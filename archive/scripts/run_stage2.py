"""Stage 2 Controlled Personalized FL Benchmark Runner.

Supports: fedavg, local_only, pfedgraph, pfedccg, and chi2_ot (uncompensated
reversible chi^2-OT with median-normalized common-point squared gradient cost).

Preserves all existing scripts, configs, and methods. Supports explicit device
selection (`auto`, `cpu`, `cuda`) without code changes across hardware.
"""

import argparse
import copy
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import spearmanr
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs.default_config import ExperimentConfig
from src.core.server import Server
from src.core.train_utils import flatten_model_params, weighted_average
from src.data.dataset import load_configured_datasets
from src.data.partition import (
    DatasetSplit,
    build_generalized_test_indices,
    compute_label_histograms_and_tv,
    partition_client_indices,
    partition_personalized_test_indices,
)
from src.methods.chi2_ot import (
    _is_bn_key,
    aggregate_with_local_bn,
    build_common_grad_cost_matrix,
    chi2_ot_aggregate_models,
    compute_common_point_gradient,
    solve_chi2_ot_plan,
    vectorized_aggregate_models,
)
from src.methods.head_bv import get_head_param_keys, head_bv_aggregate_models
from src.methods.head_reot import head_reot_aggregate_models
from src.methods.layer_reot import layer_reot_aggregate_models
from src.methods.pfedccg import (
    build_S_from_head_cosine,
    optimize_W_l2,
    optimize_W_l2_from_S,
    pfedccg_alpha_schedule,
)
from src.methods.pfedgraph import (
    compute_pfedgraph_cosine_diff,
    pfedgraph_aggregate_models,
    solve_pfedgraph_matrix,
)
from src.methods.rev_entropic_ot import (
    build_centered_model_cosine_cost,
    rev_entropic_ot_aggregate_models,
    solve_reversible_sinkhorn,
)
from src.models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device_pref: str, num_threads: int = 4) -> torch.device:
    pref = device_pref.strip().lower()
    if pref == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda, but torch.cuda.is_available() is False.")
        dev = torch.device("cuda")
    elif pref == "cpu":
        dev = torch.device("cpu")
    else:
        raise ValueError(f"Unsupported device '{device_pref}'. Use 'auto', 'cpu', or 'cuda'.")
    if dev.type == "cpu" and num_threads > 0:
        torch.set_num_threads(int(num_threads))
    return dev


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def load_stage2_config(yaml_path: str, preset: Optional[str]) -> Dict[str, Any]:
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    presets = raw.pop("presets", {}) or {}
    cfg = copy.deepcopy(raw)
    if preset and preset.strip().lower() not in ("", "none"):
        if preset not in presets:
            raise ValueError(f"Unknown preset '{preset}'. Valid: {sorted(presets.keys())}")
        cfg = _deep_merge(cfg, presets[preset] or {})
        cfg["preset"] = preset
    else:
        cfg["preset"] = "none"
    return cfg


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return float("nan")
    res = spearmanr(x, y)
    return float(getattr(res, "statistic", res[0]))


def _materialize_tensor_dataset(dataset) -> TensorDataset:
    """Pre-cache a deterministic dataset (e.g. test set) into contiguous tensors once
    to eliminate repeated CPU PIL/transform overhead during evaluation."""
    loader = DataLoader(dataset, batch_size=1024, shuffle=False)
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    return TensorDataset(torch.cat(xs, dim=0), torch.cat(ys, dim=0))


def eval_model(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    non_blocking = device.type == "cuda"
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking)
            logits = model(x)
            total_loss += float(criterion(logits, y).item()) * y.size(0)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += int(y.size(0))
    if total == 0:
        return 0.0, 0.0
    return 100.0 * correct / total, total_loss / total


def evaluate_all(
    server: Server,
    method: str,
    num_users: int,
    device: torch.device,
    global_test_loader: DataLoader,
    pers_test_loaders: List[DataLoader],
    gen_test_loader: DataLoader,
    eval_net: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    net = eval_net if eval_net is not None else copy.deepcopy(server.global_model).to(device)
    if method == "local_only":
        glob_acc, glob_loss = float("nan"), float("nan")
    else:
        net.load_state_dict(server.global_state)
        glob_acc, glob_loss = eval_model(net, global_test_loader, device)

    pers_accs, pers_losses, gen_accs, gen_losses = [], [], [], []
    if method == "fedavg":
        # All clients share the exact same global model; evaluate gen_test once.
        net.load_state_dict(server.global_state)
        shared_ga, shared_gl = eval_model(net, gen_test_loader, device)
        for cid in range(num_users):
            pa, pl = eval_model(net, pers_test_loaders[cid], device)
            pers_accs.append(pa)
            pers_losses.append(pl)
            gen_accs.append(shared_ga)
            gen_losses.append(shared_gl)
    else:
        for cid in range(num_users):
            net.load_state_dict(server.personalized_states[cid])
            pa, pl = eval_model(net, pers_test_loaders[cid], device)
            ga, gl = eval_model(net, gen_test_loader, device)
            pers_accs.append(pa)
            pers_losses.append(pl)
            gen_accs.append(ga)
            gen_losses.append(gl)

    return {
        "global_acc": float(glob_acc),
        "global_loss": float(glob_loss),
        "pers_mean_acc": float(np.mean(pers_accs)),
        "pers_min_acc": float(np.min(pers_accs)),
        "pers_std_acc": float(np.std(pers_accs)),
        "pers_mean_loss": float(np.mean(pers_losses)),
        "gen_mean_acc": float(np.mean(gen_accs)),
        "gen_min_acc": float(np.min(gen_accs)),
        "gen_std_acc": float(np.std(gen_accs)),
        "gen_mean_loss": float(np.mean(gen_losses)),
        "per_client_pers_acc": {str(i): float(pers_accs[i]) for i in range(num_users)},
        "per_client_gen_acc": {str(i): float(gen_accs[i]) for i in range(num_users)},
    }


def train_local_controlled(
    net: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer_name: str,
    lr: float,
    momentum: float,
    weight_decay: float,
    local_steps: int,
    pfedgraph_cluster_vec: Optional[torch.Tensor] = None,
    pfedgraph_lam: float = 0.0,
) -> dict:
    """Train client locally with controlled optimizer & step budget on CPU or CUDA."""
    net.train()
    if optimizer_name == "sgd":
        opt = torch.optim.SGD(
            net.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    elif optimizer_name == "adam":
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    criterion = nn.CrossEntropyLoss()
    non_blocking = device.type == "cuda"
    c_vec = pfedgraph_cluster_vec.to(device, non_blocking=non_blocking) if pfedgraph_cluster_vec is not None else None

    def _step(x: torch.Tensor, y: torch.Tensor) -> None:
        x = x.to(device, non_blocking=non_blocking)
        y = y.to(device, non_blocking=non_blocking)
        opt.zero_grad()
        loss = criterion(net(x), y)
        if c_vec is not None and pfedgraph_lam > 0.0:
            flat_p = torch.cat([p.reshape(-1) for p in net.parameters() if p.requires_grad])
            loss = loss + float(pfedgraph_lam) * torch.dot(c_vec, flat_p) / torch.clamp(
                torch.linalg.norm(flat_p), min=1e-12
            )
        loss.backward()
        opt.step()

    if local_steps > 0:
        it = iter(loader)
        for _ in range(local_steps):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(loader)
                x, y = next(it)
            _step(x, y)
    else:
        for x, y in loader:
            _step(x, y)

    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def train_fedrep_controlled(
    net: nn.Module,
    loader: DataLoader,
    device: torch.device,
    head_key_set: set,
    optimizer_name: str,
    lr: float,
    momentum: float,
    weight_decay: float,
    local_steps: int,
) -> dict:
    """Faithful FedRep (Collins et al., ICML 2021) two-phase local update with matched
    total step budget: head_steps updating only the classifier head, then rep_steps
    updating only the shared representation backbone."""
    net.train()
    criterion = nn.CrossEntropyLoss()
    non_blocking = device.type == "cuda"

    total_steps = max(2, int(local_steps)) if local_steps > 0 else max(2, len(loader))
    head_steps = max(1, total_steps // 2)
    rep_steps = max(1, total_steps - head_steps)

    def _make_opt(params):
        if optimizer_name == "sgd":
            return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
        if optimizer_name == "adam":
            return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    it = iter(loader)

    def _next_batch():
        nonlocal it
        try:
            return next(it)
        except StopIteration:
            it = iter(loader)
            return next(it)

    # Phase 1: Train head with backbone frozen
    head_params = []
    for name, p in net.named_parameters():
        is_head = name in head_key_set
        p.requires_grad = is_head
        if is_head:
            head_params.append(p)
    opt_h = _make_opt(head_params)
    for _ in range(head_steps):
        x, y = _next_batch()
        x = x.to(device, non_blocking=non_blocking)
        y = y.to(device, non_blocking=non_blocking)
        opt_h.zero_grad()
        loss = criterion(net(x), y)
        loss.backward()
        opt_h.step()

    # Phase 2: Train backbone with head frozen
    rep_params = []
    for name, p in net.named_parameters():
        is_head = name in head_key_set
        p.requires_grad = not is_head
        if not is_head:
            rep_params.append(p)
    opt_r = _make_opt(rep_params)
    for _ in range(rep_steps):
        x, y = _next_batch()
        x = x.to(device, non_blocking=non_blocking)
        y = y.to(device, non_blocking=non_blocking)
        opt_r.zero_grad()
        loss = criterion(net(x), y)
        loss.backward()
        opt_r.step()

    for p in net.parameters():
        p.requires_grad = True

    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def compute_round_comm_bytes(
    method: str, m_active: int, model_bytes: int, grad_bytes: int, backbone_bytes: Optional[int] = None
) -> Tuple[int, int]:
    """Return `(comm_up_bytes, comm_down_bytes)` for one training round."""
    if method == "local_only":
        return 0, 0
    if method == "fedrep":
        b_bytes = model_bytes if backbone_bytes is None else int(backbone_bytes)
        return m_active * b_bytes, m_active * b_bytes
    if method in ("fedavg", "fedavg_ft", "pfedccg", "pfedccg_cosine", "rev_entropic_ot", "layer_reot", "head_bv", "head_reot"):
        return m_active * model_bytes, m_active * model_bytes
    if method == "pfedgraph":
        return m_active * model_bytes, m_active * (model_bytes + grad_bytes)
    if method == "chi2_ot":
        # Upload local model + common-point gradient; download personalized + global reference model
        return m_active * (model_bytes + grad_bytes), m_active * (2 * model_bytes)
    raise ValueError(f"Unsupported method: {method}")


def run_stage2(cfg: Dict[str, Any]) -> Dict[str, Any]:
    t_total_start = time.perf_counter()
    method = str(cfg["method"]).strip().lower()
    valid_methods = (
        "fedavg", "fedavg_ft", "fedrep", "local_only", "pfedgraph",
        "pfedccg", "pfedccg_cosine", "chi2_ot", "rev_entropic_ot",
        "layer_reot", "head_bv", "head_reot",
    )
    if method not in valid_methods:
        raise ValueError(f"Unsupported Stage 2 method: {method}")

    device = resolve_device(str(cfg.get("device", "auto")), int(cfg.get("num_threads", 4)))
    seed = int(cfg["seed"])
    set_seed(seed)

    exp_cfg = ExperimentConfig(
        dataset=str(cfg["dataset"]), model=str(cfg["model"]),
        num_users=int(cfg["num_users"]), alpha=float(cfg["alpha"]),
        seed=seed, global_rounds=int(cfg["global_rounds"]),
        local_epochs=1, learning_rate=float(cfg["lr"]),
        frac=float(cfg["frac"]), batch_size=int(cfg["batch_size"]),
        method="baseline",
        max_samples_per_client=cfg.get("max_samples_per_client"),
        max_test_samples=cfg.get("max_test_samples"),
    )

    out_dir = cfg.get("output_dir")
    if not out_dir:
        tag = cfg.get("preset", method)
        if tag == "none":
            tag = f"{method}_g{cfg['chi2_ot']['gamma']:g}" if method == "chi2_ot" else method
        out_dir = os.path.join("results", f"stage2_{exp_cfg.dataset}_{tag}_seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    rounds_dir = os.path.join(out_dir, "rounds")
    os.makedirs(rounds_dir, exist_ok=True)

    resolved_to_save = copy.deepcopy(cfg)
    resolved_to_save["resolved_device"] = str(device)
    resolved_to_save["output_dir"] = out_dir
    with open(os.path.join(out_dir, "resolved_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_to_save, f, sort_keys=False)

    print(
        f"[Stage2] method={method} | preset={cfg.get('preset')} | device={device} | "
        f"dataset={exp_cfg.dataset} | model={exp_cfg.model} | N={exp_cfg.num_users} | "
        f"alpha={exp_cfg.alpha} | rounds={exp_cfg.global_rounds} | opt={cfg['optimizer']} | "
        f"lr={cfg['lr']} | local_steps={cfg['local_steps']} | local_bn={cfg['local_bn']}"
    )

    dataset_train, dataset_test, train_labels, test_labels = load_configured_datasets(exp_cfg)
    dict_users = partition_client_indices(exp_cfg, dataset_train, train_labels)
    _, client_histograms, tv_matrix = compute_label_histograms_and_tv(
        dict_users, train_labels, exp_cfg.num_users, exp_cfg.num_classes
    )

    pin_mem = device.type == "cuda"
    cached_test_ds = _materialize_tensor_dataset(dataset_test)
    if exp_cfg.max_test_samples is not None and len(cached_test_ds) > exp_cfg.max_test_samples:
        test_rng = np.random.default_rng(seed + 777)
        test_indices = sorted(
            test_rng.choice(len(cached_test_ds), size=exp_cfg.max_test_samples, replace=False).tolist()
        )
        eval_test_dataset = DatasetSplit(cached_test_ds, test_indices)
    else:
        test_indices = list(range(len(cached_test_ds)))
        eval_test_dataset = cached_test_ds

    eval_test_labels = test_labels[test_indices]
    pers_test_idcs = partition_personalized_test_indices(
        dict_users, train_labels, eval_test_labels, exp_cfg.num_users, exp_cfg.num_classes, seed=seed
    )
    gen_test_indices = build_generalized_test_indices(
        test_labels, num_classes=exp_cfg.num_classes, seed=seed, max_test_samples=exp_cfg.max_test_samples
    )

    train_loaders = [
        DataLoader(
            DatasetSplit(dataset_train, dict_users[i]),
            batch_size=min(exp_cfg.batch_size, max(1, len(dict_users[i]))),
            shuffle=True,
            drop_last=len(dict_users[i]) >= exp_cfg.batch_size,
            pin_memory=pin_mem,
        )
        for i in range(exp_cfg.num_users)
    ]
    pers_test_loaders = [
        DataLoader(
            DatasetSplit(eval_test_dataset, pers_test_idcs[i]),
            batch_size=512, shuffle=False, pin_memory=pin_mem,
        )
        for i in range(exp_cfg.num_users)
    ]
    gen_test_loader = DataLoader(
        DatasetSplit(cached_test_ds, gen_test_indices),
        batch_size=512, shuffle=False, pin_memory=pin_mem,
    )
    global_test_loader = DataLoader(
        eval_test_dataset, batch_size=512, shuffle=False, pin_memory=pin_mem,
    )

    set_seed(seed)
    base_model = build_model(exp_cfg).to(device)
    model_bytes = sum(t.numel() * t.element_size() for t in base_model.state_dict().values())
    grad_bytes = sum(p.numel() * p.element_size() for p in base_model.parameters() if p.requires_grad)
    param_keys = [n for n, p in base_model.named_parameters() if p.requires_grad]
    head_keys = get_head_param_keys(list(base_model.state_dict().keys()), param_keys, exclude_bn=bool(cfg.get("local_bn", True)))
    head_key_set = set(head_keys)
    head_bytes = sum(base_model.state_dict()[k].numel() * base_model.state_dict()[k].element_size() for k in head_keys)
    backbone_bytes = max(0, model_bytes - head_bytes)

    server = Server(global_model=base_model, device=device, num_users=exp_cfg.num_users)
    init_global_state = copy.deepcopy(server.global_state)
    static_S_cos: Optional[np.ndarray] = None
    # Single reusable models on target device (zero per-client/per-round model allocation)
    work_net = copy.deepcopy(base_model).to(device)
    eval_net = copy.deepcopy(base_model).to(device)
    pfedgraph_cluster_vecs: Dict[int, torch.Tensor] = {}

    r0_t = time.perf_counter()
    r0_eval = evaluate_all(
        server, method, exp_cfg.num_users, device, global_test_loader, pers_test_loaders, gen_test_loader,
        eval_net=eval_net,
    )
    init_down = exp_cfg.num_users * model_bytes
    init_up = (exp_cfg.num_users * exp_cfg.num_classes * 8) if method == "pfedccg" else 0
    cum_comm_bytes = init_up + init_down
    rows: List[dict] = [{
        "round": 0, "method": method, "device": str(device),
        "global_acc": r0_eval["global_acc"], "global_loss": r0_eval["global_loss"],
        "pers_mean_acc": r0_eval["pers_mean_acc"], "pers_min_acc": r0_eval["pers_min_acc"],
        "pers_std_acc": r0_eval["pers_std_acc"], "pers_mean_loss": r0_eval["pers_mean_loss"],
        "gen_mean_acc": r0_eval["gen_mean_acc"], "gen_min_acc": r0_eval["gen_min_acc"],
        "gen_std_acc": r0_eval["gen_std_acc"], "gen_mean_loss": r0_eval["gen_mean_loss"],
        "round_time_sec": time.perf_counter() - r0_t, "agg_time_sec": 0.0,
        "comm_up_bytes": init_up, "comm_down_bytes": init_down,
        "comm_total_bytes": init_up + init_down, "cum_comm_mb": cum_comm_bytes / (1024.0 ** 2),
        "spearman_cost_tv": float("nan"), "weighted_offdiag_tv": float("nan"),
        "A_diag_min": float("nan"), "A_diag_med": float("nan"), "A_diag_max": float("nan"),
    }]
    print(
        f"Round   0/{exp_cfg.global_rounds} | Glob={r0_eval['global_acc']:5.2f}% | "
        f"Pers Mean/Min={r0_eval['pers_mean_acc']:5.2f}%/{r0_eval['pers_min_acc']:5.2f}% | "
        f"Gen={r0_eval['gen_mean_acc']:5.2f}%"
    )

    local_bn = bool(cfg.get("local_bn", True))
    local_steps = int(cfg.get("local_steps", 20))
    eval_every = max(1, int(cfg.get("eval_every", 1)))
    opt_name = str(cfg.get("optimizer", "sgd")).strip().lower()
    lr = float(cfg["lr"])
    momentum = float(cfg.get("momentum", 0.9))
    weight_decay = float(cfg.get("weight_decay", 0.0))

    best_pers_mean = float(r0_eval["pers_mean_acc"])
    best_gen_mean = float(r0_eval["gen_mean_acc"])
    best_glob = float(r0_eval["global_acc"])
    layer_reot_block_rows: List[dict] = []
    head_bv_diag_rows: List[dict] = []
    head_reot_diag_rows: List[dict] = []
    per_client_eval_rows: List[dict] = [{
        "round": 0,
        "per_client_pers_acc": json.dumps(r0_eval["per_client_pers_acc"]),
        "per_client_gen_acc": json.dumps(r0_eval["per_client_gen_acc"]),
    }]

    for round_idx in range(exp_cfg.global_rounds):
        r_num = round_idx + 1
        t_round = time.perf_counter()

        rng = np.random.default_rng(seed + round_idx)
        active = sorted(
            int(x) for x in rng.choice(exp_cfg.num_users, exp_cfg.num_active_clients, replace=False)
        )
        m = len(active)
        counts = np.array([len(dict_users[c]) for c in active], dtype=np.float64)
        rho = counts / max(float(counts.sum()), 1e-12)

        w_locals: List[dict] = []
        active_deltas: List[np.ndarray] = []
        common_grads: List[np.ndarray] = []
        glob_vec = flatten_model_params(server.global_model) if method == "pfedgraph" else None

        for cid in active:
            if method == "chi2_ot":
                set_seed(seed + round_idx * 1000 + cid)
                g_c = compute_common_point_gradient(
                    server.global_model, train_loaders[cid], device,
                    max_batches=int(cfg["chi2_ot"].get("grad_probe_batches", 8)),
                    work_model=work_net, ref_state=server.global_state,
                )
                common_grads.append(g_c)

            set_seed(seed + round_idx * 1000 + cid)
            init_state = server.global_state if method in ("fedavg", "fedavg_ft") else server.personalized_states[cid]
            work_net.load_state_dict(init_state)

            if method == "fedrep":
                w_c = train_fedrep_controlled(
                    work_net, train_loaders[cid], device, head_key_set,
                    opt_name, lr, momentum, weight_decay, local_steps,
                )
            else:
                c_vec = pfedgraph_cluster_vecs.get(cid) if (method == "pfedgraph" and round_idx > 0) else None
                lam_pg = float(cfg["pfedgraph"].get("lam", 0.01)) if method == "pfedgraph" else 0.0
                w_c = train_local_controlled(
                    work_net, train_loaders[cid], device, opt_name, lr, momentum, weight_decay,
                    local_steps, pfedgraph_cluster_vec=c_vec, pfedgraph_lam=lam_pg,
                )
            w_locals.append(w_c)
            if method == "pfedgraph":
                active_deltas.append(flatten_model_params(work_net) - glob_vec)

        t_agg = time.perf_counter()
        A_mat: Optional[np.ndarray] = None
        C_diag_mat: Optional[np.ndarray] = None

        if method in ("fedavg", "fedavg_ft"):
            server.aggregate_fedavg(w_locals, counts.tolist(), round_num=r_num)
        elif method == "fedrep":
            w_glob = weighted_average(w_locals, rho)
            pers_by_id = {}
            for pos, cid in enumerate(active):
                p_state = {}
                for k in w_glob.keys():
                    if k in head_key_set or (local_bn and _is_bn_key(k, include_affine=True)):
                        p_state[k] = w_locals[pos][k].detach().cpu().clone()
                    else:
                        p_state[k] = w_glob[k].clone()
                pers_by_id[cid] = p_state
            server.update_from_tca(w_glob, pers_by_id, round_num=r_num)
        elif method == "local_only":
            server.update_from_local_only(
                {cid: w_locals[pos] for pos, cid in enumerate(active)}, round_num=r_num
            )
        elif method == "pfedccg":
            p_cfg = cfg["pfedccg"]
            alpha_t = pfedccg_alpha_schedule(
                round_idx,
                alpha_base=float(p_cfg["alpha_base"]), alpha_amp=float(p_cfg["alpha_amp"]),
                tau0=float(p_cfg["tau0"]), tau_scale=float(p_cfg["tau_scale"]),
            )
            A_mat = optimize_W_l2(
                rho, client_histograms[active], alpha_t,
                max_iters=int(p_cfg["max_iters"]), proj_iters=int(p_cfg["proj_iters"]),
                tol=float(p_cfg["tol"]),
            )
            w_glob, pers_by_id = vectorized_aggregate_models(
                w_locals, A_mat, rho, active, local_bn=local_bn
            )
            server.update_from_pfedccg(w_glob, pers_by_id, round_num=r_num)
        elif method == "pfedccg_cosine":
            p_cfg = cfg["pfedccg"]
            if static_S_cos is None:
                # Build static similarity template from Round-1 classifier-head updates (pFedCCG Table 4)
                head_deltas_r1 = []
                for pos in range(m):
                    parts = [
                        (w_locals[pos][k].detach().cpu().to(dtype=torch.float64) - init_global_state[k].detach().cpu().to(dtype=torch.float64)).reshape(-1).numpy()
                        for k in head_keys
                    ]
                    head_deltas_r1.append(np.concatenate(parts, axis=0))
                S_active_r1 = build_S_from_head_cosine(head_deltas_r1)
                static_S_cos = np.eye(exp_cfg.num_users, dtype=np.float64)
                for p_i, cid_i in enumerate(active):
                    for p_j, cid_j in enumerate(active):
                        static_S_cos[cid_i, cid_j] = S_active_r1[p_i, p_j]
                np.save(os.path.join(out_dir, "pfedccg_cosine_similarity_matrix.npy"), static_S_cos)
            S_act = static_S_cos[np.ix_(active, active)]
            C_diag_mat = 1.0 - S_act
            alpha_t = pfedccg_alpha_schedule(
                round_idx,
                alpha_base=float(p_cfg["alpha_base"]), alpha_amp=float(p_cfg["alpha_amp"]),
                tau0=float(p_cfg["tau0"]), tau_scale=float(p_cfg["tau_scale"]),
            )
            A_mat = optimize_W_l2_from_S(
                rho, S_act, alpha_t,
                max_iters=int(p_cfg["max_iters"]), proj_iters=int(p_cfg["proj_iters"]),
                tol=float(p_cfg["tol"]),
            )
            w_glob, pers_by_id = vectorized_aggregate_models(
                w_locals, A_mat, rho, active, local_bn=local_bn
            )
            server.update_from_pfedccg(w_glob, pers_by_id, round_num=r_num)
        elif method == "pfedgraph":
            diff_mat = compute_pfedgraph_cosine_diff(active_deltas)
            C_diag_mat = diff_mat
            A_mat = solve_pfedgraph_matrix(diff_mat, rho, alpha=float(cfg["pfedgraph"]["alpha"]))
            w_glob, pers_by_id, pfedgraph_cluster_vecs = pfedgraph_aggregate_models(
                w_locals, A_mat, rho, active, param_keys, local_bn=local_bn
            )
            server.update_from_tca(w_glob, pers_by_id, round_num=r_num)
        elif method == "chi2_ot":
            C_norm, _ = build_common_grad_cost_matrix(common_grads)
            C_diag_mat = C_norm
            A_mat, _ = solve_chi2_ot_plan(C_norm, rho, gamma=float(cfg["chi2_ot"]["gamma"]))
            w_glob, pers_by_id = chi2_ot_aggregate_models(
                w_locals, A_mat, rho, active, local_bn=local_bn
            )
            server.update_from_tca(w_glob, pers_by_id, round_num=r_num)
        elif method == "rev_entropic_ot":
            w_glob_tmp = weighted_average(w_locals, rho)
            C_cos = build_centered_model_cosine_cost(w_locals, w_glob_tmp, param_keys)
            C_diag_mat = C_cos
            eps_reg = float(cfg.get("rev_entropic_ot", {}).get("eps_reg", 0.25))
            A_mat, _ = solve_reversible_sinkhorn(C_cos, rho, eps_reg=eps_reg)
            w_glob, pers_by_id = rev_entropic_ot_aggregate_models(
                w_locals, A_mat, rho, active, local_bn=local_bn
            )
            server.update_from_tca(w_glob, pers_by_id, round_num=r_num)
        elif method == "layer_reot":
            tv_act = tv_matrix[np.ix_(active, active)] if m > 1 else None
            lr_gamma = float(cfg.get("layer_reot", {}).get("gamma", 0.05))
            w_glob, pers_by_id, C_by_blk, A_by_blk, blk_stats = layer_reot_aggregate_models(
                w_locals, rho, active, param_keys, gamma=lr_gamma,
                tv_active=tv_act, local_bn=local_bn,
            )
            server.update_from_tca(w_glob, pers_by_id, round_num=r_num)
            for b_row in blk_stats:
                layer_reot_block_rows.append({"round": r_num, **b_row})
            if r_num in (1, exp_cfg.global_rounds) or (r_num % eval_every == 0):
                npz_payload = {}
                for bname, C_b in C_by_blk.items():
                    npz_payload[f"C_{bname}"] = C_b
                for bname, A_b in A_by_blk.items():
                    npz_payload[f"A_{bname}"] = A_b
                np.savez_compressed(
                    os.path.join(rounds_dir, f"layer_reot_mats_round_{r_num:03d}.npz"),
                    **npz_payload,
                )
            # Track the final (deepest/classifier) block in main round_metrics.csv summary cols
            if blk_stats:
                last_blk = blk_stats[-1]["block"]
                A_mat = A_by_blk[last_blk]
                C_diag_mat = C_by_blk[last_blk]
        elif method == "head_bv":
            hbv_gamma = float(cfg.get("head_bv", {}).get("gamma", 0.05))
            w_glob, pers_by_id, C_head, W_mat, hbv_stats = head_bv_aggregate_models(
                w_locals, rho, active, param_keys, gamma=hbv_gamma, local_bn=local_bn,
            )
            server.update_from_tca(w_glob, pers_by_id, round_num=r_num)
            A_mat = W_mat
            C_diag_mat = C_head
            if r_num in (1, exp_cfg.global_rounds) or (r_num % eval_every == 0):
                np.save(os.path.join(rounds_dir, f"A_round_{r_num:03d}.npy"), W_mat)
                np.save(os.path.join(rounds_dir, f"C_head_round_{r_num:03d}.npy"), C_head)
            head_bv_diag_rows.append({
                "round": r_num,
                "head_relative_drift": hbv_stats["head_relative_drift"],
                "conservation_err_l1": hbv_stats["conservation_err_l1"],
                "conservation_err_l2": hbv_stats["conservation_err_l2"],
                "model_conservation_rel_l2": hbv_stats["model_conservation_rel_l2"],
                "neff_min": hbv_stats["neff_min"],
                "neff_med": hbv_stats["neff_med"],
                "neff_max": hbv_stats["neff_max"],
                "diag_per_client": json.dumps(hbv_stats["diag_per_client"]),
                "neff_per_client": json.dumps(hbv_stats["neff_per_client"]),
            })
        elif method == "head_reot":
            hr_eps = float(cfg.get("head_reot", {}).get("eps_reg", 0.25))
            w_glob, pers_by_id, D_head_cos, A_hr, hr_stats = head_reot_aggregate_models(
                w_locals, rho, active, param_keys, eps_reg=hr_eps, local_bn=local_bn,
            )
            server.update_from_tca(w_glob, pers_by_id, round_num=r_num)
            A_mat = A_hr
            C_diag_mat = D_head_cos
            if r_num in (1, exp_cfg.global_rounds) or (r_num % eval_every == 0):
                np.save(os.path.join(rounds_dir, f"A_round_{r_num:03d}.npy"), A_hr)
                np.save(os.path.join(rounds_dir, f"D_head_cos_round_{r_num:03d}.npy"), D_head_cos)
            head_reot_diag_rows.append({
                "round": r_num,
                "conservation_err_l1": hr_stats["conservation_err_l1"],
                "conservation_err_l2": hr_stats["conservation_err_l2"],
                "model_conservation_rel_l2": hr_stats["model_conservation_rel_l2"],
                "neff_min": hr_stats["neff_min"],
                "neff_med": hr_stats["neff_med"],
                "neff_max": hr_stats["neff_max"],
                "diag_per_client": json.dumps(hr_stats["diag_per_client"]),
                "neff_per_client": json.dumps(hr_stats["neff_per_client"]),
            })

        agg_time_sec = time.perf_counter() - t_agg

        sp_cost_tv, w_off_tv = float("nan"), float("nan")
        d_min, d_med, d_max = float("nan"), float("nan"), float("nan")
        if A_mat is not None and m > 1:
            diag = np.diag(A_mat)
            d_min, d_med, d_max = float(diag.min()), float(np.median(diag)), float(diag.max())
            tv_act = tv_matrix[np.ix_(active, active)]
            off_mask = ~np.eye(m, dtype=bool)
            off_w = np.maximum(A_mat[off_mask], 0.0)
            if float(off_w.sum()) > 1e-12:
                w_off_tv = float(np.sum(off_w * tv_act[off_mask]) / float(off_w.sum()))
            if C_diag_mat is not None:
                iu, ju = np.triu_indices(m, k=1)
                sp_cost_tv = safe_spearman(C_diag_mat[iu, ju], tv_act[iu, ju])
            if r_num in (1, exp_cfg.global_rounds) or r_num % 25 == 0:
                np.save(os.path.join(rounds_dir, f"A_round_{r_num:03d}.npy"), A_mat)

        do_eval = (r_num % eval_every == 0) or (r_num == exp_cfg.global_rounds)
        if do_eval:
            if method == "fedavg_ft":
                # Local fine-tuning from current global model without mutating server.global_state
                for cid_ft in range(exp_cfg.num_users):
                    set_seed(seed + round_idx * 10000 + cid_ft)
                    work_net.load_state_dict(server.global_state)
                    ft_state = train_local_controlled(
                        work_net, train_loaders[cid_ft], device, opt_name, lr, momentum, weight_decay, local_steps
                    )
                    server.personalized_states[cid_ft] = ft_state
            ev = evaluate_all(
                server, method, exp_cfg.num_users, device, global_test_loader, pers_test_loaders, gen_test_loader,
                eval_net=eval_net,
            )
            best_pers_mean = max(best_pers_mean, ev["pers_mean_acc"])
            best_gen_mean = max(best_gen_mean, ev["gen_mean_acc"])
            if np.isfinite(ev["global_acc"]):
                best_glob = ev["global_acc"] if np.isnan(best_glob) else max(best_glob, ev["global_acc"])
            per_client_eval_rows.append({
                "round": r_num,
                "per_client_pers_acc": json.dumps(ev["per_client_pers_acc"]),
                "per_client_gen_acc": json.dumps(ev["per_client_gen_acc"]),
            })
        else:
            ev = {k: float("nan") for k in (
                "global_acc", "global_loss", "pers_mean_acc", "pers_min_acc", "pers_std_acc",
                "pers_mean_loss", "gen_mean_acc", "gen_min_acc", "gen_std_acc", "gen_mean_loss",
            )}

        up_b, down_b = compute_round_comm_bytes(method, m, model_bytes, grad_bytes, backbone_bytes=backbone_bytes)
        cum_comm_bytes += up_b + down_b
        r_time = time.perf_counter() - t_round

        rows.append({
            "round": r_num, "method": method, "device": str(device),
            "global_acc": ev["global_acc"], "global_loss": ev["global_loss"],
            "pers_mean_acc": ev["pers_mean_acc"], "pers_min_acc": ev["pers_min_acc"],
            "pers_std_acc": ev["pers_std_acc"], "pers_mean_loss": ev["pers_mean_loss"],
            "gen_mean_acc": ev["gen_mean_acc"], "gen_min_acc": ev["gen_min_acc"],
            "gen_std_acc": ev["gen_std_acc"], "gen_mean_loss": ev["gen_mean_loss"],
            "round_time_sec": r_time, "agg_time_sec": agg_time_sec,
            "comm_up_bytes": up_b, "comm_down_bytes": down_b,
            "comm_total_bytes": up_b + down_b, "cum_comm_mb": cum_comm_bytes / (1024.0 ** 2),
            "spearman_cost_tv": sp_cost_tv, "weighted_offdiag_tv": w_off_tv,
            "A_diag_min": d_min, "A_diag_med": d_med, "A_diag_max": d_max,
        })
        if do_eval:
            print(
                f"Round {r_num:3d}/{exp_cfg.global_rounds} | Glob={ev['global_acc']:5.2f}% | "
                f"Pers Mean/Min={ev['pers_mean_acc']:5.2f}%/{ev['pers_min_acc']:5.2f}% | "
                f"Gen={ev['gen_mean_acc']:5.2f}% | t={r_time:.1f}s (agg={agg_time_sec:.2f}s) | comm={cum_comm_bytes/(1024**2):.1f}MB"
            )
        else:
            print(
                f"Round {r_num:3d}/{exp_cfg.global_rounds} | [eval skipped] | "
                f"t={r_time:.1f}s (agg={agg_time_sec:.2f}s) | comm={cum_comm_bytes/(1024**2):.1f}MB"
            )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "round_metrics.csv"), index=False)
    pd.DataFrame(per_client_eval_rows).to_csv(
        os.path.join(out_dir, "per_client_accuracies.csv"), index=False
    )
    if layer_reot_block_rows:
        pd.DataFrame(layer_reot_block_rows).to_csv(
            os.path.join(out_dir, "layer_reot_block_metrics.csv"), index=False
        )
    if head_bv_diag_rows:
        pd.DataFrame(head_bv_diag_rows).to_csv(
            os.path.join(out_dir, "head_bv_diagnostics.csv"), index=False
        )
    if head_reot_diag_rows:
        pd.DataFrame(head_reot_diag_rows).to_csv(
            os.path.join(out_dir, "head_reot_diagnostics.csv"), index=False
        )

    last = rows[-1]
    summary = {
        "run_name": os.path.basename(out_dir.rstrip("/")),
        "method": method,
        "preset": cfg.get("preset", "none"),
        "gamma": (
            float(cfg["chi2_ot"]["gamma"]) if method == "chi2_ot"
            else (
                float(cfg.get("layer_reot", {}).get("gamma", 0.05)) if method == "layer_reot"
                else (float(cfg.get("head_bv", {}).get("gamma", 0.05)) if method == "head_bv" else float("nan"))
            )
        ),
        "eps_reg": (
            float(cfg.get("rev_entropic_ot", {}).get("eps_reg", 0.25)) if method == "rev_entropic_ot"
            else (float(cfg.get("head_reot", {}).get("eps_reg", 0.25)) if method == "head_reot" else float("nan"))
        ),
        "device": str(device),
        "rounds": exp_cfg.global_rounds,
        "final_global_acc": float(last["global_acc"]),
        "best_global_acc": float(best_glob),
        "final_pers_mean_acc": float(last["pers_mean_acc"]),
        "final_pers_min_acc": float(last["pers_min_acc"]),
        "best_pers_mean_acc": float(best_pers_mean),
        "final_gen_mean_acc": float(last["gen_mean_acc"]),
        "best_gen_mean_acc": float(best_gen_mean),
        "total_time_sec": float(time.perf_counter() - t_total_start),
        "mean_agg_time_sec": float(df.loc[df["round"] > 0, "agg_time_sec"].mean()),
        "cum_comm_mb": float(last["cum_comm_mb"]),
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "COMPLETED"), "w", encoding="utf-8") as f:
        f.write(f"method={method}\nrounds={exp_cfg.global_rounds}\ndevice={device}\n")
    print(f"[Stage2] Done. Artifacts saved to {out_dir}")
    return summary


def main():
    p = argparse.ArgumentParser(description="Stage 2 Controlled PFL Runner")
    p.add_argument("--config", type=str, default="configs/stage2_config.yaml")
    p.add_argument("--preset", type=str, default="none")
    p.add_argument("--method", type=str, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--eps-reg", type=float, default=None)
    p.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"])
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--local-steps", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--num-threads", type=int, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    args = p.parse_args()

    cfg = load_stage2_config(args.config, args.preset)
    if args.method is not None:
        cfg["method"] = args.method
    if args.gamma is not None:
        cfg.setdefault("chi2_ot", {})["gamma"] = float(args.gamma)
        cfg.setdefault("layer_reot", {})["gamma"] = float(args.gamma)
        cfg.setdefault("head_bv", {})["gamma"] = float(args.gamma)
    if args.eps_reg is not None:
        cfg.setdefault("rev_entropic_ot", {})["eps_reg"] = float(args.eps_reg)
        cfg.setdefault("head_reot", {})["eps_reg"] = float(args.eps_reg)
    if args.device is not None:
        cfg["device"] = args.device
    if args.rounds is not None:
        cfg["global_rounds"] = int(args.rounds)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.local_steps is not None:
        cfg["local_steps"] = int(args.local_steps)
    if args.eval_every is not None:
        cfg["eval_every"] = int(args.eval_every)
    if args.num_threads is not None:
        cfg["num_threads"] = int(args.num_threads)
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir

    run_stage2(cfg)


if __name__ == "__main__":
    main()


