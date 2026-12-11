"""10-Round Private Validation Hypergradient Diagnostic (pFedCCG-JS Reference Trajectory).

Evaluates four questions on the paper-faithful CIFAR-10 / ResNet-10-GN (N=50, beta=0.2)
setup using each client's existing held-out 20% local validation split:
  1. Exact validation hypergradients G_ij(t) = <grad F_i^val(bar_theta_i(t)), theta_j(t) - bar_theta_i(t)>.
  2. First-order agreement between G(t) and actual validation loss changes under feasible
     simplex perturbations of A_i(t).
  3. Reliability of memory-efficient CountSketch-projected hypergradients across projection
     dimensions k in {64, 256, 1024, 4096} and >= 5 seeds (no dense k x d matrix materialized).
  4. 1-round temporal transfer at (2 -> 3) and (9 -> 10): matrix similarity and actual
     validation loss improvements using G(t-1) vs G(t) under matched feasible perturbations.

Saves full checkpoints at diagnostic rounds {2, 3, 9, 10} for offline analysis and exports
all diagnostic metrics, timings, memory, and auxiliary communication overhead to CSV/JSON.
"""

import argparse
import copy
import json
import os
import resource
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
import yaml
from scipy.stats import pearsonr
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from scripts.run_pfedccg_faithful_benchmark import (
    CifarTruncated,
    _materialize_test_tensor_loader,
    compute_tv_matrix,
    evaluate_all_clients,
    evaluate_distribution_weighted,
    partition_capped_dirichlet_official,
    resolve_device,
    safe_spearman,
    set_seed,
    train_client_epochs,
)
from src.methods.chi2_ot import vectorized_aggregate_models
from src.methods.pfedccg import optimize_W_l2, pfedccg_alpha_schedule
from src.models.resnet_cifar_gn import build_pfedccg_resnet10_gn


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return float("nan")
    res = pearsonr(x, y)
    return float(getattr(res, "statistic", res[0]))


def get_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def flatten_state_params(state: dict, param_keys: List[str]) -> torch.Tensor:
    return torch.cat([state[k].detach().cpu().to(torch.float32).reshape(-1) for k in param_keys])


def load_flat_params_into_model(
    model: nn.Module,
    flat: torch.Tensor,
    param_meta: List[Tuple[str, torch.Size, int]],
) -> None:
    offset = 0
    param_dict = dict(model.named_parameters())
    with torch.no_grad():
        for name, shape, numel in param_meta:
            p = param_dict[name]
            p.copy_(flat[offset : offset + numel].view(shape).to(device=p.device, dtype=p.dtype))
            offset += numel


def eval_val_loss(model: nn.Module, val_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    non_blocking = device.type == "cuda"
    total_loss = 0.0
    total_n = 0
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            total_loss += float(criterion(model(x), y).item())
            total_n += int(y.size(0))
    return total_loss / max(total_n, 1)


def compute_val_loss_and_grad(
    model: nn.Module,
    state: dict,
    val_loader: DataLoader,
    param_keys: List[str],
    device: torch.device,
) -> Tuple[float, torch.Tensor]:
    """Compute exact full-batch validation loss and gradient vector in `param_keys` order."""
    model.load_state_dict(state)
    model.eval()
    model.zero_grad(set_to_none=True)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    non_blocking = device.type == "cuda"
    total_n = len(val_loader.dataset)
    total_loss = 0.0

    for x, y in val_loader:
        x = x.to(device, non_blocking=non_blocking)
        y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
        loss_sum = criterion(model(x), y)
        total_loss += float(loss_sum.item())
        (loss_sum / max(total_n, 1)).backward()

    param_dict = dict(model.named_parameters())
    grads = []
    for k in param_keys:
        g = param_dict[k].grad
        if g is None:
            grads.append(torch.zeros(param_dict[k].numel(), dtype=torch.float32))
        else:
            grads.append(g.detach().cpu().to(torch.float32).reshape(-1))
    model.zero_grad(set_to_none=True)
    return total_loss / max(total_n, 1), torch.cat(grads)


def select_stratified_clients(data_distributions: np.ndarray, num_select: int) -> List[int]:
    """Deterministically select `num_select` clients spanning label-entropy quantiles."""
    n = data_distributions.shape[0]
    if num_select >= n:
        return list(range(n))
    p = np.clip(data_distributions, 1e-12, 1.0)
    entropies = -np.sum(data_distributions * np.log(p), axis=1)
    order = np.argsort(entropies, kind="mergesort")
    positions = np.linspace(0, n - 1, num_select).round().astype(int)
    return [int(order[pos]) for pos in positions]


def countsketch_project_matrix(
    X: torch.Tensor,
    proj_dim: int,
    proj_seed: int,
    chunk_size: int = 262144,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Memory-efficient CountSketch projection X (N, d) -> Z (N, k) without dense k x d matrix.

    Uses chunked seeded hash buckets h(p) in {0..k-1} and Rademacher signs s(p) in {-1, +1}.
    Satisfies E[Phi^T Phi] = I_d with peak temporary buffer O(chunk_size).
    """
    n, d = X.shape
    Z = torch.zeros((n, proj_dim), dtype=torch.float32, device=device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(proj_seed) * 1000003 + int(proj_dim) * 9176 + 17)

    for start in range(0, d, chunk_size):
        end = min(start + chunk_size, d)
        c_len = end - start
        buckets = torch.randint(0, proj_dim, (c_len,), generator=gen, dtype=torch.int64)
        signs = (torch.randint(0, 2, (c_len,), generator=gen, dtype=torch.int8) * 2 - 1).to(
            torch.float32
        )
        X_chunk = X[:, start:end].to(device=device, dtype=torch.float32)
        signed_chunk = X_chunk * signs.to(device=device).unsqueeze(0)
        Z.index_add_(1, buckets.to(device=device), signed_chunk)

    return Z.cpu()


def rowwise_matrix_agreement(
    G_est: np.ndarray, G_ref: np.ndarray, top_k: int = 5
) -> Dict[str, float]:
    """Compare estimated vs reference hypergradient matrices row-by-row."""
    n = G_ref.shape[0]
    cos_list, sp_list, sign_list, topk_list = [], [], [], []
    for i in range(n):
        e = G_est[i]
        r = G_ref[i]
        en = float(np.linalg.norm(e))
        rn = float(np.linalg.norm(r))
        cos_list.append(float(np.dot(e, r) / max(en * rn, 1e-12)))
        sp_list.append(safe_spearman(e, r))
        sign_list.append(float(np.mean(np.sign(e) == np.sign(r))))

        peers = np.array([j for j in range(n) if j != i], dtype=int)
        top_e = set(peers[np.argsort(e[peers])[:top_k]].tolist())
        top_r = set(peers[np.argsort(r[peers])[:top_k]].tolist())
        topk_list.append(float(len(top_e & top_r)) / float(top_k))

    frob_ref = float(np.linalg.norm(G_ref))
    rel_frob = float(np.linalg.norm(G_est - G_ref) / max(frob_ref, 1e-12))
    return {
        "row_cos_mean": float(np.nanmean(cos_list)),
        "row_cos_med": float(np.nanmedian(cos_list)),
        "row_cos_min": float(np.nanmin(cos_list)),
        "row_spearman_mean": float(np.nanmean(sp_list)),
        "row_spearman_med": float(np.nanmedian(sp_list)),
        "sign_acc_mean": float(np.mean(sign_list)),
        "top5_overlap_mean": float(np.mean(topk_list)),
        "rel_frob_err": rel_frob,
    }


def evaluate_first_order_perturbations(
    round_num: int,
    selected_clients: List[int],
    G_exact: np.ndarray,
    A_mat: np.ndarray,
    Theta: torch.Tensor,
    Theta_bar: torch.Tensor,
    val_losses_base: np.ndarray,
    val_loaders: List[DataLoader],
    work_net: nn.Module,
    param_meta: List[Tuple[str, torch.Size, int]],
    device: torch.device,
    eps_list: List[float],
    seed: int,
) -> Tuple[List[dict], List[dict]]:
    """Diagnostic 2: Compare predicted vs actual validation loss change under simplex perturbations."""
    n = G_exact.shape[0]
    rng = np.random.default_rng(seed + round_num * 997)
    detail_rows: List[dict] = []

    for cid in selected_clients:
        g_row = G_exact[cid]
        base_loss = float(val_losses_base[cid])
        base_vec = Theta_bar[cid].to(device=device)
        peers = np.array([j for j in range(n) if j != cid], dtype=int)
        order = peers[np.argsort(g_row[peers])]

        best_peers = order[:3].tolist()
        worst_peers = order[-3:].tolist()
        rem = [int(j) for j in peers if j not in best_peers and j not in worst_peers]
        rand_peers = rng.choice(rem, size=min(4, len(rem)), replace=False).tolist()

        targets: List[Tuple[str, torch.Tensor, float]] = []
        for idx_r, j in enumerate(best_peers):
            targets.append((f"best_peer_{idx_r+1}", Theta[j].to(device=device), float(g_row[j])))
        for idx_r, j in enumerate(worst_peers):
            targets.append((f"worst_peer_{idx_r+1}", Theta[j].to(device=device), float(g_row[j])))
        for idx_r, j in enumerate(rand_peers):
            targets.append((f"rand_peer_{idx_r+1}", Theta[j].to(device=device), float(g_row[j])))
        if float(A_mat[cid, cid]) < 0.999:
            targets.append(("self_peer", Theta[cid].to(device=device), float(g_row[cid])))

        top5 = order[:5]
        targets.append(("top5_uniform", Theta[top5].mean(dim=0).to(device=device), float(np.mean(g_row[top5]))))

        for t_name, target_vec, slope in targets:
            cat = t_name.split("_")[0]
            for eps in eps_list:
                pert_vec = (1.0 - eps) * base_vec + eps * target_vec
                load_flat_params_into_model(work_net, pert_vec, param_meta)
                new_loss = eval_val_loss(work_net, val_loaders[cid], device)
                actual_df = float(new_loss - base_loss)
                pred_df = float(eps * slope)
                detail_rows.append({
                    "round": round_num,
                    "client_id": cid,
                    "target_type": t_name,
                    "target_group": cat,
                    "eps": float(eps),
                    "base_val_loss": base_loss,
                    "new_val_loss": float(new_loss),
                    "pred_delta_loss": pred_df,
                    "actual_delta_loss": actual_df,
                    "sign_match": int(np.sign(pred_df) == np.sign(actual_df)),
                })

    df = pd.DataFrame(detail_rows)
    summary_rows: List[dict] = []
    for eps in eps_list:
        sub = df[df["eps"] == float(eps)]
        pred = sub["pred_delta_loss"].to_numpy()
        act = sub["actual_delta_loss"].to_numpy()
        desc_mask = pred < 0.0
        summary_rows.append({
            "round": round_num,
            "eps": float(eps),
            "num_evals": int(len(sub)),
            "pearson_r": safe_pearson(pred, act),
            "spearman_rho": safe_spearman(pred, act),
            "sign_agreement": float(sub["sign_match"].mean()),
            "descent_hit_rate": float((act[desc_mask] < 0.0).mean()) if np.any(desc_mask) else float("nan"),
            "mean_actual_df_best": float(sub[sub["target_group"] == "best"]["actual_delta_loss"].mean()),
            "mean_actual_df_rand": float(sub[sub["target_group"] == "rand"]["actual_delta_loss"].mean()),
            "mean_actual_df_worst": float(sub[sub["target_group"] == "worst"]["actual_delta_loss"].mean()),
            "mean_actual_df_top5": float(sub[sub["target_group"] == "top5"]["actual_delta_loss"].mean()),
            "mean_pred_df_best": float(sub[sub["target_group"] == "best"]["pred_delta_loss"].mean()),
        })
    return detail_rows, summary_rows


def evaluate_projected_hypergradients(
    round_num: int,
    G_exact: np.ndarray,
    A_mat: np.ndarray,
    Grad_val: torch.Tensor,
    Theta: torch.Tensor,
    proj_dims: List[int],
    proj_seeds: List[int],
    chunk_size: int,
    device: torch.device,
) -> Tuple[List[dict], List[dict], Dict[int, List[np.ndarray]]]:
    """Diagnostic 3: CountSketch-projected hypergradients across k and >=5 projection seeds."""
    A_t = torch.from_numpy(A_mat.astype(np.float32))
    per_seed_rows: List[dict] = []
    proj_mats: Dict[int, List[np.ndarray]] = {int(k): [] for k in proj_dims}

    for k in proj_dims:
        for p_seed in proj_seeds:
            t0 = time.perf_counter()
            Z_g = countsketch_project_matrix(Grad_val, k, p_seed, chunk_size=chunk_size, device=device)
            Z_th = countsketch_project_matrix(Theta, k, p_seed, chunk_size=chunk_size, device=device)
            Z_bar = A_t @ Z_th
            G_hat = (Z_g @ Z_th.T - (Z_g * Z_bar).sum(dim=1, keepdim=True)).numpy().astype(np.float64)
            elapsed = time.perf_counter() - t0
            proj_mats[int(k)].append(G_hat)

            ag = rowwise_matrix_agreement(G_hat, G_exact, top_k=5)
            per_seed_rows.append({
                "round": round_num,
                "proj_dim": int(k),
                "proj_seed": int(p_seed),
                "proj_time_sec": float(elapsed),
                **ag,
            })

    df = pd.DataFrame(per_seed_rows)
    summary_rows: List[dict] = []
    metrics = [
        "row_cos_mean", "row_spearman_mean", "sign_acc_mean",
        "top5_overlap_mean", "rel_frob_err", "proj_time_sec",
    ]
    for k in proj_dims:
        sub = df[df["proj_dim"] == int(k)]
        row = {"round": round_num, "proj_dim": int(k), "num_seeds": int(len(sub))}
        for m in metrics:
            row[f"{m}_mean"] = float(sub[m].mean())
            row[f"{m}_std"] = float(sub[m].std(ddof=1)) if len(sub) > 1 else 0.0
        summary_rows.append(row)
    return per_seed_rows, summary_rows, proj_mats


def evaluate_temporal_transfer(
    prev_round: int,
    curr_round: int,
    selected_clients: List[int],
    G_prev: np.ndarray,
    G_curr: np.ndarray,
    prev_proj_mats: Dict[int, List[np.ndarray]],
    Theta_curr: torch.Tensor,
    Theta_bar_curr: torch.Tensor,
    val_losses_curr: np.ndarray,
    val_loaders: List[DataLoader],
    work_net: nn.Module,
    param_meta: List[Tuple[str, torch.Size, int]],
    device: torch.device,
    eps_list: List[float],
    seed: int,
) -> Tuple[dict, List[dict], List[dict]]:
    """Diagnostic 4: 1-round temporal transfer (matrix agreement + matched perturbation loss)."""
    mat_ag = rowwise_matrix_agreement(G_prev, G_curr, top_k=5)
    matrix_row = {"prev_round": prev_round, "curr_round": curr_round, **mat_ag}

    n = G_curr.shape[0]
    rng = np.random.default_rng(seed + curr_round * 7919)

    sources: List[Tuple[str, List[np.ndarray]]] = [
        ("current_exact", [G_curr]),
        ("prev_exact", [G_prev]),
    ]
    for k in sorted(prev_proj_mats.keys()):
        sources.append((f"prev_proj_k{k}", prev_proj_mats[k]))

    detail_rows: List[dict] = []
    for cid in selected_clients:
        base_loss = float(val_losses_curr[cid])
        base_vec = Theta_bar_curr[cid].to(device=device)
        peers = np.array([j for j in range(n) if j != cid], dtype=int)

        rand_top1 = rng.choice(peers, size=5, replace=False)
        for s_idx, rj in enumerate(rand_top1):
            t_vec = Theta_curr[int(rj)].to(device=device)
            for eps in eps_list:
                pert_vec = (1.0 - eps) * base_vec + eps * t_vec
                load_flat_params_into_model(work_net, pert_vec, param_meta)
                new_loss = eval_val_loss(work_net, val_loaders[cid], device)
                detail_rows.append({
                    "prev_round": prev_round, "curr_round": curr_round,
                    "client_id": cid, "source": "random_peer", "seed_idx": s_idx,
                    "move_type": "top1_peer", "eps": float(eps),
                    "actual_delta_loss": float(new_loss - base_loss),
                })

        for src_name, mat_list in sources:
            for s_idx, S_mat in enumerate(mat_list):
                order = peers[np.argsort(S_mat[cid, peers])]
                top1_vec = Theta_curr[int(order[0])].to(device=device)
                top5_vec = Theta_curr[order[:5]].mean(dim=0).to(device=device)
                for move_type, t_vec in (("top1_peer", top1_vec), ("top5_uniform", top5_vec)):
                    for eps in eps_list:
                        pert_vec = (1.0 - eps) * base_vec + eps * t_vec
                        load_flat_params_into_model(work_net, pert_vec, param_meta)
                        new_loss = eval_val_loss(work_net, val_loaders[cid], device)
                        detail_rows.append({
                            "prev_round": prev_round, "curr_round": curr_round,
                            "client_id": cid, "source": src_name, "seed_idx": s_idx,
                            "move_type": move_type, "eps": float(eps),
                            "actual_delta_loss": float(new_loss - base_loss),
                        })

    df = pd.DataFrame(detail_rows)
    summary_rows: List[dict] = []
    for (src_name, move_type, eps), grp in df.groupby(["source", "move_type", "eps"], sort=False):
        vals = grp["actual_delta_loss"].to_numpy()
        summary_rows.append({
            "prev_round": prev_round,
            "curr_round": curr_round,
            "source": str(src_name),
            "move_type": str(move_type),
            "eps": float(eps),
            "num_evals": int(len(vals)),
            "mean_delta_loss": float(np.mean(vals)),
            "median_delta_loss": float(np.median(vals)),
            "improve_rate": float(np.mean(vals < 0.0)),
        })
    return matrix_row, detail_rows, summary_rows


def run_diagnostic(
    cfg: Dict[str, Any],
    output_dir: str,
    diag_rounds: List[int],
    proj_dims: List[int],
    proj_seeds: List[int],
    eps_list: List[float],
    pert_clients: int,
    chunk_size: int,
) -> Dict[str, Any]:
    t_total_start = time.perf_counter()
    device = resolve_device(str(cfg.get("device", "auto")), int(cfg.get("num_threads", 4)))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    seed = int(cfg["seed"])
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    n_users = int(cfg["num_users"])
    n_classes = int(cfg["num_classes"])
    beta = float(cfg["beta"])
    batch_size = int(cfg["batch_size"])
    comm_rounds = int(cfg["comm_rounds"])
    local_epochs = int(cfg["local_epochs"])
    eval_every = max(1, int(cfg.get("eval_every", comm_rounds)))
    lr = float(cfg["lr"])
    momentum = float(cfg["momentum"])
    weight_decay = float(cfg["weight_decay"])
    train_ratio = float(cfg.get("train_val_ratio", 0.8))

    resolved = copy.deepcopy(cfg)
    resolved.update({
        "method": "pfedccg_js_val_hypergrad_diagnostic",
        "resolved_device": str(device),
        "output_dir": output_dir,
        "diag_rounds": diag_rounds,
        "proj_dims": proj_dims,
        "proj_seeds": proj_seeds,
        "eps_list": eps_list,
        "pert_clients": pert_clients,
        "chunk_size": chunk_size,
    })
    with open(os.path.join(output_dir, "resolved_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)

    data_root = str(cfg.get("data_root", "data/CIFAR10"))
    raw_train = CIFAR10(data_root, train=True, download=True)
    raw_test = CIFAR10(data_root, train=False, download=True)
    transform_train = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    train_images = raw_train.data
    train_labels = np.array(raw_train.targets)
    test_images = raw_test.data
    test_labels = np.array(raw_test.targets)

    # Identical RNG sequence for partition & model init as paper-faithful benchmark
    set_seed(seed)
    net_dataidx_map, cls_counts, data_distributions = partition_capped_dirichlet_official(
        train_labels, n_parties=n_users, beta=beta
    )
    tv_matrix = compute_tv_matrix(data_distributions)
    counts = np.array([len(net_dataidx_map[i]) for i in range(n_users)], dtype=np.float64)
    rho = counts / counts.sum()

    pin_mem = device.type == "cuda"
    train_loaders: List[DataLoader] = []
    val_loaders: List[DataLoader] = []
    train_counts, val_counts = [], []
    for i in range(n_users):
        idxs = net_dataidx_map[i]
        split = int(train_ratio * len(idxs))
        tr_idxs, val_idxs = idxs[:split], idxs[split:]
        train_counts.append(len(tr_idxs))
        val_counts.append(len(val_idxs))
        ds_tr = CifarTruncated(train_images[tr_idxs], train_labels[tr_idxs], transform=transform_train)
        ds_val = CifarTruncated(train_images[val_idxs], train_labels[val_idxs], transform=transform_test)
        train_loaders.append(DataLoader(ds_tr, batch_size=batch_size, shuffle=True, pin_memory=pin_mem))
        val_loaders.append(DataLoader(ds_val, batch_size=256, shuffle=False, pin_memory=pin_mem))

    selected_clients = select_stratified_clients(data_distributions, pert_clients)
    with open(os.path.join(output_dir, "partition_metadata.json"), "w", encoding="utf-8") as f:
        json.dump({
            "selected_clients": selected_clients,
            "train_counts": train_counts,
            "val_counts": val_counts,
            "rho": rho.tolist(),
            "data_distributions": data_distributions.tolist(),
        }, f, indent=2)

    test_ds = CifarTruncated(test_images, test_labels, transform=transform_test)
    test_loader = _materialize_test_tensor_loader(test_ds, batch_size=512, pin_mem=pin_mem)

    set_seed(seed)
    init_model = build_pfedccg_resnet10_gn(num_classes=n_classes).to(device)
    init_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    param_keys = [n for n, p in init_model.named_parameters() if p.requires_grad]
    param_meta = [(n, p.shape, p.numel()) for n, p in init_model.named_parameters() if p.requires_grad]
    param_dim = int(sum(m[2] for m in param_meta))
    model_bytes = sum(t.numel() * t.element_size() for t in init_state.values())

    client_states = [copy.deepcopy(init_state) for _ in range(n_users)]
    work_net = copy.deepcopy(init_model).to(device)
    eval_net = copy.deepcopy(init_model).to(device)
    active_ids = list(range(n_users))
    diag_set = set(diag_rounds)
    pair_map = {r: r - 1 for r in diag_rounds if (r - 1) in diag_set}


    traj_rows: List[dict] = []
    exact_rows: List[dict] = []
    pert_detail_all: List[dict] = []
    pert_summary_all: List[dict] = []
    proj_seed_all: List[dict] = []
    proj_summary_all: List[dict] = []
    temp_matrix_all: List[dict] = []
    temp_detail_all: List[dict] = []
    temp_summary_all: List[dict] = []

    prev_cache: Dict[int, Dict[str, Any]] = {}
    timings: Dict[str, float] = {
        "train_sec": 0.0,
        "agg_sec": 0.0,
        "test_eval_sec": 0.0,
        "diag1_exact_grad_sec": 0.0,
        "diag2_perturbations_sec": 0.0,
        "diag3_projections_sec": 0.0,
        "diag4_temporal_sec": 0.0,
        "checkpoint_save_sec": 0.0,
    }
    ckpt_sizes_mb: Dict[str, float] = {}

    print(
        f"[ValHypergradDiag] device={device} | N={n_users} | d={param_dim} ({model_bytes / 1024**2:.2f} MB) | "
        f"rounds={comm_rounds} | diag_rounds={diag_rounds} | proj_dims={proj_dims} | seeds={proj_seeds}"
    )

    for round_idx in range(comm_rounds):
        r_num = round_idx + 1
        t_tr = time.perf_counter()
        w_locals: List[dict] = []
        for cid in range(n_users):
            set_seed(seed + round_idx * 1000 + cid)
            work_net.load_state_dict(client_states[cid])
            w_c, _ = train_client_epochs(
                work_net, train_loaders[cid], device, local_epochs, lr, momentum, weight_decay
            )
            w_locals.append(w_c)
        tr_sec = time.perf_counter() - t_tr
        timings["train_sec"] += tr_sec

        t_ag = time.perf_counter()
        p_cfg = cfg["pfedccg"]
        alpha_t = pfedccg_alpha_schedule(
            round_idx,
            alpha_base=float(p_cfg["alpha_base"]),
            alpha_amp=float(p_cfg["alpha_amp"]),
            tau0=float(p_cfg["tau0"]),
            tau_scale=float(p_cfg["tau_scale"]),
        )
        A_mat = optimize_W_l2(
            rho,
            data_distributions,
            alpha_t,
            max_iters=int(p_cfg["max_iters"]),
            proj_iters=int(p_cfg["proj_iters"]),
            tol=float(p_cfg["tol"]),
        )
        global_state, pers_by_id = vectorized_aggregate_models(
            w_locals, A_mat, rho, active_ids, local_bn=False
        )
        client_states = [pers_by_id[i] for i in range(n_users)]
        ag_sec = time.perf_counter() - t_ag
        timings["agg_sec"] += ag_sec

        do_eval = (r_num % eval_every == 0) or (r_num == comm_rounds)
        pre_p = post_p = post_g = float("nan")
        if do_eval:
            t_ev = time.perf_counter()
            pre_pers, _ = evaluate_all_clients(
                eval_net, w_locals, test_loader, data_distributions, device, num_classes=n_classes
            )
            post_pers, _ = evaluate_all_clients(
                eval_net, client_states, test_loader, data_distributions, device, num_classes=n_classes
            )
            eval_net.load_state_dict(global_state)
            _, post_g = evaluate_distribution_weighted(
                eval_net, test_loader, np.full(n_classes, 1.0 / n_classes), device, num_classes=n_classes
            )
            pre_p, post_p = float(pre_pers.mean()), float(post_pers.mean())
            timings["test_eval_sec"] += time.perf_counter() - t_ev

        traj_rows.append({
            "round": r_num,
            "train_sec": tr_sec,
            "agg_sec": ag_sec,
            "pre_agg_pers_mean": pre_p,
            "post_agg_pers_mean": post_p,
            "post_agg_global_acc": post_g,
        })
        print(
            f"Round {r_num:2d}/{comm_rounds} | train={tr_sec:.1f}s | agg={ag_sec:.2f}s"
            + (f" | PreAgg={pre_p:.2f} | PostAgg={post_p:.2f} | Glob={post_g:.2f}%" if do_eval else "")
        )

        if r_num not in diag_set:
            continue

        # --- Diagnostic 1: Exact validation hypergradients ---
        t_d1 = time.perf_counter()
        val_losses = np.zeros(n_users, dtype=np.float64)
        val_grad_norms = np.zeros(n_users, dtype=np.float64)
        grad_list: List[torch.Tensor] = []
        for cid in range(n_users):
            v_loss, g_vec = compute_val_loss_and_grad(
                work_net, client_states[cid], val_loaders[cid], param_keys, device
            )
            val_losses[cid] = v_loss
            val_grad_norms[cid] = float(torch.linalg.vector_norm(g_vec).item())
            grad_list.append(g_vec)

        Grad_val = torch.stack(grad_list, dim=0)
        Theta = torch.stack([flatten_state_params(w, param_keys) for w in w_locals], dim=0)
        Theta_bar = torch.stack([flatten_state_params(w, param_keys) for w in client_states], dim=0)

        # G_ij = <g_i^val, theta_j - bar_theta_i>
        G_exact = (
            (Grad_val @ Theta.T - (Grad_val * Theta_bar).sum(dim=1, keepdim=True))
            .numpy()
            .astype(np.float64)
        )
        d1_sec = time.perf_counter() - t_d1
        timings["diag1_exact_grad_sec"] += d1_sec

        simplex_res = float(np.max(np.abs(np.sum(A_mat * G_exact, axis=1))))
        off_mask = ~np.eye(n_users, dtype=bool)
        exact_rows.append({
            "round": r_num,
            "mean_val_loss": float(val_losses.mean()),
            "mean_val_grad_norm": float(val_grad_norms.mean()),
            "simplex_identity_max_err": simplex_res,
            "frac_diag_neg": float(np.mean(np.diag(G_exact) < 0.0)),
            "frac_offdiag_neg": float(np.mean(G_exact[off_mask] < 0.0)),
            "spearman_G_vs_tv": safe_spearman(G_exact[off_mask], tv_matrix[off_mask]),
            "diag1_sec": d1_sec,
        })
        np.save(os.path.join(output_dir, f"G_exact_round_{r_num:03d}.npy"), G_exact)


        # --- Diagnostic 2: First-order agreement under feasible simplex perturbations ---
        t_d2 = time.perf_counter()
        p_det, p_sum = evaluate_first_order_perturbations(
            r_num, selected_clients, G_exact, A_mat, Theta, Theta_bar,
            val_losses, val_loaders, work_net, param_meta, device, eps_list, seed,
        )
        pert_detail_all.extend(p_det)
        pert_summary_all.extend(p_sum)
        d2_sec = time.perf_counter() - t_d2
        timings["diag2_perturbations_sec"] += d2_sec

        # --- Diagnostic 3: Memory-efficient CountSketch projections across seeds ---
        t_d3 = time.perf_counter()
        pr_seeds, pr_sum, proj_mats = evaluate_projected_hypergradients(
            r_num, G_exact, A_mat, Grad_val, Theta, proj_dims, proj_seeds, chunk_size, device
        )
        proj_seed_all.extend(pr_seeds)
        proj_summary_all.extend(pr_sum)
        d3_sec = time.perf_counter() - t_d3
        timings["diag3_projections_sec"] += d3_sec

        # --- Diagnostic 4: 1-round temporal transfer (if previous round was cached) ---
        if r_num in pair_map and pair_map[r_num] in prev_cache:
            t_d4 = time.perf_counter()
            pr = pair_map[r_num]
            prev = prev_cache.pop(pr)
            tm_row, td_rows, ts_rows = evaluate_temporal_transfer(
                pr, r_num, selected_clients, prev["G_exact"], G_exact, prev["proj_mats"],
                Theta, Theta_bar, val_losses, val_loaders, work_net, param_meta,
                device, eps_list, seed,
            )
            temp_matrix_all.append(tm_row)
            temp_detail_all.extend(td_rows)
            temp_summary_all.extend(ts_rows)
            d4_sec = time.perf_counter() - t_d4
            timings["diag4_temporal_sec"] += d4_sec
            print(
                f"  [Diag4 {pr}->{r_num}] cos={tm_row['row_cos_mean']:.3f} | "
                f"spearman={tm_row['row_spearman_mean']:.3f} | top5={tm_row['top5_overlap_mean']:.3f} | t={d4_sec:.1f}s"
            )

        if (r_num + 1) in pair_map:
            prev_cache[r_num] = {"G_exact": G_exact, "proj_mats": proj_mats}

        # --- Save full checkpoint for offline analysis ---
        t_ck = time.perf_counter()
        ckpt_path = os.path.join(ckpt_dir, f"round_{r_num:03d}.pt")
        torch.save({
            "round": r_num,
            "param_keys": param_keys,
            "A": A_mat,
            "w_locals": w_locals,
            "client_states": client_states,
            "G_exact": G_exact,
            "val_losses": val_losses,
            "val_grad_norms": val_grad_norms,
        }, ckpt_path)
        ck_sec = time.perf_counter() - t_ck
        timings["checkpoint_save_sec"] += ck_sec
        ckpt_sizes_mb[f"round_{r_num:03d}"] = os.path.getsize(ckpt_path) / (1024.0 ** 2)

        print(
            f"  [Diag R{r_num}] val_loss={val_losses.mean():.4f} | simplex_err={simplex_res:.2e} | "
            f"d1={d1_sec:.1f}s d2={d2_sec:.1f}s d3={d3_sec:.1f}s ckpt={ck_sec:.1f}s"
        )


    # --- Export CSV / JSON outputs ---
    pd.DataFrame(traj_rows).to_csv(os.path.join(output_dir, "trajectory_metrics.csv"), index=False)
    pd.DataFrame(exact_rows).to_csv(os.path.join(output_dir, "diag1_exact_hypergrad.csv"), index=False)
    pd.DataFrame(pert_detail_all).to_csv(os.path.join(output_dir, "diag2_perturbation_details.csv"), index=False)
    pd.DataFrame(pert_summary_all).to_csv(os.path.join(output_dir, "diag2_perturbation_summary.csv"), index=False)
    pd.DataFrame(proj_seed_all).to_csv(os.path.join(output_dir, "diag3_projection_per_seed.csv"), index=False)
    pd.DataFrame(proj_summary_all).to_csv(os.path.join(output_dir, "diag3_projection_summary.csv"), index=False)
    pd.DataFrame(temp_matrix_all).to_csv(os.path.join(output_dir, "diag4_temporal_matrix.csv"), index=False)
    pd.DataFrame(temp_detail_all).to_csv(os.path.join(output_dir, "diag4_temporal_perturbation_details.csv"), index=False)
    pd.DataFrame(temp_summary_all).to_csv(os.path.join(output_dir, "diag4_temporal_perturbation_summary.csv"), index=False)

    # --- Resource, memory, and auxiliary communication report ---
    comm_rows = []
    for k in proj_dims + [param_dim]:
        bytes_fp32 = int(k) * 4
        bytes_fp16 = int(k) * 2
        comm_rows.append({
            "mode": "exact_full_grad" if k == param_dim else f"countsketch_k{k}",
            "proj_dim": int(k),
            "aux_uplink_per_client_bytes_fp32": bytes_fp32,
            "aux_uplink_per_client_kb_fp32": bytes_fp32 / 1024.0,
            "aux_uplink_per_client_kb_fp16": bytes_fp16 / 1024.0,
            "aux_uplink_all_clients_mb_fp32": (n_users * bytes_fp32) / (1024.0 ** 2),
            "aux_uplink_all_clients_mb_fp16": (n_users * bytes_fp16) / (1024.0 ** 2),
            "pct_of_single_model_uplink_fp32": 100.0 * (bytes_fp32 / max(model_bytes, 1)),
            "extra_round_trips": 0,
        })
    pd.DataFrame(comm_rows).to_csv(os.path.join(output_dir, "auxiliary_comm_payload.csv"), index=False)

    timings["total_diag_sec"] = (
        timings["diag1_exact_grad_sec"]
        + timings["diag2_perturbations_sec"]
        + timings["diag3_projections_sec"]
        + timings["diag4_temporal_sec"]
    )
    timings["total_wall_sec"] = float(time.perf_counter() - t_total_start)

    gpu_peak_alloc_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2) if device.type == "cuda" else 0.0
    )
    gpu_peak_res_mb = (
        float(torch.cuda.max_memory_reserved(device)) / (1024.0 ** 2) if device.type == "cuda" else 0.0
    )
    proj_chunk_buf_mb = float(chunk_size * (8 + 4 + n_users * 4)) / (1024.0 ** 2)

    report = {
        "model_param_dim": param_dim,
        "single_model_mb": model_bytes / (1024.0 ** 2),
        "num_clients": n_users,
        "diag_rounds": diag_rounds,
        "timings_sec": timings,
        "memory_mb": {
            "peak_cpu_rss_mb": get_rss_mb(),
            "peak_gpu_allocated_mb": gpu_peak_alloc_mb,
            "peak_gpu_reserved_mb": gpu_peak_res_mb,
            "countsketch_chunk_buffer_mb": proj_chunk_buf_mb,
            "checkpoints_disk_mb": ckpt_sizes_mb,
            "checkpoints_total_disk_mb": float(sum(ckpt_sizes_mb.values())),
        },
        "auxiliary_comm": comm_rows,
        "diag1_exact_summary": exact_rows,
        "diag2_perturbation_summary": pert_summary_all,
        "diag3_projection_summary": proj_summary_all,
        "diag4_temporal_matrix": temp_matrix_all,
        "diag4_temporal_perturbation_summary": temp_summary_all,
    }
    with open(os.path.join(output_dir, "diagnostic_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(output_dir, "COMPLETED"), "w", encoding="utf-8") as f:
        f.write("status=completed\n")
    print(f"[ValHypergradDiag] Completed. Results saved to {output_dir}")
    return report


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description="10-Round Private Validation Hypergradient Diagnostic")
    p.add_argument("--config", type=str, default="configs/pfedccg_paper_faithful_cifar10.yaml")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--diag-rounds", type=str, default="2,3,9,10")
    p.add_argument("--proj-dims", type=str, default="64,256,1024,4096")
    p.add_argument("--proj-seeds", type=str, default="0,1,2,3,4")
    p.add_argument("--eps-list", type=str, default="0.02,0.05,0.1,0.2")
    p.add_argument("--pert-clients", type=int, default=16)
    p.add_argument("--chunk-size", type=int, default=262144)
    p.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    p.add_argument(
        "--output-dir",
        type=str,
        default="results/val_hypergrad_diag_cifar10_n50_b0.2_r10_seed42",
    )
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["comm_rounds"] = int(args.rounds)
    cfg["eval_every"] = int(args.eval_every)
    cfg["device"] = args.device

    run_diagnostic(
        cfg=cfg,
        output_dir=args.output_dir,
        diag_rounds=_parse_int_list(args.diag_rounds),
        proj_dims=_parse_int_list(args.proj_dims),
        proj_seeds=_parse_int_list(args.proj_seeds),
        eps_list=_parse_float_list(args.eps_list),
        pert_clients=int(args.pert_clients),
        chunk_size=int(args.chunk_size),
    )


if __name__ == "__main__":
    main()

