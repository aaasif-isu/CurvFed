"""Paper-Faithful pFedCCG Benchmark Runner (CIFAR-10 / ResNet-10-GN, N=50, beta=0.2).

Matches YinHonb/pFedCCG (`Data/cifar_dataset.py`, `Data/data_partition.py`,
`model/cifar_model.py`, `evaluate/evaluate_classification.py`,
`pFedCCG/pFedCCG_classification.py`, `pFedCCG/utils.py`) exactly while comparing:
  - local_only
  - pfedccg_js
  - head_reot (epsilon=0.25, unchanged)

Records three strictly separated evaluation protocols:
  1. Current-round pre-aggregation (after local training, before aggregation)
  2. Current-round post-aggregation (after aggregation, before next local training)
  3. Official client-wise running-best (matching pFedCCG_classification.py)
"""

import argparse
import copy
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
import yaml
from scipy.stats import spearmanr
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.datasets import CIFAR10

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.train_utils import weighted_average
from src.methods.chi2_ot import vectorized_aggregate_models
from src.methods.head_reot import head_reot_aggregate_models
from src.methods.pfedccg import optimize_W_l2, pfedccg_alpha_schedule
from src.models.resnet_cifar_gn import build_pfedccg_resnet10_gn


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
            raise RuntimeError("Requested --device cuda, but CUDA is unavailable.")
        dev = torch.device("cuda")
    elif pref == "cpu":
        dev = torch.device("cpu")
    else:
        raise ValueError(f"Unsupported device: {device_pref}")
    if dev.type == "cpu" and num_threads > 0:
        torch.set_num_threads(int(num_threads))
    return dev


class CifarTruncated(Dataset):
    """Exact match to YinHonb/pFedCCG/Data/cifar_dataset.py:Cifar_Truncated."""

    def __init__(self, data: np.ndarray, labels: np.ndarray, transform=None):
        self.data = data
        self.labels = labels
        self.transform = transform

    def __getitem__(self, index: int):
        img, target = self.data[index], int(self.labels[index])
        if self.transform is not None:
            img = self.transform(img)
        return img, target

    def __len__(self) -> int:
        return len(self.data)


def partition_capped_dirichlet_official(
    train_label: np.ndarray, n_parties: int, beta: float, min_require_size: int = 10
) -> Tuple[Dict[int, List[int]], np.ndarray, np.ndarray]:
    """Exact match to YinHonb/pFedCCG/Data/data_partition.py (`partition == 'noniid'`)."""
    N = int(train_label.shape[0])
    K = int(train_label.max() + 1)
    min_size = 0
    idx_batch: List[List[int]] = []

    while min_size < min_require_size:
        idx_batch = [[] for _ in range(n_parties)]
        for k in range(K):
            idx_k = np.where(train_label == k)[0]
            np.random.shuffle(idx_k)
            proportions = np.random.dirichlet(np.repeat(beta, n_parties))
            proportions = np.array(
                [p * (len(idx_j) < N / n_parties) for p, idx_j in zip(proportions, idx_batch)]
            )
            proportions = proportions / proportions.sum()
            split_pts = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            idx_batch = [
                idx_j + idx.tolist()
                for idx_j, idx in zip(idx_batch, np.split(idx_k, split_pts))
            ]
            min_size = min(len(idx_j) for idx_j in idx_batch)

    net_dataidx_map: Dict[int, List[int]] = {}
    cls_counts = np.zeros((n_parties, K), dtype=np.int64)
    for j in range(n_parties):
        np.random.shuffle(idx_batch[j])
        net_dataidx_map[j] = idx_batch[j]
        cls_counts[j] = np.bincount(train_label[idx_batch[j]], minlength=K)

    data_distributions = cls_counts.astype(np.float64) / np.maximum(
        cls_counts.sum(axis=1, keepdims=True), 1.0
    )
    return net_dataidx_map, cls_counts, data_distributions


def compute_tv_matrix(histograms: np.ndarray) -> np.ndarray:
    n = histograms.shape[0]
    tv = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            v = 0.5 * float(np.sum(np.abs(histograms[i] - histograms[j])))
            tv[i, j] = tv[j, i] = v
    return tv


def _materialize_test_tensor_loader(test_ds: Dataset, batch_size: int, pin_mem: bool) -> DataLoader:
    loader = DataLoader(test_ds, batch_size=1024, shuffle=False)
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    return DataLoader(
        TensorDataset(torch.cat(xs, dim=0), torch.cat(ys, dim=0)),
        batch_size=batch_size, shuffle=False, pin_memory=pin_mem,
    )


def evaluate_distribution_weighted(
    model: nn.Module,
    test_loader: DataLoader,
    data_dist: np.ndarray,
    device: torch.device,
    num_classes: int = 10,
) -> Tuple[float, float]:
    """Exact match to YinHonb/pFedCCG/evaluate/evaluate_classification.py:compute_local_test_accuracy.
    Returns `(personalized_acc_pct, generalized_acc_pct)` in [0, 100]."""
    model.eval()
    non_blocking = device.type == "cuda"
    total_per_cls = torch.zeros(num_classes, dtype=torch.int64, device=device)
    correct_per_cls = torch.zeros(num_classes, dtype=torch.int64, device=device)

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            preds = model(x).argmax(dim=1)
            correct_mask = preds == y
            total_per_cls.scatter_add_(0, y, torch.ones_like(y))
            correct_per_cls.scatter_add_(0, y, correct_mask.to(dtype=torch.int64))

    tot_np = total_per_cls.cpu().numpy().astype(np.float64)
    cor_np = correct_per_cls.cpu().numpy().astype(np.float64)
    pers_acc = 100.0 * float((cor_np * data_dist).sum() / max((tot_np * data_dist).sum(), 1e-12))
    gen_acc = 100.0 * float(cor_np.sum() / max(tot_np.sum(), 1e-12))
    return pers_acc, gen_acc


def evaluate_all_clients(
    eval_net: nn.Module,
    client_states: List[dict],
    test_loader: DataLoader,
    data_distributions: np.ndarray,
    device: torch.device,
    num_classes: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(client_states)
    pers = np.zeros(n, dtype=np.float64)
    gen = np.zeros(n, dtype=np.float64)
    for i in range(n):
        eval_net.load_state_dict(client_states[i])
        pers[i], gen[i] = evaluate_distribution_weighted(
            eval_net, test_loader, data_distributions[i], device, num_classes=num_classes
        )
    return pers, gen


def train_client_epochs(
    net: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    momentum: float,
    weight_decay: float,
) -> Tuple[dict, int]:
    """Exact match to YinHonb/pFedCCG/pFedCCG/pFedCCG_classification.py:local_train."""
    net.train()
    opt = torch.optim.SGD(
        filter(lambda p: p.requires_grad, net.parameters()),
        lr=lr, momentum=momentum, weight_decay=weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    non_blocking = device.type == "cuda"
    steps = 0
    for _ in range(epochs):
        for x, y in loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            opt.zero_grad()
            loss = criterion(net(x), y)
            loss.backward()
            opt.step()
            steps += 1
    state_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return state_cpu, steps


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return float("nan")
    res = spearmanr(x, y)
    return float(getattr(res, "statistic", res[0]))


def run_faithful_experiment(cfg: Dict[str, Any], method: str, output_dir: str) -> Dict[str, Any]:
    method = method.strip().lower()
    if method not in ("local_only", "pfedccg_js", "head_reot"):
        raise ValueError(f"Unsupported method: {method}")

    t_start = time.perf_counter()
    device = resolve_device(str(cfg.get("device", "auto")), int(cfg.get("num_threads", 4)))
    seed = int(cfg["seed"])
    set_seed(seed)

    os.makedirs(output_dir, exist_ok=True)
    rounds_dir = os.path.join(output_dir, "rounds")
    os.makedirs(rounds_dir, exist_ok=True)

    resolved = copy.deepcopy(cfg)
    resolved["method"] = method
    resolved["resolved_device"] = str(device)
    resolved["output_dir"] = output_dir
    with open(os.path.join(output_dir, "resolved_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)

    n_users = int(cfg["num_users"])
    n_classes = int(cfg["num_classes"])
    beta = float(cfg["beta"])
    batch_size = int(cfg["batch_size"])
    comm_rounds = int(cfg["comm_rounds"])
    local_epochs = int(cfg["local_epochs"])
    eval_every = max(1, int(cfg.get("eval_every", 1)))
    lr = float(cfg["lr"])
    momentum = float(cfg["momentum"])
    weight_decay = float(cfg["weight_decay"])

    print(
        f"[pFedCCG-Faithful] method={method} | device={device} | N={n_users} | beta={beta} | "
        f"rounds={comm_rounds} | epochs={local_epochs} | bs={batch_size} | lr={lr} | "
        f"wd={weight_decay} | eval_every={eval_every} | seed={seed}"
    )

    # Exact official CIFAR-10 transforms & normalization (YinHonb/pFedCCG/Data/cifar_dataset.py)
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

    # Identical RNG sequence for partition & model init across all methods
    set_seed(seed)
    net_dataidx_map, cls_counts, data_distributions = partition_capped_dirichlet_official(
        train_labels, n_parties=n_users, beta=beta
    )
    tv_matrix = compute_tv_matrix(data_distributions)
    counts = np.array([len(net_dataidx_map[i]) for i in range(n_users)], dtype=np.float64)
    rho = counts / counts.sum()

    pd.DataFrame(
        {"client_id": np.arange(n_users), "total_samples": counts.astype(int)}
    ).to_csv(os.path.join(output_dir, "client_sample_counts.csv"), index=False)

    pin_mem = device.type == "cuda"
    train_ratio = float(cfg.get("train_val_ratio", 0.8))
    train_loaders: List[DataLoader] = []
    for i in range(n_users):
        idxs = net_dataidx_map[i]
        tr_idxs = idxs[: int(train_ratio * len(idxs))]
        ds_tr = CifarTruncated(train_images[tr_idxs], train_labels[tr_idxs], transform=transform_train)
        train_loaders.append(DataLoader(ds_tr, batch_size=batch_size, shuffle=True, pin_memory=pin_mem))

    test_ds = CifarTruncated(test_images, test_labels, transform=transform_test)
    test_loader = _materialize_test_tensor_loader(test_ds, batch_size=512, pin_mem=pin_mem)

    set_seed(seed)
    init_model = build_pfedccg_resnet10_gn(num_classes=n_classes).to(device)
    init_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    model_bytes = sum(t.numel() * t.element_size() for t in init_state.values())
    param_keys = [n for n, p in init_model.named_parameters() if p.requires_grad]

    client_states = [copy.deepcopy(init_state) for _ in range(n_users)]
    global_state = copy.deepcopy(init_state)
    work_net = copy.deepcopy(init_model).to(device)
    eval_net = copy.deepcopy(init_model).to(device)

    best_pers = np.zeros(n_users, dtype=np.float64)
    best_gen = np.zeros(n_users, dtype=np.float64)
    init_down = n_users * model_bytes
    init_up = (n_users * n_classes * 8) if method == "pfedccg_js" else 0
    cum_comm_bytes = init_up + init_down

    active_ids = list(range(n_users))
    iu, ju = np.triu_indices(n_users, k=1)
    off_mask = ~np.eye(n_users, dtype=bool)
    rows: List[dict] = []

    for round_idx in range(comm_rounds):
        r_num = round_idx + 1
        t_round = time.perf_counter()
        do_eval = (r_num % eval_every == 0) or (r_num == comm_rounds)

        w_locals: List[dict] = []
        steps_list: List[int] = []
        for cid in range(n_users):
            set_seed(seed + round_idx * 1000 + cid)
            work_net.load_state_dict(client_states[cid])
            w_c, n_steps = train_client_epochs(
                work_net, train_loaders[cid], device, local_epochs, lr, momentum, weight_decay
            )
            w_locals.append(w_c)
            steps_list.append(n_steps)

        # Protocol 1: Current-round PRE-AGGREGATION (after local training, before aggregation)
        t_ev = time.perf_counter()
        if do_eval:
            pre_pers, pre_gen = evaluate_all_clients(
                eval_net, w_locals, test_loader, data_distributions, device, num_classes=n_classes
            )
            best_pers = np.maximum(best_pers, pre_pers)
            best_gen = np.maximum(best_gen, pre_gen)
            pre_p_mean, pre_p_std, pre_p_min = float(pre_pers.mean()), float(pre_pers.std()), float(pre_pers.min())
            pre_g_mean = float(pre_gen.mean())
        else:
            pre_p_mean = pre_p_std = pre_p_min = pre_g_mean = float("nan")

        t_agg = time.perf_counter()
        A_mat = None
        C_mat = None
        cons_l1 = float("nan")
        neff_med = float("nan")

        if method == "local_only":
            client_states = w_locals
            up_b, down_b = 0, 0
        elif method == "pfedccg_js":
            p_cfg = cfg["pfedccg"]
            alpha_t = pfedccg_alpha_schedule(
                round_idx,
                alpha_base=float(p_cfg["alpha_base"]), alpha_amp=float(p_cfg["alpha_amp"]),
                tau0=float(p_cfg["tau0"]), tau_scale=float(p_cfg["tau_scale"]),
            )
            A_mat = optimize_W_l2(
                rho, data_distributions, alpha_t,
                max_iters=int(p_cfg["max_iters"]), proj_iters=int(p_cfg["proj_iters"]),
                tol=float(p_cfg["tol"]),
            )
            global_state, pers_by_id = vectorized_aggregate_models(
                w_locals, A_mat, rho, active_ids, local_bn=False
            )
            client_states = [pers_by_id[i] for i in range(n_users)]
            up_b, down_b = n_users * model_bytes, n_users * model_bytes
        elif method == "head_reot":
            eps_reg = float(cfg["head_reot"]["eps_reg"])
            global_state, pers_by_id, D_cos, A_mat, hr_stats = head_reot_aggregate_models(
                w_locals, rho, active_ids, param_keys, eps_reg=eps_reg, local_bn=False
            )
            client_states = [pers_by_id[i] for i in range(n_users)]
            C_mat = D_cos
            cons_l1 = float(hr_stats["conservation_err_l1"])
            neff_med = float(hr_stats["neff_med"])
            up_b, down_b = n_users * model_bytes, n_users * model_bytes

        agg_sec = time.perf_counter() - t_agg
        # Protocol 2: Current-round POST-AGGREGATION & Protocol 3: Official client-wise running-best
        if do_eval:
            if method == "local_only":
                post_p_mean, post_p_std, post_p_min, post_g_mean = pre_p_mean, pre_p_std, pre_p_min, pre_g_mean
                post_glob_acc = float("nan")
            else:
                post_pers, post_gen = evaluate_all_clients(
                    eval_net, client_states, test_loader, data_distributions, device, num_classes=n_classes
                )
                best_pers = np.maximum(best_pers, post_pers)
                best_gen = np.maximum(best_gen, post_gen)
                post_p_mean, post_p_std, post_p_min = float(post_pers.mean()), float(post_pers.std()), float(post_pers.min())
                post_g_mean = float(post_gen.mean())
                eval_net.load_state_dict(global_state)
                _, post_glob_acc = evaluate_distribution_weighted(
                    eval_net, test_loader, np.full(n_classes, 1.0 / n_classes), device, num_classes=n_classes
                )
            off_best_mean, off_best_std, off_best_min = float(best_pers.mean()), float(best_pers.std()), float(best_pers.min())
            off_best_gen = float(best_gen.mean())
        else:
            post_p_mean = post_p_std = post_p_min = post_g_mean = post_glob_acc = float("nan")
            off_best_mean = off_best_std = off_best_min = off_best_gen = float("nan")

        eval_sec = time.perf_counter() - t_ev - agg_sec
        round_sec = time.perf_counter() - t_round

        sp_tv = w_tv = d_min = d_med = d_max = float("nan")
        if A_mat is not None:
            diag = np.diag(A_mat)
            d_min, d_med, d_max = float(diag.min()), float(np.median(diag)), float(diag.max())
            if np.isnan(neff_med):
                neff_med = float(np.median(1.0 / np.maximum(np.sum(A_mat ** 2, axis=1), 1e-12)))
            off_w = np.maximum(A_mat[off_mask], 0.0)
            if float(off_w.sum()) > 1e-12:
                w_tv = float(np.sum(off_w * tv_matrix[off_mask]) / float(off_w.sum()))
            if C_mat is not None:
                sp_tv = safe_spearman(C_mat[iu, ju], tv_matrix[iu, ju])
            if r_num in (1, 10, 25, comm_rounds):
                np.save(os.path.join(rounds_dir, f"A_round_{r_num:03d}.npy"), A_mat)

        rows.append({
            "round": r_num, "method": method, "device": str(device),
            "pre_agg_pers_mean": pre_p_mean, "pre_agg_pers_std": pre_p_std, "pre_agg_pers_min": pre_p_min,
            "pre_agg_gen_mean": pre_g_mean,
            "post_agg_pers_mean": post_p_mean, "post_agg_pers_std": post_p_std, "post_agg_pers_min": post_p_min,
            "post_agg_gen_mean": post_g_mean, "post_agg_global_acc": post_glob_acc,
            "official_best_pers_mean": off_best_mean, "official_best_pers_std": off_best_std,
            "official_best_pers_min": off_best_min, "official_best_gen_mean": off_best_gen,
            "total_local_steps_round": int(sum(steps_list)),
            "mean_local_steps_per_client": float(np.mean(steps_list)),
            "min_local_steps_per_client": int(min(steps_list)),
            "max_local_steps_per_client": int(max(steps_list)),
            "comm_up_bytes": up_b, "comm_down_bytes": down_b,
            "cum_comm_mb": cum_comm_bytes / (1024.0 ** 2),
            "round_time_sec": round_sec, "agg_time_sec": agg_sec, "eval_time_sec": eval_sec,
            "spearman_cost_tv": sp_tv, "weighted_offdiag_tv": w_tv,
            "A_diag_min": d_min, "A_diag_med": d_med, "A_diag_max": d_max,
            "neff_med": neff_med, "conservation_err_l1": cons_l1,
        })
        if do_eval:
            print(
                f"Round {r_num:2d}/{comm_rounds} | PreAgg={pre_p_mean:5.2f}±{pre_p_std:4.2f} (min={pre_p_min:5.2f}) | "
                f"PostAgg={post_p_mean:5.2f}±{post_p_std:4.2f} (min={post_p_min:5.2f}) | "
                f"OfficialBest={off_best_mean:5.2f}±{off_best_std:4.2f} | Glob={post_glob_acc:5.2f}% | "
                f"steps={np.mean(steps_list):.1f}/c | t={round_sec:.1f}s"
            )

        cum_comm_bytes += up_b + down_b



    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "round_metrics.csv"), index=False)
    last = rows[-1]
    summary = {
        "method": method, "device": str(device), "rounds": comm_rounds,
        "pre_agg_pers_mean": last["pre_agg_pers_mean"], "pre_agg_pers_std": last["pre_agg_pers_std"],
        "pre_agg_pers_min": last["pre_agg_pers_min"], "pre_agg_gen_mean": last["pre_agg_gen_mean"],
        "post_agg_pers_mean": last["post_agg_pers_mean"], "post_agg_pers_std": last["post_agg_pers_std"],
        "post_agg_pers_min": last["post_agg_pers_min"], "post_agg_gen_mean": last["post_agg_gen_mean"],
        "post_agg_global_acc": last["post_agg_global_acc"],
        "official_best_pers_mean": last["official_best_pers_mean"],
        "official_best_pers_std": last["official_best_pers_std"],
        "official_best_pers_min": last["official_best_pers_min"],
        "official_best_gen_mean": last["official_best_gen_mean"],
        "mean_local_steps_per_client": float(df["mean_local_steps_per_client"].mean()),
        "cum_comm_mb": float(last["cum_comm_mb"]),
        "total_time_sec": float(time.perf_counter() - t_start),
        "mean_agg_time_sec": float(df["agg_time_sec"].mean()),
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(output_dir, "COMPLETED"), "w", encoding="utf-8") as f:
        f.write(f"method={method}\nrounds={comm_rounds}\n")
    print(f"[pFedCCG-Faithful] Finished {method}. Saved to {output_dir}")
    return summary


def main():
    p = argparse.ArgumentParser(description="Paper-Faithful pFedCCG Benchmark Runner")
    p.add_argument("--config", type=str, default="configs/pfedccg_paper_faithful_cifar10.yaml")
    p.add_argument("--method", type=str, required=True, choices=["local_only", "pfedccg_js", "head_reot"])
    p.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"])
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.device is not None:
        cfg["device"] = args.device
    if args.eval_every is not None:
        cfg["eval_every"] = int(args.eval_every)
    if args.rounds is not None:
        cfg["comm_rounds"] = int(args.rounds)

    out_root = str(cfg.get("output_root", "results/pfedccg_faithful_cifar10_n50_b0.2_r50_seed42"))
    out_dir = args.output_dir or os.path.join(out_root, args.method)
    run_faithful_experiment(cfg, args.method, out_dir)


if __name__ == "__main__":
    main()
