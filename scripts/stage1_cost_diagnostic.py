"""Stage 1 Cost-Matrix & Variance-Coefficient Diagnostic on CIFAR-10 / ResNet-18.

Preserves all existing FL training code and artifacts. Evaluates:
  1. Five distance metrics: full_l2, full_cos, fc_cos, common_grad_l2, common_grad_cos
  2. Three controlled training conditions (20 rounds FedAvg, N=20, alpha=0.1, seed=42):
       - adam_1epoch:  Adam(lr=1e-3), 1 epoch (variable steps, matching cifar10_pfl_300)
       - adam_fixed20: Adam(lr=1e-3), fixed 20 steps/client/round
       - sgd_fixed20:  SGD(lr=1e-2, momentum=0.9), fixed 20 steps/client/round
  3. Correlations with Label TV, (n_i + n_j), |n_i - n_j|
  4. Actual pairwise beneficial collaboration on held-out client test sets (rounds 1, 5, 10, 20)
  5. Practical empirical estimation of statistical variance coefficient gamma from
     within-client mini-batch gradient variance, and resulting reversible chi^2-OT plans.

Saves all configs and outputs to `results/stage1_cost_diagnostic/`.
"""

import copy
import json
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import cvxpy as cp
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs.default_config import ExperimentConfig
from src.core.train_utils import weighted_average
from src.data.dataset import load_configured_datasets
from src.data.partition import (
    DatasetSplit,
    compute_label_histograms_and_tv,
    partition_client_indices,
    partition_personalized_test_indices,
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


def flatten_params(model: nn.Module, fc_only: bool = False) -> np.ndarray:
    vecs = []
    for name, p in model.named_parameters():
        if not p.is_floating_point():
            continue
        if fc_only and "fc" not in name:
            continue
        vecs.append(p.detach().cpu().reshape(-1).to(dtype=torch.float64).numpy())
    return np.concatenate(vecs, axis=0)


def pairwise_l2(vecs: List[np.ndarray]) -> np.ndarray:
    mat = np.stack(vecs, axis=0)
    D = squareform(pdist(mat, metric="euclidean"))
    return 0.5 * (D + D.T)


def pairwise_cosine_dist(vecs: List[np.ndarray], eps: float = 1e-12) -> np.ndarray:
    mat = np.stack(vecs, axis=0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    unit = mat / np.maximum(norms, eps)
    sim = np.clip(unit @ unit.T, -1.0, 1.0)
    D = 1.0 - sim
    np.fill_diagonal(D, 0.0)
    return 0.5 * (D + D.T)


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return float("nan")
    res = spearmanr(x, y)
    return float(getattr(res, "statistic", res[0]))


def compute_common_point_grad_and_var(
    base_model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 8,
) -> Tuple[np.ndarray, np.ndarray, float, float, int]:
    """Compute common-point mean gradient and unbiased within-client full-dataset
    estimator variance Var(g_bar_full) = s_batch^2 / B_total from mini-batch gradients."""
    model = copy.deepcopy(base_model).to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()

    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    fc_mask = ["fc" in n for n, _ in named_params]

    sum_g_full = None
    sum_sq_norm_full = 0.0
    sum_g_fc = None
    sum_sq_norm_fc = 0.0
    num_batches = 0
    total_batches = max(len(loader), 1)

    for x, y in loader:
        if max_batches > 0 and num_batches >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        model.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()

        g_full_parts, g_fc_parts = [], []
        for (_, p), is_fc in zip(named_params, fc_mask):
            g = p.grad.detach().reshape(-1).to(dtype=torch.float64)
            g_full_parts.append(g)
            if is_fc:
                g_fc_parts.append(g)

        g_full = torch.cat(g_full_parts)
        g_fc = torch.cat(g_fc_parts)

        if sum_g_full is None:
            sum_g_full = g_full.clone()
            sum_g_fc = g_fc.clone()
        else:
            sum_g_full += g_full
            sum_g_fc += g_fc

        sum_sq_norm_full += float(torch.dot(g_full, g_full).item())
        sum_sq_norm_fc += float(torch.dot(g_fc, g_fc).item())
        num_batches += 1

    B = max(num_batches, 1)
    mean_g_full = (sum_g_full / B).cpu().numpy()
    mean_g_fc = (sum_g_fc / B).cpu().numpy()

    if B >= 2:
        ss_full = max(0.0, sum_sq_norm_full - B * float(np.dot(mean_g_full, mean_g_full)))
        ss_fc = max(0.0, sum_sq_norm_fc - B * float(np.dot(mean_g_fc, mean_g_fc)))
        var_full = (ss_full / (B - 1)) / total_batches
        var_fc = (ss_fc / (B - 1)) / total_batches
    else:
        var_full, var_fc = float("nan"), float("nan")

    return mean_g_full, mean_g_fc, var_full, var_fc, B


def train_client_controlled(
    base_model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer_name: str,
    lr: float,
    fixed_steps: int,
) -> Tuple[dict, np.ndarray, np.ndarray]:
    """Train client locally; if fixed_steps > 0 run exactly fixed_steps, else 1 epoch."""
    model = copy.deepcopy(base_model).to(device)
    start_full = flatten_params(model, fc_only=False)
    start_fc = flatten_params(model, fc_only=True)

    model.train()
    if optimizer_name == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    criterion = nn.CrossEntropyLoss()
    if fixed_steps > 0:
        it = iter(loader)
        for _ in range(fixed_steps):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(loader)
                x, y = next(it)
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
    else:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()

    delta_full = flatten_params(model, fc_only=False) - start_full
    delta_fc = flatten_params(model, fc_only=True) - start_fc
    state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return state_cpu, delta_full, delta_fc


def eval_loss_acc(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += float(criterion(logits, y).item()) * y.size(0)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += int(y.size(0))
    if total == 0:
        return 0.0, 0.0
    return total_loss / total, 100.0 * correct / total


def evaluate_pairwise_benefit(
    template_model: nn.Module,
    w_locals: List[dict],
    pers_test_loaders: List[DataLoader],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Measure actual pairwise collaboration benefit on held-out client test sets.

    For each pair (i, j): form midpoint model 0.5*(theta_i + theta_j) (preserving
    local BN running stats for client i when evaluating on client i, to isolate
    weight-space compatibility from BN drift), and measure:
        delta_loss_{i<-j} = loss_i(theta_i) - loss_i(mid_{ij})   (positive = beneficial)
        delta_acc_{i<-j}  = acc_i(mid_{ij}) - acc_i(theta_i)     (positive = beneficial)
    Returns symmetric matrices B_loss, B_acc where B[i, j] = 0.5 * (delta_{i<-j} + delta_{j<-i}).
    """
    m = len(w_locals)
    eval_net = copy.deepcopy(template_model).to(device)

    base_loss = np.zeros(m, dtype=np.float64)
    base_acc = np.zeros(m, dtype=np.float64)
    for i in range(m):
        eval_net.load_state_dict(w_locals[i])
        base_loss[i], base_acc[i] = eval_loss_acc(eval_net, pers_test_loaders[i], device)

    dir_loss = np.zeros((m, m), dtype=np.float64)
    dir_acc = np.zeros((m, m), dtype=np.float64)

    for i in range(m):
        for j in range(i + 1, m):
            mid_state = {}
            for k in w_locals[i].keys():
                v_i, v_j = w_locals[i][k], w_locals[j][k]
                if torch.is_floating_point(v_i):
                    mid_state[k] = 0.5 * (v_i + v_j)
                else:
                    mid_state[k] = v_i.clone()

            # Evaluate on client i (keep client i's BN running stats)
            state_for_i = dict(mid_state)
            for k in w_locals[i].keys():
                if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k:
                    state_for_i[k] = w_locals[i][k]
            eval_net.load_state_dict(state_for_i)
            l_ij, a_ij = eval_loss_acc(eval_net, pers_test_loaders[i], device)
            dir_loss[i, j] = base_loss[i] - l_ij
            dir_acc[i, j] = a_ij - base_acc[i]

            # Evaluate on client j (keep client j's BN running stats)
            state_for_j = dict(mid_state)
            for k in w_locals[j].keys():
                if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k:
                    state_for_j[k] = w_locals[j][k]
            eval_net.load_state_dict(state_for_j)
            l_ji, a_ji = eval_loss_acc(eval_net, pers_test_loaders[j], device)
            dir_loss[j, i] = base_loss[j] - l_ji
            dir_acc[j, i] = a_ji - base_acc[j]

    B_loss = 0.5 * (dir_loss + dir_loss.T)
    B_acc = 0.5 * (dir_acc + dir_acc.T)
    return B_loss, B_acc


def solve_chi2_ot(C: np.ndarray, rho: np.ndarray, gamma: float) -> np.ndarray:
    """Solve reversible chi^2-OT: min_{K in U_sym(rho)} <C, K> + gamma * sum K_{ij}^2/(rho_i rho_j)."""
    m = C.shape[0]
    K = cp.Variable((m, m), nonneg=True)
    inv_rho_outer = 1.0 / np.outer(rho, rho)
    obj = cp.sum(cp.multiply(C, K)) + float(gamma) * cp.sum(
        cp.multiply(cp.square(K), inv_rho_outer)
    )
    prob = cp.Problem(cp.Minimize(obj), [K == K.T, cp.sum(K, axis=1) == rho])
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        prob.solve(solver=cp.SCS)
    if K.value is None:
        prob.solve(solver=cp.SCS)
    K_val = np.maximum(0.5 * (K.value + K.value.T), 0.0)
    A = K_val / np.maximum(rho[:, None], 1e-12)
    return A / np.maximum(A.sum(axis=1, keepdims=True), 1e-12)


def _eval_gamma_plans(
    cond_name: str,
    r: int,
    dist_mats: Dict[str, np.ndarray],
    var_full_list: List[float],
    var_fc_list: List[float],
    gnorm_full_sq: List[float],
    gnorm_fc_sq: List[float],
    n_vec: np.ndarray,
    rho: np.ndarray,
    tv_matrix: np.ndarray,
    B_loss: np.ndarray,
) -> List[dict]:
    m = len(rho)
    off_mask = ~np.eye(m, dtype=bool)
    v_full_arr = np.asarray(var_full_list, dtype=np.float64)
    v_fc_arr = np.asarray(var_fc_list, dtype=np.float64)
    gn_full_arr = np.maximum(np.asarray(gnorm_full_sq, dtype=np.float64), 1e-12)
    gn_fc_arr = np.maximum(np.asarray(gnorm_fc_sq, dtype=np.float64), 1e-12)

    rho_var_inv_n = safe_spearman(v_full_arr, 1.0 / n_vec)
    rho_var_fc_inv_n = safe_spearman(v_fc_arr, 1.0 / n_vec)

    gamma_candidates = {
        "common_grad_l2": (dist_mats["common_grad_l2"] ** 2, float(np.nanmean(rho * v_full_arr))),
        "common_grad_cos": (dist_mats["common_grad_cos"], float(np.nanmean(rho * (v_full_arr / (2.0 * gn_full_arr))))),
        "common_grad_fc_cos": (dist_mats["common_grad_fc_cos"], float(np.nanmean(rho * (v_fc_arr / (2.0 * gn_fc_arr))))),
        "fc_cos": (dist_mats["fc_cos"], float(np.nanmean(rho * (v_fc_arr / (2.0 * gn_fc_arr))))),
        "full_cos": (dist_mats["full_cos"], float(np.nanmean(rho * (v_full_arr / (2.0 * gn_full_arr))))),
    }
    rows = []
    for cname, (C_mat, g_hat) in gamma_candidates.items():
        if not np.isfinite(g_hat) or g_hat <= 0:
            continue
        A_plan = solve_chi2_ot(C_mat, rho, g_hat)
        diag = np.diag(A_plan)
        off_w = np.maximum(A_plan[off_mask], 0.0)
        w_sum = max(float(off_w.sum()), 1e-12)
        rows.append({
            "condition": cond_name, "round": r, "cost_metric": cname,
            "gamma_hat": g_hat,
            "C_offdiag_med": float(np.median(C_mat[off_mask])),
            "spearman_var_inv_n_full": rho_var_inv_n,
            "spearman_var_inv_n_fc": rho_var_fc_inv_n,
            "A_diag_min": float(diag.min()),
            "A_diag_med": float(np.median(diag)),
            "A_diag_max": float(diag.max()),
            "mean_offdiag_tv": float(np.mean(tv_matrix[off_mask])),
            "weighted_offdiag_tv": float(np.sum(off_w * tv_matrix[off_mask]) / w_sum),
            "unweighted_benefit_loss": float(np.mean(B_loss[off_mask])),
            "weighted_benefit_loss": float(np.sum(off_w * B_loss[off_mask]) / w_sum),
        })
    return rows



def run_condition(
    cond_name: str,
    optimizer_name: str,
    lr: float,
    fixed_steps: int,
    cfg: ExperimentConfig,
    dataset_train,
    dict_users: Dict[int, List[int]],
    pers_test_loaders: List[DataLoader],
    global_test_loader: DataLoader,
    tv_matrix: np.ndarray,
    device: torch.device,
    rounds: int = 20,
    benefit_rounds: Tuple[int, ...] = (1, 5, 10, 20),
) -> Tuple[List[dict], List[dict], List[dict]]:
    print(f"\n=== CONDITION: {cond_name} ({optimizer_name}, lr={lr}, fixed_steps={fixed_steps}) ===")
    set_seed(cfg.seed)
    global_model = build_model(cfg).to(device)
    m = cfg.num_users
    n_vec = np.array([len(dict_users[i]) for i in range(m)], dtype=np.float64)
    rho = n_vec / n_vec.sum()

    iu, ju = np.triu_indices(m, k=1)
    tv_pairs = tv_matrix[iu, ju]
    n_sum_pairs = (n_vec[:, None] + n_vec[None, :])[iu, ju]
    n_diff_pairs = np.abs(n_vec[:, None] - n_vec[None, :])[iu, ju]

    train_loaders = [
        DataLoader(
            DatasetSplit(dataset_train, dict_users[i]),
            batch_size=min(cfg.batch_size, max(1, len(dict_users[i]))),
            shuffle=True,
            drop_last=len(dict_users[i]) >= cfg.batch_size,
        )
        for i in range(m)
    ]

    corr_rows, benefit_rows, gamma_rows = [], [], []
    for r in range(1, rounds + 1):
        t_r = time.perf_counter()
        w_locals, deltas_full, deltas_fc = [], [], []
        grads_full, grads_fc = [], []
        var_full_list, var_fc_list = [], []
        gnorm_full_sq, gnorm_fc_sq = [], []

        for cid in range(m):
            set_seed(cfg.seed + r * 1000 + cid)
            g_full, g_fc, v_full, v_fc, _ = compute_common_point_grad_and_var(
                global_model, train_loaders[cid], device
            )
            grads_full.append(g_full)
            grads_fc.append(g_fc)
            var_full_list.append(v_full)
            var_fc_list.append(v_fc)
            gnorm_full_sq.append(float(np.dot(g_full, g_full)))
            gnorm_fc_sq.append(float(np.dot(g_fc, g_fc)))

            set_seed(cfg.seed + r * 1000 + cid)
            w_c, d_full, d_fc = train_client_controlled(
                global_model, train_loaders[cid], device, optimizer_name, lr, fixed_steps
            )
            w_locals.append(w_c)
            deltas_full.append(d_full)
            deltas_fc.append(d_fc)

        dist_mats = {
            "full_l2": pairwise_l2(deltas_full),
            "full_cos": pairwise_cosine_dist(deltas_full),
            "fc_cos": pairwise_cosine_dist(deltas_fc),
            "common_grad_l2": pairwise_l2(grads_full),
            "common_grad_cos": pairwise_cosine_dist(grads_full),
            "common_grad_fc_cos": pairwise_cosine_dist(grads_fc),
        }
        for dname, D in dist_mats.items():
            dp = D[iu, ju]
            corr_rows.append({
                "condition": cond_name, "round": r, "metric": dname,
                "spearman_tv": safe_spearman(dp, tv_pairs),
                "spearman_n_sum": safe_spearman(dp, n_sum_pairs),
                "spearman_n_diff": safe_spearman(dp, n_diff_pairs),
            })

        if r in benefit_rounds:
            B_loss, B_acc = evaluate_pairwise_benefit(
                global_model, w_locals, pers_test_loaders, device
            )
            b_loss_pairs, b_acc_pairs = B_loss[iu, ju], B_acc[iu, ju]
            for dname, D in {"oracle_label_tv": tv_matrix, **dist_mats}.items():
                dp = D[iu, ju]
                benefit_rows.append({
                    "condition": cond_name, "round": r, "metric": dname,
                    "spearman_tv": safe_spearman(dp, tv_pairs),
                    "spearman_benefit_loss": safe_spearman(dp, -b_loss_pairs),
                    "spearman_benefit_acc": safe_spearman(dp, -b_acc_pairs),
                    "mean_benefit_loss": float(np.mean(b_loss_pairs)),
                    "frac_beneficial_loss": float(np.mean(b_loss_pairs > 0)),
                })
            gamma_rows.extend(_eval_gamma_plans(
                cond_name, r, dist_mats, var_full_list, var_fc_list,
                gnorm_full_sq, gnorm_fc_sq, n_vec, rho, tv_matrix, B_loss,
            ))

        w_glob = weighted_average(w_locals, rho)
        global_model.load_state_dict(w_glob)
        g_loss, g_acc = eval_loss_acc(global_model, global_test_loader, device)
        if r in (1, 5, 10, 15, 20):
            print(f"  [{cond_name}] Round {r:2d}/{rounds} | Glob Acc={g_acc:5.2f}% Loss={g_loss:.4f} | {time.perf_counter()-t_r:.1f}s")

    return corr_rows, benefit_rows, gamma_rows


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", type=str, default="all")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    out_dir = os.path.join("results", "stage1_cost_diagnostic")
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 1 Cost Diagnostic | device={device} | condition={args.condition} | rounds={args.rounds} | threads={args.threads}")

    cfg = ExperimentConfig(
        dataset="cifar10", model="resnet18", num_users=20, alpha=0.1,
        seed=42, global_rounds=args.rounds, local_epochs=1, learning_rate=0.001,
        frac=1.0, batch_size=64, method="baseline",
    )
    all_conditions = [
        {"name": "adam_1epoch", "optimizer": "adam", "lr": 0.001, "fixed_steps": 0},
        {"name": "adam_fixed20", "optimizer": "adam", "lr": 0.001, "fixed_steps": 20},
        {"name": "sgd_fixed20", "optimizer": "sgd", "lr": 0.01, "fixed_steps": 20},
    ]
    conditions = (
        all_conditions
        if args.condition == "all"
        else [c for c in all_conditions if c["name"] == args.condition]
    )
    benefit_rounds = tuple(r for r in (1, 5, 10, 20) if r <= args.rounds)

    suffix = "" if args.condition == "all" else f"_{args.condition}"
    diag_cfg = {
        "dataset": cfg.dataset, "model": cfg.model, "num_users": cfg.num_users,
        "alpha": cfg.alpha, "seed": cfg.seed, "rounds": args.rounds, "batch_size": cfg.batch_size,
        "max_grad_batches": 8, "benefit_rounds": list(benefit_rounds), "conditions": conditions,
    }
    with open(os.path.join(out_dir, f"config{suffix}.json"), "w", encoding="utf-8") as f:
        json.dump(diag_cfg, f, indent=2)

    set_seed(cfg.seed)
    dataset_train, dataset_test, train_labels, test_labels = load_configured_datasets(cfg)
    dict_users = partition_client_indices(cfg, dataset_train, train_labels)
    _, _, tv_matrix = compute_label_histograms_and_tv(
        dict_users, train_labels, cfg.num_users, cfg.num_classes
    )
    pers_test_idcs = partition_personalized_test_indices(
        dict_users, train_labels, test_labels, cfg.num_users, cfg.num_classes, seed=cfg.seed
    )
    pers_test_loaders = [
        DataLoader(DatasetSplit(dataset_test, pers_test_idcs[i]), batch_size=256, shuffle=False)
        for i in range(cfg.num_users)
    ]
    global_test_loader = DataLoader(dataset_test, batch_size=256, shuffle=False)

    all_corr, all_ben, all_gamma = [], [], []
    for cond in conditions:
        c_rows, b_rows, g_rows = run_condition(
            cond_name=cond["name"],
            optimizer_name=cond["optimizer"],
            lr=cond["lr"],
            fixed_steps=cond["fixed_steps"],
            cfg=cfg,
            dataset_train=dataset_train,
            dict_users=dict_users,
            pers_test_loaders=pers_test_loaders,
            global_test_loader=global_test_loader,
            tv_matrix=tv_matrix,
            device=device,
            rounds=args.rounds,
            benefit_rounds=benefit_rounds,
        )
        all_corr.extend(c_rows)
        all_ben.extend(b_rows)
        all_gamma.extend(g_rows)

    df_corr = pd.DataFrame(all_corr)
    df_ben = pd.DataFrame(all_ben)
    df_gamma = pd.DataFrame(all_gamma)

    df_corr.to_csv(os.path.join(out_dir, f"round_correlations{suffix}.csv"), index=False)
    df_ben.to_csv(os.path.join(out_dir, f"beneficial_collaboration{suffix}.csv"), index=False)
    df_gamma.to_csv(os.path.join(out_dir, f"gamma_estimation{suffix}.csv"), index=False)

    print("\n=== MEAN CORRELATIONS OVER ROUNDS 1..20 ===")
    print(
        df_corr.groupby(["condition", "metric"], as_index=False)[
            ["spearman_tv", "spearman_n_sum", "spearman_n_diff"]
        ].mean().round(4).to_string(index=False)
    )
    print("\n=== ACTUAL BENEFICIAL COLLABORATION (MEAN OVER ROUNDS 1, 5, 10, 20) ===")
    print(
        df_ben.groupby(["condition", "metric"], as_index=False)[
            ["spearman_tv", "spearman_benefit_loss", "spearman_benefit_acc", "frac_beneficial_loss"]
        ].mean().round(4).to_string(index=False)
    )
    print("\n=== EMPIRICAL GAMMA ESTIMATION & CHI2-OT PLAN SUMMARY (MEAN OVER ROUNDS 1, 5, 10, 20) ===")
    print(
        df_gamma.groupby(["condition", "cost_metric"], as_index=False)[
            [
                "gamma_hat", "C_offdiag_med", "spearman_var_inv_n_full",
                "A_diag_min", "A_diag_med", "A_diag_max",
                "mean_offdiag_tv", "weighted_offdiag_tv",
                "unweighted_benefit_loss", "weighted_benefit_loss",
            ]
        ].mean().round(4).to_string(index=False)
    )
    print(f"\nStage 1 completed in {time.perf_counter() - t0:.1f}s. Saved to {out_dir}")


if __name__ == "__main__":
    main()


