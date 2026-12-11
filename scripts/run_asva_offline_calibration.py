"""Offline Calibration of ASVA Using Saved Diagnostic Checkpoints (No Retraining).

Uses saved checkpoints from `results/val_hypergrad_diag_cifar10_n50_b0.2_r10_seed42/` to:
  1. Compute empirical directional curvature quantiles from Diag-2 perturbations and recommend lambda.
  2. Compute hypergradient row-spread quantiles and recommend tau.
  3. Solve ASVA with exact centered Gram M_c = (Theta - mean)(Theta - mean)^T and
     CountSketch (k=4096) validation hypergradients via vectorized composite Entropic Mirror Descent.
  4. Verify solver KKT convergence and measure exact Gram + solver runtimes separately.
  5. Evaluate a principled 3x3 (lambda, tau) grid on transition 2->3 (calibration) and
     9->10 (transfer), comparing unchanged pFedCCG, self-weight increases, exact-current ASVA,
     exact-delayed ASVA, and CountSketch-4096 delayed ASVA across all 50 clients.
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
import yaml
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from scripts.run_pfedccg_faithful_benchmark import (
    CifarTruncated,
    partition_capped_dirichlet_official,
    resolve_device,
    set_seed,
)
from scripts.run_val_hypergrad_diagnostic import (
    compute_val_loss_and_grad,
    countsketch_project_matrix,
    eval_val_loss,
    flatten_state_params,
    load_flat_params_into_model,
)
from src.models.resnet_cifar_gn import build_pfedccg_resnet10_gn


def compute_centered_gram(
    Theta: torch.Tensor, chunk_size: int = 262144, device: torch.device = torch.device("cpu")
) -> Tuple[np.ndarray, float]:
    """Compute exact centered Gram M_c = (Theta - mean)(Theta - mean)^T in float64."""
    t0 = time.perf_counter()
    n, d = Theta.shape
    M = torch.zeros((n, n), dtype=torch.float64, device=device)
    for start in range(0, d, chunk_size):
        end = min(start + chunk_size, d)
        X = Theta[:, start:end].to(device=device, dtype=torch.float64)
        X = X - X.mean(dim=0, keepdim=True)
        M += X @ X.T
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    M_np = M.cpu().numpy()
    M_np = 0.5 * (M_np + M_np.T)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return M_np, elapsed_ms


def solve_asva_emd(
    G: np.ndarray,
    M_c: np.ndarray,
    A0: np.ndarray,
    rho: np.ndarray,
    lam: float,
    tau: float,
    max_iters: int = 2000,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Vectorized composite Entropic Mirror Descent for all N clients simultaneously.

    Solves for each row i:
      min_{a in Delta} <G_i, a - A0_i> + (lam/2)(a - A0_i)^T M_c (a - A0_i) + tau KL(a || rho).
    """
    t0 = time.perf_counter()
    log_rho = np.log(np.clip(rho, 1e-15, 1.0))[None, :]
    eig_max = float(np.max(np.linalg.eigvalsh(M_c)))
    L_h = max(float(lam) * max(eig_max, 0.0), 0.0)

    if L_h <= 1e-15:
        logits = log_rho - G / max(tau, 1e-15)
        logits -= np.max(logits, axis=1, keepdims=True)
        A = np.exp(logits)
        A /= np.sum(A, axis=1, keepdims=True)
        kkt = _compute_kkt_residual(A, G, M_c, A0, log_rho, lam, tau)
        return A, {
            "iters": 1,
            "kkt_max_res": kkt,
            "step_linf": 0.0,
            "L_h": L_h,
            "solve_time_ms": (time.perf_counter() - t0) * 1000.0,
            "converged": float(kkt <= tol),
        }

    eta_min = 1.0 / L_h
    eta_max = 50.0 / L_h
    eta = eta_min
    A = np.clip(A0.copy(), 1e-15, 1.0)
    A /= np.sum(A, axis=1, keepdims=True)
    grad_h = G + lam * ((A - A0) @ M_c)

    def _h_val(A_cur: np.ndarray) -> float:
        D = A_cur - A0
        return float(np.sum(G * D) + 0.5 * lam * np.sum((D @ M_c) * D))

    h_cur = _h_val(A)
    iters = 0
    kkt = float("inf")
    step_linf = float("inf")
    for it in range(1, max_iters + 1):
        iters = it
        log_A = np.log(np.clip(A, 1e-30, 1.0))
        # Backtracking line search with Pinsker-guaranteed acceptance at eta <= 1/L_h
        while True:
            denom = 1.0 + eta * tau
            logits = (log_A + (eta * tau) * log_rho - eta * grad_h) / denom
            logits -= np.max(logits, axis=1, keepdims=True)
            A_new = np.exp(logits)
            A_new /= np.sum(A_new, axis=1, keepdims=True)
            h_new = _h_val(A_new)
            dA = A_new - A
            kl_step = float(np.sum(A_new * (np.log(np.clip(A_new, 1e-30, 1.0)) - log_A)))
            if h_new <= h_cur + float(np.sum(grad_h * dA)) + (kl_step / eta) + 1e-12 or eta <= eta_min:
                break
            eta = max(0.5 * eta, eta_min)

        step_linf = float(np.max(np.abs(dA)))
        grad_h_new = G + lam * ((A_new - A0) @ M_c)
        dg = grad_h_new - grad_h
        denom_bb = float(np.sum(dA * dg))
        if denom_bb > 1e-18:
            eta_bb = float(np.sum(dA * dA)) / denom_bb
            eta = float(np.clip(eta_bb, eta_min, eta_max))
        else:
            eta = eta_min

        A, grad_h, h_cur = A_new, grad_h_new, h_new
        if it % 5 == 0 or it == max_iters:
            kkt = _compute_kkt_residual(A, G, M_c, A0, log_rho, lam, tau)
            if kkt <= tol:
                break

    solve_ms = (time.perf_counter() - t0) * 1000.0
    return A, {
        "iters": iters,
        "kkt_max_res": kkt,
        "step_linf": step_linf,
        "L_h": L_h,
        "solve_time_ms": solve_ms,
        "converged": float(kkt <= tol),
    }


def _compute_kkt_residual(
    A: np.ndarray,
    G: np.ndarray,
    M_c: np.ndarray,
    A0: np.ndarray,
    log_rho: np.ndarray,
    lam: float,
    tau: float,
) -> float:
    grad_total = G + lam * ((A - A0) @ M_c) + tau * (np.log(np.clip(A, 1e-30, 1.0)) - log_rho)
    row_spread = np.max(grad_total, axis=1) - np.min(grad_total, axis=1)
    return float(np.max(row_spread))


def matrix_diagnostics(A: np.ndarray) -> Dict[str, float]:
    diag = np.diag(A)
    neff = 1.0 / np.maximum(np.sum(A ** 2, axis=1), 1e-12)
    eigvals = np.linalg.eigvals(A)
    mags = np.sort(np.abs(eigvals))[::-1]
    spectral_gap = float(1.0 - mags[1]) if len(mags) > 1 else 1.0
    return {
        "self_weight_mean": float(np.mean(diag)),
        "self_weight_med": float(np.median(diag)),
        "self_weight_min": float(np.min(diag)),
        "self_weight_max": float(np.max(diag)),
        "neff_mean": float(np.mean(neff)),
        "neff_med": float(np.median(neff)),
        "neff_min": float(np.min(neff)),
        "spectral_gap": spectral_gap,
    }


def compute_empirical_curvatures(
    diag_dir: str,
    ckpts: Dict[int, Dict[str, Any]],
    selected_clients: List[int],
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute directional curvature L_hat = 2*(dF - <G, da>) / ||dtheta||_2^2 for Diag-2 rows."""
    d2 = pd.read_csv(os.path.join(diag_dir, "diag2_perturbation_details.csv"))
    rows = []

    for r_num in sorted(ckpts.keys()):
        ck = ckpts[r_num]
        G = ck["G_exact"]
        A = ck["A"]
        M_c = ck["M_c"]
        n = G.shape[0]
        rng = np.random.default_rng(seed + r_num * 997)
        sub_r = d2[d2["round"] == r_num]

        target_da_map: Dict[Tuple[int, str], Tuple[np.ndarray, float]] = {}
        for cid in selected_clients:
            g_row = G[cid]
            a_row = A[cid]
            peers = np.array([j for j in range(n) if j != cid], dtype=int)
            order = peers[np.argsort(g_row[peers])]
            best_peers = order[:3].tolist()
            worst_peers = order[-3:].tolist()
            rem = [int(j) for j in peers if j not in best_peers and j not in worst_peers]
            rand_peers = rng.choice(rem, size=min(4, len(rem)), replace=False).tolist()

            for idx_r, j in enumerate(best_peers):
                q = np.zeros(n, dtype=np.float64); q[j] = 1.0
                target_da_map[(cid, f"best_peer_{idx_r+1}")] = (q - a_row, float(g_row[j]))
            for idx_r, j in enumerate(worst_peers):
                q = np.zeros(n, dtype=np.float64); q[j] = 1.0
                target_da_map[(cid, f"worst_peer_{idx_r+1}")] = (q - a_row, float(g_row[j]))
            for idx_r, j in enumerate(rand_peers):
                q = np.zeros(n, dtype=np.float64); q[j] = 1.0
                target_da_map[(cid, f"rand_peer_{idx_r+1}")] = (q - a_row, float(g_row[j]))
            if float(A[cid, cid]) < 0.999:
                q = np.zeros(n, dtype=np.float64); q[cid] = 1.0
                target_da_map[(cid, "self_peer")] = (q - a_row, float(g_row[cid]))

            q5 = np.zeros(n, dtype=np.float64); q5[order[:5]] = 0.2
            target_da_map[(cid, "top5_uniform")] = (q5 - a_row, float(np.mean(g_row[order[:5]])))

        for rec in sub_r.itertuples(index=False):
            key = (int(rec.client_id), str(rec.target_type))
            da_unit, slope = target_da_map[key]
            eps = float(rec.eps)
            pred_check = eps * slope
            if abs(pred_check - float(rec.pred_delta_loss)) > 1e-4:
                raise RuntimeError(
                    f"Mismatch reconstructing Diag2 row {key}: {pred_check} vs {rec.pred_delta_loss}"
                )
            dtheta_sq = (eps ** 2) * float(da_unit @ M_c @ da_unit)
            rem_loss = float(rec.actual_delta_loss) - float(rec.pred_delta_loss)
            L_hat = 2.0 * rem_loss / max(dtheta_sq, 1e-18)
            rows.append({
                "round": r_num,
                "client_id": int(rec.client_id),
                "target_group": str(rec.target_group),
                "eps": eps,
                "dtheta_norm2": float(np.sqrt(max(dtheta_sq, 0.0))),
                "dtheta_sq": dtheta_sq,
                "pred_delta_loss": float(rec.pred_delta_loss),
                "actual_delta_loss": float(rec.actual_delta_loss),
                "L_hat": L_hat,
            })

    curv_df = pd.DataFrame(rows)

    def _qstats(vals: np.ndarray) -> Dict[str, float]:
        pos = vals[vals > 0.0]
        qs = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        out = {
            "count": int(len(vals)),
            "frac_positive": float(np.mean(vals > 0.0)),
            "mean_all": float(np.mean(vals)),
            "mean_pos": float(np.mean(pos)) if len(pos) > 0 else float("nan"),
        }
        for q in qs:
            out[f"q{int(q*100)}_all"] = float(np.quantile(vals, q))
            out[f"q{int(q*100)}_pos"] = float(np.quantile(pos, q)) if len(pos) > 0 else float("nan")
        return out

    summary = {
        "overall": _qstats(curv_df["L_hat"].to_numpy()),
        "by_round": {
            str(r): _qstats(curv_df[curv_df["round"] == r]["L_hat"].to_numpy())
            for r in sorted(ckpts.keys())
        },
        "by_eps": {
            str(e): _qstats(curv_df[curv_df["eps"] == e]["L_hat"].to_numpy())
            for e in sorted(curv_df["eps"].unique())
        },
    }
    return curv_df, summary


def compute_hypergrad_spread_stats(ckpts: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute row-wise hypergradient spread quantiles across rounds."""
    out: Dict[str, Any] = {}
    all_stds, all_iqrs, all_ranges = [], [], []
    for r_num in sorted(ckpts.keys()):
        G = ckpts[r_num]["G_exact"]
        stds = np.std(G, axis=1)
        iqrs = np.quantile(G, 0.75, axis=1) - np.quantile(G, 0.25, axis=1)
        ranges = np.max(G, axis=1) - np.min(G, axis=1)
        all_stds.append(stds)
        all_iqrs.append(iqrs)
        all_ranges.append(ranges)
        out[f"round_{r_num}"] = {
            "row_std_q10": float(np.quantile(stds, 0.10)),
            "row_std_q25": float(np.quantile(stds, 0.25)),
            "row_std_q50": float(np.quantile(stds, 0.50)),
            "row_std_q75": float(np.quantile(stds, 0.75)),
            "row_std_q90": float(np.quantile(stds, 0.90)),
            "row_iqr_q50": float(np.quantile(iqrs, 0.50)),
            "row_range_q50": float(np.quantile(ranges, 0.50)),
        }
    stds_cat = np.concatenate(all_stds)
    out["overall"] = {
        "row_std_q10": float(np.quantile(stds_cat, 0.10)),
        "row_std_q25": float(np.quantile(stds_cat, 0.25)),
        "row_std_q50": float(np.quantile(stds_cat, 0.50)),
        "row_std_q75": float(np.quantile(stds_cat, 0.75)),
        "row_std_q90": float(np.quantile(stds_cat, 0.90)),
        "row_iqr_q50": float(np.quantile(np.concatenate(all_iqrs), 0.50)),
        "row_range_q50": float(np.quantile(np.concatenate(all_ranges), 0.50)),
    }
    return out


def evaluate_A_on_all_clients(
    A_eval: np.ndarray,
    Theta_curr: torch.Tensor,
    base_val_losses: np.ndarray,
    val_loaders: List[DataLoader],
    work_net: nn.Module,
    param_meta: List[Tuple[str, torch.Size, int]],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate actual post-aggregation validation losses for all N clients under A_eval."""
    n = A_eval.shape[0]
    A_t = torch.from_numpy(A_eval.astype(np.float32))
    # Aggregate all N client models in one matmul on CPU (50 x 50 @ 50 x d)
    Theta_agg = A_t @ Theta_curr
    new_losses = np.zeros(n, dtype=np.float64)
    for cid in range(n):
        load_flat_params_into_model(work_net, Theta_agg[cid], param_meta)
        new_losses[cid] = eval_val_loss(work_net, val_loaders[cid], device)
    deltas = new_losses - base_val_losses
    mstats = matrix_diagnostics(A_eval)
    return {
        "mean_val_loss": float(np.mean(new_losses)),
        "mean_delta_loss": float(np.mean(deltas)),
        "median_delta_loss": float(np.median(deltas)),
        "improve_rate": float(np.mean(deltas < 0.0)),
        "worst_client_degradation": float(np.max(deltas)),
        "p90_delta_loss": float(np.quantile(deltas, 0.90)),
        "best_client_improvement": float(np.min(deltas)),
        **mstats,
    }


def run_offline_calibration(
    diag_dir: str,
    output_dir: str,
    device_pref: str = "cuda",
    proj_dim: int = 4096,
    proj_seeds: List[int] = [0, 1, 2, 3, 4],
    chunk_size: int = 262144,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    device = resolve_device(device_pref, 4)

    with open(os.path.join(diag_dir, "resolved_config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(diag_dir, "partition_metadata.json"), "r", encoding="utf-8") as f:
        part_meta = json.load(f)

    seed = int(cfg["seed"])
    n_users = int(cfg["num_users"])
    n_classes = int(cfg["num_classes"])
    beta = float(cfg["beta"])
    train_ratio = float(cfg.get("train_val_ratio", 0.8))
    data_root = str(cfg.get("data_root", "data/CIFAR10"))
    selected_clients = [int(c) for c in part_meta["selected_clients"]]
    rho = np.asarray(part_meta["rho"], dtype=np.float64)

    # Rebuild identical held-out local validation loaders
    raw_train = CIFAR10(data_root, train=True, download=False)
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    train_images = raw_train.data
    train_labels = np.array(raw_train.targets)
    set_seed(seed)
    net_dataidx_map, _, _ = partition_capped_dirichlet_official(
        train_labels, n_parties=n_users, beta=beta
    )

    pin_mem = device.type == "cuda"
    val_loaders: List[DataLoader] = []
    for i in range(n_users):
        idxs = net_dataidx_map[i]
        val_idxs = idxs[int(train_ratio * len(idxs)) :]
        ds_val = CifarTruncated(train_images[val_idxs], train_labels[val_idxs], transform=transform_test)
        val_loaders.append(DataLoader(ds_val, batch_size=256, shuffle=False, pin_memory=pin_mem))

    work_net = build_pfedccg_resnet10_gn(num_classes=n_classes).to(device)
    param_meta = [(n, p.shape, p.numel()) for n, p in work_net.named_parameters() if p.requires_grad]

    # Load saved checkpoints {2, 3, 9, 10} and compute exact centered Gram M_c
    ckpts: Dict[int, Dict[str, Any]] = {}
    gram_times_ms: Dict[str, float] = {}
    for r_num in [2, 3, 9, 10]:
        ck_path = os.path.join(diag_dir, "checkpoints", f"round_{r_num:03d}.pt")
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        param_keys = ck["param_keys"]
        Theta = torch.stack([flatten_state_params(w, param_keys) for w in ck["w_locals"]], dim=0)
        M_c, gram_ms = compute_centered_gram(Theta, chunk_size=chunk_size, device=device)
        gram_times_ms[f"round_{r_num}"] = gram_ms
        ck["Theta"] = Theta
        ck["M_c"] = M_c
        ckpts[r_num] = ck
        print(f"[Load R{r_num}] exact centered Gram M_c computed in {gram_ms:.2f} ms | eig_max={np.max(np.linalg.eigvalsh(M_c)):.4f}")


    # 1. Empirical directional curvature distribution
    curv_df, curv_summary = compute_empirical_curvatures(diag_dir, ckpts, selected_clients, seed=seed)
    curv_df.to_csv(os.path.join(output_dir, "empirical_curvatures.csv"), index=False)

    # 2. Hypergradient row-spread distribution
    spread_summary = compute_hypergrad_spread_stats(ckpts)

    # Calibrate principled 3x3 (lambda, tau) candidates strictly from Round-2 statistics
    r2_curv = curv_summary["by_round"]["2"]
    r2_spread = spread_summary["round_2"]
    lam_candidates = [
        ("L_q50_r2", float(r2_curv["q50_pos"])),
        ("L_q75_r2", float(r2_curv["q75_pos"])),
        ("L_q90_r2", float(r2_curv["q90_pos"])),
    ]
    tau_base = float(r2_spread["row_std_q50"])
    tau_candidates = [
        ("0.5x_std_r2", 0.5 * tau_base),
        ("1.0x_std_r2", 1.0 * tau_base),
        ("2.0x_std_r2", 2.0 * tau_base),
    ]

    print(
        f"[Calib R2] lambda candidates: {[(n, round(v, 4)) for n, v in lam_candidates]} | "
        f"tau candidates: {[(n, round(v, 4)) for n, v in tau_candidates]}"
    )

    # Recompute exact Grad_val and CountSketch (k=4096, 5 seeds) at delayed source rounds 2 and 9
    cs_delayed_G: Dict[int, List[np.ndarray]] = {}
    cs_proj_times_ms: Dict[str, float] = {}
    for prev_r in [2, 9]:
        ck = ckpts[prev_r]
        param_keys = ck["param_keys"]
        grad_list = []
        for cid in range(n_users):
            _, g_vec = compute_val_loss_and_grad(
                work_net, ck["client_states"][cid], val_loaders[cid], param_keys, device
            )
            grad_list.append(g_vec)
        Grad_val = torch.stack(grad_list, dim=0)
        A_t = torch.from_numpy(ck["A"].astype(np.float32))
        mats = []
        t_list = []
        for p_seed in proj_seeds:
            t0 = time.perf_counter()
            Z_g = countsketch_project_matrix(Grad_val, proj_dim, p_seed, chunk_size=chunk_size, device=device)
            Z_th = countsketch_project_matrix(ck["Theta"], proj_dim, p_seed, chunk_size=chunk_size, device=device)
            Z_bar = A_t @ Z_th
            G_hat = (Z_g @ Z_th.T - (Z_g * Z_bar).sum(dim=1, keepdim=True)).numpy().astype(np.float64)
            t_list.append((time.perf_counter() - t0) * 1000.0)
            mats.append(G_hat)
        cs_delayed_G[prev_r] = mats
        cs_proj_times_ms[f"round_{prev_r}_mean_ms"] = float(np.mean(t_list))


    # 3 & 4. Offline evaluation on transitions 2->3 (calibration) and 9->10 (transfer)
    eval_rows: List[dict] = []
    solver_rows: List[dict] = []

    for prev_r, curr_r in [(2, 3), (9, 10)]:
        ck_prev = ckpts[prev_r]
        ck_curr = ckpts[curr_r]
        A_prev, A_curr = ck_prev["A"], ck_curr["A"]
        M_prev, M_curr = ck_prev["M_c"], ck_curr["M_c"]
        G_prev, G_curr = ck_prev["G_exact"], ck_curr["G_exact"]
        Theta_curr = ck_curr["Theta"]
        base_losses = ck_curr["val_losses"]

        # Baseline 1: Unchanged pFedCCG weights at curr_r
        res_base = evaluate_A_on_all_clients(
            A_curr, Theta_curr, base_losses, val_loaders, work_net, param_meta, device
        )
        eval_rows.append({
            "transition": f"{prev_r}->{curr_r}", "method": "pfedccg_unchanged",
            "lam_label": "none", "lam": float("nan"), "tau_label": "none", "tau": float("nan"),
            "seed_idx": -1, **res_base,
        })

        # Baseline 2: Self-weight increases a' = (1-eps)*A_curr + eps*I
        I_n = np.eye(n_users, dtype=np.float64)
        for eps_self in [0.10, 0.25, 0.50]:
            A_self = (1.0 - eps_self) * A_curr + eps_self * I_n
            res_s = evaluate_A_on_all_clients(
                A_self, Theta_curr, base_losses, val_loaders, work_net, param_meta, device
            )
            eval_rows.append({
                "transition": f"{prev_r}->{curr_r}", "method": f"self_increase_eps{eps_self:.2f}",
                "lam_label": "none", "lam": float("nan"), "tau_label": "none", "tau": float("nan"),
                "seed_idx": -1, **res_s,
            })

        # ASVA grid: exact_current (oracle), exact_delayed, cs4096_delayed (5 seeds)
        for lam_label, lam_val in lam_candidates:
            for tau_label, tau_val in tau_candidates:
                A_oc, s_oc = solve_asva_emd(G_curr, M_curr, A_curr, rho, lam_val, tau_val)
                res_oc = evaluate_A_on_all_clients(
                    A_oc, Theta_curr, base_losses, val_loaders, work_net, param_meta, device
                )
                eval_rows.append({
                    "transition": f"{prev_r}->{curr_r}", "method": "asva_exact_current",
                    "lam_label": lam_label, "lam": lam_val, "tau_label": tau_label, "tau": tau_val,
                    "seed_idx": -1, **res_oc,
                })
                solver_rows.append({
                    "transition": f"{prev_r}->{curr_r}", "method": "asva_exact_current",
                    "lam_label": lam_label, "tau_label": tau_label, **s_oc,
                })

                A_ed, s_ed = solve_asva_emd(G_prev, M_prev, A_prev, rho, lam_val, tau_val)
                res_ed = evaluate_A_on_all_clients(
                    A_ed, Theta_curr, base_losses, val_loaders, work_net, param_meta, device
                )
                eval_rows.append({
                    "transition": f"{prev_r}->{curr_r}", "method": "asva_exact_delayed",
                    "lam_label": lam_label, "lam": lam_val, "tau_label": tau_label, "tau": tau_val,
                    "seed_idx": -1, **res_ed,
                })
                solver_rows.append({
                    "transition": f"{prev_r}->{curr_r}", "method": "asva_exact_delayed",
                    "lam_label": lam_label, "tau_label": tau_label, **s_ed,
                })

                for s_idx, G_cs in enumerate(cs_delayed_G[prev_r]):
                    A_cs, s_cs = solve_asva_emd(G_cs, M_prev, A_prev, rho, lam_val, tau_val)
                    res_cs = evaluate_A_on_all_clients(
                        A_cs, Theta_curr, base_losses, val_loaders, work_net, param_meta, device
                    )
                    eval_rows.append({
                        "transition": f"{prev_r}->{curr_r}", "method": "asva_cs4096_delayed",
                        "lam_label": lam_label, "lam": lam_val, "tau_label": tau_label, "tau": tau_val,
                        "seed_idx": s_idx, **res_cs,
                    })
                    if s_idx == 0:
                        solver_rows.append({
                            "transition": f"{prev_r}->{curr_r}", "method": "asva_cs4096_delayed",
                            "lam_label": lam_label, "tau_label": tau_label, **s_cs,
                        })


    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(os.path.join(output_dir, "offline_eval_details.csv"), index=False)

    # Aggregate over seeds for summary table
    agg_cols = [
        "mean_val_loss", "mean_delta_loss", "median_delta_loss", "improve_rate",
        "worst_client_degradation", "p90_delta_loss", "best_client_improvement",
        "self_weight_mean", "self_weight_med", "self_weight_min", "self_weight_max",
        "neff_mean", "neff_med", "neff_min", "spectral_gap",
    ]
    summary_df = (
        eval_df.groupby(["transition", "method", "lam_label", "lam", "tau_label", "tau"], dropna=False, sort=False)[agg_cols]
        .mean()
        .reset_index()
    )
    summary_df.to_csv(os.path.join(output_dir, "offline_eval_summary.csv"), index=False)

    solver_df = pd.DataFrame(solver_rows)
    solver_df.to_csv(os.path.join(output_dir, "solver_convergence.csv"), index=False)

    summary_json = {
        "diag_dir": diag_dir,
        "output_dir": output_dir,
        "proj_dim": proj_dim,
        "proj_seeds": proj_seeds,
        "gram_times_ms": gram_times_ms,
        "cs_proj_times_ms": cs_proj_times_ms,
        "curvature_summary": curv_summary,
        "hypergrad_spread_summary": spread_summary,
        "lambda_candidates": [{"label": k, "value": v} for k, v in lam_candidates],
        "tau_candidates": [{"label": k, "value": v} for k, v in tau_candidates],
        "solver_summary": {
            "all_converged": bool((solver_df["converged"] == 1.0).all()),
            "iters_min": int(solver_df["iters"].min()),
            "iters_med": float(solver_df["iters"].median()),
            "iters_max": int(solver_df["iters"].max()),
            "kkt_max_res_worst": float(solver_df["kkt_max_res"].max()),
            "solve_time_ms_mean": float(solver_df["solve_time_ms"].mean()),
            "solve_time_ms_max": float(solver_df["solve_time_ms"].max()),
        },
    }
    with open(os.path.join(output_dir, "calibration_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)
    print(f"[ASVA Offline Calibration] Done. Saved to {output_dir}")
    return summary_json


def main() -> None:
    p = argparse.ArgumentParser(description="Offline Calibration of ASVA on Saved Checkpoints")
    p.add_argument(
        "--diag-dir",
        type=str,
        default="results/val_hypergrad_diag_cifar10_n50_b0.2_r10_seed42",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="results/asva_offline_calibration_cifar10_n50_b0.2_seed42",
    )
    p.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    p.add_argument("--proj-dim", type=int, default=4096)
    p.add_argument("--chunk-size", type=int, default=262144)
    args = p.parse_args()

    run_offline_calibration(
        diag_dir=args.diag_dir,
        output_dir=args.output_dir,
        device_pref=args.device,
        proj_dim=int(args.proj_dim),
        chunk_size=int(args.chunk_size),
    )


if __name__ == "__main__":
    main()

