"""Offline tau=0 Ablation for ASVA Using Saved Diagnostic Checkpoints (No Retraining).

Isolates the effect of fixed-prior KL regularization by solving the tau=0 simplex QP:
    min_{a_i in Delta} <g_i, a_i - a_{i,0}> + (lam/2)(a_i - a_{i,0})^T M_c (a_i - a_{i,0})
using vectorized FISTA with exact Euclidean simplex projection and adaptive restart,
certified by the Frank-Wolfe duality gap <= 1e-8.

Compares exact-current, exact-delayed, and CountSketch-4096 delayed (5 seeds) variants at
tau=0 across the three Round-2 calibrated lambda candidates against unchanged pFedCCG,
best tau>0 ASVA, fixed self-weight increases, and N_eff-matched self-weight baselines.
Reports linear, quadratic, and KL objective changes separately alongside actual val losses.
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
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from scripts.run_asva_offline_calibration import (
    compute_centered_gram,
    evaluate_A_on_all_clients,
    matrix_diagnostics,
    solve_asva_emd,
)
from scripts.run_pfedccg_faithful_benchmark import (
    CifarTruncated,
    partition_capped_dirichlet_official,
    resolve_device,
    set_seed,
)
from scripts.run_val_hypergrad_diagnostic import (
    compute_val_loss_and_grad,
    countsketch_project_matrix,
    flatten_state_params,
)
from src.models.resnet_cifar_gn import build_pfedccg_resnet10_gn


def project_rows_simplex(V: np.ndarray) -> np.ndarray:
    """Exact vectorized Euclidean projection of each row of V onto Delta_{n-1} (Duchi et al. 2008)."""
    n_rows, d = V.shape
    U = np.sort(V, axis=1)[:, ::-1]
    cssv = np.cumsum(U, axis=1) - 1.0
    ind = np.arange(1, d + 1, dtype=np.float64)[None, :]
    cond = U - cssv / ind > 0.0
    rho_idx = np.sum(cond, axis=1) - 1
    theta = cssv[np.arange(n_rows), rho_idx] / (rho_idx + 1.0)
    return np.maximum(V - theta[:, None], 0.0)


def solve_asva_qp_fista(
    G: np.ndarray,
    M_c: np.ndarray,
    A0: np.ndarray,
    lam: float,
    max_iters: int = 5000,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Vectorized FISTA with adaptive restart for the tau=0 simplex-constrained QP.

    Certifies global optimality via exact Frank-Wolfe duality gap:
      gap_i = <grad h_i(a_i), a_i> - min_j grad h_i(a_i)_j <= tol.
    """
    t0 = time.perf_counter()
    eig_max = float(np.max(np.linalg.eigvalsh(M_c)))
    L_h = max(float(lam) * max(eig_max, 0.0), 1e-12)
    step = 1.0 / L_h

    A = A0.copy()
    Y = A.copy()
    tk = 1.0
    iters = 0
    fw_gap = float("inf")

    for it in range(1, max_iters + 1):
        iters = it
        grad_Y = G + lam * ((Y - A0) @ M_c)
        A_new = project_rows_simplex(Y - step * grad_Y)

        # Adaptive gradient restart (O'Donoghue & Candes 2015)
        if float(np.sum((Y - A_new) * (A_new - A))) > 0.0:
            tk = 1.0
            Y = A_new.copy()
        else:
            tk_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
            Y = A_new + ((tk - 1.0) / tk_next) * (A_new - A)
            tk = tk_next
        A = A_new

        if it % 10 == 0 or it == max_iters:
            grad_A = G + lam * ((A - A0) @ M_c)
            row_gaps = np.sum(grad_A * A, axis=1) - np.min(grad_A, axis=1)
            fw_gap = float(np.max(row_gaps))
            if fw_gap <= tol:
                break

    solve_ms = (time.perf_counter() - t0) * 1000.0
    return A, {
        "iters": iters,
        "fw_gap_max": fw_gap,
        "L_h": L_h,
        "solve_time_ms": solve_ms,
        "converged": float(fw_gap <= tol),
    }


def decompose_objective_changes(
    A: np.ndarray,
    A0: np.ndarray,
    G: np.ndarray,
    M_c: np.ndarray,
    rho: np.ndarray,
    lam: float,
    tau: float,
) -> Dict[str, float]:
    """Compute linear, quadratic, KL, and displacement norm changes relative to A0."""
    D = A - A0
    lin = np.sum(G * D, axis=1)
    dtheta_sq = np.maximum(np.sum((D @ M_c) * D, axis=1), 0.0)
    quad = 0.5 * lam * dtheta_sq
    dtheta = np.sqrt(dtheta_sq)

    log_rho = np.log(np.clip(rho, 1e-30, 1.0))[None, :]
    kl0 = np.sum(np.where(A0 > 0, A0 * (np.log(np.clip(A0, 1e-30, 1.0)) - log_rho), 0.0), axis=1)
    kl1 = np.sum(np.where(A > 0, A * (np.log(np.clip(A, 1e-30, 1.0)) - log_rho), 0.0), axis=1)
    dkl = kl1 - kl0
    tau_dkl = tau * dkl

    return {
        "mean_lin_change": float(np.mean(lin)),
        "mean_quad_change": float(np.mean(quad)),
        "mean_pred2_change": float(np.mean(lin + quad)),
        "mean_dkl": float(np.mean(dkl)),
        "mean_tau_dkl": float(np.mean(tau_dkl)),
        "mean_total_obj_change": float(np.mean(lin + quad + tau_dkl)),
        "dtheta_norm_med": float(np.median(dtheta)),
        "dtheta_norm_max": float(np.max(dtheta)),
    }


def match_self_increase_to_neff(A_base: np.ndarray, target_neff_med: float) -> Tuple[np.ndarray, float]:
    """Find eps in [0, 1] such that median N_eff of (1-eps)*A_base + eps*I matches target_neff_med."""
    n = A_base.shape[0]
    I_n = np.eye(n, dtype=np.float64)

    def _med_neff(eps: float) -> float:
        A_s = (1.0 - eps) * A_base + eps * I_n
        return float(np.median(1.0 / np.maximum(np.sum(A_s ** 2, axis=1), 1e-12)))

    base_neff = _med_neff(0.0)
    if target_neff_med >= base_neff:
        return A_base.copy(), 0.0
    if target_neff_med <= 1.0:
        return I_n.copy(), 1.0

    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _med_neff(mid) > target_neff_med:
            lo = mid
        else:
            hi = mid
    eps_star = 0.5 * (lo + hi)
    return (1.0 - eps_star) * A_base + eps_star * I_n, float(eps_star)


def run_tau0_ablation(
    diag_dir: str,
    calib_dir: str,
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
    with open(os.path.join(calib_dir, "calibration_summary.json"), "r", encoding="utf-8") as f:
        calib_sum = json.load(f)

    seed = int(cfg["seed"])
    n_users = int(cfg["num_users"])
    n_classes = int(cfg["num_classes"])
    beta = float(cfg["beta"])
    train_ratio = float(cfg.get("train_val_ratio", 0.8))
    data_root = str(cfg.get("data_root", "data/CIFAR10"))
    rho = np.asarray(part_meta["rho"], dtype=np.float64)

    lam_candidates = [(c["label"], float(c["value"])) for c in calib_sum["lambda_candidates"]]
    tau_best_ref = float(calib_sum["tau_candidates"][0]["value"])  # 0.5x_std_r2 = 0.2395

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

    ckpts: Dict[int, Dict[str, Any]] = {}
    for r_num in [2, 3, 9, 10]:
        ck = torch.load(
            os.path.join(diag_dir, "checkpoints", f"round_{r_num:03d}.pt"),
            map_location="cpu",
            weights_only=False,
        )
        Theta = torch.stack([flatten_state_params(w, ck["param_keys"]) for w in ck["w_locals"]], dim=0)
        M_c, gram_ms = compute_centered_gram(Theta, chunk_size=chunk_size, device=device)
        ck["Theta"] = Theta
        ck["M_c"] = M_c
        ck["gram_ms"] = gram_ms
        ckpts[r_num] = ck

    # Recompute CountSketch-4096 delayed hypergradients at rounds 2 and 9 (5 seeds)
    cs_delayed_G: Dict[int, List[np.ndarray]] = {}
    for prev_r in [2, 9]:
        ck = ckpts[prev_r]
        grad_list = []
        for cid in range(n_users):
            _, g_vec = compute_val_loss_and_grad(
                work_net, ck["client_states"][cid], val_loaders[cid], ck["param_keys"], device
            )
            grad_list.append(g_vec)
        Grad_val = torch.stack(grad_list, dim=0)
        A_t = torch.from_numpy(ck["A"].astype(np.float32))
        mats = []
        for p_seed in proj_seeds:
            Z_g = countsketch_project_matrix(Grad_val, proj_dim, p_seed, chunk_size=chunk_size, device=device)
            Z_th = countsketch_project_matrix(ck["Theta"], proj_dim, p_seed, chunk_size=chunk_size, device=device)
            Z_bar = A_t @ Z_th
            G_hat = (Z_g @ Z_th.T - (Z_g * Z_bar).sum(dim=1, keepdim=True)).numpy().astype(np.float64)
            mats.append(G_hat)
        cs_delayed_G[prev_r] = mats


    eval_rows: List[dict] = []
    solver_rows: List[dict] = []
    I_n = np.eye(n_users, dtype=np.float64)

    for prev_r, curr_r in [(2, 3), (9, 10)]:
        ck_prev, ck_curr = ckpts[prev_r], ckpts[curr_r]
        A_prev, A_curr = ck_prev["A"], ck_curr["A"]
        M_prev, M_curr = ck_prev["M_c"], ck_curr["M_c"]
        G_prev, G_curr = ck_prev["G_exact"], ck_curr["G_exact"]
        Theta_curr = ck_curr["Theta"]
        base_losses = ck_curr["val_losses"]

        def _record(method: str, lam_lbl: str, lam_v: float, tau_v: float, s_idx: int,
                    A_eval: np.ndarray, A_ref: np.ndarray, G_ref: np.ndarray, M_ref: np.ndarray,
                    extra: Dict[str, Any] = None) -> Dict[str, float]:
            res = evaluate_A_on_all_clients(
                A_eval, Theta_curr, base_losses, val_loaders, work_net, param_meta, device
            )
            dec = decompose_objective_changes(
                A_eval, A_ref, G_ref, M_ref, rho,
                lam=0.0 if np.isnan(lam_v) else lam_v,
                tau=0.0 if np.isnan(tau_v) else tau_v,
            )
            row = {
                "transition": f"{prev_r}->{curr_r}",
                "method": method, "lam_label": lam_lbl, "lam": lam_v, "tau": tau_v,
                "seed_idx": s_idx, **dec, **res,
            }
            if extra:
                row.update(extra)
            eval_rows.append(row)
            return res

        _record("pfedccg_unchanged", "none", float("nan"), float("nan"), -1, A_curr, A_curr, G_curr, M_curr)
        for eps_s in [0.10, 0.25, 0.50]:
            A_self = (1.0 - eps_s) * A_curr + eps_s * I_n
            _record(
                f"self_increase_eps{eps_s:.2f}", "none", float("nan"), float("nan"), -1,
                A_self, A_curr, G_curr, M_curr, extra={"matched_eps": eps_s},
            )

        lam_q90_lbl, lam_q90_val = lam_candidates[-1]
        A_ref_cur, _ = solve_asva_emd(G_curr, M_curr, A_curr, rho, lam_q90_val, tau_best_ref)
        _record("asva_tau024_exact_current", lam_q90_lbl, lam_q90_val, tau_best_ref, -1,
                A_ref_cur, A_curr, G_curr, M_curr)
        A_ref_del, _ = solve_asva_emd(G_prev, M_prev, A_prev, rho, lam_q90_val, tau_best_ref)
        _record("asva_tau024_exact_delayed", lam_q90_lbl, lam_q90_val, tau_best_ref, -1,
                A_ref_del, A_prev, G_prev, M_prev)

        for lam_lbl, lam_val in lam_candidates:
            A_oc, s_oc = solve_asva_qp_fista(G_curr, M_curr, A_curr, lam_val)
            res_oc = _record("asva_tau0_exact_current", lam_lbl, lam_val, 0.0, -1,
                             A_oc, A_curr, G_curr, M_curr)
            solver_rows.append({"transition": f"{prev_r}->{curr_r}", "method": "asva_tau0_exact_current",
                                "lam_label": lam_lbl, **s_oc})

            A_ed, s_ed = solve_asva_qp_fista(G_prev, M_prev, A_prev, lam_val)
            res_ed = _record("asva_tau0_exact_delayed", lam_lbl, lam_val, 0.0, -1,
                             A_ed, A_prev, G_prev, M_prev)
            solver_rows.append({"transition": f"{prev_r}->{curr_r}", "method": "asva_tau0_exact_delayed",
                                "lam_label": lam_lbl, **s_ed})

            neff_cs_list = []
            for s_idx, G_cs in enumerate(cs_delayed_G[prev_r]):
                A_cs, s_cs = solve_asva_qp_fista(G_cs, M_prev, A_prev, lam_val)
                res_cs = _record("asva_tau0_cs4096_delayed", lam_lbl, lam_val, 0.0, s_idx,
                                 A_cs, A_prev, G_cs, M_prev)
                neff_cs_list.append(res_cs["neff_med"])
                if s_idx == 0:
                    solver_rows.append({"transition": f"{prev_r}->{curr_r}", "method": "asva_tau0_cs4096_delayed",
                                        "lam_label": lam_lbl, **s_cs})

            target_neff = float(np.mean(neff_cs_list))
            A_self_m, eps_m = match_self_increase_to_neff(A_curr, target_neff)
            _record(
                f"self_matched_neff_{lam_lbl}", lam_lbl, lam_val, 0.0, -1,
                A_self_m, A_curr, G_curr, M_curr, extra={"matched_eps": eps_m},
            )
            print(
                f"[{prev_r}->{curr_r} {lam_lbl}] tau0 exact_cur={res_oc['mean_delta_loss']:+.4f} "
                f"exact_del={res_ed['mean_delta_loss']:+.4f} | neff_med={target_neff:.2f} (matched self eps={eps_m:.3f})"
            )


    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(os.path.join(output_dir, "tau0_ablation_details.csv"), index=False)

    num_cols = [c for c in eval_df.columns if c not in ("transition", "method", "lam_label", "lam", "tau", "seed_idx")]
    summary_df = (
        eval_df.groupby(["transition", "method", "lam_label", "lam", "tau"], dropna=False, sort=False)[num_cols]
        .mean()
        .reset_index()
    )
    summary_df.to_csv(os.path.join(output_dir, "tau0_ablation_summary.csv"), index=False)

    solver_df = pd.DataFrame(solver_rows)
    solver_df.to_csv(os.path.join(output_dir, "tau0_solver_convergence.csv"), index=False)

    out_json = {
        "diag_dir": diag_dir,
        "calib_dir": calib_dir,
        "output_dir": output_dir,
        "solver_summary": {
            "all_converged": bool((solver_df["converged"] == 1.0).all()),
            "iters_min": int(solver_df["iters"].min()),
            "iters_med": float(solver_df["iters"].median()),
            "iters_max": int(solver_df["iters"].max()),
            "fw_gap_max_worst": float(solver_df["fw_gap_max"].max()),
            "solve_time_ms_mean": float(solver_df["solve_time_ms"].mean()),
            "solve_time_ms_max": float(solver_df["solve_time_ms"].max()),
        },
    }
    with open(os.path.join(output_dir, "tau0_ablation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print(f"[ASVA tau=0 Ablation] Completed. Saved to {output_dir}")
    return out_json


def main() -> None:
    p = argparse.ArgumentParser(description="ASVA tau=0 Offline Ablation")
    p.add_argument("--diag-dir", type=str, default="results/val_hypergrad_diag_cifar10_n50_b0.2_r10_seed42")
    p.add_argument("--calib-dir", type=str, default="results/asva_offline_calibration_cifar10_n50_b0.2_seed42_gpu")
    p.add_argument("--output-dir", type=str, default="results/asva_tau0_ablation_cifar10_n50_b0.2_seed42")
    p.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    p.add_argument("--proj-dim", type=int, default=4096)
    p.add_argument("--chunk-size", type=int, default=262144)
    args = p.parse_args()
    run_tau0_ablation(
        diag_dir=args.diag_dir, calib_dir=args.calib_dir, output_dir=args.output_dir,
        device_pref=args.device, proj_dim=int(args.proj_dim), chunk_size=int(args.chunk_size),
    )


if __name__ == "__main__":
    main()

