"""Head-BV: Head-Guided Variance-Optimal Asymmetric Aggregation for Personalized FL.

Formulation:
  1. Server-side classifier-head relative squared distance (1x FedAvg comm):
         C_{ij} = ||theta_i^{(fc)} - theta_j^{(fc)}||_2^2 / (||theta_glob^{(fc)}||_2^2 + eta)
  2. Independent row-wise bias-variance QP over the probability simplex:
         w_i* = argmin_{w in Delta_m}  sum_j C_{ij} w_j + gamma * sum_j w_j^2 / rho_j
     solved in exact closed form in O(m log m) via sorted KKT conditions:
         w_{ij}* = (rho_j / (2 * gamma)) * max(lambda_i* - C_{ij}, 0)
  3. Full-model vectorized aggregation (backbone + head, preserving local BN when enabled):
         bar_theta_i = sum_j w_{ij}* theta_j
"""

from typing import Dict, List, Tuple

import numpy as np
import torch

from .chi2_ot import _is_bn_key, vectorized_aggregate_models
from .layer_reot import compute_block_relative_cost, group_param_keys_by_block


def get_head_param_keys(
    state_keys: List[str],
    trainable_keys: List[str],
    exclude_bn: bool = True,
) -> List[str]:
    """Return classifier-head parameter keys (`fc` if present, else the final block)."""
    blocks = group_param_keys_by_block(state_keys, trainable_keys, exclude_bn=exclude_bn)
    if "fc" in blocks:
        return blocks["fc"]
    if not blocks:
        return list(trainable_keys)
    last_name = list(blocks.keys())[-1]
    return blocks[last_name]


def solve_head_bv_row_kkt(
    c_row: np.ndarray,
    rho: np.ndarray,
    gamma: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """Exact O(m log m) closed-form KKT solver for:
        min_{w >= 0, sum(w) = 1}  sum_j c_j w_j + gamma * sum_j w_j^2 / rho_j
    """
    c = np.asarray(c_row, dtype=np.float64).reshape(-1)
    r = np.asarray(rho, dtype=np.float64).reshape(-1)
    r = r / max(float(r.sum()), eps)
    m = c.size
    if m == 1:
        return np.ones(1, dtype=np.float64)
    if gamma <= 0.0:
        raise ValueError("gamma must be strictly positive.")

    order = np.argsort(c, kind="mergesort")
    c_sorted = c[order]
    r_sorted = r[order]

    cum_r = np.cumsum(r_sorted)
    cum_rc = np.cumsum(r_sorted * c_sorted)
    lambdas = (2.0 * float(gamma) + cum_rc) / np.maximum(cum_r, eps)

    active_mask = lambdas > c_sorted
    if np.any(active_mask):
        k_star = int(np.nonzero(active_mask)[0][-1])
        lam_star = float(lambdas[k_star])
        w_sorted = np.maximum(lam_star - c_sorted, 0.0) * (r_sorted / (2.0 * float(gamma)))
    else:
        w_sorted = np.zeros(m, dtype=np.float64)
        w_sorted[0] = 1.0

    w = np.empty(m, dtype=np.float64)
    w[order] = w_sorted
    w = np.maximum(w, 0.0)
    w_sum = float(w.sum())
    return (w / w_sum) if w_sum > eps else r.copy()


def solve_head_bv_weights(
    C: np.ndarray,
    rho: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Solve row-wise Head-BV weights for all m clients via exact KKT solver."""
    C = np.asarray(C, dtype=np.float64)
    m = C.shape[0]
    W = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        W[i] = solve_head_bv_row_kkt(C[i], rho, gamma)
    return np.ascontiguousarray(W, dtype=np.float64)



def compute_model_conservation_error(
    w_locals: List[dict],
    pers_by_id: Dict[int, dict],
    active_users: List[int],
    rho: np.ndarray,
    param_keys: List[str],
    local_bn: bool = True,
    eps: float = 1e-12,
) -> float:
    """Compute relative L2 deviation between weighted mean of personalized models
    and weighted mean of local models:
        || sum_i rho_i bar_theta_i - sum_i rho_i theta_i ||_2 / (|| sum_i rho_i theta_i ||_2 + eps)
    """
    rho_arr = np.asarray(rho, dtype=np.float64).reshape(-1)
    rho_arr = rho_arr / max(float(rho_arr.sum()), eps)
    rho_t = torch.as_tensor(rho_arr, dtype=torch.float32)

    diff_sq = 0.0
    glob_sq = 0.0
    for k in param_keys:
        if local_bn and _is_bn_key(k, include_affine=True):
            continue
        loc_stack = torch.stack(
            [w[k].detach().cpu().to(dtype=torch.float32).reshape(-1) for w in w_locals], dim=0
        )
        pers_stack = torch.stack(
            [pers_by_id[int(cid)][k].detach().cpu().to(dtype=torch.float32).reshape(-1) for cid in active_users],
            dim=0,
        )
        g_loc = rho_t @ loc_stack
        g_pers = rho_t @ pers_stack
        d = (g_pers - g_loc).to(dtype=torch.float64)
        diff_sq += float(torch.dot(d, d).item())
        g64 = g_loc.to(dtype=torch.float64)
        glob_sq += float(torch.dot(g64, g64).item())

    return float(np.sqrt(diff_sq) / (np.sqrt(glob_sq) + eps))


def head_bv_aggregate_models(
    w_locals: List[dict],
    rho: np.ndarray,
    active_users: List[int],
    param_keys: List[str],
    gamma: float,
    local_bn: bool = True,
    eta: float = 1e-12,
) -> Tuple[dict, Dict[int, dict], np.ndarray, np.ndarray, Dict[str, float]]:
    """Run Head-BV aggregation (head relative L2 cost + exact row-wise KKT + full-model agg)."""
    m = len(w_locals)
    rho_arr = np.asarray(rho, dtype=np.float64).reshape(-1)
    rho_arr = rho_arr / max(float(rho_arr.sum()), 1e-12)
    rho_t = torch.as_tensor(rho_arr, dtype=torch.float32)

    all_keys = list(w_locals[0].keys())
    head_keys = get_head_param_keys(all_keys, param_keys, exclude_bn=local_bn)

    w_glob_head: dict = {}
    for k in head_keys:
        t0 = w_locals[0][k]
        stacked = torch.stack(
            [w[k].detach().cpu().to(dtype=torch.float32) for w in w_locals], dim=0
        )
        w_glob_head[k] = (rho_t @ stacked.reshape(m, -1)).reshape_as(t0).to(dtype=t0.dtype)

    C_head, r_head, _ = compute_block_relative_cost(w_locals, w_glob_head, head_keys, rho_arr, eta=eta)
    W = solve_head_bv_weights(C_head, rho_arr, gamma=float(gamma))
    w_glob, pers_by_id = vectorized_aggregate_models(
        w_locals, W, rho_arr, active_users, local_bn=local_bn
    )

    col_mass = rho_arr @ W
    cons_err_l1 = float(np.sum(np.abs(col_mass - rho_arr)))
    cons_err_l2 = float(np.linalg.norm(col_mass - rho_arr))
    model_cons_rel_l2 = compute_model_conservation_error(
        w_locals, pers_by_id, active_users, rho_arr, param_keys, local_bn=local_bn
    )
    neff = 1.0 / np.maximum(np.sum(W ** 2, axis=1), 1e-12)
    diag = np.diag(W)

    stats = {
        "head_relative_drift": float(r_head),
        "conservation_err_l1": cons_err_l1,
        "conservation_err_l2": cons_err_l2,
        "model_conservation_rel_l2": model_cons_rel_l2,
        "neff_min": float(neff.min()),
        "neff_med": float(np.median(neff)),
        "neff_max": float(neff.max()),
        "diag_per_client": {str(int(cid)): float(diag[idx]) for idx, cid in enumerate(active_users)},
        "neff_per_client": {str(int(cid)): float(neff[idx]) for idx, cid in enumerate(active_users)},
    }
    return w_glob, pers_by_id, C_head, W, stats
