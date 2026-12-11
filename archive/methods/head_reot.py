"""Head-ReOT: Head-Guided Reversible Entropic Optimal Self-Transport for Personalized FL.

Formulation:
  1. Server-side centered classifier-head cosine distance (1x FedAvg comm):
         D_{ij}^{(fc)} = 1 - cos(theta_i^{(fc)} - theta_glob^{(fc)},
                                 theta_j^{(fc)} - theta_glob^{(fc)}) in [0, 2]
  2. Reversible entropic self-transport over U_sym(rho) via symmetric Sinkhorn:
         K* = argmin_{K in U_sym(rho)} <D^{(fc)}, K> + eps_reg * KL(K || rho (x) rho)
         A* = diag(rho)^{-1} K*
  3. Full-model vectorized aggregation (backbone + head, preserving local BN when enabled):
         bar_theta_i = sum_j A_{ij}* theta_j
"""

from typing import Dict, List, Tuple

import numpy as np
import torch

from .chi2_ot import vectorized_aggregate_models
from .head_bv import compute_model_conservation_error, get_head_param_keys
from .rev_entropic_ot import build_centered_model_cosine_cost, solve_reversible_sinkhorn


def head_reot_aggregate_models(
    w_locals: List[dict],
    rho: np.ndarray,
    active_users: List[int],
    param_keys: List[str],
    eps_reg: float = 0.25,
    local_bn: bool = True,
) -> Tuple[dict, Dict[int, dict], np.ndarray, np.ndarray, Dict[str, object]]:
    """Run Head-ReOT aggregation (centered head cosine cost + symmetric Sinkhorn + full-model agg)."""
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

    D_head_cos = build_centered_model_cosine_cost(w_locals, w_glob_head, head_keys)
    A, _ = solve_reversible_sinkhorn(D_head_cos, rho_arr, eps_reg=float(eps_reg))
    w_glob, pers_by_id = vectorized_aggregate_models(
        w_locals, A, rho_arr, active_users, local_bn=local_bn
    )

    col_mass = rho_arr @ A
    cons_err_l1 = float(np.sum(np.abs(col_mass - rho_arr)))
    cons_err_l2 = float(np.linalg.norm(col_mass - rho_arr))
    model_cons_rel_l2 = compute_model_conservation_error(
        w_locals, pers_by_id, active_users, rho_arr, param_keys, local_bn=local_bn
    )
    neff = 1.0 / np.maximum(np.sum(A ** 2, axis=1), 1e-12)
    diag = np.diag(A)

    stats: Dict[str, object] = {
        "conservation_err_l1": cons_err_l1,
        "conservation_err_l2": cons_err_l2,
        "model_conservation_rel_l2": model_cons_rel_l2,
        "neff_min": float(neff.min()),
        "neff_med": float(np.median(neff)),
        "neff_max": float(neff.max()),
        "diag_per_client": {str(int(cid)): float(diag[idx]) for idx, cid in enumerate(active_users)},
        "neff_per_client": {str(int(cid)): float(neff[idx]) for idx, cid in enumerate(active_users)},
    }
    return w_glob, pers_by_id, D_head_cos, A, stats
