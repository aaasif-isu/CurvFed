"""Layer-ReOT (chi^2): Layerwise Reversible Optimal Self-Transport for Personalized FL.

Formulation:
  Partition trainable non-BN parameters into architectural stage blocks l = 1..L.
  For each block l, using only standard uploaded local models theta_i^{(l)} and
  their weighted mean theta_glob^{(l)} = sum_j rho_j theta_j^{(l)} (1x FedAvg comm):

      C_{ij}^{(l)} = ||theta_i^{(l)} - theta_j^{(l)}||_2^2 / (||theta_glob^{(l)}||_2^2 + eta)

      K^{(l)*} = argmin_{K in U_sym(rho)} <C^{(l)}, K> + gamma * sum_{i,j} K_{ij}^2 / (rho_i rho_j)
      A^{(l)*} = diag(rho)^{-1} K^{(l)*}

  Note: Using a single global gamma across all blocks is a practical approximation
  to the theoretically block-dependent normalized variance coefficient
  gamma_l = (sigma_l^2 / N) / ||theta_glob^{(l)}||_2^2.
"""

import time
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr

from .chi2_ot import _is_bn_key, solve_chi2_ot_plan


def group_param_keys_by_block(
    state_keys: List[str],
    trainable_keys: List[str],
    exclude_bn: bool = True,
) -> "OrderedDict[str, List[str]]":
    """Group trainable parameter keys into natural architectural stage blocks
    using each parameter's top-level module name (e.g. layer1..layer6, fc for ResNet18;
    conv1, conv2, fc1, fc2 for SmallCNN)."""
    trainable_set = set(trainable_keys)
    blocks: "OrderedDict[str, List[str]]" = OrderedDict()
    for k in state_keys:
        if k not in trainable_set:
            continue
        if exclude_bn and _is_bn_key(k, include_affine=True):
            continue
        block_name = k.split(".", 1)[0]
        blocks.setdefault(block_name, []).append(k)
    return blocks


def compute_block_relative_cost(
    w_locals: List[dict],
    w_glob: dict,
    block_keys: List[str],
    rho: np.ndarray,
    eta: float = 1e-12,
) -> Tuple[np.ndarray, float, int]:
    """Compute dimensionless relative squared Euclidean distance matrix for one block:
        C_{ij}^{(l)} = ||theta_i^{(l)} - theta_j^{(l)}||_2^2 / (||theta_glob^{(l)}||_2^2 + eta)
    Returns `(C_rel, r_l, num_params)` where `r_l = 0.5 * rho^T C_rel rho` is the exact
    fractional block drift.
    """
    m = len(w_locals)
    if m <= 1:
        return np.zeros((m, m), dtype=np.float64), 0.0, 0

    sq_dist = torch.zeros((m, m), dtype=torch.float64)
    glob_norm_sq = 0.0
    num_params = 0

    for k in block_keys:
        g_t = w_glob[k].detach().cpu().to(dtype=torch.float32).reshape(-1)
        glob_norm_sq += float(torch.dot(g_t, g_t).item())
        num_params += int(g_t.numel())
        stacked = torch.stack(
            [w[k].detach().cpu().to(dtype=torch.float32).reshape(-1) for w in w_locals], dim=0
        )
        gram = (stacked @ stacked.T).to(dtype=torch.float64)
        diag = torch.diag(gram)
        sq_dist += torch.clamp(diag[:, None] + diag[None, :] - 2.0 * gram, min=0.0)

    denom = max(glob_norm_sq + float(eta), float(eta))
    C_rel = (sq_dist / denom).numpy()
    C_rel = 0.5 * (C_rel + C_rel.T)
    np.fill_diagonal(C_rel, 0.0)
    C_rel = np.ascontiguousarray(np.maximum(C_rel, 0.0), dtype=np.float64)

    rho_arr = np.asarray(rho, dtype=np.float64).reshape(-1)
    rho_arr = rho_arr / max(float(rho_arr.sum()), 1e-12)
    r_l = 0.5 * float(rho_arr @ C_rel @ rho_arr)
    return C_rel, r_l, num_params


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return float("nan")
    res = spearmanr(x, y)
    return float(getattr(res, "statistic", res[0]))


def layer_reot_aggregate_models(
    w_locals: List[dict],
    rho: np.ndarray,
    active_users: List[int],
    param_keys: List[str],
    gamma: float,
    tv_active: Optional[np.ndarray] = None,
    local_bn: bool = True,
    eta: float = 1e-12,
) -> Tuple[dict, Dict[int, dict], Dict[str, np.ndarray], Dict[str, np.ndarray], List[dict]]:
    """Run blockwise reversible chi^2-OT aggregation (Layer-ReOT) with vectorized
    per-tensor matrix multiplication and full per-block diagnostics."""
    m = len(w_locals)
    rho_arr = np.asarray(rho, dtype=np.float64).reshape(-1)
    rho_arr = rho_arr / max(float(rho_arr.sum()), 1e-12)
    rho_t = torch.as_tensor(rho_arr, dtype=torch.float32)

    all_keys = list(w_locals[0].keys())
    blocks = group_param_keys_by_block(all_keys, param_keys, exclude_bn=local_bn)

    w_glob: dict = {}
    stacked_cache: Dict[str, torch.Tensor] = {}
    for k in all_keys:
        t0 = w_locals[0][k]
        if torch.is_floating_point(t0):
            stacked = torch.stack(
                [w[k].detach().cpu().to(dtype=torch.float32) for w in w_locals], dim=0
            )
            stacked_cache[k] = stacked
            w_glob[k] = (rho_t @ stacked.reshape(m, -1)).reshape_as(t0).to(dtype=t0.dtype)
        else:
            w_glob[k] = t0.detach().cpu().clone()

    C_by_block: Dict[str, np.ndarray] = {}
    A_by_block: Dict[str, np.ndarray] = {}
    block_stats: List[dict] = []
    key_to_block: Dict[str, str] = {}

    iu, ju = np.triu_indices(m, k=1) if m > 1 else (np.array([], dtype=int), np.array([], dtype=int))
    off_mask = ~np.eye(m, dtype=bool)

    for bname, bkeys in blocks.items():
        t_b = time.perf_counter()
        C_rel, r_l, n_params = compute_block_relative_cost(w_locals, w_glob, bkeys, rho_arr, eta=eta)
        A_b, _ = solve_chi2_ot_plan(C_rel, rho_arr, gamma=float(gamma))
        solve_sec = time.perf_counter() - t_b

        C_by_block[bname] = C_rel
        A_by_block[bname] = A_b
        for k in bkeys:
            key_to_block[k] = bname

        diag = np.diag(A_b)
        sp_tv, w_tv = float("nan"), float("nan")
        if tv_active is not None and m > 1:
            sp_tv = _safe_spearman(C_rel[iu, ju], tv_active[iu, ju])
            off_w = np.maximum(A_b[off_mask], 0.0)
            if float(off_w.sum()) > 1e-12:
                w_tv = float(np.sum(off_w * tv_active[off_mask]) / float(off_w.sum()))

        off_c = C_rel[off_mask] if m > 1 else np.zeros(1)
        block_stats.append({
            "block": bname,
            "num_params": int(n_params),
            "relative_drift": float(r_l),
            "C_offdiag_med": float(np.median(off_c)),
            "C_offdiag_max": float(np.max(off_c)),
            "spearman_cost_tv": sp_tv,
            "weighted_offdiag_tv": w_tv,
            "A_diag_min": float(diag.min()),
            "A_diag_med": float(np.median(diag)),
            "A_diag_max": float(diag.max()),
            "block_solve_time_sec": float(solve_sec),
        })

    A_tensors = {b: torch.as_tensor(A_b, dtype=torch.float32) for b, A_b in A_by_block.items()}
    pers_list: List[dict] = [{} for _ in range(m)]

    for k in all_keys:
        t0 = w_locals[0][k]
        if torch.is_floating_point(t0):
            if local_bn and _is_bn_key(k, include_affine=True):
                for i in range(m):
                    pers_list[i][k] = w_locals[i][k].detach().cpu().clone()
            elif k in key_to_block:
                A_t = A_tensors[key_to_block[k]]
                mixed = (A_t @ stacked_cache[k].reshape(m, -1)).reshape(m, *t0.shape).to(dtype=t0.dtype)
                for i in range(m):
                    pers_list[i][k] = mixed[i]
            else:
                for i in range(m):
                    pers_list[i][k] = w_glob[k].clone()
        else:
            for i in range(m):
                pers_list[i][k] = w_locals[i][k].detach().cpu().clone()

    pers_by_id = {int(cid): pers_list[idx] for idx, cid in enumerate(active_users)}
    return w_glob, pers_by_id, C_by_block, A_by_block, block_stats

