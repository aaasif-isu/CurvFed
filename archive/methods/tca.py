"""Transport-Curvature Aggregation (TCA) method utilities."""

import warnings
from typing import Dict, List, Optional, Tuple, Union

import cvxpy as cp
import numpy as np
import ot
import torch
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

from ..core.train_utils import flatten_model_params, weighted_average




def estimate_q(
    norm_v1: Union[float, List[float], np.ndarray],
    norm_v2: Union[float, List[float], np.ndarray],
    eps: float = 1e-12,
    return_raw: bool = False,
) -> Union[float, Tuple[float, float], Tuple[np.ndarray, float], Tuple[np.ndarray, float, np.ndarray]]:
    """Estimate round contraction rate q from half-round norms:
        ratio = n2 / n1
        q = clip(ratio, 0.0, 0.999) ** 2

    If scalar floats are provided, returns `q` (or `(q, q_half_raw)` if `return_raw=True`).
    If 1D arrays/lists of per-client norms are provided, returns `(q_per_client, median_q)`
    (or `(q_per_client, median_q, q_half_raw)` if `return_raw=True`).
    """
    if np.isscalar(norm_v1) and np.isscalar(norm_v2):
        n1 = float(norm_v1)
        n2 = float(norm_v2)
        ratio = (n2 / n1) if n1 > eps else 1.0
        q = float(np.clip(ratio, 0.0, 0.999) ** 2)
        if return_raw:
            return q, float(ratio)
        return q

    arr1 = np.asarray(norm_v1, dtype=np.float64)
    arr2 = np.asarray(norm_v2, dtype=np.float64)
    if arr1.ndim > 1:
        arr1 = np.linalg.norm(arr1, axis=1)
    if arr2.ndim > 1:
        arr2 = np.linalg.norm(arr2, axis=1)

    q_half_raw = np.where(arr1 > eps, arr2 / np.maximum(arr1, eps), 1.0)
    q_vals = np.clip(q_half_raw, 0.0, 0.999) ** 2
    median_q = float(np.median(q_vals)) if q_vals.size > 0 else 1.0
    if return_raw:
        return q_vals, median_q, q_half_raw
    return q_vals, median_q


def build_variance_vector(
    sample_counts: Union[List[int], List[float], np.ndarray],
    var_scale: float = 1.0,
    reg: Optional[float] = None,
) -> np.ndarray:
    """Compute per-client variance weights v_k = var_scale * mean(n) / n_k."""
    if reg is not None:
        warnings.warn("`reg` is deprecated; use `var_scale` instead.", DeprecationWarning, stacklevel=2)
        var_scale = float(reg)
    n = np.asarray(sample_counts, dtype=np.float64)
    if n.size == 0:
        raise ValueError("sample_counts must be non-empty.")
    if np.any(n <= 0):
        raise ValueError("All sample_counts must be strictly positive.")
    return float(var_scale) * (float(np.mean(n)) / n)


def build_cost_matrix(
    cost_mode: str = "update",
    deltas: Optional[List[np.ndarray]] = None,
    D: Optional[np.ndarray] = None,
    eps: float = 1e-12,
    return_raw: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Build median-normalized m x m pairwise update distance/cost matrix D (`cost_mode='update'`).

    If `return_raw=True`, returns `(D_norm, D_raw)` where `D_raw` is the unnormalized
    pairwise Euclidean distance matrix and `D_norm` is its median-normalized version.
    """
    cost_mode = cost_mode.strip().lower()
    if D is not None:
        raw_d = np.asarray(D, dtype=np.float64).copy()
    elif cost_mode == "update":
        if deltas is None or len(deltas) == 0:
            raise ValueError("build_cost_matrix requires non-empty `deltas` when cost_mode='update'.")
        stacked = np.stack([np.asarray(d, dtype=np.float64).reshape(-1) for d in deltas], axis=0)
        if stacked.shape[0] == 1:
            zero_mat = np.zeros((1, 1), dtype=np.float64)
            return (zero_mat, zero_mat.copy()) if return_raw else zero_mat
        raw_d = squareform(pdist(stacked, metric="euclidean"))
    else:
        raise ValueError(f"Unsupported TCA cost_mode: {cost_mode}. Expected 'update'.")

    raw_d = 0.5 * (raw_d + raw_d.T)
    np.fill_diagonal(raw_d, 0.0)
    off_diag = raw_d[np.triu_indices(raw_d.shape[0], k=1)]
    pos_vals = off_diag[off_diag > eps]
    median_d = float(np.median(pos_vals)) if pos_vals.size > 0 else 1.0
    D_norm = raw_d / max(median_d, eps)
    np.fill_diagonal(D_norm, 0.0)
    if return_raw:
        return D_norm, raw_d
    return D_norm


def _safe_spearman_offdiag(
    vec_x: np.ndarray,
    vec_y: np.ndarray,
    eps: float = 1e-12,
) -> Tuple[float, float, str]:
    """Compute Spearman rank correlation on 1D arrays of unique off-diagonal pairs,
    explicitly handling constant vectors or insufficient pairs (< 2)."""
    x = np.asarray(vec_x, dtype=np.float64).reshape(-1)
    y = np.asarray(vec_y, dtype=np.float64).reshape(-1)
    if x.size != y.size or x.size < 2:
        return float("nan"), float("nan"), "insufficient_pairs"
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return float("nan"), float("nan"), "non_finite_values"
    if float(np.ptp(x)) <= eps or float(np.ptp(y)) <= eps:
        return float("nan"), float("nan"), "constant_input"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = spearmanr(x, y)
        rho_val = float(getattr(res, "statistic", res[0]))
        p_val = float(getattr(res, "pvalue", res[1]))

    if not np.isfinite(rho_val):
        return float("nan"), float("nan"), "undefined_statistic"
    return rho_val, (p_val if np.isfinite(p_val) else float("nan")), "ok"


def compute_tca_diagnostics(
    D_raw: np.ndarray,
    D_norm: np.ndarray,
    tv_active: np.ndarray,
    A: np.ndarray,
    active_users: List[int],
    eps: float = 1e-12,
) -> Dict[str, Union[float, int, bool, str, List[int]]]:
    """Compute per-round TCA diagnostics over the m active clients:
    - Spearman rank correlation between unique off-diagonal update distances and label TV distances.
    - Spearman rank correlation between unique off-diagonal collaboration weights
      A_sym[i, j] = 0.5 * (A[i, j] + A[j, i]) and label TV distances (and label similarity 1 - TV).
    - Unweighted vs. collaboration-weighted mean off-diagonal TV distance, reporting whether
      clients with higher collaboration weights tend to have more similar label distributions.
    """
    m = len(active_users)
    D_raw = np.asarray(D_raw, dtype=np.float64)
    D_norm = np.asarray(D_norm, dtype=np.float64)
    tv_active = np.asarray(tv_active, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)

    if D_raw.shape != (m, m) or D_norm.shape != (m, m) or tv_active.shape != (m, m) or A.shape != (m, m):
        raise ValueError(
            f"All active diagnostic matrices must have shape ({m}, {m}); got "
            f"D_raw={D_raw.shape}, D_norm={D_norm.shape}, tv={tv_active.shape}, A={A.shape}."
        )

    triu_i, triu_j = np.triu_indices(m, k=1)
    num_unique_pairs = int(triu_i.size)

    raw_pairs = D_raw[triu_i, triu_j]
    tv_pairs = tv_active[triu_i, triu_j]
    a_sym = 0.5 * (A + A.T)
    weight_pairs = a_sym[triu_i, triu_j]

    upd_tv_rho, upd_tv_pval, upd_tv_status = _safe_spearman_offdiag(raw_pairs, tv_pairs, eps=eps)
    wt_tv_rho, wt_tv_pval, wt_tv_status = _safe_spearman_offdiag(weight_pairs, tv_pairs, eps=eps)
    wt_sim_rho = -wt_tv_rho if np.isfinite(wt_tv_rho) else float("nan")

    offdiag_mask = ~np.eye(m, dtype=bool)
    if np.any(offdiag_mask):
        mean_offdiag_tv = float(np.mean(tv_active[offdiag_mask]))
        offdiag_weights = np.maximum(A[offdiag_mask], 0.0)
        offdiag_weight_sum = float(np.sum(offdiag_weights))
        if offdiag_weight_sum > eps:
            weighted_offdiag_tv = float(
                np.sum(offdiag_weights * tv_active[offdiag_mask]) / offdiag_weight_sum
            )
        else:
            weighted_offdiag_tv = float("nan")
    else:
        mean_offdiag_tv = float("nan")
        weighted_offdiag_tv = float("nan")

    if np.isfinite(wt_sim_rho):
        high_weight_similar: Union[bool, str] = bool(wt_sim_rho > 0.0)
    elif (
        np.isfinite(weighted_offdiag_tv)
        and np.isfinite(mean_offdiag_tv)
        and abs(weighted_offdiag_tv - mean_offdiag_tv) > eps
    ):
        high_weight_similar = bool(weighted_offdiag_tv < mean_offdiag_tv)
    else:
        high_weight_similar = "undefined"

    return {
        "active_clients": [int(u) for u in active_users],
        "num_unique_pairs": num_unique_pairs,
        "spearman_update_tv_rho": upd_tv_rho,
        "spearman_update_tv_pval": upd_tv_pval,
        "spearman_update_tv_status": upd_tv_status,
        "spearman_weight_tv_rho": wt_tv_rho,
        "spearman_weight_tv_pval": wt_tv_pval,
        "spearman_weight_label_sim_rho": wt_sim_rho,
        "spearman_weight_tv_status": wt_tv_status,
        "mean_offdiag_tv": mean_offdiag_tv,
        "weighted_offdiag_tv": weighted_offdiag_tv,
        "high_weight_similar_labels": high_weight_similar,
    }






def solve_tca_plan(
    C: np.ndarray,
    v: Optional[Union[float, List[float], np.ndarray]] = None,
    rho: Optional[Union[List[float], np.ndarray]] = None,
    marginal: str = "hard",
    tau: float = 1.0,
    var_scale: Optional[float] = None,
    sample_counts: Optional[Union[List[int], np.ndarray]] = None,
    reg: Optional[float] = None,
) -> np.ndarray:
    """Solve for the m x m row-stochastic aggregation plan A using CVXPY + Clarabel.

    Per-client variance weights satisfy:
        v_k = var_scale * mean(n) / n_k
    Data shares satisfy:
        rho = np.asarray(rho, float); rho = rho / rho.sum(); col_target = m * rho
    Objective:
        min_{A >= 0} sum_{i,k} C_{ik} A_{ik} + sum_{i,k} v_k A_{ik}^2
                     [+ tau * sum_k rel_entr(sum_i A_{ik}, col_target_k) if marginal == 'unbalanced']
    Constraints:
        - A >= 0, sum_k A_{ik} == 1          (all modes)
        - sum_i A_{ik} == col_target_k       (when marginal == 'hard')
    """
    if reg is not None:
        warnings.warn("`reg` is deprecated; use `var_scale` instead.", DeprecationWarning, stacklevel=2)
        if var_scale is None:
            var_scale = float(reg)

    C = np.asarray(C, dtype=np.float64)
    m = C.shape[0]
    if m == 1:
        return np.ones((1, 1), dtype=np.float64)

    if sample_counts is not None:
        scale = 1.0 if var_scale is None else float(var_scale)
        v_vec = build_variance_vector(sample_counts, var_scale=scale)
        if rho is None:
            rho = np.asarray(sample_counts, dtype=float)
    elif v is not None:
        if np.isscalar(v):
            v_vec = np.full(m, float(v), dtype=np.float64)
        else:
            v_vec = np.asarray(v, dtype=np.float64).reshape(-1)
        if var_scale is not None:
            v_vec = v_vec * float(var_scale)
    else:
        scale = 1.0 if var_scale is None else float(var_scale)
        v_vec = np.full(m, scale, dtype=np.float64)

    if v_vec.shape[0] != m:
        raise ValueError(f"Length of v ({v_vec.shape[0]}) must match C dimension ({m}).")

    if rho is None:
        rho = np.ones(m, dtype=float) / float(m)
    rho = np.asarray(rho, float)
    rho = rho / rho.sum()
    col_target = m * rho

    marginal = marginal.strip().lower()
    A = cp.Variable((m, m), nonneg=True)

    bias_term = cp.sum(cp.multiply(C, A))
    var_term = cp.sum(cp.multiply(cp.square(A), v_vec[None, :]))
    constraints = [A >= 0, cp.sum(A, axis=1) == 1]

    if marginal == "hard":
        constraints.append(cp.sum(A, axis=0) == col_target)
        objective = cp.Minimize(bias_term + var_term)
    elif marginal == "unbalanced":
        if tau <= 0:
            raise ValueError("`tau` must be strictly positive when marginal='unbalanced'.")
        kl_term = float(tau) * cp.sum(cp.rel_entr(cp.sum(A, axis=0), col_target))
        objective = cp.Minimize(bias_term + var_term + kl_term)
    elif marginal == "none":
        objective = cp.Minimize(bias_term + var_term)
    else:
        raise ValueError(
            f"Unsupported TCA marginal mode: {marginal}. Expected 'hard', 'unbalanced', or 'none'."
        )

    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        prob.solve(solver=cp.SCS)

    if A.value is None:
        prob.solve(solver=cp.SCS)
    if A.value is None:
        raise RuntimeError(f"TCA optimization solver failed to produce a valid plan (status={prob.status}).")

    # Numerical postprocessing: clip negative solver noise, zero out entries < 1e-7
    # for sparsity, and renormalize each row to ensure exact row-stochasticity.
    # Note: hard-thresholding entries < 1e-7 followed by row renormalization can
    # perturb column sums by up to O(m * 1e-7) when marginal == 'hard'.
    A_val = np.ascontiguousarray(A.value, dtype=np.float64)
    A_val = np.maximum(A_val, 0.0)
    A_val[A_val < 1e-7] = 0.0
    row_sums = A_val.sum(axis=1, keepdims=True)
    A_val = np.where(row_sums > 1e-12, A_val / np.maximum(row_sums, 1e-12), rho[None, :])
    return np.ascontiguousarray(A_val, dtype=np.float64)



def plan_curvature(
    A: np.ndarray,
    D: Optional[np.ndarray] = None,
    C: Optional[np.ndarray] = None,
    zero_tol: float = 1e-6,
    violation_tol: float = 1e-7,
) -> Dict[str, Union[float, int, np.ndarray]]:
    """Compute pairwise Ollivier-Ricci curvature of plan A under ground metric D."""
    A = np.ascontiguousarray(A, dtype=np.float64)
    metric_d = D if D is not None else C
    if metric_d is None:
        raise ValueError("plan_curvature requires ground metric `D`.")
    D_mat = np.ascontiguousarray(metric_d, dtype=np.float64)
    m = A.shape[0]

    row_sums = np.maximum(A.sum(axis=1, keepdims=True), 1e-12)
    A_norm = np.ascontiguousarray(A / row_sums, dtype=np.float64)
    b = np.sum(A_norm * D_mat, axis=1)

    sparsity = float(np.mean(np.abs(A) <= zero_tol))
    if m <= 1:
        return {
            "kappa_matrix": np.zeros((m, m), dtype=np.float64),
            "kappa_min": 1.0,
            "kappa_mean": 1.0,
            "b": b,
            "sparsity": sparsity,
            "inequality_violations": 0,
            "metric_violations": 0,
        }

    kappa_mat = np.zeros((m, m), dtype=np.float64)
    np.fill_diagonal(kappa_mat, 1.0)
    pair_kappas: List[float] = []
    inequality_violations = 0
    metric_violations = 0

    for i in range(m):
        for j in range(i + 1, m):
            for k in range(m):
                if k != i and k != j and D_mat[i, j] > D_mat[i, k] + D_mat[k, j] + violation_tol:
                    metric_violations += 1

    for i in range(m):
        ai = np.ascontiguousarray(A_norm[i], dtype=np.float64)
        for j in range(i + 1, m):
            dij = float(D_mat[i, j])
            if dij <= 1e-12:
                kij = 1.0
            else:
                aj = np.ascontiguousarray(A_norm[j], dtype=np.float64)
                w1 = float(ot.emd2(ai, aj, D_mat))
                kij = 1.0 - (w1 / dij)
                upper_bound = (float(b[i]) + float(b[j])) / dij
                if kij > upper_bound + 1e-7:
                    inequality_violations += 1
            kappa_mat[i, j] = kappa_mat[j, i] = kij
            pair_kappas.append(kij)

    kappa_min = float(np.min(pair_kappas)) if pair_kappas else 1.0
    kappa_mean = float(np.mean(pair_kappas)) if pair_kappas else 1.0

    return {
        "kappa_matrix": kappa_mat,
        "kappa_min": kappa_min,
        "kappa_mean": kappa_mean,
        "b": b,
        "sparsity": sparsity,
        "inequality_violations": int(inequality_violations),
        "metric_violations": int(metric_violations),
    }


def lazy_calibrate(
    A: np.ndarray,
    median_q: float,
    kappa_target: Union[str, float] = "auto",
    D: Optional[np.ndarray] = None,
    C: Optional[np.ndarray] = None,
    curv_stats: Optional[Dict[str, Union[float, int, np.ndarray]]] = None,
) -> Tuple[np.ndarray, float, float]:
    """Calibrate plan A by mixing toward the identity matrix I:
        A_round = (1 - beta) * I + beta * A

    Note on marginal constraints:
        - Row-stochasticity (sum_k A_round[i, k] == 1) is preserved for all beta in [0, 1].
        - If A satisfies a hard column marginal sum_i A[i, k] == m * rho_k, then
          sum_i A_round[i, k] == (1 - beta) + beta * m * rho_k. This equals m * rho_k
          when rho is uniform (rho_k = 1/m) or beta == 1, but deviates by
          (1 - beta) * (1 - m * rho_k) when client sample sizes are unequal and beta < 1.
    """
    A = np.asarray(A, dtype=np.float64)
    m = A.shape[0]
    metric_d = D if D is not None else C
    if metric_d is None and curv_stats is None:
        metric_d = np.ones((m, m), dtype=np.float64) - np.eye(m, dtype=np.float64)

    if curv_stats is None:
        curv_stats = plan_curvature(A, metric_d)

    q = float(np.clip(median_q, 0.0, 0.999))
    kappa_A = float(curv_stats["kappa_mean"])
    if isinstance(kappa_target, str):
        target = kappa_A if kappa_target.strip().lower() == "auto" else float(kappa_target)
    elif kappa_target is None:
        target = kappa_A
    else:
        target = float(kappa_target)

    kappa_round = target * (1.0 - q) / max(1.0 - q * target, 1e-12)
    if kappa_A <= 1e-6:
        warnings.warn("kappa_A <= 1e-6: calibration skipped (beta=1.0).", RuntimeWarning, stacklevel=2)
        beta = 1.0
    else:
        beta = float(np.clip(kappa_round / kappa_A, 0.0, 1.0))

    A_round = (1.0 - beta) * np.eye(m, dtype=np.float64) + beta * A
    return A_round, beta, target


def tca_aggregate_models(
    w_locals: List[dict],
    A: np.ndarray,
    rho: np.ndarray,
    active_users: List[int],
) -> Tuple[dict, Dict[int, dict]]:
    """Aggregate complete client state_dicts using plan A; global model is sum_k rho_k * theta_k.

    Row/column index `r` in {0, ..., m-1} of `A` and entry `r` of `rho` and `w_locals`
    correspond to client ID `active_users[r]`.
    """
    m = len(w_locals)
    if m == 0:
        raise ValueError("tca_aggregate_models requires non-empty `w_locals`.")
    if len(active_users) != m:
        raise ValueError(
            f"Length of active_users ({len(active_users)}) must match len(w_locals) ({m})."
        )
    A = np.asarray(A, dtype=np.float64)
    if A.shape != (m, m):
        raise ValueError(f"Plan matrix A shape {A.shape} must be ({m}, {m}).")
    rho = np.asarray(rho, dtype=np.float64).reshape(-1)
    if rho.shape[0] != m:
        raise ValueError(f"Length of rho ({rho.shape[0]}) must match len(w_locals) ({m}).")
    rho = rho / max(float(rho.sum()), 1e-12)

    pers_models_by_id: Dict[int, dict] = {}

    for row_idx, cid in enumerate(active_users):
        cid_int = int(cid)
        row_weights = np.maximum(A[row_idx], 0.0)
        if float(row_weights.sum()) <= 0.0:
            row_weights = rho.copy()
        pers_models_by_id[cid_int] = weighted_average(w_locals, row_weights)

    w_glob = weighted_average(w_locals, rho)

    return w_glob, pers_models_by_id




