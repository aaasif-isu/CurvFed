"""Degree-Preserving Adaptive Collaboration (DPAC) for Personalized Federated Learning.

Given a reversible reference collaboration matrix W0 with stationary distribution q
(F0 = diag(q) W0) and dynamic pairwise innovation cosine affinity S_ij = <U_i, U_j>
where U_i = (Theta_i - X_i) / ||Theta_i - X_i||_2 (zero vector if norm is zero):

  1. E = F0 - diag(diag(F0))
  2. M = diag(E 1) + E,   b_i = sum_j E_ij S_ij
  3. Solve M lambda = b  (FP64 minimum-norm lstsq)
  4. R_ij = S_ij - lambda_i - lambda_j  (0 on diagonal and outside supp(E))
  5. h = max_{E_ij > 0} |R_ij|,   eta = min(1, 0.5 / h) if h > 0 else 1
  6. F = F0 + eta * (E * R),   W = diag(q)^{-1} F

Preserves row-stochasticity, nonnegativity, reversibility, stationary distribution q,
self-weights, total off-diagonal collaboration, reference support, [0.5, 1.5] relative
edge flows, non-decreasing innovation alignment, and 0.5 L(W0) <= L(W) <= 1.5 L(W0)
up to any feasibility residual already present in W0.
"""

import time
from typing import Dict, List, Tuple

import numpy as np
import torch


def compute_innovation_affinity(
    prev_states: List[dict],
    local_states: List[dict],
    param_keys: List[str],
    chunk_size: int = 262144,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute exact full-model innovation cosine affinity S_ij = <U_i, U_j> in FP64.

    Delta_i = Theta_i - X_i over trainable `param_keys`, processed chunk-by-chunk
    without forming any D x D matrix or full-model copies. Zero-norm innovations map
    to zero vectors U_i = 0 (yielding zero affinity with all clients).
    """
    t0 = time.perf_counter()
    n = len(local_states)
    if len(prev_states) != n:
        raise ValueError(f"prev_states ({len(prev_states)}) and local_states ({n}) length mismatch.")
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64), {"affinity_time_sec": 0.0, "num_zero_innov": 0}

    gram = torch.zeros((n, n), dtype=torch.float64, device=device)

    for key in param_keys:
        diffs = torch.stack(
            [
                (
                    local_states[i][key].detach().to(torch.float32)
                    - prev_states[i][key].detach().to(torch.float32)
                ).reshape(-1)
                for i in range(n)
            ],
            dim=0,
        )
        d_k = diffs.shape[1]
        for start in range(0, d_k, chunk_size):
            end = min(start + chunk_size, d_k)
            chunk = diffs[:, start:end].to(device=device, dtype=torch.float64)
            gram += chunk @ chunk.T

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    gram_np = gram.cpu().numpy()
    gram_np = 0.5 * (gram_np + gram_np.T)
    diag = np.maximum(np.diag(gram_np), 0.0)
    norms = np.sqrt(diag)
    zero_mask = norms == 0.0

    inv_norms = np.zeros_like(norms)
    nz = ~zero_mask
    inv_norms[nz] = 1.0 / norms[nz]

    S = gram_np * (inv_norms[:, None] * inv_norms[None, :])
    S = np.clip(S, -1.0, 1.0)
    S = 0.5 * (S + S.T)
    S[zero_mask, :] = 0.0
    S[:, zero_mask] = 0.0
    for i in np.where(nz)[0]:
        S[i, i] = 1.0

    elapsed = time.perf_counter() - t0
    return S, {
        "affinity_time_sec": float(elapsed),
        "num_zero_innov": int(np.sum(zero_mask)),
        "mean_innov_norm": float(np.mean(norms)),
        "min_innov_norm": float(np.min(norms)),
    }


def compute_matrix_spectral_stats(W: np.ndarray, q: np.ndarray) -> Dict[str, float]:
    """Compute self-weight, N_eff, spectral gap, and nonstationary spectral radius of W."""
    W = np.asarray(W, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    q = q / np.sum(q)

    diag = np.diag(W)
    neff = 1.0 / np.maximum(np.sum(W ** 2, axis=1), 1e-12)

    eigvals = np.linalg.eigvals(W)
    idx_stat = int(np.argmin(np.abs(eigvals - 1.0)))
    nonstat = np.delete(eigvals, idx_stat)
    if nonstat.size > 0:
        abs_nonstat_radius = float(np.max(np.abs(nonstat)))
        spectral_gap = float(1.0 - np.max(np.real(nonstat)))
    else:
        abs_nonstat_radius = 0.0
        spectral_gap = 1.0

    return {
        "self_mean": float(np.mean(diag)),
        "self_med": float(np.median(diag)),
        "self_min": float(np.min(diag)),
        "self_max": float(np.max(diag)),
        "neff_mean": float(np.mean(neff)),
        "neff_med": float(np.median(neff)),
        "neff_min": float(np.min(neff)),
        "spectral_gap": spectral_gap,
        "abs_nonstat_radius": abs_nonstat_radius,
    }


def dpac_adapt_matrix(
    W0: np.ndarray,
    q: np.ndarray,
    S: np.ndarray,
    rel_bound: float = 0.5,
    rcond: float = 1e-12,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Run DPAC degree-preserving adaptive flow update in FP64 without modifying W0."""
    t0 = time.perf_counter()
    W0 = np.asarray(W0, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    S = np.asarray(S, dtype=np.float64)
    n = q.size

    if W0.shape != (n, n) or S.shape != (n, n):
        raise ValueError(f"Expected W0 and S of shape ({n}, {n}), got {W0.shape}, {S.shape}.")
    if np.any(q <= 0.0):
        raise ValueError("Stationary distribution q must be strictly positive.")
    q = q / np.sum(q)

    # Step B: Reference information flow F0 = Q W0
    F0 = q[:, None] * W0
    E = F0.copy()
    np.fill_diagonal(E, 0.0)
    support = E > 0.0

    # Step C: Signless Laplacian linear system M lambda = b
    t_solve = time.perf_counter()
    M = np.diag(np.sum(E, axis=1)) + E
    b = np.sum(E * S, axis=1)
    lam, _, rank, _ = np.linalg.lstsq(M, b, rcond=rcond)
    solve_sec = time.perf_counter() - t_solve

    lin_res_l2 = float(np.linalg.norm(M @ lam - b))
    lin_res_inf = float(np.max(np.abs(M @ lam - b))) if n > 0 else 0.0

    R = S - lam[:, None] - lam[None, :]
    np.fill_diagonal(R, 0.0)
    R[~support] = 0.0

    # Step D: Bound relative edge-flow change
    h = float(np.max(np.abs(R[support]))) if np.any(support) else 0.0
    eta = min(1.0, float(rel_bound) / h) if h > 0.0 else 1.0

    F = F0 + eta * (E * R)
    W = F / q[:, None]
    total_sec = time.perf_counter() - t0

    # Diagnostics measured directly on W without post-hoc modification
    row_stoch_res = float(np.max(np.abs(np.sum(W, axis=1) - 1.0)))
    stat_res = float(np.max(np.abs(q @ W - q)))
    rev_diff = F - F.T
    rev_res_inf = float(np.max(np.abs(rev_diff)))
    rev_res_frob = float(np.linalg.norm(rev_diff, ord="fro"))
    max_self_dev = float(np.max(np.abs(np.diag(W) - np.diag(W0))))
    off_w = W.copy(); np.fill_diagonal(off_w, 0.0)
    off_w0 = W0.copy(); np.fill_diagonal(off_w0, 0.0)
    max_offdiag_sum_dev = float(np.max(np.abs(np.sum(off_w, axis=1) - np.sum(off_w0, axis=1))))

    rel_frob_dev = float(
        np.linalg.norm(W - W0, ord="fro") / max(float(np.linalg.norm(W0, ord="fro")), 1e-15)
    )
    if np.any(support):
        ratios = F[support] / F0[support]
        min_ratio = float(np.min(ratios))
        max_ratio = float(np.max(ratios))
    else:
        min_ratio = 1.0
        max_ratio = 1.0

    iu, ju = np.triu_indices(n, k=1)
    align_before = float(np.sum(F0[iu, ju] * S[iu, ju]))
    align_after = float(np.sum(F[iu, ju] * S[iu, ju]))

    info = {
        "eta": float(eta),
        "h_max": float(h),
        "M_rank": int(rank),
        "linear_system_res_l2": lin_res_l2,
        "linear_system_res_inf": lin_res_inf,
        "row_stochasticity_res": row_stoch_res,
        "stationarity_res": stat_res,
        "reversibility_res_inf": rev_res_inf,
        "reversibility_res_frob": rev_res_frob,
        "max_self_weight_dev": max_self_dev,
        "max_offdiag_sum_dev": max_offdiag_sum_dev,
        "rel_frob_dev": rel_frob_dev,
        "min_rel_edge_ratio": min_ratio,
        "max_rel_edge_ratio": max_ratio,
        "align_obj_before": align_before,
        "align_obj_after": align_after,
        "align_obj_gain": align_after - align_before,
        "solve_time_sec": float(solve_sec),
        "adapt_total_time_sec": float(total_sec),
    }
    return W, info


def verify_laplacian_bounds(W: np.ndarray, W0: np.ndarray, q: np.ndarray) -> Dict[str, float]:
    """Numerically verify 0.5 L(W0) <= L(W) <= 1.5 L(W0) in PSD order for L(W) = I - Q^{1/2} W Q^{-1/2}."""
    W = np.asarray(W, dtype=np.float64)
    W0 = np.asarray(W0, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    q = q / np.sum(q)
    sq = np.sqrt(q)
    inv_sq = 1.0 / sq
    n = q.size

    L0 = np.eye(n, dtype=np.float64) - (sq[:, None] * W0 * inv_sq[None, :])
    L = np.eye(n, dtype=np.float64) - (sq[:, None] * W * inv_sq[None, :])
    L0_s = 0.5 * (L0 + L0.T)
    L_s = 0.5 * (L + L.T)

    lower_min_eig = float(np.min(np.linalg.eigvalsh(L_s - 0.5 * L0_s)))
    upper_min_eig = float(np.min(np.linalg.eigvalsh(1.5 * L0_s - L_s)))
    return {
        "lower_bound_min_eig": lower_min_eig,
        "upper_bound_min_eig": upper_min_eig,
        "L_asym_frob": float(np.linalg.norm(L - L.T, ord="fro")),
    }

