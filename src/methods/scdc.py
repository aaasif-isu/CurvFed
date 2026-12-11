"""Spectrally Controlled Dynamic Collaboration (SCDC) for Personalized Federated Learning.

Reference-free dynamic collaboration with explicit lower and upper spectral bounds
on the reversible collaboration Laplacian:
  1. Dynamic innovation cosine affinity S_ij = <U_i, U_j> (reusing DPAC chunked Gram),
     positive kernel K_ij = exp((S_ij - 1) / tau).
  2. Symmetric matrix balancing in FP64: F = D K D, F 1 = q, A = Q^{-1} F.
  3. Spectral control on L(A) = I - Q^{1/2} A Q^{-1/2} with nonstationary spectrum in [m, M]:
       W = c I + a A + b 1 q^T
     maximizing a >= 0 subject to a*m + b >= ell_t, a*M + b <= u_t, a + b <= 1, b >= 0.
"""

import time
from typing import Dict, Tuple

import numpy as np

from .dpac import compute_innovation_affinity  # noqa: F401 (re-exported for callers)


def validate_scdc_config(
    q: np.ndarray,
    temperature: float = 0.5,
    gap_start: float = 0.30,
    gap_end: float = 0.20,
    upper_start: float = 0.90,
    upper_end: float = 0.75,
    balance_tol: float = 1e-10,
    balance_max_iter: int = 1000,
) -> np.ndarray:
    """Validate SCDC hyperparameters and return normalized FP64 stationary distribution q."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if q_arr.size == 0:
        raise ValueError("Client weight vector q must be non-empty.")
    if not np.all(np.isfinite(q_arr)) or np.any(q_arr <= 0.0):
        raise ValueError("All client weights q_i must be finite and strictly positive.")
    q_arr = q_arr / np.sum(q_arr)

    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"scdc_temperature must be > 0, got {temperature}.")
    if not np.isfinite(balance_tol) or balance_tol <= 0.0:
        raise ValueError(f"scdc_balance_tol must be > 0, got {balance_tol}.")
    if int(balance_max_iter) < 1:
        raise ValueError(f"scdc_balance_max_iter must be >= 1, got {balance_max_iter}.")

    for name, val in (
        ("scdc_gap_start", gap_start),
        ("scdc_gap_end", gap_end),
        ("scdc_upper_start", upper_start),
        ("scdc_upper_end", upper_end),
    ):
        if not np.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"{name} must lie in [0, 1], got {val}.")
    if gap_start > upper_start:
        raise ValueError(f"scdc_gap_start ({gap_start}) > scdc_upper_start ({upper_start}).")
    if gap_end > upper_end:
        raise ValueError(f"scdc_gap_end ({gap_end}) > scdc_upper_end ({upper_end}).")

    return q_arr


def scdc_spectral_bounds(
    round_idx: int,
    total_rounds: int,
    gap_start: float = 0.30,
    gap_end: float = 0.20,
    upper_start: float = 0.90,
    upper_end: float = 0.75,
) -> Tuple[float, float, float]:
    """Compute (ell_t, u_t, progress_p_t) for 0-based round_idx in a total_rounds horizon."""
    if total_rounds <= 1:
        p_t = 0.0
    else:
        p_t = float(np.clip(round_idx / float(total_rounds - 1), 0.0, 1.0))
    ell_t = float(gap_start + (gap_end - gap_start) * p_t)
    u_t = float(upper_start + (upper_end - upper_start) * p_t)
    if ell_t > u_t + 1e-15:
        raise ValueError(f"Invalid spectral interval at round_idx={round_idx}: [{ell_t}, {u_t}].")
    return ell_t, u_t, p_t


def symmetric_matrix_balance(
    K: np.ndarray,
    q: np.ndarray,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Find positive diagonal d such that F = diag(d) K diag(d) satisfies F 1 = q in FP64.

    Uses geometric-mean damped symmetric Sinkhorn scaling (Knight 2008):
      d <- d * sqrt(q / (d * (K @ d)))
    which avoids 2-cycle oscillations and converges globally for symmetric K > 0.
    Raises RuntimeError if convergence tolerance is not met within max_iter.
    """
    t0 = time.perf_counter()
    K = np.asarray(K, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    n = q.size

    if K.shape != (n, n):
        raise ValueError(f"Expected K of shape ({n}, {n}), got {K.shape}.")
    if np.any(K <= 0.0) or not np.all(np.isfinite(K)):
        raise ValueError("Kernel K must be finite and strictly positive for symmetric balancing.")
    K = 0.5 * (K + K.T)

    if n == 1:
        d = np.sqrt(q / K[0, 0])
        F = np.array([[q[0]]], dtype=np.float64)
        A = np.ones((1, 1), dtype=np.float64)
        return A, F, d, {
            "balance_iters": 0,
            "balance_res_inf": 0.0,
            "balance_rel_res_inf": 0.0,
            "balance_time_sec": float(time.perf_counter() - t0),
        }

    row_sums_K = K.sum(axis=1)
    d = np.sqrt(q / np.maximum(row_sums_K, 1e-300))

    converged = False
    iters = 0
    abs_res = float("inf")
    rel_res = float("inf")

    for it in range(1, int(max_iter) + 1):
        iters = it
        Kd = K @ d
        r = d * Kd
        abs_res = float(np.max(np.abs(r - q)))
        rel_res = float(np.max(np.abs(r - q) / q))
        if rel_res <= tol and abs_res <= tol:
            converged = True
            break
        d = d * np.sqrt(q / np.maximum(r, 1e-300))

    if not converged:
        r = d * (K @ d)
        abs_res = float(np.max(np.abs(r - q)))
        rel_res = float(np.max(np.abs(r - q) / q))
        if rel_res <= tol and abs_res <= tol:
            converged = True

    if not converged:
        raise RuntimeError(
            f"Symmetric matrix balancing failed to converge in {max_iter} iterations "
            f"(abs_res={abs_res:.3e}, rel_res={rel_res:.3e}, tol={tol:.3e})."
        )

    F = (d[:, None] * K) * d[None, :]
    F = 0.5 * (F + F.T)
    A = F / q[:, None]
    elapsed = time.perf_counter() - t0
    return A, F, d, {
        "balance_iters": int(iters),
        "balance_res_inf": abs_res,
        "balance_rel_res_inf": rel_res,
        "balance_time_sec": float(elapsed),
    }


def solve_scdc_coefficients(
    m: float,
    M: float,
    ell: float,
    u: float,
    eps: float = 1e-12,
) -> Tuple[float, float, float]:
    """Closed-form solution to max_{a, b >= 0} a s.t. a*m+b >= ell, a*M+b <= u, a+b <= 1.

    Includes each ratio bound only when its denominator is strictly positive (> eps).
    Returns (a, b, c) with a, b, c >= 0 and a + b + c = 1.
    """
    m = float(m)
    M = float(M)
    ell = float(ell)
    u = float(u)
    if M < m:
        M = m

    candidates = [1.0]
    if M > eps:
        candidates.append(u / M)
    if (M - m) > eps:
        candidates.append((u - ell) / (M - m))
    if (1.0 - m) > eps:
        candidates.append((1.0 - ell) / (1.0 - m))

    a = float(min(candidates))
    a = float(np.clip(a, 0.0, 1.0))
    b = max(0.0, ell - a * m)
    b = min(b, max(0.0, 1.0 - a))
    c = max(0.0, 1.0 - a - b)
    # Normalize any 1e-16 rounding in a + b + c
    total = a + b + c
    if total > 0.0 and abs(total - 1.0) > 0.0:
        c = 1.0 - a - b
        if c < 0.0:
            b = max(0.0, 1.0 - a)
            c = 0.0
    return float(a), float(b), float(c)


def scdc_build_matrix(
    S: np.ndarray,
    q: np.ndarray,
    round_idx: int,
    total_rounds: int,
    temperature: float = 0.5,
    gap_start: float = 0.30,
    gap_end: float = 0.20,
    upper_start: float = 0.90,
    upper_end: float = 0.75,
    balance_tol: float = 1e-10,
    balance_max_iter: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Build controlled reversible matrix W and uncontrolled balanced matrix A from affinity S."""
    q_arr = validate_scdc_config(
        q=q,
        temperature=temperature,
        gap_start=gap_start,
        gap_end=gap_end,
        upper_start=upper_start,
        upper_end=upper_end,
        balance_tol=balance_tol,
        balance_max_iter=balance_max_iter,
    )
    S_arr = np.asarray(S, dtype=np.float64)
    n = q_arr.size
    if S_arr.shape != (n, n):
        raise ValueError(f"Expected S of shape ({n}, {n}), got {S_arr.shape}.")
    S_arr = np.clip(0.5 * (S_arr + S_arr.T), -1.0, 1.0)

    # Step 1 (kernel): K_ij = exp((S_ij - 1) / tau)
    K = np.exp((S_arr - 1.0) / float(temperature))
    K = 0.5 * (K + K.T)

    # Step 2: Reversible matrix balancing
    A, F_A, _, bal_info = symmetric_matrix_balance(
        K, q_arr, tol=balance_tol, max_iter=balance_max_iter
    )

    # Step 3: Spectral geometry control
    t_spec = time.perf_counter()
    ell_t, u_t, p_t = scdc_spectral_bounds(
        round_idx=round_idx,
        total_rounds=total_rounds,
        gap_start=gap_start,
        gap_end=gap_end,
        upper_start=upper_start,
        upper_end=upper_end,
    )

    sq = np.sqrt(q_arr)
    inv_sq = 1.0 / sq
    if n == 1:
        m_un, M_un = 0.0, 0.0
        a_coef, b_coef, c_coef = 0.0, 0.0, 1.0
        W = np.ones((1, 1), dtype=np.float64)
        m_ctrl, M_ctrl = 0.0, 0.0
    else:
        P_A = (sq[:, None] * A) * inv_sq[None, :]
        L_A = np.eye(n, dtype=np.float64) - 0.5 * (P_A + P_A.T)
        eigs_A = np.linalg.eigvalsh(L_A)
        m_un = float(eigs_A[1])
        M_un = float(eigs_A[-1])

        a_coef, b_coef, c_coef = solve_scdc_coefficients(m_un, M_un, ell_t, u_t)
        W = c_coef * np.eye(n, dtype=np.float64) + a_coef * A + b_coef * np.broadcast_to(q_arr[None, :], (n, n))

        P_W = (sq[:, None] * W) * inv_sq[None, :]
        L_W = np.eye(n, dtype=np.float64) - 0.5 * (P_W + P_W.T)
        eigs_W = np.linalg.eigvalsh(L_W)
        m_ctrl = float(eigs_W[1])
        M_ctrl = float(eigs_W[-1])

    spec_sec = time.perf_counter() - t_spec

    # Diagnostics
    off_mask = ~np.eye(n, dtype=bool)
    if np.any(off_mask):
        s_off = S_arr[off_mask]
        aff_mean = float(np.mean(s_off))
        aff_std = float(np.std(s_off))
        aff_min = float(np.min(s_off))
        aff_max = float(np.max(s_off))
    else:
        aff_mean = aff_std = aff_min = aff_max = float("nan")

    F_W = q_arr[:, None] * W
    row_stoch_res = float(np.max(np.abs(W.sum(axis=1) - 1.0)))
    stat_res = float(np.max(np.abs(q_arr @ W - q_arr)))
    rev_res_inf = float(np.max(np.abs(F_W - F_W.T)))
    rev_res_frob = float(np.linalg.norm(F_W - F_W.T, ord="fro"))
    rel_frob_diff = float(
        np.linalg.norm(W - A, ord="fro") / max(float(np.linalg.norm(A, ord="fro")), 1e-15)
    )

    diag_W = np.diag(W)
    neff = 1.0 / np.maximum(np.sum(W ** 2, axis=1), 1e-12)

    info = {
        "progress_p_t": float(p_t),
        "ell_t": float(ell_t),
        "u_t": float(u_t),
        "coef_a": float(a_coef),
        "coef_b": float(b_coef),
        "coef_c": float(c_coef),
        "aff_offdiag_mean": aff_mean,
        "aff_offdiag_std": aff_std,
        "aff_offdiag_min": aff_min,
        "aff_offdiag_max": aff_max,
        "uncontrolled_spectral_gap": float(m_un),
        "uncontrolled_lap_max_eig": float(M_un),
        "controlled_spectral_gap": float(m_ctrl),
        "controlled_lap_max_eig": float(M_ctrl),
        "self_weight_mean": float(np.mean(diag_W)),
        "self_weight_med": float(np.median(diag_W)),
        "self_weight_min": float(np.min(diag_W)),
        "self_weight_max": float(np.max(diag_W)),
        "neff_mean": float(np.mean(neff)),
        "neff_med": float(np.median(neff)),
        "neff_min": float(np.min(neff)),
        "rel_frob_diff_W_vs_A": rel_frob_diff,
        "row_stochasticity_res": row_stoch_res,
        "stationarity_res": stat_res,
        "reversibility_res_inf": rev_res_inf,
        "reversibility_res_frob": rev_res_frob,
        "balance_iters": bal_info["balance_iters"],
        "balance_res_inf": bal_info["balance_res_inf"],
        "balance_rel_res_inf": bal_info["balance_rel_res_inf"],
        "balance_time_sec": bal_info["balance_time_sec"],
        "spectral_time_sec": float(spec_sec),
    }
    return W, A, info

