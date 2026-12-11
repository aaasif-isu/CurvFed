"""Controlled Collaboration Geometry for Personalized Federated Learning (pFedCCG, ICML 2026).

Reference implementation: https://github.com/YinHonb/pFedCCG
- `pFedCCG/utils.py`: `_normalize_prob_rows`, `_js_divergence_log2`, `build_S_from_1_minus_js`,
  `_proj_symmetric_row_sums`, `optimize_W_l2`
- `pFedCCG/pFedCCG_classification.py`: sigmoid collaboration-strength schedule and
  collaboration-weighted model aggregation.
"""

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..core.train_utils import weighted_average


def _normalize_prob_rows(d: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    d = np.asarray(d, dtype=float)
    d = np.clip(d, 0.0, None)
    row_sum = d.sum(axis=1, keepdims=True)
    row_sum = np.maximum(row_sum, eps)
    return d / row_sum


def _js_divergence_log2(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    m = 0.5 * (p + q)
    mp = m + eps
    mask_p = p > 0
    mask_q = q > 0
    kl_pm = np.sum(p[mask_p] * np.log2(p[mask_p] / mp[mask_p]))
    kl_qm = np.sum(q[mask_q] * np.log2(q[mask_q] / mp[mask_q]))
    return float(0.5 * (kl_pm + kl_qm))


def build_S_from_1_minus_js(d: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    d = _normalize_prob_rows(d, eps=eps)
    n_clients = d.shape[0]
    S = np.empty((n_clients, n_clients), dtype=float)
    for i in range(n_clients):
        S[i, i] = 1.0
        for j in range(i + 1, n_clients):
            js = _js_divergence_log2(d[i], d[j], eps=eps)
            s = float(np.clip(1.0 - js, 0.0, 1.0))
            S[i, j] = s
            S[j, i] = s
    return S


def _proj_symmetric_row_sums(X: np.ndarray, q: np.ndarray) -> np.ndarray:
    Xs = 0.5 * (X + X.T)
    n_clients = q.size
    s = Xs.sum(axis=1)
    r = q - s
    c = r.sum() / (2.0 * n_clients)
    a = (r - c) / n_clients
    return Xs + a[:, None] + a[None, :]


def build_S_from_head_cosine(
    head_deltas: List[np.ndarray],
    eps: float = 1e-12,
) -> np.ndarray:
    """Build [0, 1] pairwise similarity matrix from initial classifier-head updates
    (pFedCCG Table 4 classifier-cosine variant):
        S_{ij} = clip(0.5 * (1 + cos(delta_i, delta_j)), 0, 1),  S_{ii} = 1.
    """
    m = len(head_deltas)
    if m <= 1:
        return np.ones((m, m), dtype=float)
    mat = np.stack([np.asarray(d, dtype=float).reshape(-1) for d in head_deltas], axis=0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    unit = mat / np.maximum(norms, eps)
    cos_sim = np.clip(unit @ unit.T, -1.0, 1.0)
    S = np.clip(0.5 * (1.0 + cos_sim), 0.0, 1.0)
    S = 0.5 * (S + S.T)
    np.fill_diagonal(S, 1.0)
    return S


def optimize_W_l2_from_S(
    q: Union[np.ndarray, Sequence[float]],
    S: np.ndarray,
    alpha: float,
    max_iters: int = 2000,
    step: Optional[float] = None,
    proj_iters: int = 5,
    tol: float = 1e-10,
    eps: float = 1e-12,
    verbose: bool = False,
) -> np.ndarray:
    """Solve the pFedCCG L2-regularized collaboration matrix problem given a precomputed
    symmetric similarity matrix S in [0, 1]^{N x N}."""
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.ndim != 1:
        raise ValueError("q must be a 1D array.")
    if np.any(q <= 0):
        raise ValueError("q must be strictly positive.")
    q = q / q.sum()

    S = np.asarray(S, dtype=float)
    n_clients = q.size
    if S.shape != (n_clients, n_clients):
        raise ValueError(f"S must have shape ({n_clients}, {n_clients}), got {S.shape}.")
    if n_clients == 1:
        return np.ones((1, 1), dtype=float)

    K = np.outer(q, q)
    L = 2.0 * np.max(1.0 / q)
    if step is None:
        step = 0.49 / L

    inv_q = 1.0 / q
    for it in range(max_iters):
        K_old = K.copy()
        grad = 2.0 * (inv_q[:, None] * K - float(alpha) * S)
        K = K - step * grad

        for _ in range(proj_iters):
            K = np.maximum(K, 0.0)
            K = _proj_symmetric_row_sums(K, q)

        rel = np.linalg.norm(K - K_old, ord="fro") / (
            np.linalg.norm(K_old, ord="fro") + eps
        )
        if verbose and (it % 100 == 0 or it == max_iters - 1):
            row_err = np.linalg.norm(K.sum(axis=1) - q)
            sym_err = np.linalg.norm(K - K.T, ord="fro")
            print(
                f"[it={it:4d}] rel={rel:.3e} row_err={row_err:.3e} "
                f"sym_err={sym_err:.3e} min={K.min():.3e}"
            )
        if rel < tol:
            break

    for _ in range(20):
        K = np.maximum(K, 0.0)
        K = _proj_symmetric_row_sums(K, q)

    W = K / q[:, None]
    W = np.maximum(W, 0.0)
    row_sum = W.sum(axis=1, keepdims=True)
    W = W / np.maximum(row_sum, eps)
    return W


def optimize_W_l2(
    q: Union[np.ndarray, Sequence[float]],
    d: np.ndarray,
    alpha: float,
    max_iters: int = 2000,
    step: Optional[float] = None,
    proj_iters: int = 5,
    tol: float = 1e-10,
    eps: float = 1e-12,
    verbose: bool = False,
) -> np.ndarray:
    """Solve the pFedCCG L2-regularized collaboration matrix optimization problem."""
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.ndim != 1:
        raise ValueError("q must be a 1D array.")
    if np.any(q <= 0):
        raise ValueError("q must be strictly positive.")
    q = q / q.sum()

    d = _normalize_prob_rows(d, eps=eps)
    n_clients = q.size
    if d.shape[0] != n_clients:
        raise ValueError(
            f"d must have shape (N,M) with N=len(q)={n_clients}, got {d.shape}."
        )
    if n_clients == 1:
        return np.ones((1, 1), dtype=float)

    S = build_S_from_1_minus_js(d, eps=eps)
    K = np.outer(q, q)

    L = 2.0 * np.max(1.0 / q)
    if step is None:
        step = 0.49 / L

    inv_q = 1.0 / q
    for it in range(max_iters):
        K_old = K.copy()
        grad = 2.0 * (inv_q[:, None] * K - float(alpha) * S)
        K = K - step * grad

        for _ in range(proj_iters):
            K = np.maximum(K, 0.0)              # C1
            K = _proj_symmetric_row_sums(K, q)  # C2

        rel = np.linalg.norm(K - K_old, ord="fro") / (
            np.linalg.norm(K_old, ord="fro") + eps
        )
        if verbose and (it % 100 == 0 or it == max_iters - 1):
            row_err = np.linalg.norm(K.sum(axis=1) - q)
            sym_err = np.linalg.norm(K - K.T, ord="fro")
            print(
                f"[it={it:4d}] rel={rel:.3e} row_err={row_err:.3e} "
                f"sym_err={sym_err:.3e} min={K.min():.3e}"
            )
        if rel < tol:
            break

    for _ in range(20):
        K = np.maximum(K, 0.0)
        K = _proj_symmetric_row_sums(K, q)

    W = K / q[:, None]
    W = np.maximum(W, 0.0)
    row_sum = W.sum(axis=1, keepdims=True)
    W = W / np.maximum(row_sum, eps)
    return W


def pfedccg_alpha_schedule(
    now_time: Union[int, float],
    alpha_base: float = 0.2,
    alpha_amp: float = 0.2,
    tau0: float = 25.0,
    tau_scale: float = 7.0,
) -> float:
    """Reference sigmoid collaboration-strength schedule:
    alpha(now_time) = 0.2 + 0.2 / (1.0 + exp((25.0 - float(now_time)) / 7.0))
    """
    tau_s = float(tau_scale) if abs(float(tau_scale)) > 1e-12 else 1.0
    exponent = np.clip((float(tau0) - float(now_time)) / tau_s, -500.0, 500.0)
    return float(alpha_base) + float(alpha_amp) / (1.0 + float(np.exp(exponent)))


def pfedccg_aggregate_models(
    w_locals: List[dict],
    W: np.ndarray,
    q: Union[np.ndarray, Sequence[float]],
    active_users: Optional[Sequence[int]] = None,
) -> Tuple[dict, Union[Dict[int, dict], List[dict]]]:
    """Aggregate client `state_dict`s using pFedCCG collaboration matrix `W` and sample weights `q`."""
    m = len(w_locals)
    W = np.asarray(W, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    q = q / max(float(q.sum()), 1e-12)

    if W.shape != (m, m):
        raise ValueError(f"Expected W of shape ({m}, {m}), got {W.shape}")
    if q.shape != (m,):
        raise ValueError(f"Expected q of shape ({m},), got {q.shape}")

    w_glob = weighted_average(w_locals, q)
    personalized_list = [weighted_average(w_locals, W[i]) for i in range(m)]

    if active_users is not None:
        if len(active_users) != m:
            raise ValueError(
                f"active_users length ({len(active_users)}) must match len(w_locals) ({m})."
            )
        pers_by_id: Dict[int, dict] = {
            int(active_users[i]): personalized_list[i] for i in range(m)
        }
        return w_glob, pers_by_id

    return w_glob, personalized_list
