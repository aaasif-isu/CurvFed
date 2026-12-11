"""Reversible Entropic Optimal Self-Transport (rev_entropic_ot) for Personalized FL.

Eliminates extra gradient communication by computing server-side centered model
chordal/cosine distance:
    C_{ij} = 1 - cos(theta_i - theta_glob, theta_j - theta_glob) in [0, 2]
and solves KL-regularized reversible self-transport:
    min_{K >= 0, K = K^T, K 1 = rho}  <C, K> + eps_reg * KL(K || rho (x) rho)
in closed form via log-domain damped symmetric Sinkhorn-Knopp scaling.
"""

from typing import Dict, List, Tuple

import numpy as np
import torch

from ..core.train_utils import weighted_average
from .chi2_ot import aggregate_with_local_bn, vectorized_aggregate_models


def build_centered_model_cosine_cost(
    w_locals: List[dict],
    w_glob: dict,
    param_keys: List[str],
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute server-side scale-invariant squared chordal (cosine) distance on
    centered model displacements `theta_i - theta_glob`:
        C_{ij} = 1 - cos(theta_i - theta_glob, theta_j - theta_glob) in [0, 2].
    Requires zero extra client-server communication beyond standard model upload.
    """
    m = len(w_locals)
    if m <= 1:
        return np.zeros((m, m), dtype=np.float64)

    dot_mat = torch.zeros((m, m), dtype=torch.float64)
    for k in param_keys:
        ref = w_glob[k].detach().cpu().to(dtype=torch.float32).reshape(1, -1)
        stacked = torch.stack(
            [w[k].detach().cpu().to(dtype=torch.float32).reshape(-1) for w in w_locals], dim=0
        )
        diff = stacked - ref
        dot_mat += (diff @ diff.T).to(dtype=torch.float64)

    norms = torch.sqrt(torch.clamp(torch.diag(dot_mat), min=eps * eps))
    sim = torch.clamp(dot_mat / (norms[:, None] * norms[None, :]), -1.0, 1.0).numpy()
    C = 1.0 - sim
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 0.0)
    return np.ascontiguousarray(np.maximum(C, 0.0), dtype=np.float64)


def solve_reversible_sinkhorn(
    C: np.ndarray,
    rho: np.ndarray,
    eps_reg: float = 0.25,
    max_iters: int = 500,
    tol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve KL-regularized reversible self-transport via log-domain symmetric Sinkhorn:
        min_{K in U_sym(rho)} <C, K> + eps_reg * sum_{i,j} K_{ij} log(K_{ij} / (rho_i rho_j))
    Returns `(A, K)` where `K = K^T > 0`, `K 1 = rho`, and `A = diag(rho)^{-1} K`.
    """
    C = np.asarray(C, dtype=np.float64)
    rho = np.asarray(rho, dtype=np.float64).reshape(-1)
    rho = rho / max(float(rho.sum()), 1e-12)
    m = C.shape[0]
    if m == 1:
        return np.ones((1, 1), dtype=np.float64), np.ones((1, 1), dtype=np.float64)
    if eps_reg <= 0.0:
        raise ValueError("eps_reg must be strictly positive.")

    log_rho = np.log(np.maximum(rho, 1e-30))
    # Log-kernel M_{ij} = -C_{ij} / eps_reg + log(rho_j)
    log_G = -C / float(eps_reg)
    f = np.zeros(m, dtype=np.float64)  # f_i = log(u_i)

    for _ in range(max_iters):
        # log_sum_j exp(log_G_{ij} + log_rho_j + f_j)
        z = log_G + (log_rho + f)[None, :]
        z_max = np.max(z, axis=1)
        lse = z_max + np.log(np.sum(np.exp(z - z_max[:, None]), axis=1))
        # Damped symmetric update: f_new = 0.5 * (f - lse) guarantees global convergence
        f_new = 0.5 * (f - lse)
        if float(np.max(np.abs(f_new - f))) < tol:
            f = f_new
            break
        f = f_new

    log_K = log_rho[:, None] + f[:, None] + log_G + log_rho[None, :] + f[None, :]
    K = np.exp(log_K)
    K = 0.5 * (K + K.T)
    A = K / np.maximum(rho[:, None], 1e-12)
    A = A / np.maximum(A.sum(axis=1, keepdims=True), 1e-12)
    return np.ascontiguousarray(A, dtype=np.float64), np.ascontiguousarray(K, dtype=np.float64)


def rev_entropic_ot_aggregate_models(
    w_locals: List[dict],
    A: np.ndarray,
    rho: np.ndarray,
    active_users: List[int],
    local_bn: bool = True,
) -> Tuple[dict, Dict[int, dict]]:
    """Aggregate global and per-client personalized models under reversible plan A."""
    return vectorized_aggregate_models(w_locals, A, rho, active_users, local_bn=local_bn)
