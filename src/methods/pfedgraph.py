"""pFedGraph: Personalized Federated Learning with Inferred Collaboration Graphs (Ye et al., ICML 2023).

Reference: https://github.com/MediaBrain-SJTU/pFedGraph (`pfedgraph_cosine/utils.py`).
"""

from typing import Dict, List, Tuple

import cvxpy as cp
import numpy as np
import torch

from ..core.train_utils import weighted_average
from .chi2_ot import aggregate_with_local_bn, vectorized_aggregate_models


def compute_pfedgraph_cosine_diff(
    deltas: List[np.ndarray],
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute pairwise negative cosine similarity matrix matching pFedGraph."""
    m = len(deltas)
    if m <= 1:
        return np.zeros((m, m), dtype=np.float64)
    mat = np.stack([np.asarray(d, dtype=np.float64).reshape(-1) for d in deltas], axis=0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    unit = mat / np.maximum(norms, eps)
    diff = -np.clip(unit @ unit.T, -1.0, 1.0)
    diff = np.where(diff < -0.9, -1.0, diff)
    diff = 0.5 * (diff + diff.T)
    return diff


def solve_pfedgraph_matrix(
    diff_matrix: np.ndarray,
    rho: np.ndarray,
    alpha: float = 0.8,
) -> np.ndarray:
    """Solve row-wise pFedGraph collaboration QP:
        min_{w_i >= 0, 1^T w_i = 1}  <d_i, w_i> + alpha * ||w_i - rho||_2^2
    """
    diff_matrix = np.asarray(diff_matrix, dtype=np.float64)
    p = np.asarray(rho, dtype=np.float64).reshape(-1)
    p = p / max(float(p.sum()), 1e-12)
    m = diff_matrix.shape[0]
    if m == 1:
        return np.ones((1, 1), dtype=np.float64)

    W = np.zeros((m, m), dtype=np.float64)
    lam = float(alpha)
    for i in range(m):
        d_i = diff_matrix[i]
        w = cp.Variable(m, nonneg=True)
        obj = cp.Minimize(d_i @ w + lam * cp.sum_squares(w - p))
        prob = cp.Problem(obj, [cp.sum(w) == 1])
        try:
            prob.solve(solver=cp.CLARABEL)
        except Exception:
            prob.solve(solver=cp.SCS)
        if w.value is None:
            prob.solve(solver=cp.SCS)
        w_val = np.maximum(np.asarray(w.value, dtype=np.float64).reshape(-1), 0.0)
        w_sum = float(w_val.sum())
        W[i] = w_val / w_sum if w_sum > 1e-12 else p.copy()
    return W


def _flatten_state_params(state_dict: dict, param_keys: List[str]) -> torch.Tensor:
    parts = [state_dict[k].detach().cpu().reshape(-1).to(dtype=torch.float32) for k in param_keys]
    return torch.cat(parts, dim=0)


def pfedgraph_aggregate_models(
    w_locals: List[dict],
    W: np.ndarray,
    rho: np.ndarray,
    active_users: List[int],
    param_keys: List[str],
    local_bn: bool = True,
) -> Tuple[dict, Dict[int, dict], Dict[int, torch.Tensor]]:
    """Aggregate global model, per-client personalized models, and normalized cluster
    vectors used by pFedGraph's cosine local regularization."""
    w_glob, pers_by_id = vectorized_aggregate_models(w_locals, W, rho, active_users, local_bn=local_bn)

    flat_mat = torch.stack([_flatten_state_params(s, param_keys) for s in w_locals], dim=0)
    norms = torch.clamp(torch.linalg.norm(flat_mat, dim=1, keepdim=True), min=1e-12)
    unit_mat = flat_mat / norms
    W_t = torch.as_tensor(np.maximum(W, 0.0), dtype=torch.float32)
    W_t = W_t / torch.clamp(W_t.sum(dim=1, keepdim=True), min=1e-12)
    c_mat = W_t @ unit_mat
    cluster_vecs = {int(cid): c_mat[idx] for idx, cid in enumerate(active_users)}
    return w_glob, pers_by_id, cluster_vecs
