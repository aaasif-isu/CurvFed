"""Reversible chi^2-OT Personalized Federated Learning with Common-Point Gradient Cost."""

import copy
from typing import Dict, List, Optional, Tuple

import cvxpy as cp
import numpy as np
import torch
from scipy.spatial.distance import pdist, squareform
from torch import nn
from torch.utils.data import DataLoader

from ..core.train_utils import weighted_average


_BN_SUBSTRINGS = ("running_mean", "running_var", "num_batches_tracked")


def _is_bn_key(key: str, include_affine: bool = True) -> bool:
    if any(tok in key for tok in _BN_SUBSTRINGS):
        return True
    if include_affine and (".bn" in key or key.startswith("bn") or "downsample.1." in key):
        return True
    return False


def compute_common_point_gradient(
    base_model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 8,
    work_model: Optional[nn.Module] = None,
    ref_state: Optional[dict] = None,
) -> np.ndarray:
    """Compute mean full-model gradient at a common reference model on `device`.
    Reuses `work_model` when provided to avoid repeated model allocation/deepcopy."""
    if work_model is not None:
        model = work_model
        if ref_state is not None:
            model.load_state_dict(ref_state)
        else:
            model.load_state_dict(base_model.state_dict())
    else:
        model = copy.deepcopy(base_model).to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    non_blocking = device.type == "cuda"

    sum_g: Optional[torch.Tensor] = None
    num_batches = 0
    for x, y in loader:
        if max_batches > 0 and num_batches >= max_batches:
            break
        x = x.to(device, non_blocking=non_blocking)
        y = y.to(device, non_blocking=non_blocking)
        model.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        g_vec = torch.cat([p.grad.detach().reshape(-1) for p in params])
        sum_g = g_vec.clone() if sum_g is None else (sum_g + g_vec)
        num_batches += 1

    if sum_g is None or num_batches == 0:
        total_dim = sum(p.numel() for p in params)
        return np.zeros(max(total_dim, 1), dtype=np.float64)
    return (sum_g / float(num_batches)).to(dtype=torch.float64).cpu().numpy()


def build_common_grad_cost_matrix(
    grads: List[np.ndarray],
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute median-normalized pairwise squared Euclidean gradient distance matrix.

    Returns `(C_norm, C_raw)` where `C_raw[i, j] = ||g_i - g_j||_2^2` and
    `C_norm = C_raw / median_{i < j}(C_raw[i, j])`.
    """
    m = len(grads)
    if m <= 1:
        z = np.zeros((m, m), dtype=np.float64)
        return z, z.copy()

    mat = np.stack([np.asarray(g, dtype=np.float64).reshape(-1) for g in grads], axis=0)
    D_raw = squareform(pdist(mat, metric="euclidean"))
    C_raw = D_raw ** 2
    C_raw = 0.5 * (C_raw + C_raw.T)
    np.fill_diagonal(C_raw, 0.0)

    off = C_raw[np.triu_indices(m, k=1)]
    pos = off[off > eps]
    med = float(np.median(pos)) if pos.size > 0 else 1.0
    C_norm = C_raw / max(med, eps)
    np.fill_diagonal(C_norm, 0.0)
    return C_norm, C_raw


def solve_chi2_ot_plan(
    C: np.ndarray,
    rho: np.ndarray,
    gamma: float,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve uncompensated reversible chi^2-OT:
        min_{K >= 0, K = K^T, K 1 = rho}  <C, K> + gamma * sum_{i,j} K_{ij}^2 / (rho_i rho_j)
    and recover row-stochastic reversible plan A = diag(rho)^{-1} K.
    """
    C = np.asarray(C, dtype=np.float64)
    rho = np.asarray(rho, dtype=np.float64).reshape(-1)
    rho = rho / max(float(rho.sum()), eps)
    m = C.shape[0]
    if m == 1:
        return np.ones((1, 1), dtype=np.float64), np.ones((1, 1), dtype=np.float64)

    # Note: use explicit nonneg=True + K == K.T (avoids CVXPY symmetric=True + square bug).
    K = cp.Variable((m, m), nonneg=True)
    inv_rho_outer = 1.0 / np.maximum(np.outer(rho, rho), eps)
    obj = cp.sum(cp.multiply(C, K)) + float(gamma) * cp.sum(
        cp.multiply(cp.square(K), inv_rho_outer)
    )
    prob = cp.Problem(cp.Minimize(obj), [K == K.T, cp.sum(K, axis=1) == rho])
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        prob.solve(solver=cp.SCS)
    if K.value is None:
        prob.solve(solver=cp.SCS)
    if K.value is None:
        raise RuntimeError(f"Reversible chi^2-OT solver failed (status={prob.status}).")

    K_val = np.maximum(0.5 * (K.value + K.value.T), 0.0)
    K_val[K_val < 1e-9] = 0.0
    A = K_val / np.maximum(rho[:, None], eps)
    row_sums = A.sum(axis=1, keepdims=True)
    A = np.where(row_sums > eps, A / np.maximum(row_sums, eps), rho[None, :])
    return np.ascontiguousarray(A, dtype=np.float64), np.ascontiguousarray(K_val, dtype=np.float64)


def aggregate_with_local_bn(
    w_locals: List[dict],
    weights: np.ndarray,
    self_state: Optional[dict] = None,
    local_bn: bool = True,
) -> dict:
    """Weighted average of state_dicts, optionally keeping client's own BN layers local."""
    agg = weighted_average(w_locals, weights)
    if local_bn and self_state is not None:
        for k in agg.keys():
            if _is_bn_key(k, include_affine=True):
                agg[k] = self_state[k].clone()
    return agg


def vectorized_aggregate_models(
    w_locals: List[dict],
    A: np.ndarray,
    rho: np.ndarray,
    active_users: List[int],
    local_bn: bool = True,
) -> Tuple[dict, Dict[int, dict]]:
    """Fast vectorized aggregation of global model (rho) and all m personalized
    models (rows of A) in one matrix multiply per parameter tensor."""
    m = len(w_locals)
    rho_arr = np.asarray(rho, dtype=np.float64).reshape(-1)
    rho_arr = rho_arr / max(float(rho_arr.sum()), 1e-12)
    A_arr = np.maximum(np.asarray(A, dtype=np.float64), 0.0)
    row_sums = A_arr.sum(axis=1, keepdims=True)
    A_arr = np.where(row_sums > 1e-12, A_arr / np.maximum(row_sums, 1e-12), rho_arr[None, :])

    rho_t = torch.as_tensor(rho_arr, dtype=torch.float32)
    A_t = torch.as_tensor(A_arr, dtype=torch.float32)

    keys = list(w_locals[0].keys())
    w_glob: dict = {}
    pers_list: List[dict] = [{} for _ in range(m)]

    for k in keys:
        t0 = w_locals[0][k]
        if torch.is_floating_point(t0):
            stacked = torch.stack([w[k].detach().cpu().to(dtype=torch.float32) for w in w_locals], dim=0)
            flat = stacked.reshape(m, -1)
            w_glob[k] = (rho_t @ flat).reshape_as(t0).to(dtype=t0.dtype)
            if local_bn and _is_bn_key(k, include_affine=True):
                for i in range(m):
                    pers_list[i][k] = w_locals[i][k].detach().cpu().clone()
            else:
                mixed = (A_t @ flat).reshape(m, *t0.shape).to(dtype=t0.dtype)
                for i in range(m):
                    pers_list[i][k] = mixed[i]
        else:
            w_glob[k] = t0.detach().cpu().clone()
            for i in range(m):
                pers_list[i][k] = w_locals[i][k].detach().cpu().clone()

    pers_by_id = {int(cid): pers_list[idx] for idx, cid in enumerate(active_users)}
    return w_glob, pers_by_id


def chi2_ot_aggregate_models(
    w_locals: List[dict],
    A: np.ndarray,
    rho: np.ndarray,
    active_users: List[int],
    local_bn: bool = True,
) -> Tuple[dict, Dict[int, dict]]:
    """Aggregate global and per-client personalized models under plan A."""
    return vectorized_aggregate_models(w_locals, A, rho, active_users, local_bn=local_bn)
