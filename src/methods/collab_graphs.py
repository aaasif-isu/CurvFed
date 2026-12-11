"""Continuous Graph & Hypernetwork Personalized FL Baselines:
  - FedAMP & HeurFedAMP (`fedamp`; Huang et al., AAAI 2021, arXiv:2007.03797)
  - GraphRx (`graphrx`; Wang, Wang, & Li, IEEE INFOCOM 2025, tesiawang/GraphRx)
  - FedAGHN (`fedaghn`; Song et al., Knowledge-Based Systems 2025, songjiarui00/FedAGHN2025)
"""

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cvxpy as cp
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .common import flatten_state_params, make_optimizer, vectorized_aggregate_models, weighted_average


# =====================================================================
# 1. FedAMP & HeurFedAMP (Huang et al., AAAI 2021)
# =====================================================================

def train_client_fedamp_epochs(
    net: nn.Module,
    cloud_u_state: dict,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    lam: float = 0.01,
    alpha_k: float = 1.0,
    optimizer_name: str = "sgd",
    lr: float = 0.01,
    momentum: float = 0.9,
    weight_decay: float = 1e-5,
) -> Tuple[dict, int]:
    """Local update for FedAMP / HeurFedAMP (Eq. 6 of Huang et al., AAAI 2021):
        min_w  F_i(w) + (lam / (2 * alpha_k)) * ||w - u_i^k||_2^2
    Note: Fixes the third-party PFLlib `p.data` bug so the proximal term has live autograd gradients.
    """
    net.train()
    trainable_named = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    u_anchors = [cloud_u_state[n].detach().to(device=device, dtype=p.dtype) for n, p in trainable_named]
    params = [p for _, p in trainable_named]

    opt = make_optimizer(params, optimizer_name=optimizer_name, lr=lr, momentum=momentum, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    non_blocking = device.type == "cuda"
    prox_coef = 0.5 * float(lam) / max(float(alpha_k), 1e-12)
    steps = 0

    for _ in range(int(epochs)):
        for x, y in loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            opt.zero_grad()
            loss = criterion(net(x), y)
            if prox_coef > 0.0:
                prox = sum(torch.sum((p - u_p) ** 2) for p, u_p in zip(params, u_anchors))
                loss = loss + prox_coef * prox
            loss.backward()
            opt.step()
            steps += 1

    state_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return state_cpu, steps


def fedamp_server_step(
    w_locals: Sequence[dict],
    param_keys: Sequence[str],
    q_train: Sequence[float],
    variant: str = "standard",
    alpha_k: float = 1.0,
    sigma: float = 1.0,
    self_weight: float = 0.5,
) -> Tuple[dict, List[dict], np.ndarray]:
    """Compute FedAMP (Eq. 5) or HeurFedAMP (Eq. 8) message weights Xi and cloud models u_i."""
    n = len(w_locals)
    mode = str(variant).strip().lower()
    vecs = np.stack([flatten_state_params(st, param_keys) for st in w_locals], axis=0)
    Xi = np.zeros((n, n), dtype=np.float64)

    if n == 1:
        Xi[0, 0] = 1.0
    elif mode == "standard":
        # Eq. (5) with A(x) = 1 - exp(-x / sigma) -> A'(x) = exp(-x / sigma) / sigma
        sig = max(float(sigma), 1e-12)
        ak = float(alpha_k)
        sq_norms = np.sum(vecs ** 2, axis=1, keepdims=True)
        sq_dists = np.maximum(sq_norms + sq_norms.T - 2.0 * (vecs @ vecs.T), 0.0)
        np.fill_diagonal(sq_dists, 0.0)
        off = ak * np.exp(-sq_dists / sig) / sig
        np.fill_diagonal(off, 0.0)
        # Ensure convex combination (Theorem 1 requires alpha_k <= sigma / N; if exceeded, normalize [1, off])
        off_sums = off.sum(axis=1)
        for i in range(n):
            if off_sums[i] <= 1.0:
                Xi[i] = off[i]
                Xi[i, i] = 1.0 - off_sums[i]
            else:
                denom = 1.0 + off_sums[i]
                Xi[i] = off[i] / denom
                Xi[i, i] = 1.0 / denom
    elif mode == "heuristic":
        # HeurFedAMP Eq. (8) for high-dimensional DNNs
        xi_self = float(self_weight)
        norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        unit = vecs / norms
        cos_mat = np.clip(unit @ unit.T, -1.0, 1.0)
        for i in range(n):
            peers = [j for j in range(n) if j != i]
            scaled = float(sigma) * cos_mat[i, peers]
            scaled = scaled - np.max(scaled)
            exp_w = np.exp(scaled)
            Xi[i, peers] = (1.0 - xi_self) * (exp_w / max(float(exp_w.sum()), 1e-12))
            Xi[i, i] = xi_self
    else:
        raise ValueError(f"Unsupported fedamp.variant '{variant}'. Expected 'standard' or 'heuristic'.")

    w_glob, u_by_id = vectorized_aggregate_models(w_locals, Xi, q_train, list(range(n)), local_bn=False)
    u_states = [u_by_id[i] for i in range(n)]
    return w_glob, u_states, Xi

# =====================================================================
# 2. GraphRx (Wang, Wang, & Li, IEEE INFOCOM 2025 — tesiawang/GraphRx)
# =====================================================================

def compute_graphrx_diff_matrix(
    w_locals: Sequence[dict],
    ref_state: dict,
    param_keys: Sequence[str],
    dist_metric: str = "l2",
) -> np.ndarray:
    """Pairwise model-update difference matrix matching `tesiawang/GraphRx:cal_model_diff`."""
    n = len(w_locals)
    if n <= 1:
        return np.zeros((n, n), dtype=np.float64)
    ref_vec = flatten_state_params(ref_state, param_keys)
    updates = np.stack([flatten_state_params(st, param_keys) - ref_vec for st in w_locals], axis=0)
    metric = str(dist_metric).strip().lower()
    diff_mat = np.zeros((n, n), dtype=np.float64)

    if metric == "cosine":
        norms = np.maximum(np.linalg.norm(updates, axis=1, keepdims=True), 1e-12)
        unit = updates / norms
        diff_mat = -np.clip(unit @ unit.T, -1.0, 1.0)
        diff_mat = np.where(diff_mat < -0.9, -1.0, diff_mat)
        diff_mat = 0.5 * (diff_mat + diff_mat.T)
        return diff_mat

    for i in range(n):
        for j in range(i + 1, n):
            delta = updates[i] - updates[j]
            if metric == "l2":
                val = float(np.linalg.norm(delta, ord=2))
            elif metric == "l1":
                val = float(np.linalg.norm(delta, ord=1))
            else:
                raise ValueError(f"Unsupported graphrx.dist_metric '{dist_metric}'. Use 'l2', 'cosine', or 'l1'.")
            diff_mat[i, j] = diff_mat[j, i] = val

    nz = diff_mat[np.nonzero(diff_mat)]
    if nz.size > 0 and float(np.max(nz)) > 1e-12:
        diff_mat = diff_mat / float(np.max(nz))
    return diff_mat


def solve_graphrx_matrix(
    diff_matrix: np.ndarray,
    rho: Sequence[float],
    hyper_c: float = 0.6,
    directed_graph: bool = True,
) -> np.ndarray:
    """Domain-adaptation generalization-bound SOCP (`tesiawang/GraphRx:update_graph_matrix_*`):
        min_{w_i >= 0, 1^T w_i = 1}  hyper_c * || w_i / sqrt(p) ||_2 + d_i^T w_i
    """
    d_mat = np.asarray(diff_matrix, dtype=np.float64)
    p = np.asarray(rho, dtype=np.float64).reshape(-1)
    p = p / max(float(p.sum()), 1e-12)
    n = d_mat.shape[0]
    if n == 1:
        return np.ones((1, 1), dtype=np.float64)
    inv_sqrt_p = 1.0 / np.sqrt(np.maximum(p, 1e-12))
    c_val = float(hyper_c)

    def _solve_prob(prob: cp.Problem) -> None:
        for solver in (cp.CLARABEL, cp.SCS):
            try:
                prob.solve(solver=solver)
                if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                    return
            except Exception:
                continue
        prob.solve()

    if directed_graph:
        W = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            x = cp.Variable(n, nonneg=True)
            x_prime = cp.multiply(x, inv_sqrt_p)
            obj = cp.Minimize(c_val * cp.norm(x_prime, 2) + d_mat[i] @ x)
            prob = cp.Problem(obj, [cp.sum(x) == 1.0])
            _solve_prob(prob)
            val = p.copy() if x.value is None else np.maximum(np.asarray(x.value, dtype=np.float64).reshape(-1), 0.0)
            s = float(val.sum())
            W[i] = val / s if s > 1e-12 else p.copy()
        return W

    X = cp.Variable((n, n), symmetric=True)
    terms = [c_val * cp.norm(cp.multiply(X[i, :], inv_sqrt_p), 2) + d_mat[i] @ X[i, :] for i in range(n)]
    prob = cp.Problem(cp.Minimize(cp.sum(terms)), [X >= 0.0, cp.sum(X, axis=1) == 1.0])
    _solve_prob(prob)
    if X.value is None:
        return np.tile(p[None, :], (n, 1))
    W = np.maximum(np.asarray(X.value, dtype=np.float64), 0.0)
    row_s = np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    return W / row_s

# =====================================================================
# 3. FedAGHN (Song et al., Knowledge-Based Systems 2025 — songjiarui00/FedAGHN2025)
# =====================================================================

def group_trainable_keys_by_layer(model: nn.Module) -> List[Tuple[str, List[str]]]:
    """Group trainable parameter keys by parent module (supporting Conv2d, Linear, BatchNorm, and GroupNorm)."""
    groups: Dict[str, List[str]] = {}
    order: List[str] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        mod_name = name.rsplit(".", 1)[0] if "." in name else name
        if mod_name not in groups:
            groups[mod_name] = []
            order.append(mod_name)
        groups[mod_name].append(name)
    return [(m, groups[m]) for m in order]


def compute_fedaghn_layer_weights(
    beta_i: torch.Tensor,
    gamma_i: torch.Tensor,
    cos_i: torch.Tensor,
    client_id: int,
    gamma_threshold: float = 0.0,
) -> torch.Tensor:
    """Exact differentiable layer-wise weights matching `AGHNConv.message` + `generate_client_params`."""
    n_clients = cos_i.shape[1]
    if n_clients == 1:
        return torch.ones((cos_i.shape[0], 1), dtype=beta_i.dtype, device=beta_i.device)
    del_self = torch.cat([cos_i[:, :client_id], cos_i[:, client_id + 1:]], dim=1)
    peer_softmax = F.softmax(beta_i.view(-1, 1) * del_self, dim=1)
    self_w = torch.clamp(gamma_i.view(-1, 1), min=float(gamma_threshold))
    alpha_outer = torch.cat([peer_softmax[:, :client_id], self_w, peer_softmax[:, client_id:]], dim=1)
    denom = alpha_outer.sum(dim=1, keepdim=True)
    return torch.where(denom > 0.0, alpha_outer / torch.clamp(denom, min=1e-12), torch.zeros_like(alpha_outer))


def init_fedaghn_state(
    n_users: int,
    init_model: nn.Module,
    init_state: dict,
    beta_init: float = 0.5,
    gamma_init: float = 0.03,
) -> Dict[str, Any]:
    layer_groups = group_trainable_keys_by_layer(init_model)
    n_layers = len(layer_groups)
    return {
        "layer_groups": layer_groups,
        "betas": torch.full((n_users, n_layers), float(beta_init), dtype=torch.float32),
        "gammas": torch.full((n_users, n_layers), float(gamma_init), dtype=torch.float32),
        "has_history": False,
        "prev_locals": [copy.deepcopy(init_state) for _ in range(n_users)],
        "prev_sim": torch.ones((n_layers, n_users, n_users), dtype=torch.float32),
    }


def _layer_cosine_similarities(
    deltas: Sequence[dict],
    layer_groups: Sequence[Tuple[str, List[str]]],
) -> torch.Tensor:
    n_users = len(deltas)
    n_layers = len(layer_groups)
    sims = torch.empty((n_layers, n_users, n_users), dtype=torch.float32)
    for l_idx, (_, keys) in enumerate(layer_groups):
        vecs = torch.stack([
            torch.cat([deltas[i][k].detach().cpu().to(torch.float32).reshape(-1) for k in keys])
            for i in range(n_users)
        ], dim=0)
        norms = torch.clamp(torch.linalg.norm(vecs, dim=1, keepdim=True), min=1e-12)
        unit = vecs / norms
        sims[l_idx] = torch.clamp(unit @ unit.T, -1.0, 1.0)
    return sims

def fedaghn_server_step(
    aghn_state: Dict[str, Any],
    init_models_round: Sequence[dict],
    w_locals: Sequence[dict],
    q_train: Sequence[float],
    hn_lr: float = 0.005,
    gamma_threshold: float = 0.0,
) -> Tuple[dict, List[dict], np.ndarray]:
    """Update per-client AGHN parameters via chain-rule hypergradient and generate next-round personalized models."""
    n_users = len(w_locals)
    layer_groups: List[Tuple[str, List[str]]] = aghn_state["layer_groups"]
    n_layers = len(layer_groups)

    deltas = [
        {
            k: (init_models_round[i][k].detach().cpu().to(torch.float32) - w_locals[i][k].detach().cpu().to(torch.float32))
            for _, keys in layer_groups for k in keys
        }
        for i in range(n_users)
    ]

    if aghn_state["has_history"] and n_users > 1:
        prev_locals = aghn_state["prev_locals"]
        prev_sim = aghn_state["prev_sim"]
        for i in range(n_users):
            b_i = aghn_state["betas"][i].clone().detach().requires_grad_(True)
            g_i = aghn_state["gammas"][i].clone().detach().requires_grad_(True)
            w_il = compute_fedaghn_layer_weights(b_i, g_i, prev_sim[:, i, :], i, gamma_threshold=gamma_threshold)
            dots = torch.empty((n_layers, n_users), dtype=torch.float32)
            for l_idx, (_, keys) in enumerate(layer_groups):
                d_vec = -torch.cat([deltas[i][k].to(torch.float64).reshape(-1) for k in keys])
                for j in range(n_users):
                    p_vec = torch.cat([prev_locals[j][k].detach().cpu().to(torch.float64).reshape(-1) for k in keys])
                    dots[l_idx, j] = torch.dot(d_vec, p_vec).to(torch.float32)
            gb, gg = torch.autograd.grad(torch.sum(w_il * dots), (b_i, g_i))
            aghn_state["betas"][i] = b_i.detach() - float(hn_lr) * gb.detach()
            aghn_state["gammas"][i] = torch.clamp(g_i.detach() - float(hn_lr) * gg.detach(), min=float(gamma_threshold))

    cur_sim = _layer_cosine_similarities(deltas, layer_groups)
    aghn_state["prev_sim"] = cur_sim
    aghn_state["prev_locals"] = [copy.deepcopy(st) for st in w_locals]
    aghn_state["has_history"] = True

    pers_states: List[dict] = [copy.deepcopy(w_locals[i]) for i in range(n_users)]
    with torch.no_grad():
        all_w = torch.stack([
            compute_fedaghn_layer_weights(
                aghn_state["betas"][i], aghn_state["gammas"][i], cur_sim[:, i, :], i, gamma_threshold=gamma_threshold
            )
            for i in range(n_users)
        ], dim=0)
        mean_W = all_w.mean(dim=1).cpu().numpy().astype(np.float64)

        for l_idx, (_, keys) in enumerate(layer_groups):
            w_l = all_w[:, l_idx, :]
            for k in keys:
                t0 = w_locals[0][k]
                stacked = torch.stack([w_locals[j][k].detach().cpu().to(torch.float32) for j in range(n_users)], dim=0)
                mixed = (w_l @ stacked.reshape(n_users, -1)).reshape(n_users, *t0.shape).to(dtype=t0.dtype)
                for i in range(n_users):
                    pers_states[i][k] = mixed[i].clone()

    w_glob = weighted_average(w_locals, q_train)
    return w_glob, pers_states, mean_W
