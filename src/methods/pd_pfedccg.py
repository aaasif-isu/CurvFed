"""Prior-Decoupled pFedCCG (PD-pFedCCG, PD-pFedCCG-CS, PD-pFedCCG-Res).

Three controlled variants preserving pFedCCG's collaboration matrix and schedule:
  1. pd_pfedccg:     Balanced Softmax local training + analytic local log-prior
                     (epsilon=0.1, tau=1.0, from training counts only) +
                     unchanged pFedCCG whole-model collaboration W^(t).
  2. pd_pfedccg_cs:  Additionally applies class-support-aware classifier row
                     aggregation on classifier.weight and classifier.bias.
                     Note: W^(t) remains rho-reversible on the backbone; the
                     per-class renormalized classifier weights W_cs[c] are
                     row-stochastic and are NOT claimed to preserve the
                     original rho-reversibility constraint on classifier rows.
  3. pd_pfedccg_res: Additionally adds a zero-initialized stop-gradient residual
                     head delta_i trained with prior-adjusted Cross-Entropy:
                       z_cal = sg(z_bal) + delta_i(sg(h)) + tau * log p_hat_i
                     and aggregated across peers via unchanged W^(t).
                     Note: Injecting tau * log p_hat_i analytically shifts the
                     prior term out of the residual objective, without claiming
                     exact mathematical prior-invariance of delta_i.
"""

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ..core.train_utils import weighted_average
from .gcdc import (
    aggregate_residual_heads,
    balanced_softmax_loss,
    make_zero_residual_head,
    prepare_balanced_softmax_buffers,
)


def compute_laplace_log_prior(
    class_counts: np.ndarray,
    epsilon: float = 0.1,
    tau: float = 1.0,
) -> np.ndarray:
    """Compute Laplace-smoothed local log-prior tau * log((n_c + eps) / (N + C*eps))."""
    counts = np.asarray(class_counts, dtype=np.float64).reshape(-1)
    if counts.ndim != 1 or counts.size == 0 or np.any(counts < 0) or counts.sum() <= 0:
        raise ValueError(f"class_counts must be 1D nonnegative with positive sum, got {counts}.")
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be strictly positive, got {epsilon}.")
    if tau < 0.0:
        raise ValueError(f"tau must be nonnegative, got {tau}.")

    num_classes = counts.size
    p_hat = (counts + float(epsilon)) / (counts.sum() + float(num_classes) * float(epsilon))
    return float(tau) * np.log(p_hat)


def train_client_balanced_epochs(
    net: nn.Module,
    loader: DataLoader,
    class_counts: np.ndarray,
    device: torch.device,
    epochs: int,
    lr: float,
    momentum: float,
    weight_decay: float,
) -> Tuple[dict, int]:
    """Run local SGD using numerically stable active-class Balanced Softmax."""
    net.train()
    active_classes, log_counts, label_map = prepare_balanced_softmax_buffers(class_counts, device)

    opt = torch.optim.SGD(
        filter(lambda p: p.requires_grad, net.parameters()),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    non_blocking = device.type == "cuda"
    steps = 0

    for _ in range(int(epochs)):
        for x, y in loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            opt.zero_grad()

            feat = net.base(x)
            z_bal = net.classifier(feat)
            loss_bal = balanced_softmax_loss(z_bal, y, active_classes, log_counts, label_map)
            loss_bal.backward()
            opt.step()
            steps += 1

    state_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return state_cpu, steps


def train_client_pd_res_epochs(
    net: nn.Module,
    res_head: nn.Linear,
    loader: DataLoader,
    class_counts: np.ndarray,
    device: torch.device,
    epochs: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    epsilon: float = 0.1,
    tau: float = 1.0,
) -> Tuple[dict, dict, int]:
    """Run local SGD for PD-pFedCCG-Res: Balanced Softmax + prior-adjusted stop-grad residual."""
    net.train()
    res_head.train()
    active_classes, log_counts, label_map = prepare_balanced_softmax_buffers(class_counts, device)
    log_prior_np = compute_laplace_log_prior(class_counts, epsilon=epsilon, tau=tau)
    log_prior = torch.from_numpy(log_prior_np.astype(np.float32)).to(device=device)

    params = list(filter(lambda p: p.requires_grad, net.parameters())) + list(res_head.parameters())
    opt = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    non_blocking = device.type == "cuda"
    steps = 0

    for _ in range(int(epochs)):
        for x, y in loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            opt.zero_grad()

            feat = net.base(x)
            z_bal = net.classifier(feat)
            loss_bal = balanced_softmax_loss(z_bal, y, active_classes, log_counts, label_map)

            z_cal = z_bal.detach() + res_head(feat.detach()) + log_prior.unsqueeze(0)
            loss_cal = F.cross_entropy(z_cal, y)

            (loss_bal + loss_cal).backward()
            opt.step()
            steps += 1

    bal_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    res_cpu = {k: v.detach().cpu().clone() for k, v in res_head.state_dict().items()}
    return bal_cpu, res_cpu, steps


def collapse_pd_model(
    bal_state: dict,
    log_prior: np.ndarray,
    res_state: Optional[dict] = None,
    weight_key: str = "classifier.weight",
    bias_key: str = "classifier.bias",
) -> dict:
    """Algebraically collapse balanced model, optional residual head, and local log-prior bias."""
    out = {k: v.detach().cpu().clone() for k, v in bal_state.items()}
    w_bal = bal_state[weight_key].detach().cpu()
    b_bal = bal_state[bias_key].detach().cpu()
    lp_t = torch.from_numpy(np.asarray(log_prior, dtype=np.float32))
    if lp_t.shape != b_bal.shape:
        raise ValueError(f"log_prior shape {tuple(lp_t.shape)} must match bias shape {tuple(b_bal.shape)}.")

    w_eff = w_bal.to(torch.float32)
    b_eff = b_bal.to(torch.float32) + lp_t
    if res_state is not None:
        w_eff = w_eff + res_state["weight"].detach().cpu().to(torch.float32)
        b_eff = b_eff + res_state["bias"].detach().cpu().to(torch.float32)

    out[weight_key] = w_eff.to(dtype=w_bal.dtype)
    out[bias_key] = b_eff.to(dtype=b_bal.dtype)
    return out


def build_class_support_weights(
    W: np.ndarray,
    train_cls_counts: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Build class-support-masked row-stochastic weights W_cs of shape (C, N, N).

    For each class c and client i:
      W_cs[c, i, j] = (W[i, j] * 1[n_{j,c} > 0]) / sum_k (W[i, k] * 1[n_{k,c} > 0])
    Falls back to row-normalized W[i, :] if the denominator is <= eps.
    """
    W_arr = np.asarray(W, dtype=np.float64)
    counts = np.asarray(train_cls_counts, dtype=np.float64)
    if W_arr.ndim != 2 or W_arr.shape[0] != W_arr.shape[1]:
        raise ValueError(f"W must be square (N, N), got {W_arr.shape}.")
    n_clients = W_arr.shape[0]
    if counts.ndim != 2 or counts.shape[0] != n_clients:
        raise ValueError(f"train_cls_counts must have shape ({n_clients}, C), got {counts.shape}.")
    n_classes = counts.shape[1]

    W_pos = np.maximum(W_arr, 0.0)
    W_row_norm = W_pos / np.maximum(W_pos.sum(axis=1, keepdims=True), eps)
    support = (counts > 0).astype(np.float64)

    W_cs = np.empty((n_classes, n_clients, n_clients), dtype=np.float64)
    for c in range(n_classes):
        masked = W_pos * support[:, c][None, :]
        denom = masked.sum(axis=1, keepdims=True)
        valid = denom[:, 0] > eps
        rows = np.empty_like(W_pos)
        rows[valid] = masked[valid] / denom[valid]
        rows[~valid] = W_row_norm[~valid]
        W_cs[c] = rows
    return W_cs


def aggregate_pd_models(
    w_locals: List[dict],
    W: np.ndarray,
    q_global: Union[np.ndarray, Sequence[float]],
    train_cls_counts: Optional[np.ndarray] = None,
    class_support_head: bool = False,
    weight_key: str = "classifier.weight",
    bias_key: str = "classifier.bias",
) -> Tuple[dict, List[dict]]:
    """Aggregate local models via pFedCCG matrix W with optional class-support head masking."""
    n_clients = len(w_locals)
    W_arr = np.asarray(W, dtype=np.float64)
    if W_arr.shape != (n_clients, n_clients):
        raise ValueError(f"Expected W of shape ({n_clients}, {n_clients}), got {W_arr.shape}.")

    q_arr = np.asarray(q_global, dtype=np.float64).reshape(-1)
    if q_arr.shape != (n_clients,):
        raise ValueError(f"Expected q_global of shape ({n_clients},), got {q_arr.shape}.")
    q_arr = q_arr / max(float(q_arr.sum()), 1e-12)

    w_glob = weighted_average(w_locals, q_arr.tolist())
    W_t = torch.from_numpy(W_arr.astype(np.float32))

    W_cs_t: Optional[torch.Tensor] = None
    if class_support_head:
        if train_cls_counts is None:
            raise ValueError("train_cls_counts is required when class_support_head=True.")
        W_cs_np = build_class_support_weights(W_arr, train_cls_counts)
        W_cs_t = torch.from_numpy(W_cs_np.astype(np.float32))

    keys = list(w_locals[0].keys())
    pers_list: List[dict] = [{} for _ in range(n_clients)]

    for k in keys:
        t0 = w_locals[0][k]
        if not t0.is_floating_point():
            for i in range(n_clients):
                pers_list[i][k] = w_locals[i][k].detach().cpu().clone()
            continue

        stacked = torch.stack([w[k].detach().cpu().to(torch.float32) for w in w_locals], dim=0)
        if class_support_head and k in (weight_key, bias_key):
            assert W_cs_t is not None
            n_classes = W_cs_t.shape[0]
            if stacked.shape[1] != n_classes:
                raise ValueError(f"Parameter {k} dim-1 ({stacked.shape[1]}) != num_classes ({n_classes}).")
            if stacked.ndim == 3:
                agg = torch.einsum("cij,jcd->icd", W_cs_t, stacked)
            elif stacked.ndim == 2:
                agg = torch.einsum("cij,jc->ic", W_cs_t, stacked)
            else:
                raise ValueError(f"Unsupported classifier tensor ndim={stacked.ndim} for {k}.")
        else:
            agg = (W_t @ stacked.reshape(n_clients, -1)).reshape_as(stacked)

        for i in range(n_clients):
            pers_list[i][k] = agg[i].to(dtype=t0.dtype).clone()

    return w_glob, pers_list


__all__ = [
    "aggregate_pd_models",
    "aggregate_residual_heads",
    "build_class_support_weights",
    "collapse_pd_model",
    "compute_laplace_log_prior",
    "make_zero_residual_head",
    "train_client_balanced_epochs",
    "train_client_pd_res_epochs",
]

