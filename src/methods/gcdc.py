"""Graph-Calibrated Decoupled Collaboration (GCDC-JS and GCDC with Prior Correction).

Formulation:
  - Local training: shared Balanced Softmax representation + stop-gradient linear residual head
    (reusing `train_client_fedrod_epochs` without code duplication).
  - Server aggregation:
      * Shared balanced model aggregated globally via sample-weighted FedAvg (`q_train`).
      * Personalized linear residual heads aggregated via pFedCCG's scheduled reversible
        collaboration matrix `W_res^(t)`: `bar_delta_i = sum_j W_{ij}^(t) delta_j`.
  - Prior correction (`gcdc_js_prior_corrected`):
      * Removes peer-mixture prior shift induced by residual head collaboration:
        `z_i^corr(x) = z_i^GCDC(x) + tau * (log p_hat_i - log (W_res^(t) p_hat)_i)`
        where `p_hat_{j,c} = (n_{j,c}^train + eps) / (N_j^train + C * eps)` from training counts only.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .common import collapse_head_with_offset, weighted_average
from .pfedccg import optimize_W_l2, pfedccg_alpha_schedule


def aggregate_residual_heads(
    res_locals: Sequence[dict],
    W: np.ndarray,
) -> List[dict]:
    """Aggregate residual heads via `bar_delta_i = sum_j W_{ij} delta_j` in FP32."""
    n = len(res_locals)
    W_t = torch.from_numpy(np.asarray(W, dtype=np.float32))
    if W_t.shape != (n, n):
        raise ValueError(f"Expected W of shape ({n}, {n}), got {tuple(W_t.shape)}.")
    keys = list(res_locals[0].keys())
    pers_res: List[dict] = [{} for _ in range(n)]
    for k in keys:
        t0 = res_locals[0][k]
        stacked = torch.stack([r[k].detach().cpu().to(torch.float32) for r in res_locals], dim=0)
        agg = (W_t @ stacked.reshape(n, -1)).reshape_as(stacked)
        for i in range(n):
            pers_res[i][k] = agg[i].to(dtype=t0.dtype).clone()
    return pers_res


def gcdc_aggregate(
    bal_locals: Sequence[dict],
    res_locals: Sequence[dict],
    q_train: Sequence[float],
    rho: np.ndarray,
    data_distributions: np.ndarray,
    round_idx: int,
    pfedccg_cfg: Dict[str, Any],
) -> Tuple[dict, List[dict], np.ndarray, float]:
    """GCDC-JS server step: FedAvg on balanced model + reversible pFedCCG-JS mixing on residual heads."""
    global_bal_state = weighted_average(bal_locals, q_train)
    alpha_t = pfedccg_alpha_schedule(
        round_idx,
        alpha_base=float(pfedccg_cfg["alpha_base"]),
        alpha_amp=float(pfedccg_cfg["alpha_amp"]),
        tau0=float(pfedccg_cfg["tau0"]),
        tau_scale=float(pfedccg_cfg["tau_scale"]),
    )
    W_res = optimize_W_l2(
        rho,
        data_distributions,
        alpha_t,
        max_iters=int(pfedccg_cfg["max_iters"]),
        proj_iters=int(pfedccg_cfg["proj_iters"]),
        tol=float(pfedccg_cfg["tol"]),
    )
    res_states = aggregate_residual_heads(res_locals, W_res)
    return global_bal_state, res_states, W_res, alpha_t


def compute_smoothed_priors(
    train_cls_counts: np.ndarray,
    epsilon: float = 0.1,
) -> np.ndarray:
    """Compute row-wise Laplace-smoothed training priors `p_hat` of shape `(N, C)`."""
    counts = np.asarray(train_cls_counts, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[0] == 0 or counts.shape[1] == 0:
        raise ValueError(f"train_cls_counts must be 2D (N, C), got shape {counts.shape}.")
    if np.any(counts < 0) or np.any(counts.sum(axis=1) <= 0):
        raise ValueError("Each client must have nonnegative class counts with positive total.")
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be strictly positive, got {epsilon}.")
    n_classes = float(counts.shape[1])
    return (counts + float(epsilon)) / (counts.sum(axis=1, keepdims=True) + n_classes * float(epsilon))


def compute_gcdc_prior_shifts(
    train_cls_counts: np.ndarray,
    W_res: np.ndarray,
    epsilon: float = 0.1,
    tau: float = 1.0,
) -> np.ndarray:
    """Compute per-client prior-correction logit shifts `tau * (log p_hat_i - log (W_res @ p_hat)_i)`."""
    if tau < 0.0:
        raise ValueError(f"tau must be nonnegative, got {tau}.")
    p_hat = compute_smoothed_priors(train_cls_counts, epsilon=epsilon)
    W_arr = np.asarray(W_res, dtype=np.float64)
    if W_arr.shape != (p_hat.shape[0], p_hat.shape[0]):
        raise ValueError(f"W_res shape {W_arr.shape} incompatible with p_hat shape {p_hat.shape}.")
    p_mix_hat = np.maximum(W_arr @ p_hat, 1e-30)
    return float(tau) * (np.log(p_hat) - np.log(p_mix_hat))


def collapse_gcdc_models(
    bal_states: Union[dict, Sequence[dict]],
    res_states: Sequence[dict],
    prior_shifts: Optional[np.ndarray] = None,
) -> List[dict]:
    """Collapse shared/per-client balanced state, GCDC residual heads, and optional prior shifts."""
    n = len(res_states)
    is_single = isinstance(bal_states, dict)
    return [
        collapse_head_with_offset(
            bal_states if is_single else bal_states[i],
            res_state=res_states[i],
            bias_offset=(None if prior_shifts is None else prior_shifts[i]),
        )
        for i in range(n)
    ]
