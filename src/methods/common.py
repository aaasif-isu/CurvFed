"""Shared tensor aggregation, Balanced Softmax, log-prior, and optimizer utilities."""

import copy
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


_BN_SUBSTRINGS = ("running_mean", "running_var", "num_batches_tracked")


def is_bn_key(key: str, include_affine: bool = True) -> bool:
    if any(tok in key for tok in _BN_SUBSTRINGS):
        return True
    if include_affine and (".bn" in key or key.startswith("bn") or "dim_change.1." in key):
        return True
    return False


def get_classifier_keys(param_keys: Sequence[str]) -> List[str]:
    cls_keys = [k for k in param_keys if k.startswith("classifier.") or k.startswith("fc.")]
    if not cls_keys:
        raise ValueError(f"Could not locate classifier keys in model parameters: {list(param_keys)}")
    return cls_keys


def make_optimizer(
    params: Iterable[torch.nn.Parameter],
    optimizer_name: str = "sgd",
    lr: float = 0.01,
    momentum: float = 0.9,
    weight_decay: float = 1e-5,
) -> torch.optim.Optimizer:
    opt = str(optimizer_name).strip().lower()
    if opt == "sgd":
        return torch.optim.SGD(params, lr=float(lr), momentum=float(momentum), weight_decay=float(weight_decay))
    if opt == "adam":
        return torch.optim.Adam(params, lr=float(lr), weight_decay=float(weight_decay))
    raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Supported: ['sgd', 'adam'].")


def flatten_state_params(state_dict: dict, param_keys: Sequence[str], dtype=torch.float64) -> np.ndarray:
    parts = [state_dict[k].detach().cpu().reshape(-1).to(dtype=dtype).numpy() for k in param_keys]
    return np.concatenate(parts, axis=0) if parts else np.zeros(1, dtype=np.float64)


def weighted_average(state_dicts: Sequence[dict], weights: Sequence[float]) -> dict:
    """Weighted average over a list of PyTorch `state_dict`s."""
    if len(state_dicts) == 0:
        raise ValueError("weighted_average received an empty list of state_dicts.")
    if len(state_dicts) != len(weights):
        raise ValueError(f"State count ({len(state_dicts)}) != weight count ({len(weights)}).")

    w_arr = np.asarray(weights, dtype=np.float64)
    if np.any(w_arr < 0.0):
        raise ValueError("Aggregation weights must be non-negative.")
    w_sum = float(np.sum(w_arr))
    if w_sum <= 0.0:
        raise ValueError("Sum of aggregation weights must be strictly positive.")
    norm_w = w_arr / w_sum

    avg_state = copy.deepcopy(state_dicts[0])
    for key, tensor in avg_state.items():
        if torch.is_floating_point(tensor):
            acc = torch.zeros_like(tensor, dtype=torch.float64)
            for st, w in zip(state_dicts, norm_w):
                acc += st[key].detach().cpu().to(dtype=torch.float64) * float(w)
            avg_state[key] = acc.to(dtype=tensor.dtype)
        else:
            avg_state[key] = state_dicts[0][key].detach().cpu().clone()
    return avg_state


def vectorized_aggregate_models(
    w_locals: Sequence[dict],
    A: np.ndarray,
    rho: Sequence[float],
    active_users: Sequence[int],
    local_bn: bool = False,
) -> Tuple[dict, Dict[int, dict]]:
    """Vectorized server aggregation for global model (`rho`) and personalized models (`A`)."""
    m = len(w_locals)
    rho_arr = np.asarray(rho, dtype=np.float64).reshape(-1)
    rho_arr = rho_arr / max(float(rho_arr.sum()), 1e-12)
    A_arr = np.maximum(np.asarray(A, dtype=np.float64), 0.0)
    row_sums = A_arr.sum(axis=1, keepdims=True)
    A_arr = np.where(row_sums > 1e-12, A_arr / np.maximum(row_sums, 1e-12), rho_arr[None, :])

    rho_t = torch.as_tensor(rho_arr, dtype=torch.float32)
    A_t = torch.as_tensor(A_arr, dtype=torch.float32)

    w_glob: dict = {}
    pers_list: List[dict] = [{} for _ in range(m)]
    for k, t0 in w_locals[0].items():
        if torch.is_floating_point(t0):
            stacked = torch.stack([w[k].detach().cpu().to(dtype=torch.float32) for w in w_locals], dim=0)
            flat = stacked.reshape(m, -1)
            w_glob[k] = (rho_t @ flat).reshape_as(t0).to(dtype=t0.dtype)
            if local_bn and is_bn_key(k, include_affine=True):
                for i in range(m):
                    pers_list[i][k] = w_locals[i][k].detach().cpu().clone()
            else:
                mixed = (A_t @ flat).reshape(m, *t0.shape).to(dtype=t0.dtype)
                for i in range(m):
                    pers_list[i][k] = mixed[i].clone()
        else:
            w_glob[k] = t0.detach().cpu().clone()
            for i in range(m):
                pers_list[i][k] = w_locals[i][k].detach().cpu().clone()

    pers_by_id = {int(cid): pers_list[idx] for idx, cid in enumerate(active_users)}
    return w_glob, pers_by_id



def prepare_balanced_softmax_buffers(
    class_counts: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build active-class index, log-count tensor, and global->local label map (exact 0 grad on absent classes)."""
    counts = np.asarray(class_counts, dtype=np.int64).reshape(-1)
    if counts.ndim != 1 or np.any(counts < 0) or np.sum(counts) <= 0:
        raise ValueError(f"class_counts must be 1D nonnegative with positive sum, got {counts}.")
    active_np = np.where(counts > 0)[0]
    log_counts_np = np.log(counts[active_np].astype(np.float64)).astype(np.float32)
    label_map_np = np.full(counts.size, -1, dtype=np.int64)
    for local_idx, global_cls in enumerate(active_np):
        label_map_np[int(global_cls)] = local_idx

    return (
        torch.from_numpy(active_np).to(device=device, dtype=torch.long),
        torch.from_numpy(log_counts_np).to(device=device, dtype=torch.float32),
        torch.from_numpy(label_map_np).to(device=device, dtype=torch.long),
    )


def balanced_softmax_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    active_classes: torch.Tensor,
    log_counts: torch.Tensor,
    label_map: torch.Tensor,
) -> torch.Tensor:
    """Numerically stable Balanced Softmax loss over active training classes."""
    mapped = label_map[targets]
    if torch.any(mapped < 0):
        raise ValueError("Target batch contains a class with zero training count.")
    logits_active = logits.index_select(dim=1, index=active_classes) + log_counts.unsqueeze(0)
    return F.cross_entropy(logits_active, mapped)


def compute_laplace_log_prior(
    class_counts: np.ndarray,
    epsilon: float = 0.1,
    tau: float = 1.0,
) -> np.ndarray:
    """Compute Laplace-smoothed local log-prior tau * log((n_c + eps) / (N + C * eps))."""
    counts = np.asarray(class_counts, dtype=np.float64).reshape(-1)
    if counts.ndim != 1 or counts.size == 0 or np.any(counts < 0) or counts.sum() <= 0:
        raise ValueError(f"class_counts must be 1D nonnegative with positive sum, got {counts}.")
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be strictly positive, got {epsilon}.")
    if tau < 0.0:
        raise ValueError(f"tau must be nonnegative, got {tau}.")
    p_hat = (counts + float(epsilon)) / (counts.sum() + float(counts.size) * float(epsilon))
    return float(tau) * np.log(p_hat)


def make_zero_residual_head(feat_dim: int, num_classes: int) -> nn.Linear:
    """Zero-initialized linear residual head matching `net.classifier`."""
    head = nn.Linear(int(feat_dim), int(num_classes), bias=True)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head


def collapse_head_with_offset(
    bal_state: dict,
    res_state: Optional[dict] = None,
    bias_offset: Optional[Union[np.ndarray, torch.Tensor]] = None,
    weight_key: str = "classifier.weight",
    bias_key: str = "classifier.bias",
) -> dict:
    """Algebraically collapse base classifier, optional residual head, and optional logit bias shift."""
    out = {k: v.detach().cpu().clone() for k, v in bal_state.items()}
    w_eff = bal_state[weight_key].detach().cpu().to(torch.float32)
    b_eff = bal_state[bias_key].detach().cpu().to(torch.float32)
    orig_dtype = bal_state[weight_key].dtype

    if res_state is not None:
        w_eff = w_eff + res_state["weight"].detach().cpu().to(torch.float32)
        b_eff = b_eff + res_state["bias"].detach().cpu().to(torch.float32)
    if bias_offset is not None:
        off_t = (
            bias_offset.detach().cpu().to(torch.float32)
            if torch.is_tensor(bias_offset)
            else torch.as_tensor(bias_offset, dtype=torch.float32)
        )
        if off_t.shape != b_eff.shape:
            raise ValueError(f"bias_offset shape {tuple(off_t.shape)} != bias shape {tuple(b_eff.shape)}.")
        b_eff = b_eff + off_t

    out[weight_key] = w_eff.to(dtype=orig_dtype)
    out[bias_key] = b_eff.to(dtype=orig_dtype)
    return out
