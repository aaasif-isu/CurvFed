"""Graph-Calibrated Decoupled Collaboration (GCDC-JS) and Standalone FedRoD.

Follows the FedRoD linear residual formulation (Chen & Chao, ICLR 2022) paired with
pFedCCG-JS reversible graph collaboration on the personalized residual heads:
  - Shared balanced model: theta_i^bal = (theta_i^body, W_i^bal, b_i^bal) trained via
    numerically stable Balanced Softmax (absent classes masked out -> exact zero gradient).
  - Personalized residual head: delta_i = (Delta_W_i, Delta_b_i) trained via standard CE
    on z_i^pers = sg(z_i^bal) + res_head(sg(h_i(x))) so label skew never corrupts the backbone.
  - Server aggregation:
      * Global aligned representation: bar_theta^bal = sum_j q_j theta_j^bal (FedAvg).
      * FedRoD: local residual retention (delta_i^(t+1) = delta_i^(t), W = I).
      * GCDC-JS: reversible pFedCCG-JS residual collaboration (bar_delta_i = sum_j W_ij delta_j).
  - Inference: exact algebraic collapse into unmodified ResNet-10-GN classifier layer.
"""

from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader


def prepare_balanced_softmax_buffers(
    class_counts: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build active-class index, log-count tensor, and global->local label map.

    Absent classes (n_c == 0) are excluded from the log-sum-exp so they never
    produce -inf/NaN and receive exact bitwise 0.0 gradient.
    """
    counts = np.asarray(class_counts, dtype=np.int64).reshape(-1)
    if counts.ndim != 1 or np.any(counts < 0) or np.sum(counts) <= 0:
        raise ValueError(f"class_counts must be nonnegative with positive sum, got {counts}.")
    num_classes = counts.size
    active_np = np.where(counts > 0)[0]
    log_counts_np = np.log(counts[active_np].astype(np.float64)).astype(np.float32)

    label_map_np = np.full(num_classes, -1, dtype=np.int64)
    for local_idx, global_cls in enumerate(active_np):
        label_map_np[int(global_cls)] = local_idx

    active_classes = torch.from_numpy(active_np).to(device=device, dtype=torch.long)
    log_counts = torch.from_numpy(log_counts_np).to(device=device, dtype=torch.float32)
    label_map = torch.from_numpy(label_map_np).to(device=device, dtype=torch.long)
    return active_classes, log_counts, label_map


def balanced_softmax_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    active_classes: torch.Tensor,
    log_counts: torch.Tensor,
    label_map: torch.Tensor,
) -> torch.Tensor:
    """Numerically stable Balanced Softmax loss over active classes only."""
    mapped_targets = label_map[targets]
    if torch.any(mapped_targets < 0):
        raise ValueError("Target batch contains a class with zero training count.")
    logits_active = logits.index_select(dim=1, index=active_classes) + log_counts.unsqueeze(0)
    return F.cross_entropy(logits_active, mapped_targets)


def make_zero_residual_head(feat_dim: int, num_classes: int) -> nn.Linear:
    """Create a zero-initialized linear residual head matching ResNetCIFARGN.classifier."""
    head = nn.Linear(int(feat_dim), int(num_classes), bias=True)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head


def train_client_fedrod_epochs(
    net: nn.Module,
    res_head: nn.Linear,
    loader: DataLoader,
    class_counts: np.ndarray,
    device: torch.device,
    epochs: int,
    lr: float,
    momentum: float,
    weight_decay: float,
) -> Tuple[dict, dict, int]:
    """Run local SGD for FedRoD / GCDC-JS with identical balanced + stop-grad residual losses."""
    net.train()
    res_head.train()
    active_classes, log_counts, label_map = prepare_balanced_softmax_buffers(class_counts, device)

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

            z_pers = z_bal.detach() + res_head(feat.detach())
            loss_pers = F.cross_entropy(z_pers, y)

            (loss_bal + loss_pers).backward()
            opt.step()
            steps += 1

    bal_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    res_cpu = {k: v.detach().cpu().clone() for k, v in res_head.state_dict().items()}
    return bal_cpu, res_cpu, steps


def collapse_balanced_and_residual(
    bal_state: dict,
    res_state: dict,
    weight_key: str = "classifier.weight",
    bias_key: str = "classifier.bias",
) -> dict:
    """Algebraically collapse (bal_state, res_state) into a single standard model state_dict."""
    out = {k: v.detach().cpu().clone() for k, v in bal_state.items()}
    w_bal = bal_state[weight_key].detach().cpu()
    b_bal = bal_state[bias_key].detach().cpu()
    out[weight_key] = (
        w_bal.to(torch.float32) + res_state["weight"].detach().cpu().to(torch.float32)
    ).to(w_bal.dtype)
    out[bias_key] = (
        b_bal.to(torch.float32) + res_state["bias"].detach().cpu().to(torch.float32)
    ).to(b_bal.dtype)
    return out


def aggregate_residual_heads(
    res_locals: List[dict],
    W: np.ndarray,
) -> List[dict]:
    """Aggregate residual heads via bar_delta_i = sum_j W_ij delta_j in FP32."""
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

