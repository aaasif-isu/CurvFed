"""FedRoD: On Bridging Generic and Personalized Federated Learning (Chen & Chao, ICLR 2022)
and the zero-residual-head Balanced Softmax + Local Log-Prior control (`balanced_plus_local_prior`).

Kept cleanly separate from GCDC while sharing low-level Balanced Softmax and collapse primitives.
"""

from typing import List, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .common import (
    balanced_softmax_loss,
    collapse_head_with_offset,
    make_optimizer,
    prepare_balanced_softmax_buffers,
    weighted_average,
)


def train_client_fedrod_epochs(
    net: nn.Module,
    res_head: nn.Linear,
    loader: DataLoader,
    class_counts: np.ndarray,
    device: torch.device,
    epochs: int,
    lr: float,
    momentum: float = 0.9,
    weight_decay: float = 1e-5,
    optimizer_name: str = "sgd",
) -> Tuple[dict, dict, int]:
    """Run local training for FedRoD (Balanced Softmax generic model + stop-grad CE residual head)."""
    net.train()
    res_head.train()
    active_classes, log_counts, label_map = prepare_balanced_softmax_buffers(class_counts, device)

    params = list(filter(lambda p: p.requires_grad, net.parameters())) + list(res_head.parameters())
    opt = make_optimizer(
        params,
        optimizer_name=optimizer_name,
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

            z_pers = z_bal.detach() + res_head(feat.detach())
            loss_pers = F.cross_entropy(z_pers, y)

            (loss_bal + loss_pers).backward()
            opt.step()
            steps += 1

    bal_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    res_cpu = {k: v.detach().cpu().clone() for k, v in res_head.state_dict().items()}
    return bal_cpu, res_cpu, steps


def train_client_balanced_epochs(
    net: nn.Module,
    loader: DataLoader,
    class_counts: np.ndarray,
    device: torch.device,
    epochs: int,
    lr: float,
    momentum: float = 0.9,
    weight_decay: float = 1e-5,
    optimizer_name: str = "sgd",
) -> Tuple[dict, int]:
    """Run pure Balanced Softmax local training (for standalone `balanced_plus_local_prior`)."""
    net.train()
    active_classes, log_counts, label_map = prepare_balanced_softmax_buffers(class_counts, device)
    opt = make_optimizer(
        filter(lambda p: p.requires_grad, net.parameters()),
        optimizer_name=optimizer_name,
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

    bal_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return bal_cpu, steps


def fedrod_aggregate(
    bal_locals: Sequence[dict],
    res_locals: List[dict],
    q_train: Sequence[float],
) -> Tuple[dict, List[dict]]:
    """FedRoD server step: global sample-weighted FedAvg on balanced model; strictly local residual heads."""
    global_bal_state = weighted_average(bal_locals, q_train)
    return global_bal_state, list(res_locals)


def collapse_fedrod_models(
    bal_states: Union[dict, Sequence[dict]],
    res_states: Sequence[dict],
) -> List[dict]:
    """Collapse shared or per-client balanced models + personalized residual heads into single state_dicts."""
    n = len(res_states)
    is_single = isinstance(bal_states, dict)
    return [
        collapse_head_with_offset(bal_states if is_single else bal_states[i], res_state=res_states[i])
        for i in range(n)
    ]


def collapse_balanced_prior_models(
    bal_states: Union[dict, Sequence[dict]],
    log_priors: Sequence[np.ndarray],
) -> List[dict]:
    """Collapse shared or per-client balanced models + analytic Laplace log-priors into single state_dicts."""
    n = len(log_priors)
    is_single = isinstance(bal_states, dict)
    return [
        collapse_head_with_offset(bal_states if is_single else bal_states[i], bias_offset=log_priors[i])
        for i in range(n)
    ]
