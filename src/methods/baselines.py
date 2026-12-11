"""Standard Federated and Split-Head Published Baselines:
  - Local-Only (`local_only`)
  - FedAvg (`fedavg`; McMahan et al., AISTATS 2017)
  - FedAvg + Fine-Tuning (`fedavg_ft`)
  - FedProx + Fine-Tuning (`fedprox_ft`; Li et al., MLSys 2020)
  - FedRep (`fedrep`; Collins et al., ICML 2021)
"""

from typing import List, Sequence, Set, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from .common import is_bn_key, make_optimizer, weighted_average


def train_client_ce_epochs(
    net: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    optimizer_name: str = "sgd",
    lr: float = 0.01,
    momentum: float = 0.9,
    weight_decay: float = 1e-5,
) -> Tuple[dict, int]:
    """Standard Cross-Entropy local client training (exact match to pFedCCG local_train for SGD)."""
    net.train()
    opt = make_optimizer(
        filter(lambda p: p.requires_grad, net.parameters()),
        optimizer_name=optimizer_name,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    non_blocking = device.type == "cuda"
    steps = 0
    for _ in range(int(epochs)):
        for x, y in loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            opt.zero_grad()
            loss = criterion(net(x), y)
            loss.backward()
            opt.step()
            steps += 1
    state_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return state_cpu, steps


def train_client_fedprox_epochs(
    net: nn.Module,
    global_state: dict,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    mu: float = 0.01,
    optimizer_name: str = "sgd",
    lr: float = 0.01,
    momentum: float = 0.9,
    weight_decay: float = 1e-5,
) -> Tuple[dict, int]:
    """FedProx (Li et al., MLSys 2020) local client update minimizing:
        L_CE(theta; x, y) + (mu / 2) * ||theta - theta_glob||_2^2
    with exact autograd gradients through all trainable parameters.
    """
    net.train()
    trainable_named = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    anchors = [global_state[n].detach().to(device=device, dtype=p.dtype) for n, p in trainable_named]
    params = [p for _, p in trainable_named]

    opt = make_optimizer(
        params,
        optimizer_name=optimizer_name,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    non_blocking = device.type == "cuda"
    mu_val = float(mu)
    steps = 0

    for _ in range(int(epochs)):
        for x, y in loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            opt.zero_grad()
            loss = criterion(net(x), y)
            if mu_val > 0.0:
                prox = sum(torch.sum((p - p0) ** 2) for p, p0 in zip(params, anchors))
                loss = loss + 0.5 * mu_val * prox
            loss.backward()
            opt.step()
            steps += 1

    state_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return state_cpu, steps


def train_client_fedrep_epochs(
    net: nn.Module,
    loader: DataLoader,
    device: torch.device,
    head_keys: Set[str],
    epochs: int,
    optimizer_name: str = "sgd",
    lr: float = 0.01,
    momentum: float = 0.9,
    weight_decay: float = 1e-5,
) -> Tuple[dict, int]:
    """FedRep (Collins et al., ICML 2021) two-phase local update with matched total epoch budget:
    first update local classifier head with backbone frozen, then update backbone with head frozen.
    """
    net.train()
    criterion = nn.CrossEntropyLoss()
    non_blocking = device.type == "cuda"

    total_epochs = max(1, int(epochs))
    head_epochs = max(1, total_epochs // 2) if total_epochs > 1 else 1
    rep_epochs = max(1, total_epochs - head_epochs) if total_epochs > 1 else 1
    steps = 0

    head_params = []
    for name, p in net.named_parameters():
        is_h = name in head_keys
        p.requires_grad = is_h
        if is_h:
            head_params.append(p)
    opt_h = make_optimizer(head_params, optimizer_name, lr, momentum, weight_decay)
    for _ in range(head_epochs):
        for x, y in loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            opt_h.zero_grad()
            criterion(net(x), y).backward()
            opt_h.step()
            steps += 1

    rep_params = []
    for name, p in net.named_parameters():
        is_h = name in head_keys
        p.requires_grad = not is_h
        if not is_h:
            rep_params.append(p)
    opt_r = make_optimizer(rep_params, optimizer_name, lr, momentum, weight_decay)
    for _ in range(rep_epochs):
        for x, y in loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            opt_r.zero_grad()
            criterion(net(x), y).backward()
            opt_r.step()
            steps += 1

    for p in net.parameters():
        p.requires_grad = True

    state_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return state_cpu, steps


def fedrep_aggregate_models(
    w_locals: Sequence[dict],
    rho: Sequence[float],
    head_keys: Set[str],
    local_bn: bool = False,
) -> Tuple[dict, List[dict]]:
    """Aggregate shared representation globally via `rho` while keeping each client's head local."""
    w_glob = weighted_average(w_locals, rho)
    pers_states: List[dict] = []
    for st in w_locals:
        p_st = {}
        for k, v_glob in w_glob.items():
            if k in head_keys or (local_bn and is_bn_key(k, include_affine=True)):
                p_st[k] = st[k].detach().cpu().clone()
            else:
                p_st[k] = v_glob.clone()
        pers_states.append(p_st)
    return w_glob, pers_states
