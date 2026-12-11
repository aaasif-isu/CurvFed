"""Evaluation protocols for Personalized Federated Learning.

Supports:
  1. Distribution-weighted Personalized & Generalized accuracy + Absent/Present Error Decomposition
     (`pers_acc + err_abs + err_pre = 100.0`), matching YinHonb/pFedCCG `evaluate_classification.py`.
  2. Single-pass shared-backbone feature extraction `(H, Y)` for instant multi-head evaluation
     across `fedrod`, `gcdc_js`, `gcdc_js_prior_corrected`, and `balanced_plus_local_prior`.
"""

from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader


def _score_predictions(
    preds_np: np.ndarray,
    targets_np: np.ndarray,
    data_dist: np.ndarray,
    present_mask: np.ndarray,
    num_classes: int,
) -> Tuple[float, float, float, float]:
    correct = preds_np == targets_np
    wrong = ~correct
    pred_abs = ~present_mask[preds_np]

    tot_cls = np.bincount(targets_np, minlength=num_classes).astype(np.float64)
    cor_cls = np.bincount(targets_np[correct], minlength=num_classes).astype(np.float64)
    ea_cls = np.bincount(targets_np[wrong & pred_abs], minlength=num_classes).astype(np.float64)
    ep_cls = np.bincount(targets_np[wrong & (~pred_abs)], minlength=num_classes).astype(np.float64)

    denom = max(float((tot_cls * data_dist).sum()), 1e-12)
    pers_acc = 100.0 * float((cor_cls * data_dist).sum() / denom)
    gen_acc = 100.0 * float(cor_cls.sum() / max(float(tot_cls.sum()), 1e-12))
    err_abs = 100.0 * float((ea_cls * data_dist).sum() / denom)
    err_pre = 100.0 * float((ep_cls * data_dist).sum() / denom)
    return pers_acc, gen_acc, err_abs, err_pre


def evaluate_distribution_weighted(
    model: nn.Module,
    test_loader: DataLoader,
    data_dist: np.ndarray,
    device: torch.device,
    num_classes: int = 10,
    train_present_mask: Optional[np.ndarray] = None,
) -> Tuple[float, float, float, float]:
    """Evaluate a single model on `test_loader`, returning `(pers_acc, gen_acc, err_abs, err_pre)`."""
    model.eval()
    non_blocking = device.type == "cuda"
    present = (
        np.ones(num_classes, dtype=bool)
        if train_present_mask is None
        else np.asarray(train_present_mask, dtype=bool)
    )

    preds_all, targets_all = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device, non_blocking=non_blocking)
            preds = model(x).argmax(dim=1).cpu().numpy()
            preds_all.append(preds)
            targets_all.append(y.numpy().astype(np.int64))

    preds_np = np.concatenate(preds_all, axis=0)
    targets_np = np.concatenate(targets_all, axis=0)
    return _score_predictions(preds_np, targets_np, data_dist, present, num_classes)


def evaluate_all_clients(
    eval_net: nn.Module,
    client_states: Sequence[dict],
    test_loader: DataLoader,
    data_distributions: np.ndarray,
    train_cls_counts: np.ndarray,
    device: torch.device,
    num_classes: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate per-client full `state_dict`s, returning `(pers, gen, err_abs, err_pre)` arrays."""
    n = len(client_states)
    pers = np.zeros(n, dtype=np.float64)
    gen = np.zeros(n, dtype=np.float64)
    err_abs = np.zeros(n, dtype=np.float64)
    err_pre = np.zeros(n, dtype=np.float64)
    present_masks = train_cls_counts > 0

    for i in range(n):
        eval_net.load_state_dict(client_states[i])
        pers[i], gen[i], err_abs[i], err_pre[i] = evaluate_distribution_weighted(
            eval_net,
            test_loader,
            data_distributions[i],
            device,
            num_classes=num_classes,
            train_present_mask=present_masks[i],
        )
    return pers, gen, err_abs, err_pre


def evaluate_shared_global_model(
    eval_net: nn.Module,
    global_state: dict,
    test_loader: DataLoader,
    data_distributions: np.ndarray,
    train_cls_counts: np.ndarray,
    device: torch.device,
    num_classes: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Evaluate one shared global model across all clients' distributions in a single forward pass."""
    eval_net.load_state_dict(global_state)
    eval_net.eval()
    non_blocking = device.type == "cuda"
    preds_all, targets_all = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device, non_blocking=non_blocking)
            preds_all.append(eval_net(x).argmax(dim=1).cpu().numpy())
            targets_all.append(y.numpy().astype(np.int64))
    preds_np = np.concatenate(preds_all, axis=0)
    targets_np = np.concatenate(targets_all, axis=0)

    n = data_distributions.shape[0]
    pers = np.zeros(n, dtype=np.float64)
    gen = np.zeros(n, dtype=np.float64)
    err_abs = np.zeros(n, dtype=np.float64)
    err_pre = np.zeros(n, dtype=np.float64)
    present_masks = train_cls_counts > 0
    for i in range(n):
        pers[i], gen[i], err_abs[i], err_pre[i] = _score_predictions(
            preds_np, targets_np, data_distributions[i], present_masks[i], num_classes
        )
    global_acc = 100.0 * float((preds_np == targets_np).mean())
    return pers, gen, err_abs, err_pre, global_acc


def extract_shared_backbone_features(
    eval_net: nn.Module,
    bal_state: dict,
    test_loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, np.ndarray, float]:
    """Extract penultimate features `H` once from a shared backbone `bal_state`."""
    eval_net.load_state_dict(bal_state)
    eval_net.eval()
    non_blocking = device.type == "cuda"
    hs, zs, ys = [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device, non_blocking=non_blocking)
            h = eval_net.base(x)
            z = eval_net.classifier(h)
            hs.append(h.detach().cpu())
            zs.append(z.detach().cpu())
            ys.append(y.numpy().astype(np.int64))
    H = torch.cat(hs, dim=0)
    Z_bal = torch.cat(zs, dim=0).numpy()
    Y_np = np.concatenate(ys, axis=0)
    global_acc = 100.0 * float((Z_bal.argmax(axis=1) == Y_np).mean())
    return H, Y_np, global_acc


def evaluate_heads_from_cached_features(
    H: torch.Tensor,
    Y_np: np.ndarray,
    bal_state: dict,
    data_distributions: np.ndarray,
    train_cls_counts: np.ndarray,
    num_classes: int,
    res_states: Optional[Sequence[dict]] = None,
    bias_offsets: Optional[np.ndarray] = None,
    weight_key: str = "classifier.weight",
    bias_key: str = "classifier.bias",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate all N personalized collapsed linear heads from cached features `H`."""
    n = data_distributions.shape[0]
    w_bal = bal_state[weight_key].detach().cpu().to(torch.float32)
    b_bal = bal_state[bias_key].detach().cpu().to(torch.float32)
    H_f32 = H.to(torch.float32)

    pers = np.zeros(n, dtype=np.float64)
    gen = np.zeros(n, dtype=np.float64)
    err_abs = np.zeros(n, dtype=np.float64)
    err_pre = np.zeros(n, dtype=np.float64)
    present_masks = train_cls_counts > 0

    with torch.no_grad():
        for i in range(n):
            w_eff = w_bal
            b_eff = b_bal
            if res_states is not None:
                w_eff = w_eff + res_states[i]["weight"].detach().cpu().to(torch.float32)
                b_eff = b_eff + res_states[i]["bias"].detach().cpu().to(torch.float32)
            if bias_offsets is not None:
                b_eff = b_eff + torch.as_tensor(bias_offsets[i], dtype=torch.float32)
            preds_np = F.linear(H_f32, w_eff, b_eff).argmax(dim=1).numpy()
            pers[i], gen[i], err_abs[i], err_pre[i] = _score_predictions(
                preds_np, Y_np, data_distributions[i], present_masks[i], num_classes
            )
    return pers, gen, err_abs, err_pre

