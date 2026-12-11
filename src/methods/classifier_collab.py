"""Classifier-Collaboration Personalized FL Baselines:
  - FedPAC (`fedpac`; Xu, Tong, & Huang, ICLR 2023 — JianXu95/FedPAC)
  - PFedCS (`pfedcs`; Wu et al., AAAI 2025 — Eqs. 3–13)
"""

import copy
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cvxpy as cp
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture
from torch import nn
from torch.utils.data import DataLoader

from .common import make_optimizer, weighted_average


# =====================================================================
# 1. FedPAC (Xu, Tong, & Huang, ICLR 2023 — JianXu95/FedPAC)
# =====================================================================

def extract_fedpac_stats_and_protos(
    net: nn.Module,
    loader: DataLoader,
    train_cls_counts: np.ndarray,
    device: torch.device,
) -> Tuple[float, np.ndarray, Dict[int, torch.Tensor]]:
    """Extract V_i, H_i (C, d), and class prototypes matching `JianXu95/FedPAC` in one no_grad pass."""
    net.eval()
    non_blocking = device.type == "cuda"
    counts = np.asarray(train_cls_counts, dtype=np.float64).reshape(-1)
    n_classes = counts.size
    total_n = max(float(counts.sum()), 1.0)
    py = counts / total_n
    d = int(net.classifier.in_features)

    sum_feat = torch.zeros((n_classes, d), dtype=torch.float64)
    sum_sq_norm = torch.zeros(n_classes, dtype=torch.float64)
    seen_counts = np.zeros(n_classes, dtype=np.int64)

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=non_blocking)
            feats = net.base(x).detach().cpu().to(torch.float64)
            y_np = y.numpy().astype(np.int64)
            for cls_id in np.unique(y_np):
                fk = feats[torch.from_numpy(y_np == cls_id)]
                c_int = int(cls_id)
                sum_feat[c_int] += fk.sum(dim=0)
                sum_sq_norm[c_int] += (fk * fk).sum()
                seen_counts[c_int] += int(fk.shape[0])

    v_val = 0.0
    h_ref = np.zeros((n_classes, d), dtype=np.float64)
    local_protos: Dict[int, torch.Tensor] = {}
    for k in range(n_classes):
        nk = int(seen_counts[k])
        if nk > 0:
            mu_k = sum_feat[k] / float(nk)
            local_protos[k] = mu_k.to(torch.float32)
            h_ref[k] = py[k] * mu_k.numpy()
            mean_sq = float(sum_sq_norm[k].item()) / float(nk)
            mu_sq = float((mu_k * mu_k).sum().item())
            v_val += py[k] * mean_sq - (py[k] ** 2) * mu_sq
    return float(max(v_val / total_n, 0.0)), h_ref, local_protos


def extract_local_protos_only(
    net: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    net.eval()
    non_blocking = device.type == "cuda"
    d = int(net.classifier.in_features)
    sums: Dict[int, torch.Tensor] = {}
    cnts: Dict[int, int] = {}
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=non_blocking)
            feats = net.base(x).detach().cpu().to(torch.float64)
            y_np = y.numpy().astype(np.int64)
            for cls_id in np.unique(y_np):
                fk = feats[torch.from_numpy(y_np == cls_id)]
                c_int = int(cls_id)
                sums[c_int] = sums.get(c_int, torch.zeros(d, dtype=torch.float64)) + fk.sum(dim=0)
                cnts[c_int] = cnts.get(c_int, 0) + int(fk.shape[0])
    return {c: (sums[c] / float(cnts[c])).to(torch.float32) for c in sums}

def train_client_fedpac_epochs(
    net: nn.Module,
    loader: DataLoader,
    train_cls_counts: np.ndarray,
    device: torch.device,
    head_keys: Set[str],
    global_protos: Dict[int, torch.Tensor],
    round_idx: int,
    epochs: int,
    head_epochs: int = 1,
    lam: float = 1.0,
    lr: float = 0.01,
    head_lr: float = 0.1,
    optimizer_name: str = "sgd",
    momentum: float = 0.9,
    weight_decay: float = 1e-5,
) -> Tuple[dict, float, np.ndarray, Dict[int, torch.Tensor], int]:
    """Official FedPAC client step: stats extraction, 1-epoch head update, E-epoch prototype-aligned body update."""
    v_stat, h_ref, protos_pre = extract_fedpac_stats_and_protos(net, loader, train_cls_counts, device)

    net.train()
    criterion = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    non_blocking = device.type == "cuda"
    steps = 0

    head_params = []
    for name, p in net.named_parameters():
        is_h = name in head_keys
        p.requires_grad = is_h
        if is_h:
            head_params.append(p)
    opt_h = make_optimizer(head_params, optimizer_name=optimizer_name, lr=head_lr, momentum=momentum, weight_decay=weight_decay)
    for _ in range(int(head_epochs)):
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
    opt_r = make_optimizer(rep_params, optimizer_name=optimizer_name, lr=lr, momentum=momentum, weight_decay=weight_decay)

    target_lookup: Dict[int, torch.Tensor] = {}
    if round_idx > 0 and float(lam) > 0.0:
        for c in set(protos_pre.keys()) | set(global_protos.keys()):
            src_p = global_protos[c] if c in global_protos else protos_pre[c]
            target_lookup[c] = src_p.detach().to(device=device)

    for _ in range(int(epochs)):
        for x, y in loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            opt_r.zero_grad()
            feats = net.base(x)
            out = net.classifier(feats)
            loss = criterion(out, y)
            if round_idx > 0 and float(lam) > 0.0 and target_lookup:
                proto_targets = torch.stack([target_lookup[int(yi.item())] for yi in y], dim=0)
                loss = loss + float(lam) * mse_loss(feats, proto_targets)
            loss.backward()
            opt_r.step()
            steps += 1

    for p in net.parameters():
        p.requires_grad = True

    protos_post = extract_local_protos_only(net, loader, device)
    state_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return state_cpu, v_stat, h_ref, protos_post, steps


def solve_fedpac_head_weights(
    Vars: Sequence[float],
    Hs: Sequence[np.ndarray],
) -> np.ndarray:
    """Official FedPAC classifier-collaboration QP (`JianXu95/FedPAC:tools.py:get_head_agg_weight`).
    Uses `np.linalg.eigh` for symmetric PSD projection (replacing deprecated PyTorch 1.x `torch.eig`).
    """
    n = len(Vars)
    if n == 1:
        return np.ones((1, 1), dtype=np.float64)
    v_arr = np.asarray(Vars, dtype=np.float64)
    H_stack = np.stack([np.asarray(h, dtype=np.float64) for h in Hs], axis=0)  # (N, C, d)
    W_head = np.eye(n, dtype=np.float64)

    for i in range(n):
        diff = H_stack[i : i + 1] - H_stack  # (N, C, d)
        flat_diff = diff.reshape(n, -1)      # (N, C*d)
        dist = flat_diff @ flat_diff.T       # exact sum_k <h_i[k]-h_j1[k], h_i[k]-h_j2[k]>
        p_mat = np.diag(v_arr) + dist
        p_mat = 0.5 * (p_mat + p_mat.T)

        evals, evecs = np.linalg.eigh(p_mat)
        if np.any(evals < 0.0):
            keep = evals >= 0.01
            if np.any(keep):
                p_mat = (evecs[:, keep] * evals[keep][None, :]) @ evecs[:, keep].T
            else:
                p_mat = np.zeros_like(p_mat)
            p_mat = 0.5 * (p_mat + p_mat.T)

        alphav = cp.Variable(n, nonneg=True)
        prob = cp.Problem(cp.Minimize(cp.quad_form(alphav, cp.psd_wrap(p_mat))), [cp.sum(alphav) == 1.0])
        solved = False
        for solver in (cp.CLARABEL, cp.SCS):
            try:
                prob.solve(solver=solver)
                if alphav.value is not None and prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                    solved = True
                    break
            except Exception:
                continue
        if solved and alphav.value is not None:
            raw_a = np.asarray(alphav.value, dtype=np.float64).reshape(-1)
            raw_a = np.where(raw_a > 1e-3, raw_a, 0.0)
            s = float(raw_a.sum())
            if s > 1e-12:
                W_head[i] = raw_a / s
    return W_head

def fedpac_server_step(
    w_locals: Sequence[dict],
    Vars: Sequence[float],
    Hs: Sequence[np.ndarray],
    local_protos_list: Sequence[Dict[int, torch.Tensor]],
    train_cls_counts: np.ndarray,
    q_train: Sequence[float],
    head_keys: Set[str],
) -> Tuple[dict, List[dict], Dict[int, torch.Tensor], np.ndarray, int, int]:
    """FedPAC server aggregation: global backbone, sample-weighted global prototypes, QP classifier collaboration."""
    n = len(w_locals)
    w_glob = weighted_average(w_locals, q_train)

    # Global class prototype aggregation weighted by per-client class sample counts
    new_global_protos: Dict[int, torch.Tensor] = {}
    n_classes = train_cls_counts.shape[1]
    for c in range(n_classes):
        num_acc: Optional[torch.Tensor] = None
        cnt_acc = 0.0
        for i in range(n):
            if c in local_protos_list[i] and train_cls_counts[i, c] > 0:
                w_ic = float(train_cls_counts[i, c])
                p_ic = local_protos_list[i][c].detach().cpu().to(torch.float64) * w_ic
                num_acc = p_ic if num_acc is None else (num_acc + p_ic)
                cnt_acc += w_ic
        if num_acc is not None and cnt_acc > 0.0:
            new_global_protos[c] = (num_acc / cnt_acc).to(torch.float32)

    W_head = solve_fedpac_head_weights(Vars, Hs)
    W_t = torch.as_tensor(W_head, dtype=torch.float32)
    pers_states: List[dict] = [{k: v.clone() for k, v in w_glob.items()} for _ in range(n)]
    for hk in head_keys:
        t0 = w_locals[0][hk]
        stacked = torch.stack([w_locals[j][hk].detach().cpu().to(torch.float32) for j in range(n)], dim=0)
        mixed = (W_t @ stacked.reshape(n, -1)).reshape(n, *t0.shape).to(dtype=t0.dtype)
        for i in range(n):
            pers_states[i][hk] = mixed[i].clone()

    feat_dim = int(Hs[0].shape[1])
    up_aux = sum(8 + n_classes * feat_dim * 4 + len(local_protos_list[i]) * feat_dim * 4 for i in range(n))
    down_aux = n * len(new_global_protos) * feat_dim * 4
    return w_glob, pers_states, new_global_protos, W_head, int(up_aux), int(down_aux)


# =====================================================================
# 2. PFedCS (Wu et al., AAAI 2025 — Eqs. 3–13)
# =====================================================================

def train_client_pfedcs_epochs(
    net: nn.Module,
    teacher_head_state: Optional[dict],
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    ft_epochs: int = 1,
    kl_weight: float = 1.0,
    lr: float = 0.01,
    optimizer_name: str = "sgd",
    momentum: float = 0.9,
    weight_decay: float = 1e-5,
) -> Tuple[dict, int]:
    """PFedCS client update (Eqs. 9–13 of Wu et al., AAAI 2025):
      1. If customized teacher classifier `v_g` is provided (round >= 2), freeze backbone `w_f`
         and fine-tune `v_g` for `ft_epochs` (`rho`) via Cross-Entropy.
      2. Freeze fine-tuned `v_g` and update full local model `(w_f, w_g)` for `epochs` via
         L_EN = L_CE(p_w, y) + kl_weight * D_KL(softmax(z_v) || softmax(z_w)).
    """
    criterion = nn.CrossEntropyLoss()
    non_blocking = device.type == "cuda"
    steps = 0

    teacher_head: Optional[nn.Linear] = None
    if teacher_head_state is not None:
        in_f = int(net.classifier.in_features)
        out_f = int(net.classifier.out_features)
        teacher_head = nn.Linear(in_f, out_f, bias=True).to(device)
        teacher_head.load_state_dict(teacher_head_state)

        if int(ft_epochs) > 0:
            net.eval()
            teacher_head.train()
            opt_v = make_optimizer(
                teacher_head.parameters(), optimizer_name=optimizer_name, lr=lr, momentum=momentum, weight_decay=weight_decay
            )
            for _ in range(int(ft_epochs)):
                for x, y in loader:
                    x = x.to(device, non_blocking=non_blocking)
                    y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
                    opt_v.zero_grad()
                    with torch.no_grad():
                        feat = net.base(x)
                    loss_v = criterion(teacher_head(feat), y)
                    loss_v.backward()
                    opt_v.step()
                    steps += 1
        teacher_head.eval()

    net.train()
    opt_w = make_optimizer(
        filter(lambda p: p.requires_grad, net.parameters()),
        optimizer_name=optimizer_name, lr=lr, momentum=momentum, weight_decay=weight_decay,
    )
    kl_w = float(kl_weight)
    for _ in range(int(epochs)):
        for x, y in loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            opt_w.zero_grad()
            feat = net.base(x)
            z_w = net.classifier(feat)
            loss = criterion(z_w, y)
            if teacher_head is not None and kl_w > 0.0:
                with torch.no_grad():
                    p_v = F.softmax(teacher_head(feat.detach()), dim=1)
                loss_kl = F.kl_div(F.log_softmax(z_w, dim=1), p_v, reduction="batchmean")
                loss = loss + kl_w * loss_kl
            loss.backward()
            opt_w.step()
            steps += 1

    state_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return state_cpu, steps

def pfedcs_server_step(
    w_locals: Sequence[dict],
    train_counts: np.ndarray,
    q_train: Sequence[float],
    round_num: int,
    comm_rounds: int,
    head_keys: Set[str],
    lam: float = 0.5,
    seed: int = 42,
) -> Tuple[dict, List[dict], List[dict], np.ndarray]:
    """PFedCS server step (Eqs. 3–8 of Wu et al., AAAI 2025):
      - Aggregates feature extractor globally via FedAvg (`q_train`) while preserving each client's local head.
      - Selects candidate collaborators per client via 2-component 1D GMM on normalized squared L2 head distance
        plus dynamic threshold tau_{t,k} (Eq. 4–5).
      - Computes Distance-Constrained Classifier Aggregation (DCA, Eq. 7–8) to form customized teacher heads v_g^(k).
    """
    n = len(w_locals)
    w_glob = weighted_average(w_locals, q_train)
    ordered_hk = sorted(head_keys)
    head_vecs = np.stack([
        np.concatenate([w_locals[i][k].detach().cpu().to(torch.float64).reshape(-1).numpy() for k in ordered_hk])
        for i in range(n)
    ], axis=0)

    sq_norms = np.sum(head_vecs ** 2, axis=1, keepdims=True)
    raw_D = np.maximum(sq_norms + sq_norms.T - 2.0 * (head_vecs @ head_vecs.T), 0.0)
    np.fill_diagonal(raw_D, 0.0)
    row_max = np.max(raw_D, axis=1, keepdims=True)
    D_mat = np.where(row_max > 1e-12, raw_D / np.maximum(row_max, 1e-12), 0.0)

    W_dca = np.eye(n, dtype=np.float64)
    phi = float(max(comm_rounds, 1))
    t_frac = min(max(float(round_num) / phi, 0.0), 1.0)
    lam_val = float(lam)

    if n > 1:
        W_dca[:] = 0.0
        for k in range(n):
            peers = np.array([j for j in range(n) if j != k], dtype=np.int64)
            d_peers = D_mat[k, peers]

            if peers.size <= 1 or float(np.std(d_peers)) <= 1e-10:
                cand_peers = peers
            else:
                gmm = GaussianMixture(n_components=2, random_state=int(seed + round_num * 100 + k))
                labels = gmm.fit_predict(d_peers.reshape(-1, 1))
                means = gmm.means_.reshape(-1)
                low_comp = int(np.argmin(means))
                cand_peers = peers[labels == low_comp]
                if cand_peers.size == 0:
                    cand_peers = peers

            d_avg_all = float(np.mean(d_peers))
            d_min_all = float(np.min(d_peers))
            tau_tk = d_avg_all + t_frac * (d_min_all - d_avg_all)
            selected = cand_peers[D_mat[k, cand_peers] <= tau_tk + 1e-12]
            collab_ids = np.unique(np.append(selected, k))

            d_sub = D_mat[k, collab_ids]
            d_max_sub = float(np.max(d_sub))
            d_avg_sub = float(np.mean(d_sub))
            n_sub = np.asarray(train_counts[collab_ids], dtype=np.float64)
            data_term = n_sub / max(float(n_sub.sum()), 1e-12)

            if collab_ids.size == 1 or (d_max_sub - d_avg_sub) <= 1e-12:
                sim_term = np.full(collab_ids.size, 1.0 / collab_ids.size, dtype=np.float64)
            else:
                sim_term = (d_max_sub - d_sub) / (float(collab_ids.size) * (d_max_sub - d_avg_sub))

            p_weights = lam_val * sim_term + (1.0 - lam_val) * data_term
            p_weights = np.maximum(p_weights, 0.0)
            p_sum = float(p_weights.sum())
            W_dca[k, collab_ids] = (p_weights / p_sum) if p_sum > 1e-12 else (1.0 / collab_ids.size)

    # Next-round client states keep global backbone + client's own local classifier
    pers_states: List[dict] = []
    for k in range(n):
        st = {key: val.clone() for key, val in w_glob.items()}
        for hk in head_keys:
            st[hk] = w_locals[k][hk].detach().cpu().clone()
        pers_states.append(st)

    # Customized teacher heads v_g^(k) = sum_i W_dca[k, i] * w_g^(i)
    W_t = torch.as_tensor(W_dca, dtype=torch.float32)
    w_key = "classifier.weight" if "classifier.weight" in head_keys else sorted(head_keys)[0]
    b_key = "classifier.bias" if "classifier.bias" in head_keys else sorted(head_keys)[-1]
    w_stack = torch.stack([w_locals[j][w_key].detach().cpu().to(torch.float32) for j in range(n)], dim=0)
    b_stack = torch.stack([w_locals[j][b_key].detach().cpu().to(torch.float32) for j in range(n)], dim=0)
    v_w = (W_t @ w_stack.reshape(n, -1)).reshape_as(w_stack)
    v_b = (W_t @ b_stack.reshape(n, -1)).reshape_as(b_stack)
    teacher_heads = [{"weight": v_w[k].clone(), "bias": v_b[k].clone()} for k in range(n)]

    return w_glob, pers_states, teacher_heads, W_dca
