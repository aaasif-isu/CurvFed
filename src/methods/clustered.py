"""Clustered and Coalition-Based Personalized FL Baselines:
  - CFL (`cfl`; Sattler, Müller, & Samek, IEEE TNNLS 2020 — felisat/clustered-federated-learning)
  - FedCollab (`fedcollab`; Bao, Wang, Wu, & He, ICML 2023 — baowenxuan/FedCollab)
  - FedGWC (`fedgwc`; Licciardi et al., ICML 2025 — arXiv:2502.03340 & davedleo/FedGWC)
  - CFLGP (`cflgp`; Kim, Kim, & de Veciana, ICML 2024 — Heasung-Kim/...-gradient-based-partitioning)
"""

import copy
import time
from itertools import combinations, permutations
from math import prod
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.manifold import SpectralEmbedding
from sklearn.metrics import davies_bouldin_score, silhouette_score
from torch import nn
from torch.utils.data import DataLoader

from .common import flatten_state_params, make_optimizer, weighted_average


def build_cluster_collab_matrix(clusters: Sequence[Sequence[int]], weights: np.ndarray, n_users: int) -> np.ndarray:
    """Build block-stochastic collaboration matrix W corresponding to disjoint client clusters."""
    W = np.zeros((n_users, n_users), dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    for cl in clusters:
        idx = np.asarray(list(cl), dtype=np.int64)
        if idx.size == 0:
            continue
        sub_w = w_arr[idx]
        s = float(sub_w.sum())
        row = (sub_w / s) if s > 1e-12 else np.full(idx.size, 1.0 / idx.size, dtype=np.float64)
        W[np.ix_(idx, idx)] = row[None, :]
    return W


# =====================================================================
# 1. CFL (Sattler, Müller, & Samek, IEEE TNNLS 2020)
# =====================================================================

def init_cfl_state(n_users: int) -> Dict[str, Any]:
    return {"clusters": [list(range(n_users))], "split_rounds": []}


def cfl_server_step(
    cfl_state: Dict[str, Any],
    init_models_round: Sequence[dict],
    w_locals: Sequence[dict],
    param_keys: Sequence[str],
    q_train: np.ndarray,
    round_num: int,
    eps_1: float = 0.4,
    eps_2: float = 1.6,
    split_warmup_rounds: int = 20,
) -> Tuple[dict, List[dict], np.ndarray]:
    """Official CFL recursive cosine bi-partitioning (`felisat/clustered-federated-learning`)."""
    n_users = len(w_locals)
    dWs = np.stack([
        flatten_state_params(w_locals[i], param_keys) - flatten_state_params(init_models_round[i], param_keys)
        for i in range(n_users)
    ], axis=0)
    norms = np.linalg.norm(dWs, axis=1, keepdims=True)
    unit = dWs / np.maximum(norms, 1e-12)
    sim_mat = np.clip(unit @ unit.T, -1.0, 1.0)

    new_clusters: List[List[int]] = []
    for cl in cfl_state["clusters"]:
        cl_arr = np.asarray(cl, dtype=np.int64)
        max_norm = float(np.max(norms[cl_arr]))
        mean_norm = float(np.linalg.norm(np.mean(dWs[cl_arr], axis=0)))

        if (
            round_num > int(split_warmup_rounds)
            and cl_arr.size > 2
            and mean_norm < float(eps_1)
            and max_norm > float(eps_2)
        ):
            sub_dist = -sim_mat[np.ix_(cl_arr, cl_arr)]
            np.fill_diagonal(sub_dist, -1.0)
            sub_dist = sub_dist - sub_dist.min()
            np.fill_diagonal(sub_dist, 0.0)
            ac = AgglomerativeClustering(n_clusters=2, metric="precomputed", linkage="complete")
            labels = ac.fit_predict(sub_dist)
            c1 = cl_arr[labels == 0].tolist()
            c2 = cl_arr[labels == 1].tolist()
            if len(c1) > 0 and len(c2) > 0:
                new_clusters.extend([c1, c2])
                cfl_state["split_rounds"].append(int(round_num))
                continue
        new_clusters.append(cl_arr.tolist())

    cfl_state["clusters"] = new_clusters
    W = build_cluster_collab_matrix(new_clusters, q_train, n_users)
    pers_states: List[dict] = [{} for _ in range(n_users)]
    for cl in new_clusters:
        cl_states = [w_locals[i] for i in cl]
        cl_weights = [float(q_train[i]) for i in cl]
        agg_cl = weighted_average(cl_states, cl_weights)
        for i in cl:
            pers_states[i] = copy.deepcopy(agg_cl)
    w_glob = weighted_average(w_locals, q_train)
    return w_glob, pers_states, W

# =====================================================================
# 2. FedCollab (Bao, Wang, Wu, & He, ICML 2023 — baowenxuan/FedCollab)
# =====================================================================

class _LinearDivEstimator(nn.Module):
    def __init__(self, feat_dim: int, label_dim: Optional[int] = None):
        super().__init__()
        self.use_label = label_dim is not None
        self.linear1_feat = nn.Linear(int(feat_dim), 1)
        if self.use_label:
            self.label_dim = int(label_dim)
            self.linear1_label = nn.Linear(self.label_dim, 1)

    def forward(self, x_flat: torch.Tensor, y: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = self.linear1_feat(x_flat)
        if self.use_label and y is not None:
            oh = F.one_hot(y, num_classes=self.label_dim).float()
            out = out + self.linear1_label(oh)
        return out


class _MLPDivEstimator(nn.Module):
    """Exact match to `baowenxuan/FedCollab:src/collab/model.py:MLPDivergenceEstimator`."""

    def __init__(self, feat_dim: int, label_dim: Optional[int] = None):
        super().__init__()
        self.use_label = label_dim is not None
        self.linear1_feat = nn.Linear(int(feat_dim), 200)
        if self.use_label:
            self.label_dim = int(label_dim)
            self.nu = float(self.label_dim) / ((max(self.label_dim - 1, 1)) ** 0.5)
            self.linear1_label = nn.Linear(self.label_dim, 200)
        self.relu1 = nn.ReLU()
        self.linear2 = nn.Linear(200, 1)

    def forward(self, x_flat: torch.Tensor, y: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = self.linear1_feat(x_flat)
        if self.use_label and y is not None:
            oh = self.nu * F.one_hot(y, num_classes=self.label_dim).float()
            out = out + 2.0 * self.linear1_label(oh)
        return self.linear2(self.relu1(out))


def _stratified_disc_split(
    X: torch.Tensor, Y: torch.Tensor, min_num_train: int, num_classes: int, rng: np.random.Generator
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_tot = int(X.shape[0])
    rate_tr = min(max(float(min_num_train / 2.0) / max(n_tot, 1), 0.1), 0.9)
    tr_idxs, va_idxs = [], []
    y_np = Y.cpu().numpy()
    for c in range(num_classes):
        c_idx = np.where(y_np == c)[0].copy()
        if c_idx.size == 0:
            continue
        rng.shuffle(c_idx)
        n_c_tr = max(1, int(round(c_idx.size * rate_tr))) if c_idx.size > 1 else 1
        tr_idxs.extend(c_idx[:n_c_tr].tolist())
        va_idxs.extend((c_idx[n_c_tr:] if c_idx.size > n_c_tr else c_idx[:1]).tolist())
    if not va_idxs:
        va_idxs = list(tr_idxs)
    return X[tr_idxs], Y[tr_idxs], X[va_idxs], Y[va_idxs]


def solve_fedcollab_coalitions(
    disc_matrix: np.ndarray,
    train_counts: np.ndarray,
    c_gen: float = 10.0,
    solver_restarts: int = 100,
    seed: int = 42,
) -> Tuple[np.ndarray, List[List[int]], float]:
    """Discrete coordinate-descent coalition solver (`baowenxuan/FedCollab:solver.py` + `collab_opt.py`)."""
    d_mat = np.maximum(np.asarray(disc_matrix, dtype=np.float64), 0.0)
    n_users = d_mat.shape[0]
    m_total = float(np.sum(train_counts))
    beta = np.asarray(train_counts, dtype=np.float64) / max(m_total, 1.0)
    rng = np.random.default_rng(int(seed) + 777)

    def _coalition_obj(ch: np.ndarray) -> float:
        same = (ch[:, None] == ch[None, :]).astype(np.float64)
        alpha = same * beta[None, :]
        alpha = alpha / np.maximum(alpha.sum(axis=1, keepdims=True), 1e-12)
        gen_err = np.sqrt(np.sum((alpha ** 2) / np.maximum(beta[None, :], 1e-12), axis=1) / max(m_total, 1.0))
        shift_err = np.sum(alpha * d_mat, axis=1)
        return float(np.mean(float(c_gen) * gen_err + shift_err))

    best_choice = np.arange(n_users, dtype=np.int64)
    best_err = _coalition_obj(best_choice)
    for _ in range(max(1, int(solver_restarts))):
        choice = np.arange(n_users, dtype=np.int64)
        cur_err = _coalition_obj(choice)
        for _ in range(100):
            order = rng.permutation(n_users)
            changed = False
            for qid in order:
                c_best = int(choice[qid])
                for cand_c in range(n_users):
                    if cand_c == c_best:
                        continue
                    choice[qid] = cand_c
                    cand_err = _coalition_obj(choice)
                    if cand_err + 1e-12 < cur_err:
                        cur_err = cand_err
                        c_best = cand_c
                        changed = True
                choice[qid] = c_best
            if not changed:
                break
        if cur_err < best_err:
            best_err = cur_err
            best_choice = choice.copy()

    coalitions = [np.where(best_choice == cid)[0].tolist() for cid in sorted(set(best_choice.tolist()))]
    W_coal = build_cluster_collab_matrix(coalitions, beta, n_users)
    return W_coal, coalitions, float(best_err)

def prepare_fedcollab_coalitions(
    train_loaders: Sequence[DataLoader],
    train_counts: np.ndarray,
    num_classes: int,
    device: torch.device,
    seed: int = 42,
    c_gen: float = 10.0,
    disc_type: str = "C",
    disc_model: str = "mlp",
    disc_rounds: int = 100,
    disc_iters: int = 1,
    disc_batch_size: int = 32,
    disc_lr: float = 0.01,
    eval_rounds: int = 10,
    early_stop: int = 10,
    use_valid: bool = True,
    solver_restarts: int = 100,
) -> Tuple[np.ndarray, List[List[int]], np.ndarray, Dict[str, Any]]:
    """Official FedCollab Stage 1 (pairwise federated discriminator) + Stage 2 (discrete coalition solver)."""
    t0 = time.perf_counter()
    n_users = len(train_loaders)
    rng = np.random.default_rng(int(seed) + 31337)

    raw_X: List[torch.Tensor] = []
    raw_Y: List[torch.Tensor] = []
    for ldr in train_loaders:
        xs, ys = [], []
        for xb, yb in ldr:
            xs.append(xb.reshape(xb.shape[0], -1).detach().cpu().to(torch.float32))
            ys.append(yb.detach().cpu().to(torch.long))
        raw_X.append(torch.cat(xs, dim=0))
        raw_Y.append(torch.cat(ys, dim=0))

    feat_dim = int(raw_X[0].shape[1])
    min_n = min(int(x.shape[0]) for x in raw_X)
    client_splits = []
    for i in range(n_users):
        if use_valid and raw_X[i].shape[0] >= 4:
            x_tr, y_tr, x_va, y_va = _stratified_disc_split(raw_X[i], raw_Y[i], min_n, num_classes, rng)
        else:
            x_tr, y_tr, x_va, y_va = raw_X[i], raw_Y[i], raw_X[i], raw_Y[i]
        client_splits.append((x_tr.to(device), y_tr.to(device), x_va.to(device), y_va.to(device)))

    dtype_u = str(disc_type).strip().upper()
    if dtype_u not in ("C", "H"):
        raise ValueError(f"Unsupported fedcollab.disc_type '{disc_type}'. Expected 'C' or 'H'.")
    label_dim = max(2, int(num_classes)) if dtype_u == "C" else None

    mtype = str(disc_model).strip().lower()
    if mtype == "mlp":
        disc_net: nn.Module = _MLPDivEstimator(feat_dim, label_dim).to(device)
    elif mtype == "linear":
        disc_net = _LinearDivEstimator(feat_dim, label_dim).to(device)
    else:
        raise ValueError(f"Unsupported fedcollab.disc_model '{disc_model}'. Expected 'mlp' or 'linear'.")

    init_disc_vec = torch.nn.utils.parameters_to_vector(disc_net.parameters()).detach().clone()
    disc_bytes = int(init_disc_vec.numel() * init_disc_vec.element_size())
    disc_matrix = np.zeros((n_users, n_users), dtype=np.float64)

    total_pair_rounds = 0
    bs = int(disc_batch_size)
    n_rds = int(disc_rounds)
    n_its = int(disc_iters)
    ev_rds = max(1, int(eval_rounds))
    es_lim = int(early_stop)

    for i, j in combinations(range(n_users), 2):
        x_i_tr, y_i_tr, x_i_va, y_i_va = client_splits[i]
        x_j_tr, y_j_tr, x_j_va, y_j_va = client_splits[j]
        vec_g = init_disc_vec.clone()
        best_metric = (
            0.0 if n_rds == 0 else -float("inf")
        )
        no_improve = 0

        for r in range(n_rds):
            total_pair_rounds += 1
            vecs_pair = []
            for (x_tr, y_tr, dom_val) in ((x_i_tr, y_i_tr, 0.0), (x_j_tr, y_j_tr, 1.0)):
                torch.nn.utils.vector_to_parameters(vec_g.clone(), disc_net.parameters())
                disc_net.train()
                opt_d = torch.optim.SGD(disc_net.parameters(), lr=float(disc_lr))
                n_s = int(x_tr.shape[0])
                for _ in range(n_its):
                    b_idx = rng.integers(0, n_s, size=min(bs, n_s))
                    logits = disc_net(x_tr[b_idx], y_tr[b_idx]).view(-1)
                    loss_d = F.binary_cross_entropy_with_logits(logits, torch.full_like(logits, dom_val))
                    opt_d.zero_grad()
                    loss_d.backward()
                    opt_d.step()
                vecs_pair.append(torch.nn.utils.parameters_to_vector(disc_net.parameters()).detach().clone())

            vec_g = 0.5 * (vecs_pair[0] + vecs_pair[1])
            if (r % ev_rds == 0) or (r == n_rds - 1):
                torch.nn.utils.vector_to_parameters(vec_g, disc_net.parameters())
                disc_net.eval()
                with torch.no_grad():
                    acc_i = float(disc_net(x_i_va, y_i_va).view(-1).lt(0.0).float().mean().item())
                    acc_j = float(disc_net(x_j_va, y_j_va).view(-1).ge(0.0).float().mean().item())
                metric = acc_i + acc_j
                if metric > best_metric + 1e-12:
                    best_metric = metric
                    no_improve = 0
                else:
                    no_improve += 1
                    if 0 < es_lim <= no_improve:
                        break

        d_ij = max(0.0, float(best_metric) - 1.0)
        disc_matrix[i, j] = disc_matrix[j, i] = d_ij

    W_coal, coalitions, best_err = solve_fedcollab_coalitions(
        disc_matrix, train_counts, c_gen=c_gen, solver_restarts=solver_restarts, seed=seed
    )
    pre_up = 2 * total_pair_rounds * disc_bytes
    pre_down = 2 * total_pair_rounds * disc_bytes
    pre_sec = time.perf_counter() - t0
    preproc_info = {
        "preproc_time_sec": float(pre_sec),
        "preproc_disc_rounds_total": int(total_pair_rounds),
        "preproc_disc_model_bytes": int(disc_bytes),
        "preproc_comm_up_bytes": int(pre_up),
        "preproc_comm_down_bytes": int(pre_down),
        "preproc_comm_mb": float((pre_up + pre_down) / (1024.0 ** 2)),
        "num_coalitions": int(len(coalitions)),
        "coalition_objective": float(best_err),
    }
    return W_coal, coalitions, disc_matrix, preproc_info

# =====================================================================
# 3. FedGWC (Licciardi et al., ICML 2025 — arXiv:2502.03340)
# =====================================================================
# Paper-faithful full-participation notes vs `davedleo/FedGWC/agents/servers.py`:
#   1. `servers.py` sets `alpha_new = |P_t| / |C|`, which equals `1.0` under full participation (violating
#      Paper Eq. 2–3's Robbins–Monro condition `alpha_t in (0, 1)` and zeroing historical memory). Following
#      Paper Appendix F, we use a configurable fractional constant `interaction_alpha in (0, 1)` (default 0.1).
#   2. `servers.py` line 345 transposes the interaction matrix (`W = self._clusters_W.T`), which under full
#      participation (`P_t = C^(n)`) makes all rows identical (`||v_k - v_j|| = 0`). We implement Paper Eq. (4)
#      verbatim using the k-th *row* of P (`v_k^j = P_{k, \{k,j}^c}`), which remains non-degenerate under full
#      participation (measuring `(K_n - 2) * (gamma_k^t - gamma_j^t)^2`).
#   3. `servers.py` sets `max_n_clusters = int(|C| / |P_t|) + 1`, yielding `range(2, 2)` (empty!) under full
#      participation. Following Paper Algorithm 1, we search `n in {2, ..., min(max_clusters, |C| - 1)}`.
#   4. Under epoch-based training across variable-size client shards (`drop_last=False`), clients record their
#      equal-length per-epoch mean empirical loss trajectory `l_k^t in R^E` (`S = local_epochs`).

def train_client_ce_with_loss_trace(
    net: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    optimizer_name: str = "sgd",
    lr: float = 0.01,
    momentum: float = 0.9,
    weight_decay: float = 1e-5,
) -> Tuple[dict, np.ndarray, int]:
    """Standard Cross-Entropy local training additionally returning per-epoch empirical loss trace l_k^t."""
    net.train()
    opt = make_optimizer(
        filter(lambda p: p.requires_grad, net.parameters()),
        optimizer_name=optimizer_name, lr=lr, momentum=momentum, weight_decay=weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    non_blocking = device.type == "cuda"
    steps = 0
    epoch_losses: List[float] = []
    for _ in range(int(epochs)):
        tot_loss = 0.0
        tot_n = 0
        for x, y in loader:
            bs = int(y.shape[0])
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            opt.zero_grad()
            loss = criterion(net(x), y)
            loss.backward()
            opt.step()
            tot_loss += float(loss.detach().item()) * bs
            tot_n += bs
            steps += 1
        epoch_losses.append(tot_loss / max(tot_n, 1))
    state_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return state_cpu, np.asarray(epoch_losses, dtype=np.float64), steps


def init_fedgwc_state(n_users: int) -> Dict[str, Any]:
    return {
        "clusters": [list(range(n_users))],
        "P_mats": [np.zeros((n_users, n_users), dtype=np.float64)],
        "mses": [1.0],
        "gammas": np.zeros(n_users, dtype=np.float64),
        "split_rounds": [],
    }


def _compute_upv_affinity(P_sub: np.ndarray, rbf_beta: float) -> np.ndarray:
    """Exact Paper Eq. (4): W_{kj} = exp(-beta * ||v_k^j - v_j^k||_2^2) on P in [0, 1]."""
    k_n = P_sub.shape[0]
    W_aff = np.ones((k_n, k_n), dtype=np.float64)
    all_idx = np.arange(k_n)
    for i in range(k_n):
        for j in range(i + 1, k_n):
            mask = (all_idx != i) & (all_idx != j)
            diff = P_sub[i, mask] - P_sub[j, mask]
            val = float(np.exp(-float(rbf_beta) * float(np.dot(diff, diff))))
            W_aff[i, j] = W_aff[j, i] = val
    return W_aff

def fedgwc_server_step(
    gwc_state: Dict[str, Any],
    w_locals: Dict[int, dict],
    loss_traces: Dict[int, np.ndarray],
    selected_clients: Sequence[int],
    q_train: np.ndarray,
    round_num: int,
    interaction_alpha: float = 0.1,
    rbf_beta: float = 1.0,
    epsilon: float = 1e-3,
    max_clusters: int = 5,
    min_cluster_size: int = 2,
    aggregation: str = "fedavg",
    seed: int = 42,
) -> Tuple[dict, List[dict], np.ndarray]:
    """Paper-faithful FedGWC (Algorithm 1 & 2, Eqs. 1–4 of Licciardi et al., ICML 2025)."""
    n_users = len(q_train)
    sel_set = set(int(i) for i in selected_clients)
    alpha = float(interaction_alpha)
    agg_mode = str(aggregation).strip().lower()

    next_clusters: List[List[int]] = []
    next_P_mats: List[np.ndarray] = []
    next_mses: List[float] = []
    cluster_models: List[Optional[dict]] = []

    for cl, P_mat, mse_prev in zip(gwc_state["clusters"], gwc_state["P_mats"], gwc_state["mses"]):
        cl_arr = np.asarray(cl, dtype=np.int64)
        active_pos = [pos for pos, cid in enumerate(cl) if cid in sel_set]
        active_cids = [cl[pos] for pos in active_pos]

        agg_model: Optional[dict] = None
        mse_cur = float(mse_prev)
        P_new = P_mat.copy()

        if len(active_cids) > 0:
            L = np.stack([loss_traces[cid] for cid in active_cids], axis=0)
            m_ts = np.mean(L, axis=0, keepdims=True)
            denom_var = max(len(active_cids) - 1, 1)
            var_ts = np.sum((L - m_ts) ** 2, axis=0, keepdims=True) / float(denom_var)
            r_kts = np.exp(-((L - m_ts) ** 2) / (2.0 * (var_ts + 1e-8)))
            omega = np.mean(r_kts, axis=1)

            for loc_idx, cid in enumerate(active_cids):
                gwc_state["gammas"][cid] = (1.0 - alpha) * gwc_state["gammas"][cid] + alpha * float(omega[loc_idx])

            idx_grid = np.ix_(active_pos, active_pos)
            old_block = P_new[idx_grid].copy()
            new_block = (1.0 - alpha) * old_block + alpha * omega[:, None]
            P_new[idx_grid] = new_block
            step_mse = float(np.mean((new_block - old_block) ** 2))
            mse_cur = (1.0 - alpha) * float(mse_prev) + alpha * step_mse

            cl_states = [w_locals[cid] for cid in active_cids]
            if agg_mode == "gaussian_weighted":
                cl_w = [max(float(gwc_state["gammas"][cid]), 1e-12) for cid in active_cids]
            elif agg_mode == "fedavg":
                cl_w = [float(q_train[cid]) for cid in active_cids]
            else:
                raise ValueError(f"Unsupported fedgwc.aggregation '{aggregation}'.")
            agg_model = weighted_average(cl_states, cl_w)

        k_n = len(cl)
        did_split = False
        upper_n = min(int(max_clusters), k_n - 2)
        if mse_cur < float(epsilon) and k_n >= max(4, 2 * int(min_cluster_size)) and upper_n >= 2:
            W_aff = _compute_upv_affinity(P_new, rbf_beta=rbf_beta)
            best_db = float("inf")
            best_labels: Optional[np.ndarray] = None
            for n_cand in range(2, upper_n + 1):
                try:
                    emb = SpectralEmbedding(
                        n_components=n_cand, affinity="precomputed", random_state=int(seed + round_num)
                    ).fit_transform(W_aff)
                    sc = SpectralClustering(
                        n_clusters=n_cand, affinity="precomputed", assign_labels="cluster_qr",
                        random_state=int(seed + round_num),
                    )
                    lbls = sc.fit_predict(W_aff)
                    counts_l = [int(np.sum(lbls == u)) for u in np.unique(lbls)]
                    if len(counts_l) < 2 or min(counts_l) < int(min_cluster_size):
                        continue
                    db = float(davies_bouldin_score(emb, lbls))
                    if db < best_db:
                        best_db = db
                        best_labels = lbls
                except Exception:
                    continue

            if best_labels is not None and best_db < 1.0:
                did_split = True
                gwc_state["split_rounds"].append(int(round_num))
                for u_lbl in sorted(np.unique(best_labels).tolist()):
                    sub_pos = np.where(best_labels == u_lbl)[0]
                    next_clusters.append(cl_arr[sub_pos].tolist())
                    next_P_mats.append(P_new[np.ix_(sub_pos, sub_pos)].copy())
                    next_mses.append(1.0)
                    cluster_models.append(copy.deepcopy(agg_model))

        if not did_split:
            next_clusters.append(cl_arr.tolist())
            next_P_mats.append(P_new)
            next_mses.append(mse_cur)
            cluster_models.append(agg_model)

    gwc_state["clusters"] = next_clusters
    gwc_state["P_mats"] = next_P_mats
    gwc_state["mses"] = next_mses

    w_all_list = [w_locals[cid] for cid in selected_clients]
    q_all_list = [float(q_train[cid]) for cid in selected_clients]
    w_glob = weighted_average(w_all_list, q_all_list)

    pers_states: List[dict] = [copy.deepcopy(w_glob) for _ in range(n_users)]
    for cl, c_mod in zip(next_clusters, cluster_models):
        src = c_mod if c_mod is not None else w_glob
        for cid in cl:
            pers_states[cid] = copy.deepcopy(src)

    w_vec = gwc_state["gammas"] if agg_mode == "gaussian_weighted" else q_train
    W_mat = build_cluster_collab_matrix(next_clusters, w_vec, n_users)
    return w_glob, pers_states, W_mat

# =====================================================================
# 4. CFLGP (Kim, Kim, & de Veciana, ICML 2024)
# =====================================================================

def init_cflgp_state(
    n_users: int,
    init_state: dict,
    param_keys: Sequence[str],
    head_keys: Sequence[str],
    num_clusters: int = 4,
    last_layer_only: bool = True,
    compression_ratio: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(int(seed) + 2024)
    probe_keys = sorted(head_keys) if bool(last_layer_only) else list(param_keys)
    full_probe_dim = int(sum(int(init_state[k].numel()) for k in probe_keys))
    if bool(last_layer_only):
        proj_indices = np.arange(full_probe_dim, dtype=np.int64)
    else:
        proj_dim = max(1, full_probe_dim // max(1, int(compression_ratio)))
        proj_indices = np.sort(rng.choice(full_probe_dim, size=proj_dim, replace=False)).astype(np.int64)

    d_proj = int(proj_indices.size)
    m_cl = int(num_clusters)
    assign = (np.arange(n_users, dtype=np.int64) % m_cl)
    rng.shuffle(assign)
    clusters = [np.where(assign == c)[0].tolist() for c in range(m_cl)]
    cluster_models = [copy.deepcopy(init_state) for _ in range(m_cl)]
    return {
        "num_clusters": m_cl,
        "probe_keys": probe_keys,
        "proj_indices": proj_indices,
        "d_proj": d_proj,
        "G_mat": np.zeros((m_cl * d_proj, n_users), dtype=np.float64),
        "criterion_idx": 0,
        "clusters": clusters,
        "cluster_models": cluster_models,
        "estimated_k": m_cl,
    }


def compute_cflgp_probe_gradients(
    probe_model: nn.Module,
    criterion_state: dict,
    train_loaders: Sequence[DataLoader],
    probe_keys: Sequence[str],
    proj_indices: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Compute 1-minibatch projected gradient vector per client on `criterion_state` (`get_G_matrix`)."""
    n_users = len(train_loaders)
    d_proj = int(proj_indices.size)
    G_block = np.zeros((d_proj, n_users), dtype=np.float64)
    criterion = nn.CrossEntropyLoss()
    non_blocking = device.type == "cuda"

    probe_model.load_state_dict(criterion_state)
    probe_model.train()
    named_map = dict(probe_model.named_parameters())

    for cid, ldr in enumerate(train_loaders):
        probe_model.zero_grad(set_to_none=True)
        xb, yb = next(iter(ldr))
        xb = xb.to(device, non_blocking=non_blocking)
        yb = yb.to(device, non_blocking=non_blocking, dtype=torch.int64)
        loss = criterion(probe_model(xb), yb)
        loss.backward()
        flat_g = np.concatenate([
            (
                named_map[k].grad.detach().cpu().to(torch.float64).reshape(-1).numpy()
                if named_map[k].grad is not None
                else np.zeros(named_map[k].numel(), dtype=np.float64)
            )
            for k in probe_keys
        ])
        G_block[:, cid] = flat_g[proj_indices]

    probe_model.zero_grad(set_to_none=True)
    return G_block

def cflgp_server_step(
    cflgp_state: Dict[str, Any],
    w_locals: Sequence[dict],
    probe_block: Optional[np.ndarray],
    q_train: np.ndarray,
    round_idx: int,
    clustering_period: int = 2,
    unknown_k: bool = False,
    warmup_rounds: int = 10,
    max_clusters: int = 6,
    seed: int = 42,
) -> Tuple[dict, List[dict], np.ndarray, int, int]:
    """Official CFLGP gradient-profile SVD + K-Means + Hungarian cluster matching (`central_unit.py`)."""
    from scipy.optimize import linear_sum_assignment

    n_users = len(w_locals)
    m_cl = int(cflgp_state["num_clusters"])
    d_proj = int(cflgp_state["d_proj"])
    prev_clusters: List[List[int]] = cflgp_state["clusters"]
    aux_up = 0
    aux_down = 0

    if probe_block is not None:
        c_idx = int(cflgp_state["criterion_idx"])
        denom_cycles = max(1, m_cl * max(1, int(clustering_period)))
        beta = 1.0 / float((round_idx + 1) // denom_cycles + 1)
        sl = slice(c_idx * d_proj, (c_idx + 1) * d_proj)
        cflgp_state["G_mat"][sl, :] = cflgp_state["G_mat"][sl, :] * (1.0 - beta) + probe_block * beta

        k_use = int(cflgp_state["estimated_k"])
        if bool(unknown_k) and round_idx >= int(warmup_rounds):
            max_k = min(int(max_clusters), n_users - 1, cflgp_state["G_mat"].shape[0])
            _, _, vh = np.linalg.svd(cflgp_state["G_mat"], full_matrices=False)
            best_sil = -2.0
            best_k = min(k_use, max_k)
            for cand_k in range(2, max_k + 1):
                emb = vh[:cand_k, :].T
                lbls = KMeans(n_clusters=cand_k, init="k-means++", n_init=10, random_state=int(seed + round_idx)).fit_predict(emb)
                if len(np.unique(lbls)) < 2:
                    continue
                sil = float(silhouette_score(emb, lbls))
                if sil > best_sil:
                    best_sil = sil
                    best_k = cand_k
            k_use = best_k
            cflgp_state["estimated_k"] = k_use

        k_eff = min(k_use, m_cl, n_users)
        _, _, vh = np.linalg.svd(cflgp_state["G_mat"], full_matrices=False)
        emb = vh[:k_eff, :].T
        lbls = KMeans(n_clusters=k_eff, init="k-means++", n_init=10, random_state=int(seed + round_idx)).fit_predict(emb)
        raw_clusters = [np.where(lbls == c)[0].tolist() for c in range(k_eff)]
        while len(raw_clusters) < m_cl:
            raw_clusters.append([])

        overlap = np.zeros((m_cl, m_cl), dtype=np.int64)
        for i_old in range(m_cl):
            s_old = set(prev_clusters[i_old])
            for j_new in range(m_cl):
                overlap[i_old, j_new] = len(s_old.intersection(raw_clusters[j_new]))
        row_ind, col_ind = linear_sum_assignment(-overlap)
        matched = [[] for _ in range(m_cl)]
        for r_i, c_j in zip(row_ind, col_ind):
            matched[int(r_i)] = raw_clusters[int(c_j)]
        cflgp_state["clusters"] = matched
        cflgp_state["criterion_idx"] = (c_idx + 1) % m_cl
        aux_up = n_users * d_proj * 4

    w_glob = weighted_average(w_locals, q_train)
    pers_states: List[dict] = [copy.deepcopy(w_glob) for _ in range(n_users)]
    for c_id, cl in enumerate(cflgp_state["clusters"]):
        if len(cl) == 0:
            continue
        cl_states = [w_locals[i] for i in cl]
        cl_w = [float(q_train[i]) for i in cl]
        agg_c = weighted_average(cl_states, cl_w)
        cflgp_state["cluster_models"][c_id] = agg_c
        for i in cl:
            pers_states[i] = copy.deepcopy(agg_c)

    W_mat = build_cluster_collab_matrix(cflgp_state["clusters"], q_train, n_users)
    return w_glob, pers_states, W_mat, int(aux_up), int(aux_down)
