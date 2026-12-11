"""Projected Collaboration Descent (PCD) for Dynamic Personalized Federated Learning.

Workflow per round t:
  1. Client i trains locally -> theta_i(t), retains theta_i(t).
  2. Client i computes private validation gradient g_i(t) = grad F_i^val(theta_i(t))
     and compresses it via shared-seed CountSketch: z_i(t) = Phi_t g_i(t) in R^k.
  3. Client i uploads (theta_i(t), z_i(t)) (0 extra round-trips, negligible aux uplink).
  4. Server estimates directional derivatives c_hat_ij = <z_i(t), Phi_t(theta_j(t) - theta_i(t))>
     and forms exact peer displacement Gram G_i^(d) from centered Gram M_c.
  5. Server solves the scale-invariant Euclidean cone projection QP:
        u_i* = argmin_{u >= 0, u_i = 0} <c_hat_i^proj, u> + 0.5 u^T G_i^(d) u
     and normalizes w_i* = u_i* / sum(u_i*) in Delta_{n-2} (when sum(u_i*) > 0),
     sending one peer-mixture model phi_i(t) = sum_{j != i} w_ij* theta_j(t) to client i.
  6. Client i performs exact 1D golden-section line search over alpha in [0, 1] (with 0, 1
     checked) on private validation loss F_i^val((1 - alpha) theta_i(t) + alpha phi_i(t)),
     guaranteeing F_i^val(bar_theta_i(t)) <= F_i^val(theta_i(t)).
"""

import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def countsketch_project_matrix(
    X: torch.Tensor,
    proj_dim: int,
    round_seed: int,
    chunk_size: int = 262144,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Memory-efficient chunked CountSketch X (N, d) -> Z (N, k) with E[Phi^T Phi] = I_d."""
    n, d = X.shape
    Z = torch.zeros((n, proj_dim), dtype=torch.float32, device=device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(round_seed) * 1000003 + int(proj_dim) * 9176 + 17)

    for start in range(0, d, chunk_size):
        end = min(start + chunk_size, d)
        c_len = end - start
        buckets = torch.randint(0, proj_dim, (c_len,), generator=gen, dtype=torch.int64)
        signs = (torch.randint(0, 2, (c_len,), generator=gen, dtype=torch.int8) * 2 - 1).to(
            torch.float32
        )
        X_chunk = X[:, start:end].to(device=device, dtype=torch.float32)
        signed_chunk = X_chunk * signs.to(device=device).unsqueeze(0)
        Z.index_add_(1, buckets.to(device=device), signed_chunk)

    return Z.cpu()


def compute_centered_gram(
    Theta: torch.Tensor,
    chunk_size: int = 262144,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, float]:
    """Compute exact centered Gram M_c = (Theta - mean)(Theta - mean)^T in float64."""
    t0 = time.perf_counter()
    n, d = Theta.shape
    M = torch.zeros((n, n), dtype=torch.float64, device=device)
    for start in range(0, d, chunk_size):
        end = min(start + chunk_size, d)
        X = Theta[:, start:end].to(device=device, dtype=torch.float64)
        X = X - X.mean(dim=0, keepdim=True)
        M += X @ X.T
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    M_np = M.cpu().numpy()
    M_np = 0.5 * (M_np + M_np.T)
    return M_np, (time.perf_counter() - t0) * 1000.0


def solve_nnqp_fista(
    c: np.ndarray,
    Q: np.ndarray,
    max_iters: int = 3000,
    tol: float = 1e-8,
    null_rel_tol: float = 1e-10,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Solve min_{u >= 0} <c_proj, u> + 0.5 u^T Q u via scale-normalized FISTA with restart.

    Projects c onto the positive eigenspace of Q (eigvals > null_rel_tol * eig_max)
    to eliminate floating-point nullspace leakage and guarantee strict boundedness.
    Scale-normalizes Q and c so eig_max(Q_norm)=1 and ||c_norm||_inf=1 (leaves u/||u||_1 invariant).
    """
    m = c.shape[0]
    if np.min(c) >= 0.0:
        return np.zeros(m, dtype=np.float64), {
            "iters": 0.0, "kkt_res": 0.0, "converged": 1.0, "rank": float(m),
        }

    eigvals, eigvecs = np.linalg.eigh(Q)
    eig_max = float(eigvals[-1])
    if eig_max <= 1e-15:
        return np.zeros(m, dtype=np.float64), {
            "iters": 0.0, "kkt_res": 0.0, "converged": 1.0, "rank": 0.0,
        }

    pos_mask = eigvals > (null_rel_tol * eig_max)
    V_pos = eigvecs[:, pos_mask]
    eig_pos = eigvals[pos_mask] / eig_max
    c_proj = V_pos @ (V_pos.T @ c)
    if np.min(c_proj) >= 0.0:
        return np.zeros(m, dtype=np.float64), {
            "iters": 0.0, "kkt_res": 0.0, "converged": 1.0, "rank": float(np.sum(pos_mask)),
        }
    c_scale = float(np.max(np.abs(c_proj)))
    c_norm = c_proj / max(c_scale, 1e-15)
    Q_norm = (V_pos * eig_pos[None, :]) @ V_pos.T
    Q_norm = 0.5 * (Q_norm + Q_norm.T)

    u = np.zeros(m, dtype=np.float64)
    y = np.zeros(m, dtype=np.float64)
    tk = 1.0
    iters = 0
    kkt = float("inf")

    for it in range(1, max_iters + 1):
        iters = it
        grad_y = Q_norm @ y + c_norm
        u_new = np.maximum(y - grad_y, 0.0)
        if float(np.dot(y - u_new, u_new - u)) > 0.0:
            tk = 1.0
            y = u_new.copy()
        else:
            tk_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
            y = u_new + ((tk - 1.0) / tk_next) * (u_new - u)
            tk = tk_next
        u = u_new

        if it % 10 == 0 or it == max_iters:
            grad_u = Q_norm @ u + c_norm
            kkt = float(np.max(np.abs(np.minimum(u, grad_u))))
            if kkt <= tol:
                break

    return u, {
        "iters": float(iters),
        "kkt_res": kkt,
        "converged": float(kkt <= tol),
        "rank": float(np.sum(pos_mask)),
    }


def solve_pcd_peer_weights(
    C_hat: np.ndarray,
    M_c: np.ndarray,
    max_iters: int = 3000,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Compute server-side PCD peer-mixture matrix W (W_ii=0, sum_{j!=i} W_ij in {0, 1}).

    Returns:
      W: (N, N) peer-mixture weights (row i is all zeros if no descent direction exists).
      has_dir: (N,) bool mask indicating whether a valid descent peer mixture was found.
      stats: solver convergence and timing diagnostics.
    """
    t0 = time.perf_counter()
    n = C_hat.shape[0]
    W = np.zeros((n, n), dtype=np.float64)
    has_dir = np.zeros(n, dtype=bool)
    iters_list, kkt_list, conv_list = [], [], []

    for i in range(n):
        peers = np.array([j for j in range(n) if j != i], dtype=int)
        c_i = C_hat[i, peers].astype(np.float64)
        M_pp = M_c[np.ix_(peers, peers)]
        m_ip = M_c[i, peers]
        Q_i = M_pp - m_ip[None, :] - m_ip[:, None] + M_c[i, i]
        Q_i = 0.5 * (Q_i + Q_i.T)

        u_star, info = solve_nnqp_fista(c_i, Q_i, max_iters=max_iters, tol=tol)
        iters_list.append(info["iters"])
        kkt_list.append(info["kkt_res"])
        conv_list.append(info["converged"])

        u_sum = float(np.sum(u_star))
        if u_sum > 1e-15:
            w_peers = u_star / u_sum
            if float(np.dot(c_i, w_peers)) < 0.0:
                W[i, peers] = w_peers
                has_dir[i] = True

    solve_ms = (time.perf_counter() - t0) * 1000.0
    stats = {
        "qp_solve_ms": solve_ms,
        "qp_iters_mean": float(np.mean(iters_list)),
        "qp_iters_max": float(np.max(iters_list)),
        "qp_kkt_max": float(np.max(kkt_list)),
        "qp_all_converged": float(np.all(np.array(conv_list) == 1.0)),
        "no_descent_peer_rate": float(1.0 - np.mean(has_dir)),
    }
    return W, has_dir, stats


def eval_flat_val_loss(
    model: nn.Module,
    flat_params: torch.Tensor,
    param_meta: List[Tuple[str, torch.Size, int]],
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    offset = 0
    param_dict = dict(model.named_parameters())
    with torch.no_grad():
        for name, shape, numel in param_meta:
            p = param_dict[name]
            p.copy_(flat_params[offset : offset + numel].view(shape).to(device=p.device, dtype=p.dtype))
            offset += numel

    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    non_blocking = device.type == "cuda"
    total_loss = 0.0
    total_n = 0
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            total_loss += float(criterion(model(x), y).item())
            total_n += int(y.size(0))
    return total_loss / max(total_n, 1)


def line_search_alpha_golden(
    model: nn.Module,
    theta_local: torch.Tensor,
    phi_peer: torch.Tensor,
    base_val_loss: float,
    param_meta: List[Tuple[str, torch.Size, int]],
    val_loader: DataLoader,
    device: torch.device,
    n_golden_iters: int = 10,
) -> Tuple[float, float]:
    """1D golden-section line search over alpha in [0, 1] with endpoints {0, 1} checked.

    Guarantees best_loss <= base_val_loss deterministically because alpha=0 is always included.
    """
    theta_d = theta_local.to(device=device, dtype=torch.float32)
    phi_d = phi_peer.to(device=device, dtype=torch.float32)

    best_alpha = 0.0
    best_loss = float(base_val_loss)

    def _eval(alpha: float) -> float:
        nonlocal best_alpha, best_loss
        cand = (1.0 - alpha) * theta_d + alpha * phi_d
        val = eval_flat_val_loss(model, cand, param_meta, val_loader, device)
        if val < best_loss:
            best_loss = val
            best_alpha = float(alpha)
        return val

    _eval(1.0)

    invphi = (np.sqrt(5.0) - 1.0) / 2.0
    invphi2 = (3.0 - np.sqrt(5.0)) / 2.0
    a, b = 0.0, 1.0
    h = b - a
    c = a + invphi2 * h
    d = a + invphi * h
    fc = _eval(c)
    fd = _eval(d)

    for _ in range(max(n_golden_iters - 2, 0)):
        if fc < fd:
            b = d
            d = c
            fd = fc
            h = invphi * h
            c = a + invphi2 * h
            fc = _eval(c)
        else:
            a = c
            c = d
            fc = fd
            h = invphi * h
            d = a + invphi * h
            fd = _eval(d)

    return best_alpha, best_loss

