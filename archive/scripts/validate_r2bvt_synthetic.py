"""Stage 0 Synthetic Quadratic Experiment for R2-BVT.

Evaluates steady-state and transient MSE, bias^2, variance, worst-client MSE,
and convergence behavior across:
  - Methods: local_only, fedavg, pfedccg, tca_orig, chi2_ot,
             chi2_ot_scalar_cal, r2_bvt, oracle_ss_rev (direct steady-state MSE opt)
  - Contraction regimes: homogeneous Q vs. heterogeneous Q
  - Population regimes: balanced n_k vs. imbalanced n_k (27x skew)
  - Heterogeneity levels: low, medium, high cluster separation
  - Multiple seeds (default: 5 seeds)

Does not modify any existing FL training code. Saves all configurations,
per-seed results, aggregated summaries, and convergence trajectories to
`results/stage0_synthetic_r2bvt/`.
"""

import json
import os
import sys
import time
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.methods.pfedccg import _proj_symmetric_row_sums
from src.methods.tca import lazy_calibrate, plan_curvature, solve_tca_plan


IMBALANCED_COUNTS_20 = np.array(
    [
        867, 3066, 3762, 4845, 416, 7412, 2127, 802, 2672, 270,
        830, 961, 3456, 948, 1777, 4340, 3864, 1328, 1612, 4645,
    ],
    dtype=np.float64,
)


def project_reversible_polytope(
    K: np.ndarray, rho: np.ndarray, n_iters: int = 50
) -> np.ndarray:
    """Project K onto U_sym(rho) = {K >= 0, K = K^T, K 1 = rho} via Dykstra's algorithm."""
    X = 0.5 * (K + K.T)
    P = np.zeros_like(X)
    Q = np.zeros_like(X)
    for _ in range(n_iters):
        Y = np.maximum(X + P, 0.0)
        P = X + P - Y
        X = _proj_symmetric_row_sums(Y + Q, rho)
        Q = Y + Q - X
    return np.maximum(0.5 * (X + X.T), 0.0)


def K_to_A(K: np.ndarray, rho: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    A = np.maximum(K, 0.0) / np.maximum(rho[:, None], eps)
    row_sums = A.sum(axis=1, keepdims=True)
    return A / np.maximum(row_sums, eps)


def solve_pfedccg_from_S(
    rho: np.ndarray,
    S: np.ndarray,
    alpha: float = 0.4,
    max_iters: int = 2000,
    proj_iters: int = 5,
    tol: float = 1e-10,
    eps: float = 1e-12,
) -> np.ndarray:
    """Exact pFedCCG L2 collaboration solver given similarity matrix S."""
    q = rho / rho.sum()
    K = np.outer(q, q)
    L = 2.0 * np.max(1.0 / q)
    step = 0.49 / L
    inv_q = 1.0 / q
    for _ in range(max_iters):
        K_old = K.copy()
        grad = 2.0 * (inv_q[:, None] * K - float(alpha) * S)
        K = K - step * grad
        for _ in range(proj_iters):
            K = np.maximum(K, 0.0)
            K = _proj_symmetric_row_sums(K, q)
        rel = np.linalg.norm(K - K_old, ord="fro") / (
            np.linalg.norm(K_old, ord="fro") + eps
        )
        if rel < tol:
            break
    for _ in range(20):
        K = np.maximum(K, 0.0)
        K = _proj_symmetric_row_sums(K, q)
    return K_to_A(K, q, eps=eps)


def solve_chi2_ot(
    C: np.ndarray, rho: np.ndarray, gamma: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve min_{K in U_sym(rho)} <C, K> + gamma * sum_{i,j} K_{ij}^2 / (rho_i rho_j)."""
    m = C.shape[0]
    K = cp.Variable((m, m), nonneg=True)
    inv_rho_outer = 1.0 / np.outer(rho, rho)
    obj = cp.sum(cp.multiply(C, K)) + float(gamma) * cp.sum(
        cp.multiply(cp.square(K), inv_rho_outer)
    )
    constraints = [K == K.T, cp.sum(K, axis=1) == rho]
    prob = cp.Problem(cp.Minimize(obj), constraints)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        prob.solve(solver=cp.SCS)
    if K.value is None:
        prob.solve(solver=cp.SCS)
    K_val = np.maximum(0.5 * (K.value + K.value.T), 0.0)
    return K_to_A(K_val, rho), K_val


def solve_r2_bvt(
    A_star: np.ndarray, rho: np.ndarray, q_vec: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve Linear-Resolvent Matching QP over U_sym(rho):
        min_{K in U_sym(rho)} || diag(rho)^{-1} K (I - Q(I - A*)) - A* ||_{rho, F}^2
    """
    m = A_star.shape[0]
    Q = np.diag(q_vec)
    M = np.eye(m) - Q @ (np.eye(m) - A_star)
    K_star = rho[:, None] * A_star
    inv_sqrt_rho = 1.0 / np.sqrt(rho)

    K = cp.Variable((m, m), nonneg=True)
    residual = cp.multiply(inv_sqrt_rho[:, None], K @ M - K_star)
    obj = cp.sum_squares(residual)
    constraints = [K == K.T, cp.sum(K, axis=1) == rho]
    prob = cp.Problem(cp.Minimize(obj), constraints)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        prob.solve(solver=cp.SCS)
    if K.value is None:
        prob.solve(solver=cp.SCS)
    K_val = np.maximum(0.5 * (K.value + K.value.T), 0.0)
    return K_to_A(K_val, rho), K_val


def evaluate_steady_state(
    A: np.ndarray,
    Theta_star: np.ndarray,
    rho: np.ndarray,
    q_vec: np.ndarray,
    sigma_tilde_sq: np.ndarray,
) -> Dict[str, float]:
    """Exact steady-state bias^2, Lyapunov variance, and MSE of feedback recursion."""
    m = A.shape[0]
    Q = np.diag(q_vec)
    AQ = A @ Q
    A_eff = np.linalg.solve(np.eye(m) - AQ, A @ (np.eye(m) - Q))
    bias_mat = A_eff @ Theta_star - Theta_star
    bias2_per_client = np.sum(bias_mat ** 2, axis=1)

    Sigma_tilde = np.diag(sigma_tilde_sq)
    V_inf = solve_discrete_lyapunov(AQ, A @ Sigma_tilde @ A.T)
    var_per_client = np.maximum(np.diag(V_inf), 0.0)

    mse_per_client = bias2_per_client + var_per_client
    rev_err = float(
        np.linalg.norm(rho[:, None] * A - (rho[:, None] * A).T, ord="fro")
    )
    return {
        "total_mse": float(np.sum(rho * mse_per_client)),
        "total_bias2": float(np.sum(rho * bias2_per_client)),
        "total_var": float(np.sum(rho * var_per_client)),
        "unweighted_mse": float(np.mean(mse_per_client)),
        "worst_client_mse": float(np.max(mse_per_client)),
        "diag_min": float(np.min(np.diag(A))),
        "diag_med": float(np.median(np.diag(A))),
        "diag_max": float(np.max(np.diag(A))),
        "reversibility_err": rev_err,
        "A_eff": A_eff,
    }


def evaluate_trajectory(
    A: np.ndarray,
    Theta_star: np.ndarray,
    rho: np.ndarray,
    q_vec: np.ndarray,
    sigma_tilde_sq: np.ndarray,
    max_rounds: int = 200,
    record_rounds: Tuple[int, ...] = (0, 1, 2, 5, 10, 20, 50, 100, 200),
) -> Tuple[Dict[int, float], int]:
    """Exact transient MSE trajectory starting from bar_Theta^{(0)} = 0."""
    m, d = Theta_star.shape
    Q = np.diag(q_vec)
    AQ = A @ Q
    A_I_minus_Q_Theta = A @ ((1.0 - q_vec)[:, None] * Theta_star)
    A_Sigma_AT = A @ np.diag(sigma_tilde_sq) @ A.T

    ss_mse = evaluate_steady_state(
        A, Theta_star, rho, q_vec, sigma_tilde_sq
    )["total_mse"]

    M = np.zeros((m, d), dtype=np.float64)
    V = np.zeros((m, m), dtype=np.float64)

    traj: Dict[int, float] = {}
    rounds_to_1pct = max_rounds
    reached = False

    for t in range(max_rounds + 1):
        bias2_t = np.sum((M - Theta_star) ** 2, axis=1)
        var_t = np.maximum(np.diag(V), 0.0)
        mse_t = float(np.sum(rho * (bias2_t + var_t)))
        if t in record_rounds:
            traj[t] = mse_t
        if not reached and abs(mse_t - ss_mse) <= 0.01 * max(ss_mse, 1e-12):
            rounds_to_1pct = t
            reached = True
        if t < max_rounds:
            M = AQ @ M + A_I_minus_Q_Theta
            V = AQ @ V @ AQ.T + A_Sigma_AT

    return traj, rounds_to_1pct


def steady_state_mse_and_grad_K(
    K: np.ndarray,
    Theta_star: np.ndarray,
    rho: np.ndarray,
    q_vec: np.ndarray,
    sigma_tilde_sq: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Exact analytical objective and gradient of steady-state rho-weighted MSE w.r.t. K."""
    m = K.shape[0]
    inv_rho = 1.0 / rho
    A = inv_rho[:, None] * K
    Q = np.diag(q_vec)
    AQ = A @ Q
    I_minus_AQ = np.eye(m) - AQ
    Theta_q = (1.0 - q_vec)[:, None] * Theta_star

    M = np.linalg.solve(I_minus_AQ, A @ Theta_q)
    E = M - Theta_star
    bias_loss = float(np.sum(rho[:, None] * (E ** 2)))

    P_b = np.linalg.solve(I_minus_AQ.T, 2.0 * rho[:, None] * E)
    grad_A_bias = P_b @ (q_vec[:, None] * M + Theta_q).T

    Sigma_tilde = np.diag(sigma_tilde_sq)
    V = solve_discrete_lyapunov(AQ, A @ Sigma_tilde @ A.T)
    var_loss = float(np.sum(rho * np.diag(V)))

    P_v = solve_discrete_lyapunov(AQ.T, np.diag(rho))
    grad_A_var = 2.0 * P_v @ (AQ @ V @ Q + A @ Sigma_tilde)

    grad_K = inv_rho[:, None] * (grad_A_bias + grad_A_var)
    grad_K = 0.5 * (grad_K + grad_K.T)
    return bias_loss + var_loss, grad_K


def optimize_oracle_steady_state_reversible(
    K_init: np.ndarray,
    Theta_star: np.ndarray,
    rho: np.ndarray,
    q_vec: np.ndarray,
    sigma_tilde_sq: np.ndarray,
    max_iters: int = 400,
) -> np.ndarray:
    """Direct projected-gradient + backtracking line search minimizing exact
    steady-state rho-weighted MSE over U_sym(rho)."""
    K = project_reversible_polytope(K_init.copy(), rho, n_iters=60)
    loss, grad = steady_state_mse_and_grad_K(
        K, Theta_star, rho, q_vec, sigma_tilde_sq
    )
    step = 0.05
    for _ in range(max_iters):
        if float(np.linalg.norm(grad, ord="fro")) < 1e-10:
            break
        improved = False
        cur_step = step
        for _ in range(20):
            K_cand = project_reversible_polytope(K - cur_step * grad, rho, n_iters=40)
            diff = K_cand - K
            if float(np.linalg.norm(diff, ord="fro")) < 1e-12:
                break
            cand_loss, cand_grad = steady_state_mse_and_grad_K(
                K_cand, Theta_star, rho, q_vec, sigma_tilde_sq
            )
            if cand_loss <= loss - 1e-4 * float(np.sum(grad * (-diff))):
                K, loss, grad = K_cand, cand_loss, cand_grad
                step = min(cur_step * 1.25, 1.0)
                improved = True
                break
            cur_step *= 0.5
        if not improved:
            break
    return K_to_A(K, rho)


def generate_instance(
    m: int,
    d: int,
    num_clusters: int,
    pop_regime: str,
    q_regime: str,
    het_regime: str,
    sigma_sq: float,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)

    if pop_regime == "balanced":
        n = np.full(m, 2500.0, dtype=np.float64)
    elif pop_regime == "imbalanced":
        n = IMBALANCED_COUNTS_20.copy()
        rng.shuffle(n)
    else:
        raise ValueError(f"Unknown pop_regime: {pop_regime}")

    rho = n / n.sum()

    if q_regime == "homogeneous":
        q_vec = np.full(m, 0.70, dtype=np.float64)
    elif q_regime == "heterogeneous":
        if pop_regime == "imbalanced":
            log_ratio = np.log(n.max() / n) / max(np.log(n.max() / n.min()), 1e-12)
            q_vec = 0.25 + 0.67 * log_ratio
        else:
            q_vec = np.linspace(0.25, 0.92, m)
            rng.shuffle(q_vec)
    else:
        raise ValueError(f"Unknown q_regime: {q_regime}")

    het_params = {
        "low": (0.15, 0.05),
        "medium": (1.00, 0.15),
        "high": (3.00, 0.20),
    }
    sep, jitter = het_params[het_regime]

    centers = rng.normal(size=(num_clusters, d))
    centers = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    centers = centers * (sep / np.sqrt(2.0))

    cluster_ids = np.arange(m) % num_clusters
    rng.shuffle(cluster_ids)
    Theta_star = centers[cluster_ids] + rng.normal(scale=jitter / np.sqrt(d), size=(m, d))

    diff = Theta_star[:, None, :] - Theta_star[None, :, :]
    C = np.sum(diff ** 2, axis=-1)
    D = np.sqrt(np.maximum(C, 0.0))

    sigma_stat_sq = sigma_sq / n
    sigma_tilde_sq = (1.0 - q_vec ** 2) * sigma_stat_sq

    return {
        "n": n,
        "rho": rho,
        "q_vec": q_vec,
        "Theta_star": Theta_star,
        "C": C,
        "D": D,
        "sigma_sq": sigma_sq,
        "sigma_stat_sq": sigma_stat_sq,
        "sigma_tilde_sq": sigma_tilde_sq,
    }


def run_scenario_instance(config: dict, pop_regime: str, q_regime: str, het_regime: str, seed: int):
    inst = generate_instance(
        m=config["m"], d=config["d"], num_clusters=config["num_clusters"],
        pop_regime=pop_regime, q_regime=q_regime, het_regime=het_regime,
        sigma_sq=config["sigma_sq"], seed=seed,
    )
    n, rho, q_vec = inst["n"], inst["rho"], inst["q_vec"]
    Theta_star, C, D = inst["Theta_star"], inst["C"], inst["D"]
    sigma_sq, sigma_stat_sq, sigma_tilde_sq = inst["sigma_sq"], inst["sigma_stat_sq"], inst["sigma_tilde_sq"]
    m = config["m"]
    gamma = sigma_sq / float(n.sum())

    A_local = np.eye(m, dtype=np.float64)
    A_fedavg = np.tile(rho[None, :], (m, 1))

    off_C = C[np.triu_indices(m, k=1)]
    med_C = float(np.median(off_C[off_C > 1e-12])) if np.any(off_C > 1e-12) else 1.0
    S_oracle = np.exp(-C / max(med_C, 1e-12))
    np.fill_diagonal(S_oracle, 1.0)
    A_pfedccg = solve_pfedccg_from_S(rho, S_oracle, alpha=config["pfedccg_alpha"])

    A_tca_orig = solve_tca_plan(C, v=sigma_stat_sq, rho=rho, marginal="hard")
    A_chi2, K_chi2 = solve_chi2_ot(C, rho, gamma)

    curv_chi2 = plan_curvature(A_chi2, D)
    A_scalar_cal, _, _ = lazy_calibrate(
        A_chi2, median_q=float(np.median(q_vec)), kappa_target="auto", D=D, curv_stats=curv_chi2,
    )
    A_r2bvt, K_r2bvt = solve_r2_bvt(A_chi2, rho, q_vec)

    ss_chi2 = evaluate_steady_state(A_chi2, Theta_star, rho, q_vec, sigma_tilde_sq)["total_mse"]
    ss_r2 = evaluate_steady_state(A_r2bvt, Theta_star, rho, q_vec, sigma_tilde_sq)["total_mse"]
    K_start = K_r2bvt if ss_r2 <= ss_chi2 else K_chi2
    A_oracle = optimize_oracle_steady_state_reversible(K_start, Theta_star, rho, q_vec, sigma_tilde_sq)

    methods = {
        "local_only": A_local, "fedavg": A_fedavg, "pfedccg": A_pfedccg, "tca_orig": A_tca_orig,
        "chi2_ot": A_chi2, "chi2_ot_scalar_cal": A_scalar_cal, "r2_bvt": A_r2bvt, "oracle_ss_rev": A_oracle,
    }
    rows, traj_rows = [], []
    for mname, A_mat in methods.items():
        ss = evaluate_steady_state(A_mat, Theta_star, rho, q_vec, sigma_tilde_sq)
        traj, r_1pct = evaluate_trajectory(
            A_mat, Theta_star, rho, q_vec, sigma_tilde_sq,
            max_rounds=config["max_rounds"], record_rounds=tuple(config["record_rounds"]),
        )
        res_err = float(np.sqrt(np.sum(rho[:, None] * ((ss["A_eff"] - A_chi2) ** 2))))
        rows.append({
            "pop_regime": pop_regime, "q_regime": q_regime, "het_regime": het_regime,
            "seed": seed, "method": mname, "total_mse": ss["total_mse"],
            "total_bias2": ss["total_bias2"], "total_var": ss["total_var"],
            "unweighted_mse": ss["unweighted_mse"], "worst_client_mse": ss["worst_client_mse"],
            "rounds_to_1pct": r_1pct, "diag_min": ss["diag_min"], "diag_med": ss["diag_med"],
            "diag_max": ss["diag_max"], "reversibility_err": ss["reversibility_err"],
            "resolvent_err_vs_chi2": res_err,
        })
        for r_num, r_mse in traj.items():
            traj_rows.append({
                "pop_regime": pop_regime, "q_regime": q_regime, "het_regime": het_regime,
                "seed": seed, "method": mname, "round": r_num, "mse": r_mse,
            })
    return rows, traj_rows




def main():
    t0 = time.perf_counter()
    out_dir = os.path.join("results", "stage0_synthetic_r2bvt")
    os.makedirs(out_dir, exist_ok=True)

    config = {
        "m": 20, "d": 16, "num_clusters": 4, "sigma_sq": 2500.0,
        "seeds": [42, 43, 44, 45, 46],
        "pop_regimes": ["balanced", "imbalanced"],
        "q_regimes": ["homogeneous", "heterogeneous"],
        "het_regimes": ["low", "medium", "high"],
        "pfedccg_alpha": 0.4,
        "max_rounds": 200,
        "record_rounds": [0, 1, 2, 5, 10, 20, 50, 100, 200],
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    all_rows, all_traj = [], []
    for pop_regime in config["pop_regimes"]:
        for q_regime in config["q_regimes"]:
            for het_regime in config["het_regimes"]:
                for seed in config["seeds"]:
                    r_list, t_list = run_scenario_instance(
                        config, pop_regime, q_regime, het_regime, seed
                    )
                    all_rows.extend(r_list)
                    all_traj.extend(t_list)

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(out_dir, "per_seed_results.csv"), index=False)
    pd.DataFrame(all_traj).to_csv(
        os.path.join(out_dir, "convergence_trajectories.csv"), index=False
    )

    agg = df.groupby(["pop_regime", "q_regime", "het_regime", "method"], as_index=False).agg(
        total_mse_mean=("total_mse", "mean"),
        total_mse_std=("total_mse", "std"),
        bias2_mean=("total_bias2", "mean"),
        var_mean=("total_var", "mean"),
        worst_mse_mean=("worst_client_mse", "mean"),
        rounds_1pct_mean=("rounds_to_1pct", "mean"),
        diag_min_mean=("diag_min", "mean"),
        diag_max_mean=("diag_max", "mean"),
        resolvent_err_mean=("resolvent_err_vs_chi2", "mean"),
    )
    agg.to_csv(os.path.join(out_dir, "summary_by_scenario.csv"), index=False)

    overall = df.groupby("method", as_index=False).agg(
        total_mse_mean=("total_mse", "mean"),
        bias2_mean=("total_bias2", "mean"),
        var_mean=("total_var", "mean"),
        worst_mse_mean=("worst_client_mse", "mean"),
        rounds_1pct_mean=("rounds_to_1pct", "mean"),
    ).sort_values("total_mse_mean")
    overall.to_csv(os.path.join(out_dir, "summary_overall.csv"), index=False)

    elapsed = time.perf_counter() - t0
    print(f"Stage 0 completed in {elapsed:.2f}s. Saved to {out_dir}")
    print("\n=== OVERALL MEAN ACROSS ALL 12 SCENARIOS x 5 SEEDS (60 RUNS) ===")
    print(overall.to_string(index=False))

    col_order = [
        "oracle_ss_rev", "r2_bvt", "chi2_ot_scalar_cal", "chi2_ot",
        "pfedccg", "tca_orig", "fedavg", "local_only",
    ]
    for metric_name in ["total_mse_mean", "bias2_mean", "var_mean", "worst_mse_mean", "rounds_1pct_mean"]:
        print(f"\n=== SCENARIO BREAKDOWN ({metric_name}) ===")
        piv = agg.pivot_table(
            index=["pop_regime", "q_regime", "het_regime"],
            columns="method",
            values=metric_name,
        )
        print(piv[col_order].round(4).to_string())


if __name__ == "__main__":
    main()
