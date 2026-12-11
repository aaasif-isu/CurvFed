"""CPU-only unit tests for Spectrally Controlled Dynamic Collaboration (SCDC)."""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linprog
from torch import nn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

import scripts.run_scdc_faithful_benchmark as scdc_runner
from src.methods.scdc import (
    compute_innovation_affinity,
    scdc_build_matrix,
    scdc_spectral_bounds,
    solve_scdc_coefficients,
    symmetric_matrix_balance,
    validate_scdc_config,
)


def _assert_scdc_invariants(
    tc: unittest.TestCase,
    W: np.ndarray,
    q: np.ndarray,
    ell: float,
    u: float,
    tol: float = 1e-9,
):
    q = q / np.sum(q)
    n = q.size
    F = q[:, None] * W

    # 1. Nonnegativity & row-stochasticity
    tc.assertGreaterEqual(float(W.min()), -tol)
    tc.assertLessEqual(float(np.max(np.abs(W.sum(axis=1) - 1.0))), tol)
    # 2. Prescribed stationary distribution
    tc.assertLessEqual(float(np.max(np.abs(q @ W - q))), tol)
    # 3. Detailed balance / reversibility
    tc.assertLessEqual(float(np.max(np.abs(F - F.T))), tol)
    # 4. Both spectral bounds on normalized Laplacian L(W) = I - Q^{1/2} W Q^{-1/2}
    if n > 1:
        sq = np.sqrt(q)
        P = (sq[:, None] * W) / sq[None, :]
        L = np.eye(n, dtype=np.float64) - 0.5 * (P + P.T)
        eigs = np.linalg.eigvalsh(L)
        tc.assertLessEqual(abs(float(eigs[0])), tol)
        tc.assertGreaterEqual(float(eigs[1]), ell - tol)
        tc.assertLessEqual(float(eigs[-1]), u + tol)


def _solve_lp_reference(m: float, M: float, ell: float, u: float):
    # Maximize a  <=>  minimize -a over a, b >= 0
    # s.t. -m*a - b <= -ell,  M*a + b <= u,  a + b <= 1
    res = linprog(
        c=[-1.0, 0.0],
        A_ub=[[-m, -1.0], [M, 1.0], [1.0, 1.0]],
        b_ub=[-ell, u, 1.0],
        bounds=[(0.0, None), (0.0, None)],
        method="highs",
    )
    assert res.success, f"LP failed: {res.message}"
    return float(res.x[0]), float(res.x[1])


class TestSCDC(unittest.TestCase):
    def test_4_client_self_clustering_exact(self):
        S = np.array([
            [1, 1, -1, -1],
            [1, 1, -1, -1],
            [-1, -1, 1, 1],
            [-1, -1, 1, 1],
        ], dtype=np.float64)
        q = np.full(4, 0.25, dtype=np.float64)
        W_exp = np.array([
            [0.475, 0.375, 0.075, 0.075],
            [0.375, 0.475, 0.075, 0.075],
            [0.075, 0.075, 0.475, 0.375],
            [0.075, 0.075, 0.375, 0.475],
        ], dtype=np.float64)

        W, A, info = scdc_build_matrix(
            S, q, round_idx=0, total_rounds=50,
            temperature=0.5, gap_start=0.30, gap_end=0.20,
            upper_start=0.90, upper_end=0.75,
        )
        # Verify matrix match
        self.assertLess(float(np.max(np.abs(W - W_exp))), 1e-10)
        # Verify cross-cluster flow per client increases from ~1.8% to 15%
        cross_uncontrolled = float(A[0, 2] + A[0, 3])
        cross_controlled = float(W[0, 2] + W[0, 3])
        self.assertAlmostEqual(cross_uncontrolled, 0.01798621, places=5)
        self.assertAlmostEqual(cross_controlled, 0.15, places=10)
        # Verify cross-cluster Cheeger bound: sum_{i in C, j not in C} q_i W_ij >= ell_t q(C)(1-q(C))
        C = [0, 1]
        notC = [2, 3]
        qC = float(np.sum(q[C]))
        flow = float(np.sum(q[C, None] * W[np.ix_(C, notC)]))
        self.assertGreaterEqual(flow, info["ell_t"] * qC * (1.0 - qC) - 1e-12)
        _assert_scdc_invariants(self, W, q, info["ell_t"], info["u_t"])

    def test_closed_form_matches_linprog(self):
        rng = np.random.default_rng(7)
        test_cases = [
            (0.0, 0.0, 0.30, 0.90),
            (0.0, 1.0, 0.30, 0.90),
            (0.5, 0.5, 0.30, 0.90),
            (0.036, 1.0, 0.30, 0.90),
            (0.9999999999, 1.0, 0.25, 0.80),
            (1.0, 1.0, 0.20, 0.75),
            (0.20, 0.75, 0.20, 0.75),
        ]
        for _ in range(100):
            m = float(rng.uniform(0.0, 1.0))
            M = float(rng.uniform(m, 1.5))
            ell = float(rng.uniform(0.05, 0.45))
            u = float(rng.uniform(max(ell + 0.05, 0.5), 1.0))
            test_cases.append((m, M, ell, u))

        for m, M, ell, u in test_cases:
            a, b, c = solve_scdc_coefficients(m, M, ell, u)
            a_lp, _ = _solve_lp_reference(m, M, ell, u)
            self.assertAlmostEqual(a, a_lp, places=8)
            self.assertGreaterEqual(a, -1e-12)
            self.assertGreaterEqual(b, -1e-12)
            self.assertGreaterEqual(c, -1e-12)
            self.assertAlmostEqual(a + b + c, 1.0, places=12)
            self.assertGreaterEqual(a * m + b, ell - 1e-9)
            self.assertLessEqual(a * M + b, u + 1e-9)

    def test_zero_and_identical_innovations(self):
        n = 6
        q = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 5.0], dtype=np.float64)
        q /= q.sum()

        prev = [{"w": torch.ones(20)} for _ in range(n)]
        loc_zero = [{"w": torch.ones(20)} for _ in range(n)]
        S_zero, _ = compute_innovation_affinity(prev, loc_zero, ["w"])
        W_z, _, info_z = scdc_build_matrix(S_zero, q, round_idx=0, total_rounds=50)
        _assert_scdc_invariants(self, W_z, q, info_z["ell_t"], info_z["u_t"])

        delta = torch.arange(20, dtype=torch.float32) + 1.0
        loc_id = [{"w": torch.ones(20) + delta} for _ in range(n)]
        S_id, _ = compute_innovation_affinity(prev, loc_id, ["w"])
        W_id, _, info_id = scdc_build_matrix(S_id, q, round_idx=25, total_rounds=50)
        _assert_scdc_invariants(self, W_id, q, info_id["ell_t"], info_id["u_t"])

        rng = np.random.default_rng(13)
        loc_part = [
            {"w": torch.ones(20)} if i == 0 else {"w": torch.ones(20) + torch.from_numpy(rng.standard_normal(20).astype(np.float32))}
            for i in range(n)
        ]
        S_part, _ = compute_innovation_affinity(prev, loc_part, ["w"])
        W_p, _, info_p = scdc_build_matrix(S_part, q, round_idx=49, total_rounds=50)
        _assert_scdc_invariants(self, W_p, q, info_p["ell_t"], info_p["u_t"])

    def test_nearly_degenerate_spectra_and_horizon_1(self):
        n = 8
        q = np.linspace(0.5, 2.0, n)
        q /= q.sum()
        S_near = np.full((n, n), 1.0 - 1e-10, dtype=np.float64)
        np.fill_diagonal(S_near, 1.0)
        W, _, info = scdc_build_matrix(S_near, q, round_idx=0, total_rounds=1)
        self.assertEqual(info["progress_p_t"], 0.0)
        _assert_scdc_invariants(self, W, q, info["ell_t"], info["u_t"])

        ell, u, p = scdc_spectral_bounds(0, 1, 0.30, 0.20, 0.90, 0.75)
        self.assertEqual((ell, u, p), (0.30, 0.90, 0.0))

    def test_randomized_cosine_grams_nonuniform_q_and_cross_cluster_bound(self):
        rng = np.random.default_rng(2026)
        for n in (5, 12, 30, 50):
            for _ in range(5):
                q = rng.lognormal(mean=0.0, sigma=0.6, size=n)
                q /= q.sum()
                dim = 32
                centers = rng.standard_normal((3, dim))
                assign = rng.integers(0, 3, size=n)
                X = centers[assign] + 0.15 * rng.standard_normal((n, dim))
                X /= np.linalg.norm(X, axis=1, keepdims=True)
                S = np.clip(X @ X.T, -1.0, 1.0)
                r_idx = int(rng.integers(0, 50))
                W, _, info = scdc_build_matrix(S, q, round_idx=r_idx, total_rounds=50)
                _assert_scdc_invariants(self, W, q, info["ell_t"], info["u_t"])

                C = np.where(assign == 0)[0]
                notC = np.where(assign != 0)[0]
                if C.size > 0 and notC.size > 0:
                    qC = float(np.sum(q[C]))
                    flow = float(np.sum(q[C, None] * W[np.ix_(C, notC)]))
                    self.assertGreaterEqual(flow, info["ell_t"] * qC * (1.0 - qC) - 1e-10)


    def test_config_validation_and_unconverged_balance_raises(self):
        q = np.array([0.5, 0.5])
        with self.assertRaises(ValueError):
            validate_scdc_config(q, temperature=0.0)
        with self.assertRaises(ValueError):
            validate_scdc_config(np.array([0.5, -0.1]))
        with self.assertRaises(ValueError):
            validate_scdc_config(q, gap_start=0.95, upper_start=0.90)
        K_coupled = np.array([[1.0, 0.8, 0.01], [0.8, 1.0, 0.7], [0.01, 0.7, 1.0]], dtype=np.float64)
        q_skew = np.array([0.8, 0.15, 0.05], dtype=np.float64)
        with self.assertRaises(RuntimeError):
            symmetric_matrix_balance(K_coupled, q_skew, tol=1e-12, max_iter=1)

    def test_end_to_end_checkpoint_resume_consistency(self):
        class TinyNet(nn.Module):
            def __init__(self, num_classes=4):
                super().__init__()
                self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, num_classes))
            def forward(self, x):
                return self.net(x)

        class FakeCIFAR:
            def __init__(self, root, train=True, download=True):
                rng_d = np.random.default_rng(0 if train else 1)
                n_s = 120 if train else 40
                self.data = rng_d.integers(0, 256, size=(n_s, 32, 32, 3), dtype=np.uint8)
                self.targets = rng_d.integers(0, 4, size=n_s).tolist()

        cfg_tiny = {
            "dataset": "cifar10", "data_root": "unused", "model": "tiny",
            "num_classes": 4, "num_users": 4, "beta": 0.5, "train_val_ratio": 0.8,
            "seed": 42, "comm_rounds": 50, "local_epochs": 1, "batch_size": 16,
            "lr": 0.01, "momentum": 0.9, "weight_decay": 1e-5, "eval_every": 1,
            "device": "cpu", "num_threads": 2,
        }
        with tempfile.TemporaryDirectory() as td:
            d_full = os.path.join(td, "full")
            d_split = os.path.join(td, "split")
            with patch.object(scdc_runner, "CIFAR10", FakeCIFAR), patch.object(scdc_runner, "build_pfedccg_resnet10_gn", TinyNet):
                scdc_runner.run_scdc_experiment(cfg_tiny, d_full, stop_at_round=2, save_ckpt_rounds={2})
                scdc_runner.run_scdc_experiment(cfg_tiny, d_split, stop_at_round=1, save_ckpt_rounds={1, 2})
                ckpt1 = os.path.join(d_split, "checkpoints", "checkpoint_round_001.pt")
                self.assertTrue(os.path.exists(ckpt1))
                scdc_runner.run_scdc_experiment(cfg_tiny, d_split, stop_at_round=2, resume_from=ckpt1, save_ckpt_rounds={1, 2})

            df_full = pd.read_csv(os.path.join(d_full, "round_metrics.csv"))
            df_res = pd.read_csv(os.path.join(d_split, "round_metrics.csv"))
            self.assertAlmostEqual(float(df_res.loc[1, "progress_p_t"]), 1.0 / 49.0, places=12)
            for col in ("pre_agg_pers_mean", "post_agg_pers_mean", "coef_a", "coef_b", "coef_c", "controlled_spectral_gap", "cum_comm_mb"):
                self.assertTrue(np.allclose(df_full[col].to_numpy(), df_res[col].to_numpy(), atol=1e-12), f"Mismatch in {col}")


if __name__ == "__main__":
    unittest.main()

