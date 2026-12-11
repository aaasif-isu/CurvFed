"""CPU-only unit tests for Degree-Preserving Adaptive Collaboration (DPAC)."""

import os
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from scripts.run_dpac_faithful_benchmark import _capture_rng_state, _restore_rng_state
from src.methods.dpac import (
    compute_innovation_affinity,
    compute_matrix_spectral_stats,
    dpac_adapt_matrix,
    verify_laplacian_bounds,
)
from src.methods.pfedccg import optimize_W_l2, pfedccg_alpha_schedule


def _make_reversible_matrix(F_off_upper: np.ndarray, diag_F: np.ndarray):
    """Build an exact reversible Markov matrix W0 with stationary q = (F0 1)."""
    F0 = F_off_upper + F_off_upper.T + np.diag(diag_F)
    q = F0.sum(axis=1)
    q = q / q.sum()
    F0 = F0 / F0.sum()
    W0 = F0 / q[:, None]
    return W0, q


def _assert_all_invariants(tc: unittest.TestCase, W: np.ndarray, W0: np.ndarray, q: np.ndarray, S: np.ndarray, tol: float = 1e-11):
    q = q / q.sum()
    F0 = q[:, None] * W0
    F = q[:, None] * W
    E0 = F0.copy(); np.fill_diagonal(E0, 0.0)
    E = F.copy(); np.fill_diagonal(E, 0.0)
    supp = E0 > 0.0

    # 1. Nonnegativity
    tc.assertGreaterEqual(float(W.min()), -tol)
    # 2. Row-stochasticity
    tc.assertLessEqual(float(np.max(np.abs(W.sum(axis=1) - 1.0))), tol)
    # 3. Stationarity
    tc.assertLessEqual(float(np.max(np.abs(q @ W - q))), tol)
    # 4. Reversibility
    tc.assertLessEqual(float(np.max(np.abs(F - F.T))), tol)
    # 5. Self-weights preserved
    tc.assertLessEqual(float(np.max(np.abs(np.diag(W) - np.diag(W0)))), tol)
    # 6. Total off-diagonal collaboration preserved
    tc.assertLessEqual(float(np.max(np.abs(E.sum(axis=1) - E0.sum(axis=1)))), tol)
    # 7. Support preserved (no new edges outside supp(E0))
    if np.any(~supp):
        tc.assertLessEqual(float(np.max(np.abs(E[~supp]))), tol)
    # 8. Relative edge-flow bounds [0.5, 1.5]
    if np.any(supp):
        ratios = F[supp] / F0[supp]
        tc.assertGreaterEqual(float(ratios.min()), 0.5 - tol)
        tc.assertLessEqual(float(ratios.max()), 1.5 + tol)
    # 9. Weighted innovation alignment non-decreasing
    iu, ju = np.triu_indices(W.shape[0], k=1)
    align0 = float(np.sum(F0[iu, ju] * S[iu, ju]))
    align1 = float(np.sum(F[iu, ju] * S[iu, ju]))
    tc.assertGreaterEqual(align1, align0 - tol)
    # 10. Reversible Laplacian PSD bounds: 0.5 L(W0) <= L(W) <= 1.5 L(W0)
    lap = verify_laplacian_bounds(W, W0, q)
    tc.assertGreaterEqual(lap["lower_bound_min_eig"], -tol)
    tc.assertGreaterEqual(lap["upper_bound_min_eig"], -tol)


class TestDPAC(unittest.TestCase):
    def test_exact_4x4_reference_example(self):
        W0 = np.array([
            [0.4, 0.3, 0.2, 0.1],
            [0.3, 0.4, 0.1, 0.2],
            [0.2, 0.1, 0.4, 0.3],
            [0.1, 0.2, 0.3, 0.4],
        ], dtype=np.float64)
        S = np.array([
            [1, 0, 0, 1],
            [0, 1, 1, 0],
            [0, 1, 1, 0],
            [1, 0, 0, 1],
        ], dtype=np.float64)
        q = np.full(4, 0.25, dtype=np.float64)
        W_exp = np.array([
            [0.40, 0.27, 0.18, 0.15],
            [0.27, 0.40, 0.15, 0.18],
            [0.18, 0.15, 0.40, 0.27],
            [0.15, 0.18, 0.27, 0.40],
        ], dtype=np.float64)

        W, info = dpac_adapt_matrix(W0, q, S)
        self.assertLess(float(np.max(np.abs(W - W_exp))), 1e-14)
        self.assertAlmostEqual(info["eta"], 0.6, places=12)
        self.assertGreater(info["align_obj_gain"], 0.0)
        _assert_all_invariants(self, W, W0, q, S)

    def test_nonuniform_q_nontrivial_redistribution(self):
        rng = np.random.default_rng(123)
        n = 10
        U = rng.uniform(0.05, 1.0, size=(n, n))
        F_up = np.triu(U, k=1)
        diag_F = rng.uniform(0.2, 1.5, size=n)
        W0, q = _make_reversible_matrix(F_up, diag_F)
        # Ensure genuinely nonuniform q
        self.assertGreater(float(q.max() / q.min()), 1.2)
        X = rng.standard_normal((n, 32))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        S = X @ X.T

        W, info = dpac_adapt_matrix(W0, q, S)
        self.assertGreater(info["rel_frob_dev"], 1e-3)
        self.assertGreater(info["align_obj_gain"], 0.0)
        _assert_all_invariants(self, W, W0, q, S)

    def test_zero_innovations_and_partial_zero(self):
        n = 5
        F_up = np.triu(np.ones((n, n)) * 0.1, k=1)
        W0, q = _make_reversible_matrix(F_up, np.full(n, 0.4))

        # All-zero innovations -> S = 0 -> W == W0
        prev = [{"w": torch.ones(16)} for _ in range(n)]
        loc = [{"w": torch.ones(16)} for _ in range(n)]
        S_zero, aff = compute_innovation_affinity(prev, loc, ["w"])
        self.assertEqual(aff["num_zero_innov"], n)
        self.assertEqual(float(np.max(np.abs(S_zero))), 0.0)
        W, info = dpac_adapt_matrix(W0, q, S_zero)
        self.assertLess(float(np.max(np.abs(W - W0))), 1e-14)
        _assert_all_invariants(self, W, W0, q, S_zero)

        # Partial zero innovation (client 0 has zero delta)
        rng = np.random.default_rng(7)
        loc2 = [{"w": torch.ones(16)} if i == 0 else {"w": torch.ones(16) + torch.from_numpy(rng.standard_normal(16).astype(np.float32))} for i in range(n)]
        S_part, aff2 = compute_innovation_affinity(prev, loc2, ["w"])
        self.assertEqual(aff2["num_zero_innov"], 1)
        self.assertEqual(float(np.max(np.abs(S_part[0, :]))), 0.0)
        W2, _ = dpac_adapt_matrix(W0, q, S_part)
        _assert_all_invariants(self, W2, W0, q, S_part)

    def test_constant_affinity_no_change(self):
        rng = np.random.default_rng(11)
        n = 8
        F_up = np.triu(rng.uniform(0.05, 0.5, size=(n, n)), k=1)
        W0, q = _make_reversible_matrix(F_up, rng.uniform(0.2, 0.8, size=n))
        S_const = np.full((n, n), 0.37, dtype=np.float64)
        np.fill_diagonal(S_const, 1.0)
        W, info = dpac_adapt_matrix(W0, q, S_const)
        self.assertLess(float(np.max(np.abs(W - W0))), 1e-13)
        self.assertLess(info["h_max"], 1e-13)
        _assert_all_invariants(self, W, W0, q, S_const)

    def test_sparse_support_and_singular_bipartite_plus_isolated(self):
        # 4-cycle (bipartite -> singular signless Laplacian M!) + 1 isolated node (node 4)
        # Edges: (0,1), (1,2), (2,3), (3,0) -> bipartite ({0,2}, {1,3}) has 1D cycle redistribution!
        F_up = np.zeros((5, 5), dtype=np.float64)
        F_up[0, 1] = 0.12
        F_up[1, 2] = 0.08
        F_up[2, 3] = 0.10
        F_up[0, 3] = 0.15
        diag_F = np.array([0.3, 0.25, 0.35, 0.2, 0.5], dtype=np.float64)
        W0, q = _make_reversible_matrix(F_up, diag_F)

        S = np.eye(5, dtype=np.float64)
        S[0, 1] = S[1, 0] = 0.9
        S[2, 3] = S[3, 2] = 0.8
        S[1, 2] = S[2, 1] = -0.4
        S[0, 3] = S[3, 0] = -0.3

        W, info = dpac_adapt_matrix(W0, q, S)
        # M has rank 3 < 5 (1 bipartite null vector + 1 isolated node)
        self.assertEqual(info["M_rank"], 3)
        self.assertLess(info["linear_system_res_inf"], 1e-12)
        self.assertGreater(info["rel_frob_dev"], 1e-2)
        self.assertAlmostEqual(float(W[4, 4]), 1.0, places=12)
        _assert_all_invariants(self, W, W0, q, S)

    def test_acyclic_tree_no_nontrivial_redistribution_possible(self):
        # On a tree (acyclic graph), B d = 0 => d = 0 uniquely!
        F_up = np.zeros((5, 5), dtype=np.float64)
        F_up[0, 1] = 0.10
        F_up[1, 2] = 0.15
        F_up[1, 3] = 0.12
        F_up[3, 4] = 0.08
        W0, q = _make_reversible_matrix(F_up, np.array([0.3, 0.4, 0.25, 0.35, 0.2]))

        rng = np.random.default_rng(99)
        X = rng.standard_normal((5, 16))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        S = X @ X.T

        W, info = dpac_adapt_matrix(W0, q, S)
        self.assertLess(float(np.max(np.abs(W - W0))), 1e-13)
        self.assertLess(info["h_max"], 1e-13)
        _assert_all_invariants(self, W, W0, q, S)

    def test_chunked_affinity_matches_exact_cosine(self):
        rng = np.random.default_rng(5)
        n = 6
        prev = [{"a": torch.from_numpy(rng.standard_normal((12, 10)).astype(np.float32)),
                 "b": torch.from_numpy(rng.standard_normal(50).astype(np.float32))} for _ in range(n)]
        loc = [{"a": prev[i]["a"] + torch.from_numpy(rng.standard_normal((12, 10)).astype(np.float32)),
                "b": prev[i]["b"] + torch.from_numpy(rng.standard_normal(50).astype(np.float32))} for i in range(n)]
        S_chunked, _ = compute_innovation_affinity(prev, loc, ["a", "b"], chunk_size=17)

        vecs = np.stack([
            np.concatenate([(loc[i]["a"] - prev[i]["a"]).numpy().ravel(),
                            (loc[i]["b"] - prev[i]["b"]).numpy().ravel()]).astype(np.float64)
            for i in range(n)
        ])
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        S_ref = vecs @ vecs.T
        self.assertLess(float(np.max(np.abs(S_chunked - S_ref))), 1e-12)

    def test_pfedccg_reference_compatibility(self):
        rng = np.random.default_rng(42)
        n, k = 10, 5
        q = rng.uniform(0.5, 1.5, size=n); q /= q.sum()
        d = rng.dirichlet(np.full(k, 0.3), size=n)
        alpha_t = pfedccg_alpha_schedule(5)
        W0 = optimize_W_l2(q, d, alpha_t)
        X = rng.standard_normal((n, 32)); X /= np.linalg.norm(X, axis=1, keepdims=True)
        S = X @ X.T
        W, info = dpac_adapt_matrix(W0, q, S)
        st0 = compute_matrix_spectral_stats(W0, q)
        st = compute_matrix_spectral_stats(W, q)
        self.assertLess(info["row_stochasticity_res"], 1e-12)
        self.assertLess(info["max_self_weight_dev"], 1e-12)
        self.assertGreaterEqual(info["min_rel_edge_ratio"], 0.5 - 1e-12)
        self.assertLessEqual(info["max_rel_edge_ratio"], 1.5 + 1e-12)
        self.assertGreaterEqual(info["align_obj_gain"], -1e-12)
        self.assertGreater(st["spectral_gap"], 0.0)
        self.assertAlmostEqual(st["self_med"], st0["self_med"], places=12)

    def test_rng_checkpoint_restore_determinism(self):
        dev = torch.device("cpu")
        torch.manual_seed(123)
        np.random.seed(123)
        state = _capture_rng_state(dev)
        a1 = (np.random.rand(5).tolist(), torch.randn(5).tolist())
        with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
            torch.save({"rng_state": state}, tmp.name)
            loaded = torch.load(tmp.name, map_location="cpu", weights_only=False)
        _restore_rng_state(loaded["rng_state"], dev)
        a2 = (np.random.rand(5).tolist(), torch.randn(5).tolist())
        self.assertEqual(a1, a2)


if __name__ == "__main__":
    unittest.main()

