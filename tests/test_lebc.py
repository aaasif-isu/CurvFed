"""CPU-only unit and integration tests for LEBC-LF and LEBC-CW."""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

import scripts.run_lebc_faithful_benchmark as lebc_runner
from src.methods.lebc import (
    compute_block_eb_stats,
    compute_classwise_shrinkage_matrix,
    group_param_keys_by_block,
    lebc_aggregate_models,
)
from src.models.resnet_cifar_gn import build_pfedccg_resnet10_gn


class TestLEBC(unittest.TestCase):
    def test_resnet_block_grouping(self):
        net = build_pfedccg_resnet10_gn(num_classes=10)
        pkeys = [n for n, p in net.named_parameters() if p.requires_grad]
        blocks = group_param_keys_by_block(pkeys)
        self.assertEqual(
            list(blocks.keys()),
            ["base.conv1", "base.n0", "base.layer1", "base.layer2", "base.layer3", "base.layer4", "classifier"],
        )
        self.assertEqual(sum(len(v) for v in blocks.values()), len(pkeys))

    def test_round1_init_and_zero_innovations(self):
        n = 4
        q = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
        pkeys = ["base.layer1.w", "classifier.weight", "classifier.bias"]
        prev = [
            {"base.layer1.w": torch.zeros(8), "classifier.weight": torch.zeros(3, 4), "classifier.bias": torch.zeros(3)}
            for _ in range(n)
        ]
        # Zero innovations at round 1 and round 2
        loc_zero = [
            {"base.layer1.w": torch.zeros(8), "classifier.weight": torch.zeros(3, 4), "classifier.bias": torch.zeros(3)}
            for _ in range(n)
        ]
        c1, v1, st1, _ = compute_block_eb_stats(prev, loc_zero, pkeys, q, prev_centered_innov=None)
        for b in ("base.layer1", "classifier"):
            self.assertEqual(st1[b]["persistence_rho"], 0.0)
            self.assertEqual(st1[b]["shrinkage_gamma"], 1.0)
            self.assertEqual(st1[b]["num_zero_innov"], n)

        _, _, st2, _ = compute_block_eb_stats(prev, loc_zero, pkeys, q, prev_centered_innov=c1, prev_vtot=v1)
        for b in ("base.layer1", "classifier"):
            self.assertEqual(st2[b]["persistence_rho"], 0.0)
            self.assertEqual(st2[b]["shrinkage_gamma"], 1.0)

    def test_cross_round_persistence_exact_and_boundaries(self):
        n = 4
        q = np.full(n, 0.25, dtype=np.float64)
        pkeys = ["base.layer1.w", "classifier.weight", "classifier.bias"]
        rng = np.random.default_rng(7)

        # Round 1 innovations: u_cls (persistent), e_body (transient)
        u_cls = torch.from_numpy(rng.standard_normal((n, 3, 4)).astype(np.float32))
        e_body1 = torch.from_numpy(rng.standard_normal((n, 16)).astype(np.float32))
        prev1 = [
            {"base.layer1.w": torch.zeros(16), "classifier.weight": torch.zeros(3, 4), "classifier.bias": torch.zeros(3)}
            for _ in range(n)
        ]
        loc1 = [
            {"base.layer1.w": e_body1[i].clone(), "classifier.weight": u_cls[i].clone(), "classifier.bias": torch.zeros(3)}
            for i in range(n)
        ]
        c1, v1, st1, _ = compute_block_eb_stats(prev1, loc1, pkeys, q, prev_centered_innov=None)
        self.assertEqual(st1["classifier"]["shrinkage_gamma"], 1.0)

        # Round 2: classifier repeats EXACT same centered innovation -> rho=1, gamma=0;
        # base.layer1 reverses sign -> raw_corr=-1 -> clipped rho=0, gamma=1.
        loc2 = [
            {"base.layer1.w": -e_body1[i].clone(), "classifier.weight": 2.0 * u_cls[i].clone(), "classifier.bias": torch.zeros(3)}
            for i in range(n)
        ]
        _, _, st2, _ = compute_block_eb_stats(prev1, loc2, pkeys, q, prev_centered_innov=c1, prev_vtot=v1)
        self.assertAlmostEqual(st2["classifier"]["persistence_rho"], 1.0, places=6)
        self.assertAlmostEqual(st2["classifier"]["shrinkage_gamma"], 0.0, places=6)
        self.assertAlmostEqual(st2["base.layer1"]["raw_corr"], -1.0, places=6)
        self.assertEqual(st2["base.layer1"]["persistence_rho"], 0.0)
        self.assertEqual(st2["base.layer1"]["shrinkage_gamma"], 1.0)

    def test_classwise_shrinkage_boundaries_and_absent_classes(self):
        # Class 2 is globally absent (N_2 = 0); client 0 is absent on class 1
        counts = np.array([
            [100, 0, 0],
            [10, 50, 0],
            [0, 50, 0],
        ], dtype=np.float64)

        # gamma_cls = 1.0 -> all 1.0
        P1, g1 = compute_classwise_shrinkage_matrix(counts, gamma_cls=1.0)
        self.assertTrue(np.allclose(g1, 1.0))
        self.assertAlmostEqual(float(P1[0, 0]), 100.0 / 110.0, places=12)
        self.assertEqual(float(P1[:, 2].sum()), 0.0)

        # gamma_cls = 0.0 -> 0.0 on active classes, 1.0 on absent classes
        _, g0 = compute_classwise_shrinkage_matrix(counts, gamma_cls=0.0)
        self.assertEqual(float(g0[0, 0]), 0.0)
        self.assertEqual(float(g0[0, 1]), 1.0)
        self.assertEqual(float(g0[2, 0]), 1.0)
        self.assertTrue(np.allclose(g0[:, 2], 1.0))

        # Interior gamma_cls = 0.5 -> r_cls = 1.0; specialist (100) shrinks less than minority (10)
        _, gm = compute_classwise_shrinkage_matrix(counts, gamma_cls=0.5)
        self.assertLess(float(gm[0, 0]), float(gm[1, 0]))
        self.assertEqual(float(gm[2, 0]), 1.0)
        self.assertTrue(np.allclose(gm[:, 2], 1.0))

    def test_lebc_cw_aggregation_absent_class_fallback_and_local_bias(self):
        n = 3
        q = np.array([0.2, 0.3, 0.5], dtype=np.float64)
        pkeys = ["base.conv1.weight", "classifier.weight", "classifier.bias"]
        counts = np.array([[100, 0, 0], [0, 80, 0], [20, 20, 0]], dtype=np.int64)

        prev = [
            {"base.conv1.weight": torch.zeros(4), "classifier.weight": torch.zeros(3, 2), "classifier.bias": torch.zeros(3)}
            for _ in range(n)
        ]
        loc = [
            {
                "base.conv1.weight": torch.full((4,), float(i + 1)),
                "classifier.weight": torch.full((3, 2), float(i + 1)),
                "classifier.bias": torch.full((3,), float(10 * (i + 1))),
            }
            for i in range(n)
        ]
        # Round 1: gamma=1.0 -> global class-wise mean on weight rows, local bias retained
        glob, pers, _, _, _, meta = lebc_aggregate_models(
            prev, loc, pkeys, q, mode="lebc_cw", class_counts=counts, prev_centered_innov=None
        )
        self.assertEqual(meta["cw_num_global_absent_classes"], 1)
        # Class 0 weighted by [100/120, 0, 20/120] on values [1, 2, 3] => 160/120 = 4/3
        self.assertAlmostEqual(float(glob["classifier.weight"][0, 0]), 160.0 / 120.0, places=5)
        # Class 2 globally absent -> fallback to q-weighted mean: 0.2*1 + 0.3*2 + 0.5*3 = 2.3
        self.assertAlmostEqual(float(glob["classifier.weight"][2, 0]), 2.3, places=5)
        # Local bias retained per client
        for i in range(n):
            self.assertAlmostEqual(float(pers[i]["classifier.bias"][0]), float(10 * (i + 1)), places=5)

    def test_end_to_end_checkpoint_resume_both_methods(self):
        class TinyResNet(nn.Module):
            def __init__(self, num_classes=4):
                super().__init__()
                self.base = nn.Module()
                self.base.layer1 = nn.Linear(3 * 32 * 32, 16)
                self.classifier = nn.Linear(16, num_classes)
            def forward(self, x):
                return self.classifier(torch.relu(self.base.layer1(torch.flatten(x, 1))))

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

        for method in ("lebc_lf", "lebc_cw"):
            with tempfile.TemporaryDirectory() as td:
                d_full = os.path.join(td, "full")
                d_split = os.path.join(td, "split")
                with patch.object(lebc_runner, "CIFAR10", FakeCIFAR), patch.object(lebc_runner, "build_pfedccg_resnet10_gn", TinyResNet):
                    lebc_runner.run_lebc_experiment(cfg_tiny, method, d_full, stop_at_round=3, save_ckpt_rounds={3})
                    lebc_runner.run_lebc_experiment(cfg_tiny, method, d_split, stop_at_round=2, save_ckpt_rounds={2, 3})
                    ckpt2 = os.path.join(d_split, "checkpoints", "checkpoint_round_002.pt")
                    self.assertTrue(os.path.exists(ckpt2))
                    lebc_runner.run_lebc_experiment(cfg_tiny, method, d_split, stop_at_round=3, resume_from=ckpt2, save_ckpt_rounds={2, 3})

                df_full = pd.read_csv(os.path.join(d_full, "round_metrics.csv"))
                df_res = pd.read_csv(os.path.join(d_split, "round_metrics.csv"))
                bf_full = pd.read_csv(os.path.join(d_full, "block_metrics.csv"))
                bf_res = pd.read_csv(os.path.join(d_split, "block_metrics.csv"))
                # Round 1 must have gamma = 1.0 (documented first-round init)
                self.assertEqual(float(df_res.loc[0, "pw_shrinkage_gamma"]), 1.0)
                for col in ("pre_agg_pers_mean", "post_agg_pers_mean", "pw_persistence_rho", "pw_shrinkage_gamma", "cls_shrinkage_gamma", "cum_comm_mb"):
                    self.assertTrue(np.allclose(df_full[col].to_numpy(), df_res[col].to_numpy(), atol=1e-12), f"{method} mismatch in {col}")
                self.assertTrue(np.allclose(bf_full["shrinkage_gamma"].to_numpy(), bf_res["shrinkage_gamma"].to_numpy(), atol=1e-12))


if __name__ == "__main__":
    unittest.main()

