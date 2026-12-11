"""CPU-only unit and integration tests for Prior-Decoupled pFedCCG variants."""

import copy
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

import scripts.run_pd_pfedccg_faithful_benchmark as pd_runner
from src.methods.gcdc import balanced_softmax_loss, prepare_balanced_softmax_buffers
from src.methods.pd_pfedccg import (
    aggregate_pd_models,
    build_class_support_weights,
    collapse_pd_model,
    compute_laplace_log_prior,
    make_zero_residual_head,
    train_client_balanced_epochs,
    train_client_pd_res_epochs,
)
from src.models.resnet_cifar_gn import build_pfedccg_resnet10_gn


class TestPDPFedCCG(unittest.TestCase):
    def test_laplace_log_prior_numerical_correctness(self):
        counts = np.array([50, 0, 10, 0], dtype=np.int64)
        lp = compute_laplace_log_prior(counts, epsilon=0.1, tau=1.0)
        expected_p = (counts + 0.1) / (60.0 + 0.4)
        self.assertTrue(np.all(np.isfinite(lp)))
        self.assertTrue(np.allclose(lp, np.log(expected_p), atol=1e-12))

        lp_tau = compute_laplace_log_prior(counts, epsilon=0.1, tau=0.5)
        self.assertTrue(np.allclose(lp_tau, 0.5 * lp, atol=1e-12))

        with self.assertRaises(ValueError):
            compute_laplace_log_prior(np.zeros(4), epsilon=0.1, tau=1.0)
        with self.assertRaises(ValueError):
            compute_laplace_log_prior(counts, epsilon=0.0, tau=1.0)

    def test_exact_collapse_equivalence(self):
        net = build_pfedccg_resnet10_gn(num_classes=10).eval()
        res = make_zero_residual_head(net.classifier.in_features, 10).eval()
        with torch.no_grad():
            res.weight.copy_(torch.randn_like(res.weight) * 0.1)
            res.bias.copy_(torch.randn_like(res.bias) * 0.1)

        counts = np.array([30, 0, 5, 0, 12, 0, 0, 20, 1, 0], dtype=np.int64)
        lp = compute_laplace_log_prior(counts, epsilon=0.1, tau=1.0)
        lp_t = torch.from_numpy(lp.astype(np.float32))
        x = torch.randn(6, 3, 32, 32)

        with torch.no_grad():
            z_ref_no_res = net(x) + lp_t.unsqueeze(0)
        st_no_res = collapse_pd_model(net.state_dict(), lp, res_state=None)
        net_c1 = build_pfedccg_resnet10_gn(num_classes=10).eval()
        net_c1.load_state_dict(st_no_res)
        with torch.no_grad():
            z_c1 = net_c1(x)
        self.assertLess(float((z_c1 - z_ref_no_res).abs().max().item()), 1e-5)

        with torch.no_grad():
            feat = net.base(x)
            z_ref_res = net.classifier(feat) + res(feat) + lp_t.unsqueeze(0)
        st_res = collapse_pd_model(net.state_dict(), lp, res_state=res.state_dict())
        net_c2 = build_pfedccg_resnet10_gn(num_classes=10).eval()
        net_c2.load_state_dict(st_res)
        with torch.no_grad():
            z_c2 = net_c2(x)
        self.assertLess(float((z_c2 - z_ref_res).abs().max().item()), 1e-5)

    def test_gradient_isolation_and_balanced_step_parity(self):
        dev = torch.device("cpu")
        net = build_pfedccg_resnet10_gn(num_classes=4)
        res = make_zero_residual_head(net.classifier.in_features, 4)
        counts = np.array([12, 0, 6, 0], dtype=np.int64)
        lp = torch.from_numpy(compute_laplace_log_prior(counts, epsilon=0.1, tau=1.0).astype(np.float32))
        x = torch.randn(4, 3, 32, 32)
        y = torch.tensor([0, 2, 0, 2], dtype=torch.long)

        net.zero_grad(); res.zero_grad()
        feat = net.base(x)
        z_bal = net.classifier(feat)
        z_cal = z_bal.detach() + res(feat.detach()) + lp.unsqueeze(0)
        F.cross_entropy(z_cal, y).backward()
        for p in net.parameters():
            self.assertIsNone(p.grad)
        self.assertIsNotNone(res.weight.grad)
        self.assertGreater(float(res.weight.grad.abs().max().item()), 0.0)

        net.zero_grad(); res.zero_grad()
        active, log_c, lmap = prepare_balanced_softmax_buffers(counts, dev)
        feat = net.base(x)
        z_bal = net.classifier(feat)
        balanced_softmax_loss(z_bal, y, active, log_c, lmap).backward()
        self.assertIsNone(res.weight.grad)
        self.assertIsNone(res.bias.grad)
        for absent_cls in (1, 3):
            self.assertEqual(float(net.classifier.weight.grad[absent_cls].abs().max().item()), 0.0)
            self.assertEqual(float(net.classifier.bias.grad[absent_cls].abs().item()), 0.0)

        ds = TensorDataset(torch.randn(16, 3, 32, 32), torch.tensor([0, 2] * 8, dtype=torch.long))
        loader_a = DataLoader(ds, batch_size=8, shuffle=False)
        loader_b = DataLoader(ds, batch_size=8, shuffle=False)
        net_a = copy.deepcopy(net)
        net_b = copy.deepcopy(net)
        res_b = make_zero_residual_head(net_b.classifier.in_features, 4)

        w_a, s_a = train_client_balanced_epochs(net_a, loader_a, counts, dev, 2, 0.01, 0.9, 1e-5)
        w_b, _, s_b = train_client_pd_res_epochs(
            net_b, res_b, loader_b, counts, dev, 2, 0.01, 0.9, 1e-5, epsilon=0.1, tau=1.0
        )
        self.assertEqual(s_a, s_b)
        for k in w_a:
            max_diff = float((w_a[k].float() - w_b[k].float()).abs().max().item())
            self.assertLess(max_diff, 1e-7, f"Gradient leak into {k}: max_diff={max_diff}")


    def test_class_support_masking_and_aggregation(self):
        counts = np.array([
            [10, 0, 0],
            [5, 8, 0],
            [0, 0, 0],
        ], dtype=np.int64)
        W = np.array([
            [0.5, 0.3, 0.2],
            [0.2, 0.6, 0.2],
            [0.1, 0.4, 0.5],
        ], dtype=np.float64)
        W_cs = build_class_support_weights(W, counts)
        self.assertEqual(W_cs.shape, (3, 3, 3))

        for c in range(3):
            self.assertTrue(np.allclose(W_cs[c].sum(axis=1), 1.0, atol=1e-12))

        self.assertTrue(np.allclose(W_cs[0, :, 2], 0.0, atol=1e-12))
        self.assertAlmostEqual(W_cs[0, 0, 0], 0.5 / 0.8, places=12)
        self.assertAlmostEqual(W_cs[0, 0, 1], 0.3 / 0.8, places=12)
        self.assertTrue(np.allclose(W_cs[1, :, 1], 1.0, atol=1e-12))
        self.assertTrue(np.allclose(W_cs[1, :, 0], 0.0, atol=1e-12))
        self.assertTrue(np.allclose(W_cs[2], W, atol=1e-12))

        w_locals = [
            {
                "base.weight": torch.full((2, 2), float(i + 1)),
                "classifier.weight": torch.tensor([
                    [float(i + 1), float(i + 1)],
                    [float(10 * (i + 1)), float(10 * (i + 1))],
                    [float(100 * (i + 1)), float(100 * (i + 1))],
                ]),
                "classifier.bias": torch.tensor([float(i + 1), float(10 * (i + 1)), float(100 * (i + 1))]),
            }
            for i in range(3)
        ]
        q = np.array([0.4, 0.4, 0.2])
        g_no, p_no = aggregate_pd_models(w_locals, W, q, class_support_head=False)
        g_cs, p_cs = aggregate_pd_models(w_locals, W, q, train_cls_counts=counts, class_support_head=True)

        for k in g_no:
            self.assertTrue(torch.allclose(g_no[k], g_cs[k], atol=1e-6))
        for i in range(3):
            self.assertTrue(torch.allclose(p_no[i]["base.weight"], p_cs[i]["base.weight"], atol=1e-6))
            self.assertAlmostEqual(float(p_cs[i]["classifier.bias"][1]), 20.0, places=5)
            self.assertAlmostEqual(float(p_cs[i]["classifier.bias"][2]), float(p_no[i]["classifier.bias"][2]), places=5)

    def test_error_decomposition_identity(self):
        class ConstModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))
            def forward(self, x):
                out = torch.zeros(x.shape[0], 3)
                out[: x.shape[0] // 2, 1] = 10.0
                out[x.shape[0] // 2 :, 0] = 10.0
                return out

        m = ConstModel()
        ds = TensorDataset(torch.zeros(12, 2), torch.tensor([0, 0, 0, 0, 2, 2, 0, 0, 2, 2, 2, 2]))
        loader = DataLoader(ds, batch_size=12, shuffle=False)
        dist = np.array([0.6, 0.0, 0.4])
        present_mask = np.array([True, False, True])
        pers, _, ea, ep = pd_runner.evaluate_distribution_weighted_with_errors(
            m, loader, dist, present_mask, torch.device("cpu"), num_classes=3
        )
        self.assertAlmostEqual(pers + ea + ep, 100.0, places=9)
        self.assertGreater(ea, 0.0)
        self.assertGreater(ep, 0.0)



    def test_end_to_end_three_variants_checkpoint_resume_and_comm(self):
        class TinyResNet(nn.Module):
            def __init__(self, num_classes=4):
                super().__init__()
                self.base = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 16), nn.ReLU())
                self.classifier = nn.Linear(16, num_classes)
            def forward(self, x):
                return self.classifier(self.base(x))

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
            "pfedccg": {"alpha_base": 0.2, "alpha_amp": 0.2, "tau0": 25.0, "tau_scale": 7.0,
                        "max_iters": 500, "proj_iters": 5, "tol": 1e-10},
        }

        r1_pre = {}
        with tempfile.TemporaryDirectory() as td:
            for method in ("pd_pfedccg", "pd_pfedccg_cs", "pd_pfedccg_res"):
                d_full = os.path.join(td, f"{method}_full")
                d_split = os.path.join(td, f"{method}_split")
                with patch.object(pd_runner, "CIFAR10", FakeCIFAR), patch.object(pd_runner, "build_pfedccg_resnet10_gn", TinyResNet):
                    pd_runner.run_pd_pfedccg_experiment(
                        cfg_tiny, method, d_full, epsilon=0.1, tau=1.0, stop_at_round=2, save_ckpt_rounds={2}
                    )
                    pd_runner.run_pd_pfedccg_experiment(
                        cfg_tiny, method, d_split, epsilon=0.1, tau=1.0, stop_at_round=1, save_ckpt_rounds={1, 2}
                    )
                    ckpt1 = os.path.join(d_split, "checkpoints", "checkpoint_round_001.pt")
                    self.assertTrue(os.path.exists(ckpt1))
                    pd_runner.run_pd_pfedccg_experiment(
                        cfg_tiny, method, d_split, epsilon=0.1, tau=1.0, stop_at_round=2,
                        resume_from=ckpt1, save_ckpt_rounds={1, 2}
                    )

                df_full = pd.read_csv(os.path.join(d_full, "round_metrics.csv"))
                df_res = pd.read_csv(os.path.join(d_split, "round_metrics.csv"))
                r1_pre[method] = float(df_full.loc[0, "pre_agg_pers_mean"])

                for prefix in ("pre_agg", "post_agg"):
                    total_p = (
                        df_full[f"{prefix}_pers_mean"].to_numpy()
                        + df_full[f"{prefix}_err_abs_mean"].to_numpy()
                        + df_full[f"{prefix}_err_pre_mean"].to_numpy()
                    )
                    self.assertTrue(np.allclose(total_p, 100.0, atol=1e-9))

                if method == "pd_pfedccg_res":
                    self.assertTrue(np.all(df_full["aux_comm_bytes"].to_numpy() > 0))
                else:
                    self.assertTrue(np.all(df_full["aux_comm_bytes"].to_numpy() == 0))

                for col in (
                    "pre_agg_pers_mean", "post_agg_pers_mean", "post_agg_global_acc",
                    "post_agg_err_abs_mean", "official_best_pers_mean", "cum_comm_mb",
                ):
                    self.assertTrue(
                        np.allclose(df_full[col].to_numpy(), df_res[col].to_numpy(), atol=1e-12),
                        f"{method} resume mismatch in {col}",
                    )

                ck_full = torch.load(os.path.join(d_full, "checkpoints", "checkpoint_round_002.pt"), map_location="cpu", weights_only=False)
                ck_res = torch.load(os.path.join(d_split, "checkpoints", "checkpoint_round_002.pt"), map_location="cpu", weights_only=False)
                for cid in range(4):
                    for k in ck_full["client_states"][cid]:
                        self.assertTrue(
                            torch.allclose(ck_full["client_states"][cid][k], ck_res["client_states"][cid][k], atol=1e-12),
                            f"{method} client {cid} param {k} mismatch after resume",
                        )

        self.assertAlmostEqual(r1_pre["pd_pfedccg"], r1_pre["pd_pfedccg_cs"], places=12)


if __name__ == "__main__":
    unittest.main()

