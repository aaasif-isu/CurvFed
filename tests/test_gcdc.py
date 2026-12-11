"""CPU-only unit and integration tests for standalone FedRoD and GCDC-JS."""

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

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

import scripts.run_gcdc_faithful_benchmark as gcdc_runner
from src.methods.gcdc import (
    aggregate_residual_heads,
    balanced_softmax_loss,
    collapse_balanced_and_residual,
    make_zero_residual_head,
    prepare_balanced_softmax_buffers,
)
from src.models.resnet_cifar_gn import build_pfedccg_resnet10_gn


class TestGCDC(unittest.TestCase):
    def test_balanced_softmax_absent_classes_and_numerical_stability(self):
        dev = torch.device("cpu")
        # Classes 1, 3, 4 are absent
        counts = np.array([50, 0, 10, 0, 0], dtype=np.int64)
        active, log_c, lmap = prepare_balanced_softmax_buffers(counts, dev)

        logits = torch.tensor([[50.0, -50.0, 49.0, 100.0, -100.0],
                               [-40.0, 60.0, -39.0, 0.0, 10.0]], requires_grad=True)
        targets = torch.tensor([0, 2], dtype=torch.long)
        loss = balanced_softmax_loss(logits, targets, active, log_c, lmap)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.all(torch.isfinite(logits.grad)))
        # Absent classes (1, 3, 4) must receive EXACT bitwise 0.0 gradient
        for absent_cls in (1, 3, 4):
            self.assertEqual(float(logits.grad[:, absent_cls].abs().max().item()), 0.0)

        # Single-class client -> exact 0 loss and 0 grad
        counts_1 = np.array([0, 0, 25, 0, 0], dtype=np.int64)
        a1, lc1, lm1 = prepare_balanced_softmax_buffers(counts_1, dev)
        logits1 = torch.randn(4, 5, requires_grad=True)
        loss1 = balanced_softmax_loss(logits1, torch.full((4,), 2, dtype=torch.long), a1, lc1, lm1)
        self.assertAlmostEqual(float(loss1.item()), 0.0, places=7)
        loss1.backward()
        self.assertEqual(float(logits1.grad.abs().max().item()), 0.0)

        # Uniform counts -> exact match to standard F.cross_entropy
        counts_u = np.array([20, 20, 20, 20, 20], dtype=np.int64)
        au, lcu, lmu = prepare_balanced_softmax_buffers(counts_u, dev)
        logits_u = torch.randn(8, 5)
        y_u = torch.randint(0, 5, (8,))
        self.assertAlmostEqual(
            float(balanced_softmax_loss(logits_u, y_u, au, lcu, lmu).item()),
            float(F.cross_entropy(logits_u, y_u).item()),
            places=6,
        )

    def test_stop_gradient_isolation(self):
        dev = torch.device("cpu")
        net = build_pfedccg_resnet10_gn(num_classes=4)
        res = make_zero_residual_head(net.classifier.in_features, 4)
        x = torch.randn(4, 3, 32, 32)
        y = torch.tensor([0, 2, 0, 2], dtype=torch.long)

        # 1. Personalized loss alone must send EXACT 0 gradient to net.base & net.classifier
        net.zero_grad(); res.zero_grad()
        feat = net.base(x)
        z_bal = net.classifier(feat)
        z_pers = z_bal.detach() + res(feat.detach())
        F.cross_entropy(z_pers, y).backward()
        for p in net.parameters():
            self.assertIsNone(p.grad)
        self.assertIsNotNone(res.weight.grad)
        self.assertGreater(float(res.weight.grad.abs().max().item()), 0.0)

        # 2. Balanced loss alone must send EXACT 0 gradient to res_head
        net.zero_grad(); res.zero_grad()
        active, log_c, lmap = prepare_balanced_softmax_buffers(np.array([10, 0, 5, 0]), dev)
        feat = net.base(x)
        z_bal = net.classifier(feat)
        balanced_softmax_loss(z_bal, y, active, log_c, lmap).backward()
        self.assertIsNone(res.weight.grad)
        self.assertIsNone(res.bias.grad)
        self.assertGreater(float(net.classifier.weight.grad.abs().max().item()), 0.0)

    def test_exact_classifier_collapse_at_inference(self):
        net = build_pfedccg_resnet10_gn(num_classes=10).eval()
        res = make_zero_residual_head(net.classifier.in_features, 10).eval()
        with torch.no_grad():
            res.weight.copy_(torch.randn_like(res.weight) * 0.1)
            res.bias.copy_(torch.randn_like(res.bias) * 0.1)

        x = torch.randn(6, 3, 32, 32)
        with torch.no_grad():
            feat = net.base(x)
            z_two_head = net.classifier(feat) + res(feat)

        collapsed_state = collapse_balanced_and_residual(net.state_dict(), res.state_dict())
        net_collapsed = build_pfedccg_resnet10_gn(num_classes=10).eval()
        net_collapsed.load_state_dict(collapsed_state)
        with torch.no_grad():
            z_collapsed = net_collapsed(x)

        self.assertLess(float((z_collapsed - z_two_head).abs().max().item()), 1e-5)

    def test_residual_head_aggregation(self):
        res_locals = [
            {"weight": torch.full((3, 4), float(i + 1)), "bias": torch.full((3,), float(10 * (i + 1)))}
            for i in range(3)
        ]
        W = np.array([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.2, 0.3, 0.5]], dtype=np.float64)
        agg = aggregate_residual_heads(res_locals, W)
        self.assertAlmostEqual(float(agg[0]["weight"][0, 0]), 1.5, places=6)
        self.assertAlmostEqual(float(agg[1]["bias"][0]), 20.0, places=6)
        self.assertAlmostEqual(float(agg[2]["weight"][0, 0]), 0.2 * 1 + 0.3 * 2 + 0.5 * 3, places=6)

    def test_end_to_end_fedrod_and_gcdc_checkpoint_resume_and_comm(self):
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
            for method in ("fedrod", "gcdc_js"):
                d_full = os.path.join(td, f"{method}_full")
                d_split = os.path.join(td, f"{method}_split")
                with patch.object(gcdc_runner, "CIFAR10", FakeCIFAR), patch.object(gcdc_runner, "build_pfedccg_resnet10_gn", TinyResNet):
                    gcdc_runner.run_gcdc_experiment(cfg_tiny, method, d_full, stop_at_round=2, save_ckpt_rounds={2})
                    gcdc_runner.run_gcdc_experiment(cfg_tiny, method, d_split, stop_at_round=1, save_ckpt_rounds={1, 2})
                    ckpt1 = os.path.join(d_split, "checkpoints", "checkpoint_round_001.pt")
                    self.assertTrue(os.path.exists(ckpt1))
                    gcdc_runner.run_gcdc_experiment(cfg_tiny, method, d_split, stop_at_round=2, resume_from=ckpt1, save_ckpt_rounds={1, 2})

                df_full = pd.read_csv(os.path.join(d_full, "round_metrics.csv"))
                df_res = pd.read_csv(os.path.join(d_split, "round_metrics.csv"))
                r1_pre[method] = float(df_full.loc[0, "pre_agg_pers_mean"])

                # Communication checks
                if method == "fedrod":
                    self.assertTrue(np.all(df_full["aux_comm_bytes"].to_numpy() == 0))
                    self.assertTrue(np.allclose(df_full["res_neff_med"].to_numpy(), 1.0))
                else:
                    self.assertTrue(np.all(df_full["aux_comm_bytes"].to_numpy() > 0))
                    self.assertTrue(np.all(df_full["res_neff_med"].to_numpy() > 1.0))

                # Bit-for-bit stop+resume parity
                for col in ("pre_agg_pers_mean", "post_agg_pers_mean", "post_agg_global_acc", "official_best_pers_mean", "cum_comm_mb"):
                    self.assertTrue(np.allclose(df_full[col].to_numpy(), df_res[col].to_numpy(), atol=1e-12), f"{method} mismatch in {col}")

        # Round-1 PreAgg must be IDENTICAL between fedrod and gcdc_js (proving identical local training)
        self.assertAlmostEqual(r1_pre["fedrod"], r1_pre["gcdc_js"], places=12)


if __name__ == "__main__":
    unittest.main()

