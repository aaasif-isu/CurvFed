"""Evaluate and save read-only comparison references from completed FedRoD/GCDC checkpoints."""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torchvision.transforms as transforms
import yaml
from torchvision.datasets import CIFAR10

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from scripts.run_pfedccg_faithful_benchmark import (
    CifarTruncated,
    _materialize_test_tensor_loader,
    partition_capped_dirichlet_official,
    resolve_device,
    set_seed,
)
from src.methods.pd_pfedccg import compute_laplace_log_prior
from src.models.resnet_cifar_gn import build_pfedccg_resnet10_gn


def _eval_logits(Z_all: np.ndarray, Y: np.ndarray, data_distributions: np.ndarray, train_cls_counts: np.ndarray) -> dict:
    n_users, _, n_classes = Z_all.shape
    tot_per_cls = np.bincount(Y, minlength=n_classes).astype(np.float64)
    pers = np.zeros(n_users, dtype=np.float64)
    gen = np.zeros(n_users, dtype=np.float64)
    err_abs = np.zeros(n_users, dtype=np.float64)
    err_pre = np.zeros(n_users, dtype=np.float64)

    for i in range(n_users):
        preds = Z_all[i].argmax(axis=1)
        correct = preds == Y
        wrong = ~correct
        present = train_cls_counts[i] > 0
        pred_abs = ~present[preds]

        cor_cls = np.bincount(Y[correct], minlength=n_classes).astype(np.float64)
        ea_cls = np.bincount(Y[wrong & pred_abs], minlength=n_classes).astype(np.float64)
        ep_cls = np.bincount(Y[wrong & (~pred_abs)], minlength=n_classes).astype(np.float64)

        dist = data_distributions[i]
        denom = max(float((tot_per_cls * dist).sum()), 1e-12)
        pers[i] = 100.0 * float((cor_cls * dist).sum() / denom)
        gen[i] = 100.0 * float(cor_cls.sum() / max(float(tot_per_cls.sum()), 1e-12))
        err_abs[i] = 100.0 * float((ea_cls * dist).sum() / denom)
        err_pre[i] = 100.0 * float((ep_cls * dist).sum() / denom)

    return {
        "post_agg_pers_mean": float(pers.mean()),
        "post_agg_pers_std": float(pers.std()),
        "post_agg_pers_min": float(pers.min()),
        "post_agg_gen_mean": float(gen.mean()),
        "post_agg_err_abs_mean": float(err_abs.mean()),
        "post_agg_err_pre_mean": float(err_pre.mean()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Save read-only PD reference metrics from completed checkpoints")
    p.add_argument("--config", type=str, default="configs/pfedccg_paper_faithful_cifar10.yaml")
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--output", type=str, default=None)
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = resolve_device(args.device, int(cfg.get("num_threads", 4)))
    out_root = str(cfg["output_root"])
    out_path = args.output or os.path.join(out_root, "pd_reference_baselines.json")

    n_users = int(cfg["num_users"])
    n_classes = int(cfg["num_classes"])
    seed = int(cfg["seed"])
    beta = float(cfg["beta"])
    train_ratio = float(cfg.get("train_val_ratio", 0.8))

    raw_train = CIFAR10(str(cfg["data_root"]), train=True, download=False)
    raw_test = CIFAR10(str(cfg["data_root"]), train=False, download=False)
    train_labels = np.array(raw_train.targets)
    test_images, test_labels = raw_test.data, np.array(raw_test.targets)

    set_seed(seed)
    net_dataidx_map, _, data_distributions = partition_capped_dirichlet_official(
        train_labels, n_parties=n_users, beta=beta
    )
    train_cls_counts = np.zeros((n_users, n_classes), dtype=np.int64)
    for i in range(n_users):
        idxs = net_dataidx_map[i]
        tr_idxs = idxs[: int(train_ratio * len(idxs))]
        train_cls_counts[i] = np.bincount(train_labels[tr_idxs], minlength=n_classes)

    p_hat = (train_cls_counts + float(args.epsilon)) / (
        train_cls_counts.sum(axis=1, keepdims=True) + float(n_classes) * float(args.epsilon)
    )
    log_priors = np.stack(
        [compute_laplace_log_prior(train_cls_counts[i], epsilon=args.epsilon, tau=args.tau) for i in range(n_users)],
        axis=0,
    )

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    test_ds = CifarTruncated(test_images, test_labels, transform=transform_test)
    test_loader = _materialize_test_tensor_loader(test_ds, batch_size=512, pin_mem=(device.type == "cuda"))

    model = build_pfedccg_resnet10_gn(num_classes=n_classes).to(device)
    results = {
        "epsilon": float(args.epsilon),
        "tau": float(args.tau),
        "priors_source": "train_cls_counts_only",
        "rounds": {},
    }

    for r in (5, 15, 25, 50):
        cf = torch.load(
            os.path.join(out_root, "fedrod", "checkpoints", f"checkpoint_round_{r:03d}.pt"),
            map_location="cpu", weights_only=False,
        )
        cg = torch.load(
            os.path.join(out_root, "gcdc_js", "checkpoints", f"checkpoint_round_{r:03d}.pt"),
            map_location="cpu", weights_only=False,
        )
        Wr = np.load(os.path.join(out_root, "gcdc_js", "rounds", f"W_round_{r:03d}.npy"))

        model.load_state_dict(cf["global_bal_state"])
        model.eval()
        hs, zs = [], []
        with torch.no_grad():
            for x, _ in test_loader:
                x = x.to(device)
                h = model.base(x)
                z = model.classifier(h)
                hs.append(h.cpu())
                zs.append(z.cpu())
        H = torch.cat(hs, 0).numpy()
        Z_bal = torch.cat(zs, 0).numpy()
        glob_acc = 100.0 * float((Z_bal.argmax(axis=1) == test_labels).mean())

        dWf = np.stack([s["weight"].float().numpy() for s in cf["res_states"]], 0)
        dbf = np.stack([s["bias"].float().numpy() for s in cf["res_states"]], 0)
        dWg = np.stack([s["weight"].float().numpy() for s in cg["res_states"]], 0)
        dbg = np.stack([s["bias"].float().numpy() for s in cg["res_states"]], 0)

        Z_f = Z_bal[None] + np.einsum("nd,mcd->mnc", H, dWf) + dbf[:, None, :]
        Z_g = Z_bal[None] + np.einsum("nd,mcd->mnc", H, dWg) + dbg[:, None, :]
        Z_bal_lp = Z_bal[None] + log_priors[:, None, :]
        p_mix_hat = Wr @ p_hat
        Z_g_corr = Z_g + (float(args.tau) * (np.log(p_hat) - np.log(p_mix_hat)))[:, None, :]

        r_entry = {"post_agg_global_acc": glob_acc}
        for name, Z in (
            ("fedrod_postagg", Z_f),
            ("gcdc_js_postagg", Z_g),
            ("balanced_plus_local_prior", Z_bal_lp),
            ("gcdc_js_prior_corrected", Z_g_corr),
        ):
            r_entry[name] = _eval_logits(Z, test_labels, data_distributions, train_cls_counts)
        results["rounds"][str(r)] = r_entry

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved reference baselines to {out_path}")
    r50 = results["rounds"]["50"]
    for name in ("fedrod_postagg", "gcdc_js_postagg", "balanced_plus_local_prior", "gcdc_js_prior_corrected"):
        m = r50[name]
        print(
            f"R50 {name:28s} | Pers={m['post_agg_pers_mean']:5.2f}±{m['post_agg_pers_std']:4.2f} "
            f"(min={m['post_agg_pers_min']:5.2f}) | Gen={m['post_agg_gen_mean']:5.2f} | "
            f"ErrAbs={m['post_agg_err_abs_mean']:4.2f} | ErrPre={m['post_agg_err_pre_mean']:4.2f}"
        )


if __name__ == "__main__":
    main()

