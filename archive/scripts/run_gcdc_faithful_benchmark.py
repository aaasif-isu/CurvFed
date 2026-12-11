"""Paper-Faithful Benchmark Runner for Standalone FedRoD and GCDC-JS.

Both methods share identical Balanced Softmax representation learning and
stop-gradient linear residual head training (`train_client_fedrod_epochs`).
The ONLY difference between them is residual head aggregation:
  - fedrod:  strictly local residual retention (delta_i^(t+1) = delta_i^(t), W = I)
  - gcdc_js: pFedCCG-JS reversible graph aggregation on residual heads
             (bar_delta_i^(t+1) = sum_j W_ij^(t) delta_j^(t))

Uses the exact paper-faithful CIFAR-10 / ResNet-10-GN configuration (N=50, beta=0.2,
10 local epochs, 50-round horizon, seed=42), exact single-model collapse at inference,
accurate communication accounting, and deterministic checkpoint/resume.
"""

import argparse
import copy
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
import yaml
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from scripts.run_pfedccg_faithful_benchmark import (
    CifarTruncated,
    _materialize_test_tensor_loader,
    compute_tv_matrix,
    evaluate_all_clients,
    evaluate_distribution_weighted,
    partition_capped_dirichlet_official,
    resolve_device,
    set_seed,
)
from src.core.train_utils import weighted_average
from src.methods.gcdc import (
    aggregate_residual_heads,
    collapse_balanced_and_residual,
    make_zero_residual_head,
    train_client_fedrod_epochs,
)
from src.methods.pfedccg import optimize_W_l2, pfedccg_alpha_schedule
from src.models.resnet_cifar_gn import build_pfedccg_resnet10_gn


def _parse_int_set(spec: str) -> Set[int]:
    return {int(x.strip()) for x in spec.split(",") if x.strip()}


def _capture_rng_state(device: torch.device) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Dict[str, Any], device: torch.device) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if device.type == "cuda" and torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def run_gcdc_experiment(
    cfg: Dict[str, Any],
    method: str,
    output_dir: str,
    stop_at_round: Optional[int] = None,
    resume_from: Optional[str] = None,
    save_ckpt_rounds: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    method = method.strip().lower()
    if method not in ("fedrod", "gcdc_js"):
        raise ValueError(f"Unsupported method: {method}. Expected 'fedrod' or 'gcdc_js'.")

    t_start = time.perf_counter()
    device = resolve_device(str(cfg.get("device", "auto")), int(cfg.get("num_threads", 4)))
    seed = int(cfg["seed"])
    set_seed(seed)

    os.makedirs(output_dir, exist_ok=True)
    rounds_dir = os.path.join(output_dir, "rounds")
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(rounds_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    n_users = int(cfg["num_users"])
    n_classes = int(cfg["num_classes"])
    beta = float(cfg["beta"])
    batch_size = int(cfg["batch_size"])
    comm_rounds = int(cfg["comm_rounds"])
    target_round = comm_rounds if stop_at_round is None else min(int(stop_at_round), comm_rounds)
    local_epochs = int(cfg["local_epochs"])
    eval_every = max(1, int(cfg.get("eval_every", 1)))
    lr = float(cfg["lr"])
    momentum = float(cfg["momentum"])
    weight_decay = float(cfg["weight_decay"])
    train_ratio = float(cfg.get("train_val_ratio", 0.8))

    ckpt_rounds = set(save_ckpt_rounds) if save_ckpt_rounds is not None else {5, 15, comm_rounds}
    ckpt_rounds.add(target_round)
    matrix_save_rounds = {1, 5, 10, 15, 25, comm_rounds}

    resolved = copy.deepcopy(cfg)
    resolved.update({
        "method": method,
        "stop_at_round": int(target_round),
        "resume_from": resume_from,
        "save_ckpt_rounds": sorted(ckpt_rounds),
        "resolved_device": str(device),
        "output_dir": output_dir,
    })
    with open(os.path.join(output_dir, "resolved_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)

    print(
        f"[GCDC-Faithful] method={method} | device={device} | N={n_users} | beta={beta} | "
        f"horizon={comm_rounds} | stop_at={target_round} | epochs={local_epochs} | bs={batch_size} | seed={seed}"
    )

    data_root = str(cfg.get("data_root", "data/CIFAR10"))
    raw_train = CIFAR10(data_root, train=True, download=True)
    raw_test = CIFAR10(data_root, train=False, download=True)
    transform_train = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    train_images, train_labels = raw_train.data, np.array(raw_train.targets)
    test_images, test_labels = raw_test.data, np.array(raw_test.targets)

    # Identical RNG sequence for partition & model init as paper-faithful benchmark
    set_seed(seed)
    net_dataidx_map, _, data_distributions = partition_capped_dirichlet_official(
        train_labels, n_parties=n_users, beta=beta
    )
    tv_matrix = compute_tv_matrix(data_distributions)
    total_counts = np.array([len(net_dataidx_map[i]) for i in range(n_users)], dtype=np.float64)

    pin_mem = device.type == "cuda"
    train_loaders: List[DataLoader] = []
    train_counts = np.zeros(n_users, dtype=np.float64)
    train_cls_counts = np.zeros((n_users, n_classes), dtype=np.int64)
    for i in range(n_users):
        idxs = net_dataidx_map[i]
        tr_idxs = idxs[: int(train_ratio * len(idxs))]
        train_counts[i] = float(len(tr_idxs))
        train_cls_counts[i] = np.bincount(train_labels[tr_idxs], minlength=n_classes)
        ds_tr = CifarTruncated(train_images[tr_idxs], train_labels[tr_idxs], transform=transform_train)
        train_loaders.append(DataLoader(ds_tr, batch_size=batch_size, shuffle=True, pin_memory=pin_mem))

    rho = total_counts / total_counts.sum()
    q_train = train_counts / train_counts.sum()
    pd.DataFrame({
        "client_id": np.arange(n_users),
        "total_samples": total_counts.astype(int),
        "train_samples": train_counts.astype(int),
        "rho": rho,
        "q_train": q_train,
    }).to_csv(os.path.join(output_dir, "client_sample_counts.csv"), index=False)

    test_ds = CifarTruncated(test_images, test_labels, transform=transform_test)
    test_loader = _materialize_test_tensor_loader(test_ds, batch_size=512, pin_mem=pin_mem)

    set_seed(seed)
    init_model = build_pfedccg_resnet10_gn(num_classes=n_classes).to(device)
    init_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    model_bytes = sum(t.numel() * t.element_size() for t in init_state.values())

    feat_dim = int(init_model.classifier.in_features)
    res_head = make_zero_residual_head(feat_dim, n_classes).to(device)
    init_res_state = {k: v.detach().cpu().clone() for k, v in res_head.state_dict().items()}
    res_bytes = sum(t.numel() * t.element_size() for t in init_res_state.values())

    global_bal_state = copy.deepcopy(init_state)
    res_states = [copy.deepcopy(init_res_state) for _ in range(n_users)]
    work_net = copy.deepcopy(init_model).to(device)
    eval_net = copy.deepcopy(init_model).to(device)

    best_pers = np.zeros(n_users, dtype=np.float64)
    best_gen = np.zeros(n_users, dtype=np.float64)
    # FedRoD: 0 label upload, 0 residual comm; GCDC-JS: round-0 label dist + residual head exchange
    init_up = (n_users * n_classes * 8) if method == "gcdc_js" else 0
    cum_comm_bytes = init_up + n_users * model_bytes
    rows: List[dict] = []
    start_round_idx = 0
    prior_elapsed_sec = 0.0

    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
        completed_round = int(ckpt["completed_round"])
        if completed_round >= target_round:
            print(f"[GCDC-Faithful] Checkpoint already at round {completed_round} >= stop_at={target_round}.")
            return ckpt.get("summary", {})
        start_round_idx = completed_round
        global_bal_state = ckpt["global_bal_state"]
        res_states = ckpt["res_states"]
        best_pers = np.asarray(ckpt["best_pers"], dtype=np.float64)
        best_gen = np.asarray(ckpt["best_gen"], dtype=np.float64)
        cum_comm_bytes = int(ckpt["cum_comm_bytes"])
        rows = list(ckpt["rows"])
        prior_elapsed_sec = float(ckpt.get("elapsed_time_sec", 0.0))
        _restore_rng_state(ckpt["rng_state"], device)
        print(f"[GCDC-Faithful] Resumed {method} from {resume_from} (round {completed_round} -> {target_round})")

    off_mask = ~np.eye(n_users, dtype=bool)
    p_cfg = cfg["pfedccg"]


    for round_idx in range(start_round_idx, target_round):
        r_num = round_idx + 1
        t_round = time.perf_counter()
        do_eval = (r_num % eval_every == 0) or (r_num == target_round)

        # Identical local training for both FedRoD and GCDC-JS
        bal_locals: List[dict] = []
        res_locals: List[dict] = []
        steps_list: List[int] = []
        for cid in range(n_users):
            set_seed(seed + round_idx * 1000 + cid)
            work_net.load_state_dict(global_bal_state)
            res_head.load_state_dict(res_states[cid])
            w_bal, w_res, n_steps = train_client_fedrod_epochs(
                work_net, res_head, train_loaders[cid], train_cls_counts[cid],
                device, local_epochs, lr, momentum, weight_decay,
            )
            bal_locals.append(w_bal)
            res_locals.append(w_res)
            steps_list.append(n_steps)

        # Protocol 1: Current-round PRE-AGGREGATION accuracy (exact collapsed local models)
        t_ev = time.perf_counter()
        if do_eval:
            pre_collapsed = [
                collapse_balanced_and_residual(bal_locals[i], res_locals[i]) for i in range(n_users)
            ]
            pre_pers, pre_gen = evaluate_all_clients(
                eval_net, pre_collapsed, test_loader, data_distributions, device, num_classes=n_classes
            )
            best_pers = np.maximum(best_pers, pre_pers)
            best_gen = np.maximum(best_gen, pre_gen)
            pre_p_mean, pre_p_std, pre_p_min = float(pre_pers.mean()), float(pre_pers.std()), float(pre_pers.min())
            pre_g_mean = float(pre_gen.mean())
            del pre_collapsed
        else:
            pre_p_mean = pre_p_std = pre_p_min = pre_g_mean = float("nan")

        # Server aggregation:
        # 1. Global balanced representation (FedAvg) — identical for FedRoD and GCDC-JS
        # 2. Residual head: local retention (FedRoD) vs pFedCCG-JS graph aggregation (GCDC-JS)
        t_agg = time.perf_counter()
        global_bal_state = weighted_average(bal_locals, q_train.tolist())

        if method == "fedrod":
            res_states = res_locals
            W_res = np.eye(n_users, dtype=np.float64)
            alpha_t = float("nan")
            aux_comm_b = 0
        else:
            alpha_t = pfedccg_alpha_schedule(
                round_idx,
                alpha_base=float(p_cfg["alpha_base"]),
                alpha_amp=float(p_cfg["alpha_amp"]),
                tau0=float(p_cfg["tau0"]),
                tau_scale=float(p_cfg["tau_scale"]),
            )
            W_res = optimize_W_l2(
                rho,
                data_distributions,
                alpha_t,
                max_iters=int(p_cfg["max_iters"]),
                proj_iters=int(p_cfg["proj_iters"]),
                tol=float(p_cfg["tol"]),
            )
            res_states = aggregate_residual_heads(res_locals, W_res)
            aux_comm_b = 2 * n_users * res_bytes  # uplink + downlink of residual heads
            if r_num in matrix_save_rounds:
                np.save(os.path.join(rounds_dir, f"W_round_{r_num:03d}.npy"), W_res)

        agg_sec = time.perf_counter() - t_agg

        # Protocol 2 & 3: Current-round POST-AGGREGATION & official running-best (exact collapsed models)
        if do_eval:
            post_collapsed = [
                collapse_balanced_and_residual(global_bal_state, res_states[i]) for i in range(n_users)
            ]
            post_pers, post_gen = evaluate_all_clients(
                eval_net, post_collapsed, test_loader, data_distributions, device, num_classes=n_classes
            )
            best_pers = np.maximum(best_pers, post_pers)
            best_gen = np.maximum(best_gen, post_gen)
            post_p_mean, post_p_std, post_p_min = float(post_pers.mean()), float(post_pers.std()), float(post_pers.min())
            post_g_mean = float(post_gen.mean())
            eval_net.load_state_dict(global_bal_state)
            _, post_glob_acc = evaluate_distribution_weighted(
                eval_net, test_loader, np.full(n_classes, 1.0 / n_classes), device, num_classes=n_classes
            )
            off_best_mean, off_best_std, off_best_min = float(best_pers.mean()), float(best_pers.std()), float(best_pers.min())
            off_best_gen = float(best_gen.mean())
            del post_collapsed
        else:
            post_p_mean = post_p_std = post_p_min = post_g_mean = post_glob_acc = float("nan")
            off_best_mean = off_best_std = off_best_min = off_best_gen = float("nan")

        eval_sec = time.perf_counter() - t_ev - agg_sec
        round_sec = time.perf_counter() - t_round


        diag = np.diag(W_res)
        neff = 1.0 / np.maximum(np.sum(W_res ** 2, axis=1), 1e-12)
        off_w = np.maximum(W_res[off_mask], 0.0)
        w_tv = float(np.sum(off_w * tv_matrix[off_mask]) / float(off_w.sum())) if float(off_w.sum()) > 1e-12 else float("nan")

        up_b = n_users * model_bytes + (n_users * res_bytes if method == "gcdc_js" else 0)
        down_b = n_users * model_bytes + (n_users * res_bytes if method == "gcdc_js" else 0)

        rows.append({
            "round": r_num, "method": method, "device": str(device),
            "pre_agg_pers_mean": pre_p_mean, "pre_agg_pers_std": pre_p_std, "pre_agg_pers_min": pre_p_min,
            "pre_agg_gen_mean": pre_g_mean,
            "post_agg_pers_mean": post_p_mean, "post_agg_pers_std": post_p_std, "post_agg_pers_min": post_p_min,
            "post_agg_gen_mean": post_g_mean, "post_agg_global_acc": post_glob_acc,
            "official_best_pers_mean": off_best_mean, "official_best_pers_std": off_best_std,
            "official_best_pers_min": off_best_min, "official_best_gen_mean": off_best_gen,
            "alpha_t": alpha_t,
            "res_W_diag_min": float(diag.min()), "res_W_diag_med": float(np.median(diag)), "res_W_diag_max": float(diag.max()),
            "res_neff_med": float(np.median(neff)), "res_weighted_offdiag_tv": w_tv,
            "total_local_steps_round": int(sum(steps_list)),
            "mean_local_steps_per_client": float(np.mean(steps_list)),
            "comm_up_bytes": up_b, "comm_down_bytes": down_b,
            "aux_comm_bytes": aux_comm_b,
            "aux_comm_pct_of_model": 100.0 * (aux_comm_b / max(2 * n_users * model_bytes, 1)),
            "cum_comm_mb": cum_comm_bytes / (1024.0 ** 2),
            "round_time_sec": round_sec, "agg_time_sec": agg_sec, "eval_time_sec": eval_sec,
        })
        cum_comm_bytes += up_b + down_b

        if do_eval:
            print(
                f"Round {r_num:2d}/{comm_rounds} [{method}] | PreAgg={pre_p_mean:5.2f}±{pre_p_std:4.2f} | "
                f"PostAgg={post_p_mean:5.2f}±{post_p_std:4.2f} | Best={off_best_mean:5.2f} | "
                f"Glob={post_glob_acc:5.2f}% | res_neff={np.median(neff):.2f} | agg={agg_sec:.2f}s t={round_sec:.1f}s"
            )

        if r_num in ckpt_rounds:
            ckpt_path = os.path.join(ckpt_dir, f"checkpoint_round_{r_num:03d}.pt")
            torch.save({
                "completed_round": r_num,
                "comm_rounds": comm_rounds,
                "method": method,
                "global_bal_state": global_bal_state,
                "res_states": res_states,
                "best_pers": best_pers,
                "best_gen": best_gen,
                "cum_comm_bytes": cum_comm_bytes,
                "rows": rows,
                "elapsed_time_sec": prior_elapsed_sec + (time.perf_counter() - t_start),
                "rng_state": _capture_rng_state(device),
            }, ckpt_path)
            print(f"  [GCDC-Faithful] Saved checkpoint to {ckpt_path}")


    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "round_metrics.csv"), index=False)
    last = rows[-1]
    total_time_sec = prior_elapsed_sec + (time.perf_counter() - t_start)
    summary = {
        "method": method, "device": str(device),
        "horizon_rounds": comm_rounds, "completed_rounds": int(last["round"]),
        "pre_agg_pers_mean": last["pre_agg_pers_mean"], "pre_agg_pers_std": last["pre_agg_pers_std"],
        "pre_agg_pers_min": last["pre_agg_pers_min"], "pre_agg_gen_mean": last["pre_agg_gen_mean"],
        "post_agg_pers_mean": last["post_agg_pers_mean"], "post_agg_pers_std": last["post_agg_pers_std"],
        "post_agg_pers_min": last["post_agg_pers_min"], "post_agg_gen_mean": last["post_agg_gen_mean"],
        "post_agg_global_acc": last["post_agg_global_acc"],
        "official_best_pers_mean": last["official_best_pers_mean"],
        "official_best_pers_std": last["official_best_pers_std"],
        "official_best_pers_min": last["official_best_pers_min"],
        "official_best_gen_mean": last["official_best_gen_mean"],
        "model_bytes": int(model_bytes),
        "res_head_bytes": int(res_bytes),
        "aux_comm_pct_of_model": float(last["aux_comm_pct_of_model"]),
        "cum_comm_mb": float(last["cum_comm_mb"]),
        "total_time_sec": float(total_time_sec),
        "mean_agg_time_sec": float(df["agg_time_sec"].mean()),
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if int(last["round"]) >= comm_rounds:
        with open(os.path.join(output_dir, "COMPLETED"), "w", encoding="utf-8") as f:
            f.write(f"method={method}\nrounds={comm_rounds}\n")
    print(f"[GCDC-Faithful] Finished {method} through round {int(last['round'])}/{comm_rounds}. Saved to {output_dir}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Paper-Faithful FedRoD / GCDC-JS Benchmark Runner")
    p.add_argument("--config", type=str, default="configs/pfedccg_paper_faithful_cifar10.yaml")
    p.add_argument("--method", type=str, required=True, choices=["fedrod", "gcdc_js"])
    p.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--stop-at-round", type=int, default=None)
    p.add_argument("--resume-from", type=str, default=None)
    p.add_argument("--save-checkpoint-rounds", type=str, default="5,15,50")
    p.add_argument("--output-dir", type=str, default=None)
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.device is not None:
        cfg["device"] = args.device
    if args.eval_every is not None:
        cfg["eval_every"] = int(args.eval_every)

    out_root = str(cfg.get("output_root", "results/pfedccg_faithful_cifar10_n50_b0.2_r50_seed42"))
    out_dir = args.output_dir or os.path.join(out_root, args.method)
    run_gcdc_experiment(
        cfg=cfg,
        method=args.method,
        output_dir=out_dir,
        stop_at_round=args.stop_at_round,
        resume_from=args.resume_from,
        save_ckpt_rounds=_parse_int_set(args.save_checkpoint_rounds),
    )


if __name__ == "__main__":
    main()

