"""Paper-Faithful Benchmark Runner for Prior-Decoupled pFedCCG Variants.

Three controlled variants on the unchanged CIFAR-10 / ResNet-10-GN benchmark:
  1. pd_pfedccg:     Balanced Softmax + analytic local log-prior (eps=0.1, tau=1.0)
                     + unchanged pFedCCG whole-model collaboration W^(t).
  2. pd_pfedccg_cs:  Additionally applies class-support-aware classifier row aggregation.
  3. pd_pfedccg_res: Additionally introduces prior-adjusted stop-gradient residual
                     calibration aggregated via unchanged W^(t).
"""

import argparse
import copy
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
import yaml
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from scripts.run_pfedccg_faithful_benchmark import (
    CifarTruncated,
    _materialize_test_tensor_loader,
    compute_tv_matrix,
    evaluate_distribution_weighted,
    partition_capped_dirichlet_official,
    resolve_device,
    set_seed,
)
from src.methods.pd_pfedccg import (
    aggregate_pd_models,
    aggregate_residual_heads,
    collapse_pd_model,
    compute_laplace_log_prior,
    make_zero_residual_head,
    train_client_balanced_epochs,
    train_client_pd_res_epochs,
)
from src.methods.pfedccg import optimize_W_l2, pfedccg_alpha_schedule
from src.models.resnet_cifar_gn import build_pfedccg_resnet10_gn


SUPPORTED_METHODS = ("pd_pfedccg", "pd_pfedccg_cs", "pd_pfedccg_res")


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


def evaluate_distribution_weighted_with_errors(
    model: nn.Module,
    test_loader: DataLoader,
    data_dist: np.ndarray,
    train_present_mask: np.ndarray,
    device: torch.device,
    num_classes: int = 10,
) -> Tuple[float, float, float, float]:
    """Return (pers_acc, gen_acc, err_abs, err_pre) in [0, 100]; pers + err_abs + err_pre = 100."""
    model.eval()
    non_blocking = device.type == "cuda"
    present_t = torch.from_numpy(np.asarray(train_present_mask, dtype=bool)).to(device=device)

    total_per_cls = torch.zeros(num_classes, dtype=torch.int64, device=device)
    correct_per_cls = torch.zeros(num_classes, dtype=torch.int64, device=device)
    err_abs_per_cls = torch.zeros(num_classes, dtype=torch.int64, device=device)
    err_pre_per_cls = torch.zeros(num_classes, dtype=torch.int64, device=device)

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking, dtype=torch.int64)
            preds = model(x).argmax(dim=1)
            correct_mask = preds == y
            wrong_mask = ~correct_mask
            pred_abs = ~present_t[preds]

            total_per_cls.scatter_add_(0, y, torch.ones_like(y))
            correct_per_cls.scatter_add_(0, y, correct_mask.to(dtype=torch.int64))
            err_abs_per_cls.scatter_add_(0, y, (wrong_mask & pred_abs).to(dtype=torch.int64))
            err_pre_per_cls.scatter_add_(0, y, (wrong_mask & (~pred_abs)).to(dtype=torch.int64))

    tot_np = total_per_cls.cpu().numpy().astype(np.float64)
    cor_np = correct_per_cls.cpu().numpy().astype(np.float64)
    ea_np = err_abs_per_cls.cpu().numpy().astype(np.float64)
    ep_np = err_pre_per_cls.cpu().numpy().astype(np.float64)

    denom = max(float((tot_np * data_dist).sum()), 1e-12)
    pers_acc = 100.0 * float((cor_np * data_dist).sum() / denom)
    gen_acc = 100.0 * float(cor_np.sum() / max(float(tot_np.sum()), 1e-12))
    err_abs = 100.0 * float((ea_np * data_dist).sum() / denom)
    err_pre = 100.0 * float((ep_np * data_dist).sum() / denom)
    return pers_acc, gen_acc, err_abs, err_pre


def evaluate_all_clients_with_errors(
    eval_net: nn.Module,
    client_states: List[dict],
    test_loader: DataLoader,
    data_distributions: np.ndarray,
    train_cls_counts: np.ndarray,
    device: torch.device,
    num_classes: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(client_states)
    pers = np.zeros(n, dtype=np.float64)
    gen = np.zeros(n, dtype=np.float64)
    err_abs = np.zeros(n, dtype=np.float64)
    err_pre = np.zeros(n, dtype=np.float64)
    present_masks = train_cls_counts > 0
    for i in range(n):
        eval_net.load_state_dict(client_states[i])
        pers[i], gen[i], err_abs[i], err_pre[i] = evaluate_distribution_weighted_with_errors(
            eval_net, test_loader, data_distributions[i], present_masks[i], device, num_classes=num_classes
        )
    return pers, gen, err_abs, err_pre


def run_pd_pfedccg_experiment(
    cfg: Dict[str, Any],
    method: str,
    output_dir: str,
    epsilon: float = 0.1,
    tau: float = 1.0,
    stop_at_round: Optional[int] = None,
    resume_from: Optional[str] = None,
    save_ckpt_rounds: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    method = method.strip().lower()
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method: {method}. Expected one of {SUPPORTED_METHODS}.")

    use_cs = method in ("pd_pfedccg_cs", "pd_pfedccg_res")
    use_res = method == "pd_pfedccg_res"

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

    ckpt_rounds = set(save_ckpt_rounds) if save_ckpt_rounds is not None else {5, 15, 25, comm_rounds}
    ckpt_rounds.add(target_round)
    matrix_save_rounds = {1, 5, 10, 15, 25, comm_rounds}

    resolved = copy.deepcopy(cfg)
    resolved.update({
        "method": method, "pd_epsilon": float(epsilon), "pd_tau": float(tau),
        "class_support_head": bool(use_cs), "use_residual_head": bool(use_res),
        "stop_at_round": int(target_round), "resume_from": resume_from,
        "save_ckpt_rounds": sorted(ckpt_rounds),
        "resolved_device": str(device), "output_dir": output_dir,
    })
    with open(os.path.join(output_dir, "resolved_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)

    print(
        f"[PD-pFedCCG-Faithful] method={method} | eps={epsilon} | tau={tau} | device={device} | "
        f"N={n_users} | beta={beta} | horizon={comm_rounds} | stop_at={target_round} | "
        f"epochs={local_epochs} | bs={batch_size} | seed={seed}"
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
    log_priors: List[np.ndarray] = []
    for i in range(n_users):
        idxs = net_dataidx_map[i]
        tr_idxs = idxs[: int(train_ratio * len(idxs))]
        train_counts[i] = float(len(tr_idxs))
        train_cls_counts[i] = np.bincount(train_labels[tr_idxs], minlength=n_classes)
        log_priors.append(compute_laplace_log_prior(train_cls_counts[i], epsilon=epsilon, tau=tau))
        ds_tr = CifarTruncated(train_images[tr_idxs], train_labels[tr_idxs], transform=transform_train)
        train_loaders.append(DataLoader(ds_tr, batch_size=batch_size, shuffle=True, pin_memory=pin_mem))

    rho = total_counts / total_counts.sum()
    q_train = train_counts / train_counts.sum()
    pd.DataFrame({
        "client_id": np.arange(n_users),
        "total_samples": total_counts.astype(int),
        "train_samples": train_counts.astype(int),
        "rho": rho, "q_train": q_train,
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

    client_states = [copy.deepcopy(init_state) for _ in range(n_users)]
    res_states: Optional[List[dict]] = (
        [copy.deepcopy(init_res_state) for _ in range(n_users)] if use_res else None
    )
    global_state = copy.deepcopy(init_state)
    work_net = copy.deepcopy(init_model).to(device)
    eval_net = copy.deepcopy(init_model).to(device)

    best_pers = np.zeros(n_users, dtype=np.float64)
    best_gen = np.zeros(n_users, dtype=np.float64)
    init_up = n_users * n_classes * 8
    cum_comm_bytes = init_up + n_users * model_bytes
    rows: List[dict] = []
    start_round_idx = 0
    prior_elapsed_sec = 0.0

    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
        completed_round = int(ckpt["completed_round"])
        if completed_round >= target_round:
            print(f"[PD-pFedCCG-Faithful] Checkpoint already at round {completed_round} >= stop_at={target_round}.")
            return ckpt.get("summary", {})
        start_round_idx = completed_round
        client_states = ckpt["client_states"]
        res_states = ckpt.get("res_states", None)
        global_state = ckpt["global_state"]
        best_pers = np.asarray(ckpt["best_pers"], dtype=np.float64)
        best_gen = np.asarray(ckpt["best_gen"], dtype=np.float64)
        cum_comm_bytes = int(ckpt["cum_comm_bytes"])
        rows = list(ckpt["rows"])
        prior_elapsed_sec = float(ckpt.get("elapsed_time_sec", 0.0))
        _restore_rng_state(ckpt["rng_state"], device)
        print(f"[PD-pFedCCG-Faithful] Resumed {method} from {resume_from} (round {completed_round} -> {target_round})")

    off_mask = ~np.eye(n_users, dtype=bool)
    p_cfg = cfg["pfedccg"]

    for round_idx in range(start_round_idx, target_round):
        r_num = round_idx + 1
        t_round = time.perf_counter()
        do_eval = (r_num % eval_every == 0) or (r_num == target_round)

        bal_locals: List[dict] = []
        res_locals: List[dict] = []
        steps_list: List[int] = []
        for cid in range(n_users):
            set_seed(seed + round_idx * 1000 + cid)
            work_net.load_state_dict(client_states[cid])
            if use_res:
                assert res_states is not None
                res_head.load_state_dict(res_states[cid])
                w_bal, w_res, n_steps = train_client_pd_res_epochs(
                    work_net, res_head, train_loaders[cid], train_cls_counts[cid],
                    device, local_epochs, lr, momentum, weight_decay, epsilon=epsilon, tau=tau,
                )
                bal_locals.append(w_bal)
                res_locals.append(w_res)
                steps_list.append(n_steps)
            else:
                w_bal, n_steps = train_client_balanced_epochs(
                    work_net, train_loaders[cid], train_cls_counts[cid],
                    device, local_epochs, lr, momentum, weight_decay,
                )
                bal_locals.append(w_bal)
                steps_list.append(n_steps)

        t_ev = time.perf_counter()
        if do_eval:
            pre_collapsed = [
                collapse_pd_model(bal_locals[i], log_priors[i], res_state=(res_locals[i] if use_res else None))
                for i in range(n_users)
            ]
            pre_pers, pre_gen, pre_eabs, pre_epre = evaluate_all_clients_with_errors(
                eval_net, pre_collapsed, test_loader, data_distributions, train_cls_counts, device, num_classes=n_classes
            )
            best_pers = np.maximum(best_pers, pre_pers)
            best_gen = np.maximum(best_gen, pre_gen)
            pre_p_mean, pre_p_std, pre_p_min = float(pre_pers.mean()), float(pre_pers.std()), float(pre_pers.min())
            pre_g_mean = float(pre_gen.mean())
            pre_ea_mean, pre_ep_mean = float(pre_eabs.mean()), float(pre_epre.mean())
            del pre_collapsed
        else:
            pre_p_mean = pre_p_std = pre_p_min = pre_g_mean = pre_ea_mean = pre_ep_mean = float("nan")

        t_agg = time.perf_counter()
        alpha_t = pfedccg_alpha_schedule(
            round_idx,
            alpha_base=float(p_cfg["alpha_base"]), alpha_amp=float(p_cfg["alpha_amp"]),
            tau0=float(p_cfg["tau0"]), tau_scale=float(p_cfg["tau_scale"]),
        )
        W_mat = optimize_W_l2(
            rho, data_distributions, alpha_t,
            max_iters=int(p_cfg["max_iters"]), proj_iters=int(p_cfg["proj_iters"]), tol=float(p_cfg["tol"]),
        )
        global_state, client_states = aggregate_pd_models(
            bal_locals, W_mat, rho,
            train_cls_counts=(train_cls_counts if use_cs else None),
            class_support_head=use_cs,
        )
        if use_res:
            res_states = aggregate_residual_heads(res_locals, W_mat)
            aux_comm_b = 2 * n_users * res_bytes
        else:
            aux_comm_b = 0

        if r_num in matrix_save_rounds:
            np.save(os.path.join(rounds_dir, f"W_round_{r_num:03d}.npy"), W_mat)

        agg_sec = time.perf_counter() - t_agg


        if do_eval:
            post_collapsed = [
                collapse_pd_model(
                    client_states[i], log_priors[i],
                    res_state=(res_states[i] if use_res and res_states is not None else None),
                )
                for i in range(n_users)
            ]
            post_pers, post_gen, post_eabs, post_epre = evaluate_all_clients_with_errors(
                eval_net, post_collapsed, test_loader, data_distributions, train_cls_counts, device, num_classes=n_classes
            )
            best_pers = np.maximum(best_pers, post_pers)
            best_gen = np.maximum(best_gen, post_gen)
            post_p_mean, post_p_std, post_p_min = float(post_pers.mean()), float(post_pers.std()), float(post_pers.min())
            post_g_mean = float(post_gen.mean())
            post_ea_mean, post_ep_mean = float(post_eabs.mean()), float(post_epre.mean())
            eval_net.load_state_dict(global_state)
            _, post_glob_acc = evaluate_distribution_weighted(
                eval_net, test_loader, np.full(n_classes, 1.0 / n_classes), device, num_classes=n_classes
            )
            off_best_mean, off_best_std, off_best_min = float(best_pers.mean()), float(best_pers.std()), float(best_pers.min())
            off_best_gen = float(best_gen.mean())
            del post_collapsed
        else:
            post_p_mean = post_p_std = post_p_min = post_g_mean = post_glob_acc = float("nan")
            post_ea_mean = post_ep_mean = float("nan")
            off_best_mean = off_best_std = off_best_min = off_best_gen = float("nan")

        eval_sec = time.perf_counter() - t_ev - agg_sec
        round_sec = time.perf_counter() - t_round

        diag = np.diag(W_mat)
        neff = 1.0 / np.maximum(np.sum(W_mat ** 2, axis=1), 1e-12)
        off_w = np.maximum(W_mat[off_mask], 0.0)
        w_tv = float(np.sum(off_w * tv_matrix[off_mask]) / float(off_w.sum())) if float(off_w.sum()) > 1e-12 else float("nan")

        up_b = n_users * model_bytes + (n_users * res_bytes if use_res else 0)
        down_b = n_users * model_bytes + (n_users * res_bytes if use_res else 0)

        rows.append({
            "round": r_num, "method": method, "device": str(device),
            "pre_agg_pers_mean": pre_p_mean, "pre_agg_pers_std": pre_p_std, "pre_agg_pers_min": pre_p_min,
            "pre_agg_gen_mean": pre_g_mean,
            "pre_agg_err_abs_mean": pre_ea_mean, "pre_agg_err_pre_mean": pre_ep_mean,
            "post_agg_pers_mean": post_p_mean, "post_agg_pers_std": post_p_std, "post_agg_pers_min": post_p_min,
            "post_agg_gen_mean": post_g_mean, "post_agg_global_acc": post_glob_acc,
            "post_agg_err_abs_mean": post_ea_mean, "post_agg_err_pre_mean": post_ep_mean,
            "official_best_pers_mean": off_best_mean, "official_best_pers_std": off_best_std,
            "official_best_pers_min": off_best_min, "official_best_gen_mean": off_best_gen,
            "alpha_t": alpha_t,
            "W_diag_min": float(diag.min()), "W_diag_med": float(np.median(diag)), "W_diag_max": float(diag.max()),
            "neff_med": float(np.median(neff)), "weighted_offdiag_tv": w_tv,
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
                f"Round {r_num:2d}/{comm_rounds} [{method}] | "
                f"PreAgg={pre_p_mean:5.2f}±{pre_p_std:4.2f} (min={pre_p_min:5.2f}, eAbs={pre_ea_mean:4.2f}) | "
                f"PostAgg={post_p_mean:5.2f}±{post_p_std:4.2f} (min={post_p_min:5.2f}, eAbs={post_ea_mean:4.2f}) | "
                f"Best={off_best_mean:5.2f} | Glob={post_glob_acc:5.2f}% | "
                f"neff={np.median(neff):.2f} | agg={agg_sec:.2f}s t={round_sec:.1f}s"
            )


        if r_num in ckpt_rounds:
            ckpt_path = os.path.join(ckpt_dir, f"checkpoint_round_{r_num:03d}.pt")
            torch.save({
                "completed_round": r_num, "comm_rounds": comm_rounds, "method": method,
                "pd_epsilon": float(epsilon), "pd_tau": float(tau),
                "client_states": client_states, "res_states": res_states, "global_state": global_state,
                "best_pers": best_pers, "best_gen": best_gen,
                "cum_comm_bytes": cum_comm_bytes, "rows": rows,
                "elapsed_time_sec": prior_elapsed_sec + (time.perf_counter() - t_start),
                "rng_state": _capture_rng_state(device),
            }, ckpt_path)
            print(f"  [PD-pFedCCG-Faithful] Saved checkpoint to {ckpt_path}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "round_metrics.csv"), index=False)
    last = rows[-1]
    total_time_sec = prior_elapsed_sec + (time.perf_counter() - t_start)
    summary = {
        "method": method, "device": str(device),
        "pd_epsilon": float(epsilon), "pd_tau": float(tau),
        "class_support_head": bool(use_cs), "use_residual_head": bool(use_res),
        "horizon_rounds": comm_rounds, "completed_rounds": int(last["round"]),
        "pre_agg_pers_mean": last["pre_agg_pers_mean"], "pre_agg_pers_std": last["pre_agg_pers_std"],
        "pre_agg_pers_min": last["pre_agg_pers_min"], "pre_agg_gen_mean": last["pre_agg_gen_mean"],
        "pre_agg_err_abs_mean": last["pre_agg_err_abs_mean"], "pre_agg_err_pre_mean": last["pre_agg_err_pre_mean"],
        "post_agg_pers_mean": last["post_agg_pers_mean"], "post_agg_pers_std": last["post_agg_pers_std"],
        "post_agg_pers_min": last["post_agg_pers_min"], "post_agg_gen_mean": last["post_agg_gen_mean"],
        "post_agg_global_acc": last["post_agg_global_acc"],
        "post_agg_err_abs_mean": last["post_agg_err_abs_mean"], "post_agg_err_pre_mean": last["post_agg_err_pre_mean"],
        "official_best_pers_mean": last["official_best_pers_mean"],
        "official_best_pers_std": last["official_best_pers_std"],
        "official_best_pers_min": last["official_best_pers_min"],
        "official_best_gen_mean": last["official_best_gen_mean"],
        "model_bytes": int(model_bytes),
        "res_head_bytes": int(res_bytes if use_res else 0),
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
    print(f"[PD-pFedCCG-Faithful] Finished {method} through round {int(last['round'])}/{comm_rounds}. Saved to {output_dir}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Paper-Faithful Prior-Decoupled pFedCCG Benchmark Runner")
    p.add_argument("--config", type=str, default="configs/pfedccg_paper_faithful_cifar10.yaml")
    p.add_argument("--method", type=str, required=True, choices=list(SUPPORTED_METHODS))
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--stop-at-round", type=int, default=None)
    p.add_argument("--resume-from", type=str, default=None)
    p.add_argument("--save-checkpoint-rounds", type=str, default="5,15,25,50")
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
    run_pd_pfedccg_experiment(
        cfg=cfg, method=args.method, output_dir=out_dir,
        epsilon=float(args.epsilon), tau=float(args.tau),
        stop_at_round=args.stop_at_round, resume_from=args.resume_from,
        save_ckpt_rounds=_parse_int_set(args.save_checkpoint_rounds),
    )


if __name__ == "__main__":
    main()

