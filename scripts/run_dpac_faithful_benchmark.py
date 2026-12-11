"""Paper-Faithful Benchmark Runner for Degree-Preserving Adaptive Collaboration (DPAC).

Matches the exact paper-faithful pFedCCG benchmark configuration:
  CIFAR-10, ResNet-10-GN, N=50 clients, capped Dirichlet beta=0.2,
  80/20 local train/val split, 10 local epochs, 50 communication rounds, seed=42.

Supports `--stop-at-round` (preserving the 50-round pFedCCG alpha schedule),
checkpoint saving at selected rounds, and `--resume-from` for seamless continuation
from round 5 -> 15 -> 50 with full RNG and training state preservation.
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
    train_client_epochs,
)
from src.methods.chi2_ot import vectorized_aggregate_models
from src.methods.dpac import (
    compute_innovation_affinity,
    compute_matrix_spectral_stats,
    dpac_adapt_matrix,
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


def run_dpac_experiment(
    cfg: Dict[str, Any],
    output_dir: str,
    stop_at_round: Optional[int] = None,
    resume_from: Optional[str] = None,
    save_ckpt_rounds: Optional[Set[int]] = None,
    chunk_size: int = 262144,
    rel_bound: float = 0.5,
) -> Dict[str, Any]:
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
        "method": "dpac",
        "dpac": {
            "rel_bound": float(rel_bound),
            "chunk_size": int(chunk_size),
            "stop_at_round": int(target_round),
            "resume_from": resume_from,
            "save_ckpt_rounds": sorted(ckpt_rounds),
        },
        "resolved_device": str(device),
        "output_dir": output_dir,
    })
    with open(os.path.join(output_dir, "resolved_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)

    print(
        f"[DPAC-Faithful] device={device} | N={n_users} | beta={beta} | horizon={comm_rounds} | "
        f"stop_at={target_round} | epochs={local_epochs} | bs={batch_size} | lr={lr} | "
        f"wd={weight_decay} | rel_bound={rel_bound} | seed={seed}"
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

    # Identical RNG sequence for partition & model init as paper-faithful pFedCCG
    set_seed(seed)
    net_dataidx_map, _, data_distributions = partition_capped_dirichlet_official(
        train_labels, n_parties=n_users, beta=beta
    )
    tv_matrix = compute_tv_matrix(data_distributions)
    counts = np.array([len(net_dataidx_map[i]) for i in range(n_users)], dtype=np.float64)
    rho = counts / counts.sum()
    pd.DataFrame(
        {"client_id": np.arange(n_users), "total_samples": counts.astype(int)}
    ).to_csv(os.path.join(output_dir, "client_sample_counts.csv"), index=False)

    pin_mem = device.type == "cuda"
    train_loaders: List[DataLoader] = []
    for i in range(n_users):
        idxs = net_dataidx_map[i]
        tr_idxs = idxs[: int(train_ratio * len(idxs))]
        ds_tr = CifarTruncated(train_images[tr_idxs], train_labels[tr_idxs], transform=transform_train)
        train_loaders.append(DataLoader(ds_tr, batch_size=batch_size, shuffle=True, pin_memory=pin_mem))

    test_ds = CifarTruncated(test_images, test_labels, transform=transform_test)
    test_loader = _materialize_test_tensor_loader(test_ds, batch_size=512, pin_mem=pin_mem)

    set_seed(seed)
    init_model = build_pfedccg_resnet10_gn(num_classes=n_classes).to(device)
    init_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    model_bytes = sum(t.numel() * t.element_size() for t in init_state.values())
    param_keys = [n for n, p in init_model.named_parameters() if p.requires_grad]

    client_states = [copy.deepcopy(init_state) for _ in range(n_users)]
    global_state = copy.deepcopy(init_state)
    work_net = copy.deepcopy(init_model).to(device)
    eval_net = copy.deepcopy(init_model).to(device)

    best_pers = np.zeros(n_users, dtype=np.float64)
    best_gen = np.zeros(n_users, dtype=np.float64)
    # Identical initial communication as pFedCCG-JS (label-dist init + model broadcast, 0 extra bytes)
    init_up = n_users * n_classes * 8
    init_down = n_users * model_bytes
    cum_comm_bytes = init_up + init_down
    rows: List[dict] = []
    start_round_idx = 0
    prior_elapsed_sec = 0.0

    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
        completed_round = int(ckpt["completed_round"])
        if completed_round >= target_round:
            print(f"[DPAC-Faithful] Checkpoint already at round {completed_round} >= stop_at={target_round}.")
            return ckpt.get("summary", {})
        start_round_idx = completed_round
        client_states = ckpt["client_states"]
        global_state = ckpt["global_state"]
        best_pers = np.asarray(ckpt["best_pers"], dtype=np.float64)
        best_gen = np.asarray(ckpt["best_gen"], dtype=np.float64)
        cum_comm_bytes = int(ckpt["cum_comm_bytes"])
        rows = list(ckpt["rows"])
        prior_elapsed_sec = float(ckpt.get("elapsed_time_sec", 0.0))
        _restore_rng_state(ckpt["rng_state"], device)
        print(f"[DPAC-Faithful] Resumed from {resume_from} (completed_round={completed_round} -> target={target_round})")

    active_ids = list(range(n_users))
    off_mask = ~np.eye(n_users, dtype=bool)
    p_cfg = cfg["pfedccg"]


    for round_idx in range(start_round_idx, target_round):
        r_num = round_idx + 1
        t_round = time.perf_counter()
        do_eval = (r_num % eval_every == 0) or (r_num == target_round)

        # Keep reference to X_i (received before local training) without copying
        prev_states = client_states

        # Local training -> Theta_i
        w_locals: List[dict] = []
        steps_list: List[int] = []
        for cid in range(n_users):
            set_seed(seed + round_idx * 1000 + cid)
            work_net.load_state_dict(prev_states[cid])
            w_c, n_steps = train_client_epochs(
                work_net, train_loaders[cid], device, local_epochs, lr, momentum, weight_decay
            )
            w_locals.append(w_c)
            steps_list.append(n_steps)

        # Protocol 1: Current-round PRE-AGGREGATION accuracy
        t_ev = time.perf_counter()
        if do_eval:
            pre_pers, pre_gen = evaluate_all_clients(
                eval_net, w_locals, test_loader, data_distributions, device, num_classes=n_classes
            )
            best_pers = np.maximum(best_pers, pre_pers)
            best_gen = np.maximum(best_gen, pre_gen)
            pre_p_mean, pre_p_std, pre_p_min = float(pre_pers.mean()), float(pre_pers.std()), float(pre_pers.min())
            pre_g_mean = float(pre_gen.mean())
        else:
            pre_p_mean = pre_p_std = pre_p_min = pre_g_mean = float("nan")

        # Server aggregation: pFedCCG-JS reference W0 + DPAC adaptation
        t_agg = time.perf_counter()
        alpha_t = pfedccg_alpha_schedule(
            round_idx,
            alpha_base=float(p_cfg["alpha_base"]),
            alpha_amp=float(p_cfg["alpha_amp"]),
            tau0=float(p_cfg["tau0"]),
            tau_scale=float(p_cfg["tau_scale"]),
        )
        W0 = optimize_W_l2(
            rho,
            data_distributions,
            alpha_t,
            max_iters=int(p_cfg["max_iters"]),
            proj_iters=int(p_cfg["proj_iters"]),
            tol=float(p_cfg["tol"]),
        )

        # Step A: Full-model innovation cosine affinity S_ij
        t_dpac_start = time.perf_counter()
        S_dyn, aff_info = compute_innovation_affinity(
            prev_states, w_locals, param_keys, chunk_size=chunk_size, device=device
        )
        # Steps B, C, D: Degree-preserving adaptive flow update
        W_dpac, dpac_info = dpac_adapt_matrix(W0, rho, S_dyn, rel_bound=rel_bound)
        dpac_extra_time_sec = time.perf_counter() - t_dpac_start

        # Aggregate X_next = W Theta
        global_state, pers_by_id = vectorized_aggregate_models(
            w_locals, W_dpac, rho, active_ids, local_bn=False
        )
        client_states = [pers_by_id[i] for i in range(n_users)]
        agg_sec = time.perf_counter() - t_agg

        # Protocol 2 & 3: Current-round POST-AGGREGATION & official running-best
        if do_eval:
            post_pers, post_gen = evaluate_all_clients(
                eval_net, client_states, test_loader, data_distributions, device, num_classes=n_classes
            )
            best_pers = np.maximum(best_pers, post_pers)
            best_gen = np.maximum(best_gen, post_gen)
            post_p_mean, post_p_std, post_p_min = float(post_pers.mean()), float(post_pers.std()), float(post_pers.min())
            post_g_mean = float(post_gen.mean())
            eval_net.load_state_dict(global_state)
            _, post_glob_acc = evaluate_distribution_weighted(
                eval_net, test_loader, np.full(n_classes, 1.0 / n_classes), device, num_classes=n_classes
            )
            off_best_mean, off_best_std, off_best_min = float(best_pers.mean()), float(best_pers.std()), float(best_pers.min())
            off_best_gen = float(best_gen.mean())
        else:
            post_p_mean = post_p_std = post_p_min = post_g_mean = post_glob_acc = float("nan")
            off_best_mean = off_best_std = off_best_min = off_best_gen = float("nan")

        eval_sec = time.perf_counter() - t_ev - agg_sec
        round_sec = time.perf_counter() - t_round

        # Matrix & spectral diagnostics for both W0 and W
        st0 = compute_matrix_spectral_stats(W0, rho)
        st = compute_matrix_spectral_stats(W_dpac, rho)
        off_w = np.maximum(W_dpac[off_mask], 0.0)
        w_tv = float(np.sum(off_w * tv_matrix[off_mask]) / float(off_w.sum())) if float(off_w.sum()) > 1e-12 else float("nan")

        if r_num in matrix_save_rounds:
            np.save(os.path.join(rounds_dir, f"W0_round_{r_num:03d}.npy"), W0)
            np.save(os.path.join(rounds_dir, f"W_round_{r_num:03d}.npy"), W_dpac)


        up_b = n_users * model_bytes
        down_b = n_users * model_bytes

        rows.append({
            "round": r_num, "method": "dpac", "device": str(device),
            "pre_agg_pers_mean": pre_p_mean, "pre_agg_pers_std": pre_p_std, "pre_agg_pers_min": pre_p_min,
            "pre_agg_gen_mean": pre_g_mean,
            "post_agg_pers_mean": post_p_mean, "post_agg_pers_std": post_p_std, "post_agg_pers_min": post_p_min,
            "post_agg_gen_mean": post_g_mean, "post_agg_global_acc": post_glob_acc,
            "official_best_pers_mean": off_best_mean, "official_best_pers_std": off_best_std,
            "official_best_pers_min": off_best_min, "official_best_gen_mean": off_best_gen,
            "ref_self_mean": st0["self_mean"], "ref_self_med": st0["self_med"],
            "ref_self_min": st0["self_min"], "ref_self_max": st0["self_max"],
            "dpac_self_mean": st["self_mean"], "dpac_self_med": st["self_med"],
            "dpac_self_min": st["self_min"], "dpac_self_max": st["self_max"],
            "ref_neff_mean": st0["neff_mean"], "ref_neff_med": st0["neff_med"], "ref_neff_min": st0["neff_min"],
            "dpac_neff_mean": st["neff_mean"], "dpac_neff_med": st["neff_med"], "dpac_neff_min": st["neff_min"],
            "ref_spectral_gap": st0["spectral_gap"], "dpac_spectral_gap": st["spectral_gap"],
            "ref_abs_nonstat_radius": st0["abs_nonstat_radius"],
            "dpac_abs_nonstat_radius": st["abs_nonstat_radius"],
            "rel_frob_dev": dpac_info["rel_frob_dev"],
            "min_rel_edge_ratio": dpac_info["min_rel_edge_ratio"],
            "max_rel_edge_ratio": dpac_info["max_rel_edge_ratio"],
            "align_obj_before": dpac_info["align_obj_before"],
            "align_obj_after": dpac_info["align_obj_after"],
            "align_obj_gain": dpac_info["align_obj_gain"],
            "eta": dpac_info["eta"], "h_max": dpac_info["h_max"], "M_rank": dpac_info["M_rank"],
            "linear_system_res_l2": dpac_info["linear_system_res_l2"],
            "linear_system_res_inf": dpac_info["linear_system_res_inf"],
            "row_stochasticity_res": dpac_info["row_stochasticity_res"],
            "stationarity_res": dpac_info["stationarity_res"],
            "reversibility_res_inf": dpac_info["reversibility_res_inf"],
            "reversibility_res_frob": dpac_info["reversibility_res_frob"],
            "max_self_weight_dev": dpac_info["max_self_weight_dev"],
            "max_offdiag_sum_dev": dpac_info["max_offdiag_sum_dev"],
            "num_zero_innov": aff_info["num_zero_innov"],
            "weighted_offdiag_tv": w_tv,
            "total_local_steps_round": int(sum(steps_list)),
            "mean_local_steps_per_client": float(np.mean(steps_list)),
            "comm_up_bytes": up_b, "comm_down_bytes": down_b,
            "cum_comm_mb": cum_comm_bytes / (1024.0 ** 2),
            "round_time_sec": round_sec, "agg_time_sec": agg_sec, "eval_time_sec": eval_sec,
            "dpac_affinity_time_sec": aff_info["affinity_time_sec"],
            "dpac_solve_time_sec": dpac_info["solve_time_sec"],
            "dpac_total_extra_time_sec": dpac_extra_time_sec,
        })
        cum_comm_bytes += up_b + down_b

        if do_eval:
            print(
                f"Round {r_num:2d}/{comm_rounds} | PreAgg={pre_p_mean:5.2f}±{pre_p_std:4.2f} (min={pre_p_min:5.2f}) | "
                f"PostAgg={post_p_mean:5.2f}±{post_p_std:4.2f} (min={post_p_min:5.2f}) | "
                f"Best={off_best_mean:5.2f} | Glob={post_glob_acc:5.2f}% | "
                f"eta={dpac_info['eta']:.3f} dF={dpac_info['rel_frob_dev']:.3f} "
                f"extra={dpac_extra_time_sec:.2f}s t={round_sec:.1f}s"
            )

        if r_num in ckpt_rounds:
            ckpt_path = os.path.join(ckpt_dir, f"checkpoint_round_{r_num:03d}.pt")
            torch.save({
                "completed_round": r_num,
                "comm_rounds": comm_rounds,
                "client_states": client_states,
                "global_state": global_state,
                "best_pers": best_pers,
                "best_gen": best_gen,
                "cum_comm_bytes": cum_comm_bytes,
                "rows": rows,
                "elapsed_time_sec": prior_elapsed_sec + (time.perf_counter() - t_start),
                "rng_state": _capture_rng_state(device),
            }, ckpt_path)
            print(f"  [DPAC-Faithful] Saved checkpoint to {ckpt_path}")


    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "round_metrics.csv"), index=False)
    last = rows[-1]
    total_time_sec = prior_elapsed_sec + (time.perf_counter() - t_start)
    summary = {
        "method": "dpac", "device": str(device),
        "horizon_rounds": comm_rounds, "completed_rounds": int(last["round"]),
        "rel_bound": float(rel_bound),
        "pre_agg_pers_mean": last["pre_agg_pers_mean"], "pre_agg_pers_std": last["pre_agg_pers_std"],
        "pre_agg_pers_min": last["pre_agg_pers_min"], "pre_agg_gen_mean": last["pre_agg_gen_mean"],
        "post_agg_pers_mean": last["post_agg_pers_mean"], "post_agg_pers_std": last["post_agg_pers_std"],
        "post_agg_pers_min": last["post_agg_pers_min"], "post_agg_gen_mean": last["post_agg_gen_mean"],
        "post_agg_global_acc": last["post_agg_global_acc"],
        "official_best_pers_mean": last["official_best_pers_mean"],
        "official_best_pers_std": last["official_best_pers_std"],
        "official_best_pers_min": last["official_best_pers_min"],
        "official_best_gen_mean": last["official_best_gen_mean"],
        "mean_eta": float(df["eta"].mean()),
        "mean_rel_frob_dev": float(df["rel_frob_dev"].mean()),
        "min_rel_edge_ratio_overall": float(df["min_rel_edge_ratio"].min()),
        "max_rel_edge_ratio_overall": float(df["max_rel_edge_ratio"].max()),
        "max_row_stochasticity_res": float(df["row_stochasticity_res"].max()),
        "max_stationarity_res": float(df["stationarity_res"].max()),
        "max_reversibility_res_inf": float(df["reversibility_res_inf"].max()),
        "max_self_weight_dev": float(df["max_self_weight_dev"].max()),
        "mean_local_steps_per_client": float(df["mean_local_steps_per_client"].mean()),
        "cum_comm_mb": float(last["cum_comm_mb"]),
        "total_time_sec": float(total_time_sec),
        "mean_agg_time_sec": float(df["agg_time_sec"].mean()),
        "mean_dpac_affinity_time_sec": float(df["dpac_affinity_time_sec"].mean()),
        "mean_dpac_solve_time_sec": float(df["dpac_solve_time_sec"].mean()),
        "mean_dpac_total_extra_time_sec": float(df["dpac_total_extra_time_sec"].mean()),
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if int(last["round"]) >= comm_rounds:
        with open(os.path.join(output_dir, "COMPLETED"), "w", encoding="utf-8") as f:
            f.write(f"method=dpac\nrounds={comm_rounds}\n")
    print(f"[DPAC-Faithful] Finished through round {int(last['round'])}/{comm_rounds}. Saved to {output_dir}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Paper-Faithful DPAC Benchmark Runner")
    p.add_argument("--config", type=str, default="configs/pfedccg_paper_faithful_cifar10.yaml")
    p.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--stop-at-round", type=int, default=None)
    p.add_argument("--resume-from", type=str, default=None)
    p.add_argument("--save-checkpoint-rounds", type=str, default="5,15,50")
    p.add_argument("--chunk-size", type=int, default=262144)
    p.add_argument("--output-dir", type=str, default=None)
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.device is not None:
        cfg["device"] = args.device
    if args.eval_every is not None:
        cfg["eval_every"] = int(args.eval_every)

    out_root = str(cfg.get("output_root", "results/pfedccg_faithful_cifar10_n50_b0.2_r50_seed42"))
    out_dir = args.output_dir or os.path.join(out_root, "dpac")
    run_dpac_experiment(
        cfg=cfg,
        output_dir=out_dir,
        stop_at_round=args.stop_at_round,
        resume_from=args.resume_from,
        save_ckpt_rounds=_parse_int_set(args.save_checkpoint_rounds),
        chunk_size=int(args.chunk_size),
    )


if __name__ == "__main__":
    main()

