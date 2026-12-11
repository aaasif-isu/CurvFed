"""Paper-Faithful Benchmark Runner for Projected Collaboration Descent (PCD).

Matches the exact paper-faithful pFedCCG benchmark configuration:
  CIFAR-10, ResNet-10-GN, N=50 clients, capped Dirichlet beta=0.2,
  80/20 local train/val split, 10 local epochs, 50 communication rounds, seed=42.

Preserves all existing baselines and results without modification.
Logs per-round collaboration strength alpha, rejection rate, self-weight,
effective contributors (N_eff), spectral gap, pre/post-aggregation test accuracy,
official running-best accuracy, validation loss (pre/post + monotonicity check),
communication overhead (model + CountSketch auxiliary uplink), and runtime breakdown.
"""

import argparse
import copy
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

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
from scripts.run_val_hypergrad_diagnostic import (
    compute_val_loss_and_grad,
    flatten_state_params,
)
from src.core.train_utils import weighted_average
from src.methods.pcd import (
    compute_centered_gram,
    countsketch_project_matrix,
    line_search_alpha_golden,
    solve_pcd_peer_weights,
)
from src.models.resnet_cifar_gn import build_pfedccg_resnet10_gn


def unflatten_to_state_dict(
    base_state: dict,
    flat: torch.Tensor,
    param_meta: List[Tuple[str, torch.Size, int]],
) -> dict:
    out = {k: v.detach().cpu().clone() for k, v in base_state.items()}
    offset = 0
    for name, shape, numel in param_meta:
        out[name] = flat[offset : offset + numel].view(shape).to(dtype=out[name].dtype).cpu().clone()
        offset += numel
    return out


def run_pcd_experiment(
    cfg: Dict[str, Any],
    output_dir: str,
    proj_dim: int = 4096,
    n_golden_iters: int = 10,
    chunk_size: int = 262144,
    qp_max_iters: int = 3000,
    qp_tol: float = 1e-8,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    device = resolve_device(str(cfg.get("device", "auto")), int(cfg.get("num_threads", 4)))
    seed = int(cfg["seed"])
    set_seed(seed)

    os.makedirs(output_dir, exist_ok=True)
    rounds_dir = os.path.join(output_dir, "rounds")
    os.makedirs(rounds_dir, exist_ok=True)

    resolved = copy.deepcopy(cfg)
    resolved.update({
        "method": "pcd",
        "pcd": {
            "proj_dim": int(proj_dim),
            "n_golden_iters": int(n_golden_iters),
            "chunk_size": int(chunk_size),
            "qp_max_iters": int(qp_max_iters),
            "qp_tol": float(qp_tol),
        },
        "resolved_device": str(device),
        "output_dir": output_dir,
    })
    with open(os.path.join(output_dir, "resolved_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)

    n_users = int(cfg["num_users"])
    n_classes = int(cfg["num_classes"])
    beta = float(cfg["beta"])
    batch_size = int(cfg["batch_size"])
    comm_rounds = int(cfg["comm_rounds"])
    local_epochs = int(cfg["local_epochs"])
    eval_every = max(1, int(cfg.get("eval_every", 1)))
    lr = float(cfg["lr"])
    momentum = float(cfg["momentum"])
    weight_decay = float(cfg["weight_decay"])
    train_ratio = float(cfg.get("train_val_ratio", 0.8))

    print(
        f"[PCD-Faithful] device={device} | N={n_users} | beta={beta} | rounds={comm_rounds} | "
        f"epochs={local_epochs} | bs={batch_size} | lr={lr} | wd={weight_decay} | "
        f"k={proj_dim} | golden_iters={n_golden_iters} | seed={seed}"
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
    counts = np.array([len(net_dataidx_map[i]) for i in range(n_users)], dtype=np.float64)
    rho = counts / counts.sum()
    pd.DataFrame(
        {"client_id": np.arange(n_users), "total_samples": counts.astype(int)}
    ).to_csv(os.path.join(output_dir, "client_sample_counts.csv"), index=False)

    pin_mem = device.type == "cuda"
    train_loaders: List[DataLoader] = []
    val_loaders: List[DataLoader] = []
    for i in range(n_users):
        idxs = net_dataidx_map[i]
        split = int(train_ratio * len(idxs))
        tr_idxs, val_idxs = idxs[:split], idxs[split:]
        ds_tr = CifarTruncated(train_images[tr_idxs], train_labels[tr_idxs], transform=transform_train)
        ds_val = CifarTruncated(train_images[val_idxs], train_labels[val_idxs], transform=transform_test)
        train_loaders.append(DataLoader(ds_tr, batch_size=batch_size, shuffle=True, pin_memory=pin_mem))
        val_loaders.append(DataLoader(ds_val, batch_size=256, shuffle=False, pin_memory=pin_mem))

    test_ds = CifarTruncated(test_images, test_labels, transform=transform_test)
    test_loader = _materialize_test_tensor_loader(test_ds, batch_size=512, pin_mem=pin_mem)

    set_seed(seed)
    init_model = build_pfedccg_resnet10_gn(num_classes=n_classes).to(device)
    init_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    model_bytes = sum(t.numel() * t.element_size() for t in init_state.values())
    param_keys = [n for n, p in init_model.named_parameters() if p.requires_grad]
    param_meta = [(n, p.shape, p.numel()) for n, p in init_model.named_parameters() if p.requires_grad]
    aux_bytes_per_client = int(proj_dim) * 4

    client_states = [copy.deepcopy(init_state) for _ in range(n_users)]
    work_net = copy.deepcopy(init_model).to(device)
    eval_net = copy.deepcopy(init_model).to(device)

    best_pers = np.zeros(n_users, dtype=np.float64)
    best_gen = np.zeros(n_users, dtype=np.float64)
    cum_comm_bytes = n_users * model_bytes
    off_mask = ~np.eye(n_users, dtype=bool)
    rows: List[dict] = []

    for round_idx in range(comm_rounds):
        r_num = round_idx + 1
        t_round = time.perf_counter()
        do_eval = (r_num % eval_every == 0) or (r_num == comm_rounds)

        # 1. Local training
        t_tr = time.perf_counter()
        w_locals: List[dict] = []
        steps_list: List[int] = []
        for cid in range(n_users):
            set_seed(seed + round_idx * 1000 + cid)
            work_net.load_state_dict(client_states[cid])
            w_c, n_steps = train_client_epochs(
                work_net, train_loaders[cid], device, local_epochs, lr, momentum, weight_decay
            )
            w_locals.append(w_c)
            steps_list.append(n_steps)
        train_sec = time.perf_counter() - t_tr

        # Protocol 1: Current-round PRE-AGGREGATION test accuracy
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
        eval_pre_sec = time.perf_counter() - t_ev

        # 2. Client-side private validation gradient at current local model + CountSketch compression
        t_vg = time.perf_counter()
        pre_val_losses = np.zeros(n_users, dtype=np.float64)
        grad_list: List[torch.Tensor] = []
        for cid in range(n_users):
            v_loss, g_vec = compute_val_loss_and_grad(
                work_net, w_locals[cid], val_loaders[cid], param_keys, device
            )
            pre_val_losses[cid] = v_loss
            grad_list.append(g_vec)
        Grad_val = torch.stack(grad_list, dim=0)
        round_sketch_seed = seed + r_num * 1009
        Z_g = countsketch_project_matrix(Grad_val, proj_dim, round_sketch_seed, chunk_size=chunk_size, device=device)
        del Grad_val, grad_list
        val_grad_sec = time.perf_counter() - t_vg


        # 3, 4, 5. Server-side Gram, directional inner products, Euclidean cone QP, peer mixtures
        t_srv = time.perf_counter()
        Theta = torch.stack([flatten_state_params(w, param_keys) for w in w_locals], dim=0)
        Z_th = countsketch_project_matrix(Theta, proj_dim, round_sketch_seed, chunk_size=chunk_size, device=device)
        C_hat = (Z_g @ Z_th.T - (Z_g * Z_th).sum(dim=1, keepdim=True)).numpy().astype(np.float64)
        M_c, gram_ms = compute_centered_gram(Theta, chunk_size=chunk_size, device=device)
        W_peer, has_dir, qp_stats = solve_pcd_peer_weights(
            C_hat, M_c, max_iters=qp_max_iters, tol=qp_tol
        )
        Phi_peers = torch.from_numpy(W_peer.astype(np.float32)) @ Theta
        global_state = weighted_average(w_locals, rho.tolist())
        server_pcd_sec = time.perf_counter() - t_srv

        # 6, 7. Client-side private validation-loss line search over alpha in [0, 1]
        t_ls = time.perf_counter()
        alphas = np.zeros(n_users, dtype=np.float64)
        post_val_losses = pre_val_losses.copy()
        new_client_states: List[dict] = []
        for cid in range(n_users):
            if has_dir[cid]:
                a_star, v_star = line_search_alpha_golden(
                    work_net, Theta[cid], Phi_peers[cid], float(pre_val_losses[cid]),
                    param_meta, val_loaders[cid], device, n_golden_iters=n_golden_iters,
                )
                alphas[cid] = a_star
                post_val_losses[cid] = v_star
                if a_star > 0.0:
                    flat_pers = (1.0 - a_star) * Theta[cid] + a_star * Phi_peers[cid]
                    new_client_states.append(unflatten_to_state_dict(w_locals[cid], flat_pers, param_meta))
                else:
                    new_client_states.append(w_locals[cid])
            else:
                new_client_states.append(w_locals[cid])
        client_states = new_client_states
        line_search_sec = time.perf_counter() - t_ls
        del Theta, Phi_peers

        # Effective collaboration matrix A_ij = (1 - alpha_i) delta_ij + alpha_i W_ij
        A_mat = np.diag(1.0 - alphas) + alphas[:, None] * W_peer
        diag = np.diag(A_mat)
        neff = 1.0 / np.maximum(np.sum(A_mat ** 2, axis=1), 1e-12)
        eig_mags = np.sort(np.abs(np.linalg.eigvals(A_mat)))[::-1]
        spectral_gap = float(1.0 - eig_mags[1]) if len(eig_mags) > 1 else 1.0
        off_w = np.maximum(A_mat[off_mask], 0.0)
        w_tv = float(np.sum(off_w * tv_matrix[off_mask]) / float(off_w.sum())) if float(off_w.sum()) > 1e-12 else float("nan")

        if r_num in (1, 10, 25, comm_rounds):
            np.save(os.path.join(rounds_dir, f"A_round_{r_num:03d}.npy"), A_mat)

        # Protocol 2 & 3: Current-round POST-AGGREGATION & official running-best
        t_ev2 = time.perf_counter()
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
        eval_sec = eval_pre_sec + (time.perf_counter() - t_ev2)
        round_sec = time.perf_counter() - t_round


        # Communication: 1 model + aux sketch up, 1 peer-mixture model down (0 extra round-trips)
        aux_up_b = n_users * aux_bytes_per_client
        up_b = n_users * model_bytes + aux_up_b
        down_b = n_users * model_bytes
        cum_comm_bytes += up_b + down_b
        val_deltas = post_val_losses - pre_val_losses

        rows.append({
            "round": r_num, "method": "pcd", "device": str(device),
            "pre_agg_pers_mean": pre_p_mean, "pre_agg_pers_std": pre_p_std, "pre_agg_pers_min": pre_p_min,
            "pre_agg_gen_mean": pre_g_mean,
            "post_agg_pers_mean": post_p_mean, "post_agg_pers_std": post_p_std, "post_agg_pers_min": post_p_min,
            "post_agg_gen_mean": post_g_mean, "post_agg_global_acc": post_glob_acc,
            "official_best_pers_mean": off_best_mean, "official_best_pers_std": off_best_std,
            "official_best_pers_min": off_best_min, "official_best_gen_mean": off_best_gen,
            "pre_agg_val_loss_mean": float(pre_val_losses.mean()),
            "post_agg_val_loss_mean": float(post_val_losses.mean()),
            "val_loss_delta_mean": float(val_deltas.mean()),
            "val_loss_max_increase": float(val_deltas.max()),
            "alpha_mean": float(alphas.mean()), "alpha_med": float(np.median(alphas)),
            "alpha_min": float(alphas.min()), "alpha_max": float(alphas.max()),
            "rejection_rate": float(np.mean(alphas == 0.0)),
            "no_descent_peer_rate": qp_stats["no_descent_peer_rate"],
            "A_diag_min": float(diag.min()), "A_diag_med": float(np.median(diag)), "A_diag_max": float(diag.max()),
            "neff_mean": float(neff.mean()), "neff_med": float(np.median(neff)), "neff_min": float(neff.min()),
            "spectral_gap": spectral_gap, "weighted_offdiag_tv": w_tv,
            "qp_iters_mean": qp_stats["qp_iters_mean"], "qp_kkt_max": qp_stats["qp_kkt_max"],
            "qp_all_converged": qp_stats["qp_all_converged"], "gram_ms": gram_ms,
            "qp_solve_ms": qp_stats["qp_solve_ms"],
            "mean_local_steps_per_client": float(np.mean(steps_list)),
            "comm_up_bytes": up_b, "comm_down_bytes": down_b, "aux_comm_up_bytes": aux_up_b,
            "aux_comm_pct_of_model": 100.0 * (aux_bytes_per_client / max(model_bytes, 1)),
            "cum_comm_mb": cum_comm_bytes / (1024.0 ** 2),
            "round_time_sec": round_sec, "train_time_sec": train_sec,
            "val_grad_time_sec": val_grad_sec, "server_pcd_time_sec": server_pcd_sec,
            "line_search_time_sec": line_search_sec, "eval_time_sec": eval_sec,
        })
        if do_eval:
            print(
                f"Round {r_num:2d}/{comm_rounds} | PreAgg={pre_p_mean:5.2f} | PostAgg={post_p_mean:5.2f} | "
                f"Best={off_best_mean:5.2f} | Glob={post_glob_acc:5.2f}% | "
                f"alpha={alphas.mean():.3f} rej={np.mean(alphas==0.0):.2f} neff={np.median(neff):.2f} "
                f"dVal={val_deltas.mean():+.4f} | t={round_sec:.1f}s"
            )


    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "round_metrics.csv"), index=False)
    last = rows[-1]
    summary = {
        "method": "pcd", "device": str(device), "rounds": comm_rounds,
        "proj_dim": int(proj_dim), "n_golden_iters": int(n_golden_iters),
        "pre_agg_pers_mean": last["pre_agg_pers_mean"], "pre_agg_pers_std": last["pre_agg_pers_std"],
        "pre_agg_pers_min": last["pre_agg_pers_min"], "pre_agg_gen_mean": last["pre_agg_gen_mean"],
        "post_agg_pers_mean": last["post_agg_pers_mean"], "post_agg_pers_std": last["post_agg_pers_std"],
        "post_agg_pers_min": last["post_agg_pers_min"], "post_agg_gen_mean": last["post_agg_gen_mean"],
        "post_agg_global_acc": last["post_agg_global_acc"],
        "official_best_pers_mean": last["official_best_pers_mean"],
        "official_best_pers_std": last["official_best_pers_std"],
        "official_best_pers_min": last["official_best_pers_min"],
        "official_best_gen_mean": last["official_best_gen_mean"],
        "mean_alpha_all_rounds": float(df["alpha_mean"].mean()),
        "mean_rejection_rate_all_rounds": float(df["rejection_rate"].mean()),
        "max_val_loss_increase_any_round": float(df["val_loss_max_increase"].max()),
        "final_neff_med": float(last["neff_med"]),
        "final_self_weight_med": float(last["A_diag_med"]),
        "final_spectral_gap": float(last["spectral_gap"]),
        "aux_comm_pct_of_model": float(last["aux_comm_pct_of_model"]),
        "cum_comm_mb": float(last["cum_comm_mb"]),
        "total_time_sec": float(time.perf_counter() - t_start),
        "mean_val_grad_time_sec": float(df["val_grad_time_sec"].mean()),
        "mean_server_pcd_time_sec": float(df["server_pcd_time_sec"].mean()),
        "mean_line_search_time_sec": float(df["line_search_time_sec"].mean()),
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(output_dir, "COMPLETED"), "w", encoding="utf-8") as f:
        f.write(f"method=pcd\nrounds={comm_rounds}\n")
    print(f"[PCD-Faithful] Finished. Saved to {output_dir}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Paper-Faithful PCD Benchmark Runner")
    p.add_argument("--config", type=str, default="configs/pfedccg_paper_faithful_cifar10.yaml")
    p.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--proj-dim", type=int, default=4096)
    p.add_argument("--golden-iters", type=int, default=10)
    p.add_argument("--chunk-size", type=int, default=262144)
    p.add_argument("--output-dir", type=str, default=None)
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.device is not None:
        cfg["device"] = args.device
    if args.rounds is not None:
        cfg["comm_rounds"] = int(args.rounds)
    if args.eval_every is not None:
        cfg["eval_every"] = int(args.eval_every)

    out_root = str(cfg.get("output_root", "results/pfedccg_faithful_cifar10_n50_b0.2_r50_seed42"))
    out_dir = args.output_dir or os.path.join(out_root, "pcd")
    run_pcd_experiment(
        cfg=cfg,
        output_dir=out_dir,
        proj_dim=int(args.proj_dim),
        n_golden_iters=int(args.golden_iters),
        chunk_size=int(args.chunk_size),
    )


if __name__ == "__main__":
    main()

