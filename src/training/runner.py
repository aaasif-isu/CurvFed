"""Unified deterministic training, evaluation, checkpoint/resume, and deduplicated GCDC runner."""

import copy
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data import (
    ArrayDataset,
    compute_tv_matrix,
    get_dataset_spec,
    load_raw_dataset,
    materialize_test_loader,
    partition_dataset,
)
from ..methods import (
    build_S_from_head_cosine,
    cfl_server_step,
    cflgp_server_step,
    collapse_balanced_prior_models,
    collapse_fedrod_models,
    compute_cflgp_probe_gradients,
    compute_gcdc_prior_shifts,
    compute_graphrx_diff_matrix,
    compute_laplace_log_prior,
    compute_pfedgraph_cosine_diff,
    fedaghn_server_step,
    fedamp_server_step,
    fedgwc_server_step,
    fedpac_server_step,
    fedrep_aggregate_models,
    fedrod_aggregate,
    flatten_state_params,
    gcdc_aggregate,
    get_classifier_keys,
    init_cfl_state,
    init_cflgp_state,
    init_fedaghn_state,
    init_fedgwc_state,
    make_zero_residual_head,
    optimize_W_l2,
    optimize_W_l2_from_S,
    pfedccg_alpha_schedule,
    pfedcs_server_step,
    pfedgraph_aggregate_models,
    prepare_fedcollab_coalitions,
    solve_graphrx_matrix,
    solve_pfedgraph_matrix,
    train_client_balanced_epochs,
    train_client_ce_epochs,
    train_client_ce_with_loss_trace,
    train_client_fedamp_epochs,
    train_client_fedpac_epochs,
    train_client_fedprox_epochs,
    train_client_fedrep_epochs,
    train_client_fedrod_epochs,
    train_client_pfedcs_epochs,
    vectorized_aggregate_models,
    weighted_average,
)
from ..methods.pfedgraph import train_client_pfedgraph_epochs
from ..models import build_model
from .config import RunSpec, build_execution_plan, load_and_expand_config
from .evaluator import (
    evaluate_all_clients,
    evaluate_heads_from_cached_features,
    evaluate_shared_global_model,
    extract_shared_backbone_features,
)
from .io import (
    allocate_unique_dir,
    capture_rng_state,
    finalize_run_directory,
    init_run_directory,
    resolve_device,
    resolve_run_target,
    restore_rng_state,
    save_configured_checkpoints,
    set_seed,
)


def _setup_federated_context(base: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Deterministically load data, partition clients, and build initial model matching pFedCCG RNG order."""
    seed = int(base["seed"])
    set_seed(seed)
    ds_name = str(base["dataset"])
    ds_spec = get_dataset_spec(ds_name)
    n_classes = int(ds_spec["num_classes"])
    in_channels = int(ds_spec["input_channels"])
    n_users = int(base["num_users"])
    batch_size = int(base["batch_size"])
    train_ratio = float(base["train_val_ratio"])

    train_images, train_labels, test_images, test_labels, tr_tf, te_tf = load_raw_dataset(
        ds_name, data_root=str(base["data_root"]), download=True
    )

    set_seed(seed)
    net_dataidx_map, _, data_distributions = partition_dataset(
        str(base["partition"]), train_labels, n_parties=n_users, beta=float(base["beta"])
    )
    tv_matrix = compute_tv_matrix(data_distributions)
    total_counts = np.array([len(net_dataidx_map[i]) for i in range(n_users)], dtype=np.float64)

    pin_mem = device.type == "cuda"
    train_loaders: List[DataLoader] = []
    train_counts = np.zeros(n_users, dtype=np.float64)
    train_cls_counts = np.zeros((n_users, n_classes), dtype=np.int64)
    for i in range(n_users):
        idxs = net_dataidx_map[i]
        n_tr = max(1, int(train_ratio * len(idxs))) if train_ratio < 1.0 else len(idxs)
        tr_idxs = idxs[:n_tr]
        train_counts[i] = float(len(tr_idxs))
        train_cls_counts[i] = np.bincount(train_labels[tr_idxs], minlength=n_classes)
        ds_tr = ArrayDataset(train_images[tr_idxs], train_labels[tr_idxs], transform=tr_tf)
        train_loaders.append(DataLoader(ds_tr, batch_size=batch_size, shuffle=True, pin_memory=pin_mem))

    rho = total_counts / total_counts.sum()
    q_train = train_counts / train_counts.sum()
    test_ds = ArrayDataset(test_images, test_labels, transform=te_tf)
    test_loader = materialize_test_loader(test_ds, batch_size=512, pin_memory=pin_mem)

    set_seed(seed)
    init_model = build_model(str(base["model"]), num_classes=n_classes, input_channels=in_channels).to(device)
    init_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    model_bytes = sum(t.numel() * t.element_size() for t in init_state.values())
    param_keys = [n for n, p in init_model.named_parameters() if p.requires_grad]

    return {
        "n_users": n_users,
        "n_classes": n_classes,
        "data_distributions": data_distributions,
        "tv_matrix": tv_matrix,
        "total_counts": total_counts,
        "train_counts": train_counts,
        "train_cls_counts": train_cls_counts,
        "rho": rho,
        "q_train": q_train,
        "train_loaders": train_loaders,
        "test_loader": test_loader,
        "init_model": init_model,
        "init_state": init_state,
        "model_bytes": model_bytes,
        "param_keys": param_keys,
    }


def _graph_stats(W: Optional[np.ndarray], tv_matrix: np.ndarray) -> Tuple[float, float, float, float, float]:
    if W is None:
        nan = float("nan")
        return nan, nan, nan, nan, nan
    n = W.shape[0]
    diag = np.diag(W)
    neff = float(np.median(1.0 / np.maximum(np.sum(W ** 2, axis=1), 1e-12)))
    off_mask = ~np.eye(n, dtype=bool)
    off_w = np.maximum(W[off_mask], 0.0)
    w_tv = float(np.sum(off_w * tv_matrix[off_mask]) / float(off_w.sum())) if float(off_w.sum()) > 1e-12 else float("nan")
    return float(diag.min()), float(np.median(diag)), float(diag.max()), neff, w_tv


def _build_metric_row(
    r_num: int,
    method: str,
    device: torch.device,
    pre_stats: Tuple[float, float, float, float, float, float],
    post_stats: Tuple[float, float, float, float, float, float, float],
    best_pers: np.ndarray,
    best_gen: np.ndarray,
    do_eval: bool,
    alpha_t: float,
    g_stats: Tuple[float, float, float, float, float],
    steps_list: Sequence[int],
    up_b: int,
    down_b: int,
    aux_comm_b: int,
    model_bytes: int,
    n_active: int,
    cum_comm_bytes_before: int,
    round_sec: float,
    agg_sec: float,
    eval_sec: float,
) -> dict:
    if do_eval:
        ob_mean, ob_std, ob_min = float(best_pers.mean()), float(best_pers.std()), float(best_pers.min())
        ob_gen = float(best_gen.mean())
    else:
        ob_mean = ob_std = ob_min = ob_gen = float("nan")
    return {
        "round": r_num,
        "method": method,
        "device": str(device),
        "pre_agg_pers_mean": pre_stats[0],
        "pre_agg_pers_std": pre_stats[1],
        "pre_agg_pers_min": pre_stats[2],
        "pre_agg_gen_mean": pre_stats[3],
        "pre_agg_err_abs_mean": pre_stats[4],
        "pre_agg_err_pre_mean": pre_stats[5],
        "post_agg_pers_mean": post_stats[0],
        "post_agg_pers_std": post_stats[1],
        "post_agg_pers_min": post_stats[2],
        "post_agg_gen_mean": post_stats[3],
        "post_agg_global_acc": post_stats[4],
        "post_agg_err_abs_mean": post_stats[5],
        "post_agg_err_pre_mean": post_stats[6],
        "official_best_pers_mean": ob_mean,
        "official_best_pers_std": ob_std,
        "official_best_pers_min": ob_min,
        "official_best_gen_mean": ob_gen,
        "alpha_t": alpha_t,
        "W_diag_min": g_stats[0],
        "W_diag_med": g_stats[1],
        "W_diag_max": g_stats[2],
        "neff_med": g_stats[3],
        "weighted_offdiag_tv": g_stats[4],
        "total_local_steps_round": int(sum(steps_list)),
        "mean_local_steps_per_client": float(np.mean(steps_list)),
        "comm_up_bytes": int(up_b),
        "comm_down_bytes": int(down_b),
        "aux_comm_bytes": int(aux_comm_b),
        "aux_comm_pct_of_model": 100.0 * (aux_comm_b / max(2 * n_active * model_bytes, 1)),
        "cum_comm_mb": cum_comm_bytes_before / (1024.0 ** 2),
        "round_time_sec": round_sec,
        "agg_time_sec": agg_sec,
        "eval_time_sec": eval_sec,
    }


def _summarize_client_arrays(
    pers: np.ndarray, gen: np.ndarray, eabs: np.ndarray, epre: np.ndarray
) -> Tuple[float, float, float, float, float, float]:
    return (
        float(pers.mean()),
        float(pers.std()),
        float(pers.min()),
        float(gen.mean()),
        float(eabs.mean()),
        float(epre.mean()),
    )


def _execute_single_run(spec: RunSpec) -> Dict[str, Any]:
    target = resolve_run_target(spec)
    if target["action"] == "skip":
        print(f"[SKIP] Completed run already exists: {target['output_dir']}")
        return {"status": "skipped", "output_dir": target["output_dir"], "method": spec.method}

    t_start = time.perf_counter()
    base, exec_cfg, method = spec.base, spec.execution, spec.method
    output_dir, resume_from = target["output_dir"], target["resume_from"]

    device = resolve_device(str(exec_cfg["device"]), int(exec_cfg["num_threads"]))
    ctx = _setup_federated_context(base, device)
    n_users, n_classes = ctx["n_users"], ctx["n_classes"]
    data_distributions, tv_matrix = ctx["data_distributions"], ctx["tv_matrix"]
    train_cls_counts, rho, q_train = ctx["train_cls_counts"], ctx["rho"], ctx["q_train"]
    train_loaders, test_loader = ctx["train_loaders"], ctx["test_loader"]
    init_model, init_state, model_bytes = ctx["init_model"], ctx["init_state"], ctx["model_bytes"]
    param_keys = ctx["param_keys"]

    rounds_dir, ckpt_dir = init_run_directory(
        spec, output_dir, device, ctx["total_counts"], ctx["train_counts"], rho, q_train, resume_from=resume_from
    )

    seed = int(base["seed"])
    comm_rounds, local_epochs = int(base["comm_rounds"]), int(base["local_epochs"])
    opt_name = str(base["optimizer"])
    lr, momentum, weight_decay = float(base["lr"]), float(base["momentum"]), float(base["weight_decay"])
    frac = float(base["frac"])
    eval_every = int(exec_cfg["eval_every"])
    ckpt_every = int(exec_cfg["checkpoint_every"])
    ckpt_rounds = {int(r) for r in exec_cfg["checkpoint_rounds"]}
    mat_rounds = {int(r) for r in exec_cfg["save_matrix_rounds"] if int(r) <= comm_rounds}

    head_keys = set(get_classifier_keys(param_keys))
    head_bytes = sum(init_state[k].numel() * init_state[k].element_size() for k in head_keys)
    backbone_bytes = max(0, model_bytes - head_bytes)
    grad_bytes = sum(init_state[k].numel() * init_state[k].element_size() for k in param_keys)

    work_net = copy.deepcopy(init_model).to(device)
    eval_net = copy.deepcopy(init_model).to(device)
    res_head = make_zero_residual_head(int(init_model.classifier.in_features), n_classes).to(device)
    init_res = {k: v.detach().cpu().clone() for k, v in res_head.state_dict().items()}
    res_bytes = sum(t.numel() * t.element_size() for t in init_res.values()) if method == "fedrod" else 0

    global_state = copy.deepcopy(init_state)
    client_states = [copy.deepcopy(init_state) for _ in range(n_users)]
    res_states = [copy.deepcopy(init_res) for _ in range(n_users)] if method == "fedrod" else []
    static_S_cos: Optional[np.ndarray] = None
    pg_cluster_vecs: Dict[int, torch.Tensor] = {}
    cloud_u_states = [copy.deepcopy(init_state) for _ in range(n_users)] if method == "fedamp" else []
    cfl_state = init_cfl_state(n_users) if method == "cfl" else None
    gwc_state = init_fedgwc_state(n_users) if method == "fedgwc" else None
    cflgp_state = (
        init_cflgp_state(
            n_users, init_state, param_keys, sorted(head_keys),
            num_clusters=int(spec.method_params["cflgp"]["num_clusters"]),
            last_layer_only=bool(spec.method_params["cflgp"]["last_layer_only"]),
            compression_ratio=int(spec.method_params["cflgp"]["compression_ratio"]),
            seed=seed,
        )
        if method == "cflgp"
        else None
    )
    pfedcs_teachers: List[Optional[dict]] = [None] * n_users if method == "pfedcs" else []
    aghn_state = (
        init_fedaghn_state(
            n_users, init_model, init_state,
            beta_init=float(spec.method_params["fedaghn"]["beta_init"]),
            gamma_init=float(spec.method_params["fedaghn"]["gamma_init"]),
        )
        if method == "fedaghn"
        else None
    )
    fedpac_protos: Dict[int, torch.Tensor] = {}
    fedcollab_state: Optional[Dict[str, Any]] = None
    extra_summary: Optional[Dict[str, Any]] = None

    best_pers = np.zeros(n_users, dtype=np.float64)
    best_gen = np.zeros(n_users, dtype=np.float64)
    init_up = (n_users * n_classes * 8) if method == "pfedccg_js" else 0
    cum_comm_bytes = init_up + n_users * model_bytes
    rows: List[dict] = []
    start_round_idx = 0
    prior_elapsed = 0.0

    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
        start_round_idx = int(ckpt["completed_round"])
        global_state = ckpt["global_state"]
        client_states = ckpt["client_states"]
        res_states = ckpt.get("res_states", res_states)
        static_S_cos = ckpt.get("static_S_cos", None)
        pg_cluster_vecs = ckpt.get("pg_cluster_vecs", {})
        cloud_u_states = ckpt.get("cloud_u_states", cloud_u_states)
        cfl_state = ckpt.get("cfl_state", cfl_state)
        gwc_state = ckpt.get("gwc_state", gwc_state)
        cflgp_state = ckpt.get("cflgp_state", cflgp_state)
        pfedcs_teachers = ckpt.get("pfedcs_teachers", pfedcs_teachers)
        aghn_state = ckpt.get("aghn_state", aghn_state)
        fedpac_protos = ckpt.get("fedpac_protos", fedpac_protos)
        fedcollab_state = ckpt.get("fedcollab_state", None)
        if fedcollab_state is not None:
            extra_summary = fedcollab_state.get("preproc_info")
        best_pers = np.asarray(ckpt["best_pers"], dtype=np.float64)
        best_gen = np.asarray(ckpt["best_gen"], dtype=np.float64)
        cum_comm_bytes = int(ckpt["cum_comm_bytes"])
        rows = list(ckpt["rows"])
        prior_elapsed = float(ckpt.get("elapsed_time_sec", 0.0))
        restore_rng_state(ckpt["rng_state"], device)
        print(f"[RESUME] {spec.method_id} from round {start_round_idx}/{comm_rounds} ({output_dir})")
    else:
        print(f"[RUN] {spec.setting_id} :: {spec.method_id} on {device} -> {output_dir}")
        if method == "fedcollab":
            fc_cfg = spec.method_params["fedcollab"]
            saved_rng = capture_rng_state(device)
            W_coal, coals, disc_mat, pre_info = prepare_fedcollab_coalitions(
                train_loaders, ctx["train_counts"], n_classes, device,
                seed=seed, c_gen=float(fc_cfg["c_gen"]), disc_type=str(fc_cfg["disc_type"]),
                disc_model=str(fc_cfg["disc_model"]), disc_rounds=int(fc_cfg["disc_rounds"]),
                disc_iters=int(fc_cfg["disc_iters"]), disc_batch_size=int(fc_cfg["disc_batch_size"]),
                disc_lr=float(fc_cfg["disc_lr"]), eval_rounds=int(fc_cfg["eval_rounds"]),
                early_stop=int(fc_cfg["early_stop"]), use_valid=bool(fc_cfg["use_valid"]),
                solver_restarts=int(fc_cfg["solver_restarts"]),
            )
            restore_rng_state(saved_rng, device)
            np.save(os.path.join(output_dir, "fedcollab_disc_matrix.npy"), disc_mat)
            np.save(os.path.join(output_dir, "fedcollab_W.npy"), W_coal)
            fedcollab_state = {"W_coal": W_coal, "coalitions": coals, "preproc_info": pre_info}
            extra_summary = pre_info
            cum_comm_bytes += int(pre_info["preproc_comm_up_bytes"]) + int(pre_info["preproc_comm_down_bytes"])

    nan6 = (float("nan"),) * 6
    nan7 = (float("nan"),) * 7

    for round_idx in range(start_round_idx, comm_rounds):
        r_num = round_idx + 1
        t_round = time.perf_counter()
        do_eval = (r_num % eval_every == 0) or (r_num == comm_rounds)

        if abs(frac - 1.0) <= 1e-12:
            active_ids = list(range(n_users))
        else:
            part_rng = np.random.default_rng(seed + 7919 + round_idx)
            m_act = max(1, int(n_users * frac))
            active_ids = sorted(int(x) for x in part_rng.choice(n_users, size=m_act, replace=False))
        n_act = len(active_ids)

        w_locals: List[dict] = []
        res_locals: List[dict] = []
        steps_list: List[int] = []
        pg_deltas: List[np.ndarray] = []
        gwc_losses_by_id: Dict[int, np.ndarray] = {}
        pac_vars: List[float] = []
        pac_hs: List[np.ndarray] = []
        pac_protos_list: List[Dict[int, torch.Tensor]] = []
        glob_vec = flatten_state_params(global_state, param_keys) if method == "pfedgraph" else None
        init_models_round = (
            [copy.deepcopy(client_states[cid]) for cid in active_ids] if method in ("cfl", "fedaghn") else []
        )

        cflgp_probe_block: Optional[np.ndarray] = None
        cflgp_probe_down_b = 0
        if method == "cflgp" and cflgp_state is not None:
            gp_cfg = spec.method_params["cflgp"]
            if (round_idx % int(gp_cfg["clustering_period"]) == 0) and (round_idx < int(gp_cfg["clustering_stop_round"])):
                c_idx = int(cflgp_state["criterion_idx"])
                crit_state = cflgp_state["cluster_models"][c_idx]
                crit_holders = set(cflgp_state["clusters"][c_idx])
                cflgp_probe_down_b = sum(model_bytes for cid in range(n_users) if cid not in crit_holders)
                saved_rng = capture_rng_state(device)
                set_seed(seed + 500000 + round_idx)
                cflgp_probe_block = compute_cflgp_probe_gradients(
                    work_net, crit_state, train_loaders, cflgp_state["probe_keys"], cflgp_state["proj_indices"], device
                )
                restore_rng_state(saved_rng, device)

        for cid in active_ids:
            set_seed(seed + round_idx * 1000 + cid)
            if method == "fedrod":
                work_net.load_state_dict(global_state)
                res_head.load_state_dict(res_states[cid])
                wb, wr, stp = train_client_fedrod_epochs(
                    work_net, res_head, train_loaders[cid], train_cls_counts[cid],
                    device, local_epochs, lr, momentum, weight_decay, optimizer_name=opt_name,
                )
                w_locals.append(wb)
                res_locals.append(wr)
            elif method in ("fedavg", "fedavg_ft"):
                work_net.load_state_dict(global_state)
                wb, stp = train_client_ce_epochs(
                    work_net, train_loaders[cid], device, local_epochs, opt_name, lr, momentum, weight_decay
                )
                w_locals.append(wb)
            elif method == "fedprox_ft":
                work_net.load_state_dict(global_state)
                wb, stp = train_client_fedprox_epochs(
                    work_net, global_state, train_loaders[cid], device, local_epochs,
                    mu=float(spec.method_params["fedprox_ft"]["mu"]),
                    optimizer_name=opt_name, lr=lr, momentum=momentum, weight_decay=weight_decay,
                )
                w_locals.append(wb)
            elif method == "fedrep":
                work_net.load_state_dict(client_states[cid])
                wb, stp = train_client_fedrep_epochs(
                    work_net, train_loaders[cid], device, head_keys, local_epochs, opt_name, lr, momentum, weight_decay
                )
                w_locals.append(wb)
            elif method == "fedamp":
                amp_cfg = spec.method_params["fedamp"]
                work_net.load_state_dict(client_states[cid])
                wb, stp = train_client_fedamp_epochs(
                    work_net, cloud_u_states[cid], train_loaders[cid], device, local_epochs,
                    lam=float(amp_cfg["lam"]), alpha_k=float(amp_cfg["alpha_k"]),
                    optimizer_name=opt_name, lr=lr, momentum=momentum, weight_decay=weight_decay,
                )
                w_locals.append(wb)
            elif method == "pfedgraph":
                work_net.load_state_dict(client_states[cid])
                c_vec = pg_cluster_vecs.get(cid) if round_idx > 0 else None
                lam_pg = float(spec.method_params["pfedgraph"]["lam"])
                wb, stp = train_client_pfedgraph_epochs(
                    work_net, train_loaders[cid], device, local_epochs, opt_name, lr, momentum, weight_decay,
                    cluster_vec=c_vec, lam=lam_pg,
                )
                w_locals.append(wb)
                pg_deltas.append(flatten_state_params(wb, param_keys) - glob_vec)
            elif method == "fedgwc":
                work_net.load_state_dict(client_states[cid])
                wb, l_trace, stp = train_client_ce_with_loss_trace(
                    work_net, train_loaders[cid], device, local_epochs, opt_name, lr, momentum, weight_decay
                )
                w_locals.append(wb)
                gwc_losses_by_id[cid] = l_trace
            elif method == "pfedcs":
                cs_cfg = spec.method_params["pfedcs"]
                work_net.load_state_dict(client_states[cid])
                wb, stp = train_client_pfedcs_epochs(
                    work_net, pfedcs_teachers[cid], train_loaders[cid], device, local_epochs,
                    ft_epochs=int(cs_cfg["ft_epochs"]), kl_weight=float(cs_cfg["kl_weight"]),
                    lr=lr, optimizer_name=opt_name, momentum=momentum, weight_decay=weight_decay,
                )
                w_locals.append(wb)
            elif method == "fedpac":
                pac_cfg = spec.method_params["fedpac"]
                work_net.load_state_dict(client_states[cid])
                wb, v_st, h_rf, pr_post, stp = train_client_fedpac_epochs(
                    work_net, train_loaders[cid], train_cls_counts[cid], device, head_keys,
                    fedpac_protos, round_idx, local_epochs,
                    head_epochs=int(pac_cfg["head_epochs"]), lam=float(pac_cfg["lam"]),
                    lr=lr, head_lr=float(pac_cfg["head_lr"]),
                    optimizer_name=opt_name, momentum=momentum, weight_decay=weight_decay,
                )
                w_locals.append(wb)
                pac_vars.append(v_st)
                pac_hs.append(h_rf)
                pac_protos_list.append(pr_post)
            else:
                work_net.load_state_dict(client_states[cid])
                wb, stp = train_client_ce_epochs(
                    work_net, train_loaders[cid], device, local_epochs, opt_name, lr, momentum, weight_decay
                )
                w_locals.append(wb)
            steps_list.append(stp)

        t_ev = time.perf_counter()
        if do_eval:
            if method == "fedrod":
                pre_eval_states = collapse_fedrod_models(w_locals, res_locals)
            elif n_act == n_users:
                pre_eval_states = w_locals
            else:
                pre_eval_states = list(client_states)
                for pos, cid in enumerate(active_ids):
                    pre_eval_states[cid] = w_locals[pos]
            pre_p, pre_g, pre_ea, pre_ep = evaluate_all_clients(
                eval_net, pre_eval_states, test_loader, data_distributions, train_cls_counts, device, n_classes
            )
            best_pers = np.maximum(best_pers, pre_p)
            best_gen = np.maximum(best_gen, pre_g)
            pre_stats = _summarize_client_arrays(pre_p, pre_g, pre_ea, pre_ep)
        else:
            pre_stats = nan6

        t_agg = time.perf_counter()
        W_mat: Optional[np.ndarray] = None
        alpha_t = float("nan")
        aux_comm_b = 0

        if method == "local_only":
            for pos, cid in enumerate(active_ids):
                client_states[cid] = w_locals[pos]
            up_b = down_b = 0
        elif method in ("fedavg", "fedavg_ft", "fedprox_ft"):
            act_w = [float(q_train[cid]) for cid in active_ids]
            global_state = weighted_average(w_locals, act_w)
            client_states = [copy.deepcopy(global_state) for _ in range(n_users)]
            up_b = down_b = n_act * model_bytes
        elif method == "fedrep":
            global_state, client_states = fedrep_aggregate_models(w_locals, q_train, head_keys, local_bn=False)
            up_b = down_b = n_act * backbone_bytes
        elif method == "fedamp":
            amp_cfg = spec.method_params["fedamp"]
            global_state, cloud_u_states, W_mat = fedamp_server_step(
                w_locals, param_keys, q_train,
                variant=str(amp_cfg["variant"]), alpha_k=float(amp_cfg["alpha_k"]),
                sigma=float(amp_cfg["sigma"]), self_weight=float(amp_cfg["self_weight"]),
            )
            client_states = [copy.deepcopy(st) for st in w_locals]
            up_b = down_b = n_act * model_bytes
        elif method == "cfl":
            cfl_cfg = spec.method_params["cfl"]
            assert cfl_state is not None
            global_state, client_states, W_mat = cfl_server_step(
                cfl_state, init_models_round, w_locals, param_keys, q_train, r_num,
                eps_1=float(cfl_cfg["eps_1"]), eps_2=float(cfl_cfg["eps_2"]),
                split_warmup_rounds=int(cfl_cfg["split_warmup_rounds"]),
            )
            up_b = down_b = n_act * model_bytes
        elif method == "fedcollab":
            assert fedcollab_state is not None
            W_mat = np.asarray(fedcollab_state["W_coal"], dtype=np.float64)
            global_state, pers_by_id = vectorized_aggregate_models(w_locals, W_mat, q_train, active_ids, local_bn=False)
            client_states = [pers_by_id[i] for i in range(n_users)]
            up_b = down_b = n_act * model_bytes
        elif method == "pfedgraph":
            diff_mat = compute_pfedgraph_cosine_diff(pg_deltas)
            W_mat = solve_pfedgraph_matrix(diff_mat, rho, alpha=float(spec.method_params["pfedgraph"]["alpha"]))
            global_state, pers_by_id, pg_cluster_vecs = pfedgraph_aggregate_models(
                w_locals, W_mat, rho, active_ids, param_keys, local_bn=False
            )
            client_states = [pers_by_id[i] for i in range(n_users)]
            up_b, down_b, aux_comm_b = n_act * model_bytes, n_act * (model_bytes + grad_bytes), n_act * grad_bytes
        elif method == "graphrx":
            gr_cfg = spec.method_params["graphrx"]
            diff_mat = compute_graphrx_diff_matrix(
                w_locals, init_state, param_keys, dist_metric=str(gr_cfg["dist_metric"])
            )
            W_mat = solve_graphrx_matrix(
                diff_mat, rho, hyper_c=float(gr_cfg["hyper_c"]), directed_graph=bool(gr_cfg["directed_graph"])
            )
            global_state, pers_by_id = vectorized_aggregate_models(w_locals, W_mat, rho, active_ids, local_bn=False)
            client_states = [pers_by_id[i] for i in range(n_users)]
            up_b = down_b = n_act * model_bytes
        elif method == "fedgwc":
            gw_cfg = spec.method_params["fedgwc"]
            assert gwc_state is not None
            w_by_id = {cid: w_locals[pos] for pos, cid in enumerate(active_ids)}
            global_state, client_states, W_mat = fedgwc_server_step(
                gwc_state, w_by_id, gwc_losses_by_id, active_ids, q_train, r_num,
                interaction_alpha=float(gw_cfg["interaction_alpha"]), rbf_beta=float(gw_cfg["rbf_beta"]),
                epsilon=float(gw_cfg["epsilon"]), max_clusters=int(gw_cfg["max_clusters"]),
                min_cluster_size=int(gw_cfg["min_cluster_size"]), aggregation=str(gw_cfg["aggregation"]), seed=seed,
            )
            aux_comm_b = n_act * local_epochs * 8
            up_b, down_b = n_act * model_bytes + aux_comm_b, n_act * model_bytes
        elif method == "cflgp":
            gp_cfg = spec.method_params["cflgp"]
            assert cflgp_state is not None
            global_state, client_states, W_mat, probe_up_b, _ = cflgp_server_step(
                cflgp_state, w_locals, cflgp_probe_block, q_train, round_idx,
                clustering_period=int(gp_cfg["clustering_period"]),
                unknown_k=bool(gp_cfg["unknown_k"]), warmup_rounds=int(gp_cfg["warmup_rounds"]),
                max_clusters=int(gp_cfg["max_clusters"]), seed=seed,
            )
            aux_comm_b = probe_up_b + cflgp_probe_down_b
            up_b, down_b = n_act * model_bytes + probe_up_b, n_act * model_bytes + cflgp_probe_down_b
        elif method == "pfedcs":
            cs_cfg = spec.method_params["pfedcs"]
            global_state, client_states, pfedcs_teachers, W_mat = pfedcs_server_step(
                w_locals, ctx["train_counts"], q_train, r_num, comm_rounds, head_keys,
                lam=float(cs_cfg["lam"]), seed=seed,
            )
            up_b = down_b = n_act * model_bytes
        elif method == "fedaghn":
            ag_cfg = spec.method_params["fedaghn"]
            assert aghn_state is not None
            global_state, client_states, W_mat = fedaghn_server_step(
                aghn_state, init_models_round, w_locals, q_train,
                hn_lr=float(ag_cfg["hn_lr"]), gamma_threshold=float(ag_cfg["gamma_threshold"]),
            )
            up_b = down_b = n_act * model_bytes
        elif method == "fedpac":
            global_state, client_states, fedpac_protos, W_mat, pac_up, pac_down = fedpac_server_step(
                w_locals, pac_vars, pac_hs, pac_protos_list, train_cls_counts, q_train, head_keys
            )
            aux_comm_b = pac_up + pac_down
            up_b, down_b = n_act * model_bytes + pac_up, n_act * model_bytes + pac_down
        elif method in ("pfedccg_js", "pfedccg_cos"):
            p_cfg = spec.method_params["pfedccg"]
            alpha_t = pfedccg_alpha_schedule(
                round_idx, float(p_cfg["alpha_base"]), float(p_cfg["alpha_amp"]),
                float(p_cfg["tau0"]), float(p_cfg["tau_scale"]),
            )
            if method == "pfedccg_js":
                W_mat = optimize_W_l2(
                    rho, data_distributions, alpha_t,
                    max_iters=int(p_cfg["max_iters"]), proj_iters=int(p_cfg["proj_iters"]), tol=float(p_cfg["tol"]),
                )
            else:
                if static_S_cos is None:
                    h_keys = sorted(head_keys)
                    h_deltas = [
                        flatten_state_params(w_locals[i], h_keys) - flatten_state_params(init_state, h_keys)
                        for i in range(n_users)
                    ]
                    static_S_cos = build_S_from_head_cosine(h_deltas)
                    np.save(os.path.join(output_dir, "pfedccg_cos_S.npy"), static_S_cos)
                W_mat = optimize_W_l2_from_S(
                    rho, static_S_cos, alpha_t,
                    max_iters=int(p_cfg["max_iters"]), proj_iters=int(p_cfg["proj_iters"]), tol=float(p_cfg["tol"]),
                )
            global_state, pers_by_id = vectorized_aggregate_models(w_locals, W_mat, rho, active_ids, local_bn=False)
            client_states = [pers_by_id[i] for i in range(n_users)]
            up_b = down_b = n_act * model_bytes
        elif method == "fedrod":
            global_state, res_states = fedrod_aggregate(w_locals, res_locals, q_train)
            W_mat = np.eye(n_users, dtype=np.float64)
            up_b = down_b = n_act * model_bytes
        else:
            raise ValueError(f"Unsupported single-run method '{method}'.")

        if W_mat is not None and r_num in mat_rounds:
            np.save(os.path.join(rounds_dir, f"W_round_{r_num:03d}.npy"), W_mat)
        agg_sec = time.perf_counter() - t_agg
        if do_eval:
            if method == "local_only":
                post_stats = (*pre_stats[:4], float("nan"), pre_stats[4], pre_stats[5])
            elif method == "fedamp":
                _, _, _, _, glob_acc = evaluate_shared_global_model(
                    eval_net, global_state, test_loader, data_distributions[:1], train_cls_counts[:1], device, n_classes
                )
                post_stats = (*pre_stats[:4], glob_acc, pre_stats[4], pre_stats[5])
            elif method == "fedavg":
                po_p, po_g, po_ea, po_ep, glob_acc = evaluate_shared_global_model(
                    eval_net, global_state, test_loader, data_distributions, train_cls_counts, device, n_classes
                )
                best_pers = np.maximum(best_pers, po_p)
                best_gen = np.maximum(best_gen, po_g)
                s6 = _summarize_client_arrays(po_p, po_g, po_ea, po_ep)
                post_stats = (*s6[:4], glob_acc, s6[4], s6[5])
            elif method == "fedrod":
                H_sh, Y_np, glob_acc = extract_shared_backbone_features(eval_net, global_state, test_loader, device)
                po_p, po_g, po_ea, po_ep = evaluate_heads_from_cached_features(
                    H_sh, Y_np, global_state, data_distributions, train_cls_counts, n_classes, res_states=res_states
                )
                best_pers = np.maximum(best_pers, po_p)
                best_gen = np.maximum(best_gen, po_g)
                s6 = _summarize_client_arrays(po_p, po_g, po_ea, po_ep)
                post_stats = (*s6[:4], glob_acc, s6[4], s6[5])
            else:
                if method in ("fedavg_ft", "fedprox_ft"):
                    ft_blk = "fedavg_ft" if method == "fedavg_ft" else "fedprox_ft"
                    ft_ep = int(spec.method_params[ft_blk]["ft_epochs"])
                    saved_rng = capture_rng_state(device)
                    ft_states = []
                    for cid_ft in range(n_users):
                        set_seed(seed + round_idx * 10000 + cid_ft)
                        work_net.load_state_dict(global_state)
                        st_ft, _ = train_client_ce_epochs(
                            work_net, train_loaders[cid_ft], device, ft_ep, opt_name, lr, momentum, weight_decay
                        )
                        ft_states.append(st_ft)
                    restore_rng_state(saved_rng, device)
                    eval_states = ft_states
                else:
                    eval_states = client_states
                po_p, po_g, po_ea, po_ep = evaluate_all_clients(
                    eval_net, eval_states, test_loader, data_distributions, train_cls_counts, device, n_classes
                )
                _, _, _, _, glob_acc = evaluate_shared_global_model(
                    eval_net, global_state, test_loader, data_distributions[:1], train_cls_counts[:1], device, n_classes
                )
                best_pers = np.maximum(best_pers, po_p)
                best_gen = np.maximum(best_gen, po_g)
                s6 = _summarize_client_arrays(po_p, po_g, po_ea, po_ep)
                post_stats = (*s6[:4], glob_acc, s6[4], s6[5])
        else:
            post_stats = nan7

        eval_sec = time.perf_counter() - t_ev - agg_sec
        round_sec = time.perf_counter() - t_round
        g_stats = _graph_stats(W_mat, tv_matrix)

        rows.append(_build_metric_row(
            r_num, method, device, pre_stats, post_stats, best_pers, best_gen, do_eval,
            alpha_t, g_stats, steps_list, up_b, down_b, aux_comm_b, model_bytes, n_act,
            cum_comm_bytes, round_sec, agg_sec, eval_sec,
        ))
        cum_comm_bytes += up_b + down_b

        if do_eval:
            print(
                f"  Round {r_num:3d}/{comm_rounds} [{spec.method_id}] | "
                f"Pre={pre_stats[0]:5.2f} | Post={post_stats[0]:5.2f}±{post_stats[1]:4.2f} "
                f"(min={post_stats[2]:5.2f}) | Best={rows[-1]['official_best_pers_mean']:5.2f} | "
                f"Glob={post_stats[4]:5.2f}% | t={round_sec:.1f}s"
            )

        if (ckpt_every > 0 and r_num % ckpt_every == 0) or (r_num in ckpt_rounds):
            save_configured_checkpoints(ckpt_dir, r_num, ckpt_every, ckpt_rounds, {
                "completed_round": r_num,
                "comm_rounds": comm_rounds,
                "method": method,
                "global_state": global_state,
                "client_states": client_states,
                "res_states": res_states,
                "static_S_cos": static_S_cos,
                "pg_cluster_vecs": pg_cluster_vecs,
                "cloud_u_states": cloud_u_states,
                "cfl_state": cfl_state,
                "gwc_state": gwc_state,
                "cflgp_state": cflgp_state,
                "pfedcs_teachers": pfedcs_teachers,
                "aghn_state": aghn_state,
                "fedpac_protos": fedpac_protos,
                "fedcollab_state": fedcollab_state,
                "best_pers": best_pers,
                "best_gen": best_gen,
                "cum_comm_bytes": cum_comm_bytes,
                "rows": rows,
                "elapsed_time_sec": prior_elapsed + (time.perf_counter() - t_start),
                "rng_state": capture_rng_state(device),
            })

    total_sec = prior_elapsed + (time.perf_counter() - t_start)
    summary = finalize_run_directory(
        spec, output_dir, device, rows, total_sec, model_bytes, res_bytes=res_bytes, extra_summary=extra_summary
    )
    print(f"[DONE] {spec.method_id} -> {output_dir} (PostAgg={summary['post_agg_pers_mean']:.2f}%)")
    return {"status": "completed", "output_dir": output_dir, "summary": summary}


def _try_posthoc_from_saved_checkpoints(
    group: Dict[str, Any],
    pending_targets: List[Dict[str, Any]],
) -> Optional[List[Dict[str, Any]]]:
    """If a completed sibling GCDC checkpoint set covers all eval rounds, evaluate post-hoc with 0 training."""
    if any(t["spec"].method in ("gcdc_js", "balanced_plus_local_prior") for t in pending_targets):
        return None
    if any(t["action"] == "resume" for t in pending_targets):
        return None

    from .config import build_method_id

    base = group["base"]
    exec_cfg = group["execution"]
    comm_rounds = int(base["comm_rounds"])
    eval_every = int(exec_cfg["eval_every"])
    req_rounds = [r for r in range(1, comm_rounds + 1) if (r % eval_every == 0) or (r == comm_rounds)]

    gcdc_dir = os.path.join(
        str(exec_cfg["output_root"]),
        group["setting_id"],
        build_method_id("gcdc_js", {"pfedccg": group["pfedccg"]}),
    )
    ckpt_dir = os.path.join(gcdc_dir, "checkpoints")
    if not os.path.isdir(ckpt_dir):
        return None
    ckpt_paths = {r: os.path.join(ckpt_dir, f"checkpoint_round_{r:03d}.pt") for r in req_rounds}
    if not all(os.path.isfile(p) for p in ckpt_paths.values()):
        return None

    device = resolve_device(str(exec_cfg["device"]), int(exec_cfg["num_threads"]))
    ctx = _setup_federated_context(base, device)
    n_users, n_classes = ctx["n_users"], ctx["n_classes"]
    data_distributions, tv_matrix = ctx["data_distributions"], ctx["tv_matrix"]
    train_cls_counts, rho, q_train = ctx["train_cls_counts"], ctx["rho"], ctx["q_train"]
    test_loader, eval_net = ctx["test_loader"], copy.deepcopy(ctx["init_model"]).to(device)
    model_bytes = ctx["model_bytes"]
    res_head = make_zero_residual_head(int(ctx["init_model"].classifier.in_features), n_classes)
    res_bytes = sum(t.numel() * t.element_size() for t in res_head.state_dict().values())

    trackers = []
    for t in pending_targets:
        sp: RunSpec = t["spec"]
        init_run_directory(sp, t["output_dir"], device, ctx["total_counts"], ctx["train_counts"], rho, q_train)
        trackers.append({
            "spec": sp,
            "output_dir": t["output_dir"],
            "eps": float(sp.method_params["gcdc"]["prior_epsilon"]),
            "tau": float(sp.method_params["gcdc"]["prior_tau"]),
            "best_pers": np.zeros(n_users, dtype=np.float64),
            "best_gen": np.zeros(n_users, dtype=np.float64),
            "rows": [],
            "t0": time.perf_counter(),
        })
    print(f"[POST-HOC] Reusing saved GCDC checkpoints in {ckpt_dir} for {len(trackers)} prior-corrected run(s)")

    init_up = n_users * n_classes * 8
    up_b = down_b = n_users * (model_bytes + res_bytes)
    aux_b = 2 * n_users * res_bytes
    nan6, nan7 = (float("nan"),) * 6, (float("nan"),) * 7

    for r_num in range(1, comm_rounds + 1):
        cum_before = init_up + n_users * model_bytes + (r_num - 1) * (up_b + down_b)
        if r_num not in ckpt_paths:
            for tr in trackers:
                tr["rows"].append(_build_metric_row(
                    r_num, tr["spec"].method, device, nan6, nan7, tr["best_pers"], tr["best_gen"],
                    False, float("nan"), (float("nan"),) * 5, [0], up_b, down_b, aux_b,
                    model_bytes, n_users, cum_before, 0.0, 0.0, 0.0,
                ))
            continue

        t_ev = time.perf_counter()
        ck = torch.load(ckpt_paths[r_num], map_location="cpu", weights_only=False)
        g_bal, r_states = ck["global_bal_state"], ck["res_states"]
        W_res = np.asarray(ck["W_res"], dtype=np.float64)
        alpha_t = float(ck.get("alpha_t", float("nan")))
        pre_p, pre_g = ck.get("pre_pers_arr"), ck.get("pre_gen_arr")
        pre_stats = tuple(ck.get("pre_stats", nan6))
        steps_list = ck.get("steps_list", [0])
        g_stats = _graph_stats(W_res, tv_matrix)

        H_sh, Y_np, glob_acc = extract_shared_backbone_features(eval_net, g_bal, test_loader, device)
        for tr in trackers:
            if pre_p is not None and pre_g is not None:
                tr["best_pers"] = np.maximum(tr["best_pers"], np.asarray(pre_p, dtype=np.float64))
                tr["best_gen"] = np.maximum(tr["best_gen"], np.asarray(pre_g, dtype=np.float64))
            shifts = compute_gcdc_prior_shifts(train_cls_counts, W_res, epsilon=tr["eps"], tau=tr["tau"])
            po_p, po_g, po_ea, po_ep = evaluate_heads_from_cached_features(
                H_sh, Y_np, g_bal, data_distributions, train_cls_counts, n_classes,
                res_states=r_states, bias_offsets=shifts,
            )
            tr["best_pers"] = np.maximum(tr["best_pers"], po_p)
            tr["best_gen"] = np.maximum(tr["best_gen"], po_g)
            s6 = _summarize_client_arrays(po_p, po_g, po_ea, po_ep)
            post_stats = (*s6[:4], glob_acc, s6[4], s6[5])
            ev_sec = time.perf_counter() - t_ev
            tr["rows"].append(_build_metric_row(
                r_num, tr["spec"].method, device, pre_stats, post_stats, tr["best_pers"], tr["best_gen"],
                True, alpha_t, g_stats, steps_list, up_b, down_b, aux_b,
                model_bytes, n_users, cum_before, ev_sec, 0.0, ev_sec,
            ))

    results = []
    for tr in trackers:
        tot_s = time.perf_counter() - tr["t0"]
        summ = finalize_run_directory(
            tr["spec"], tr["output_dir"], device, tr["rows"], tot_s, model_bytes, res_bytes=res_bytes
        )
        print(f"[DONE POST-HOC] {tr['spec'].method_id} -> {tr['output_dir']} (PostAgg={summ['post_agg_pers_mean']:.2f}%)")
        results.append({"status": "completed_posthoc", "output_dir": tr["output_dir"], "summary": summ})
    return results


def _execute_coupled_group(group: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Train once and co-evaluate all coupled GCDC / Balanced+Prior targets without duplication."""
    targets = [resolve_run_target(sp) for sp in group["runs"]]
    results: List[Dict[str, Any]] = []
    pending: List[Dict[str, Any]] = []

    for t in targets:
        if t["action"] == "skip":
            print(f"[SKIP] Completed run already exists: {t['output_dir']}")
            results.append({"status": "skipped", "output_dir": t["output_dir"], "method": t["spec"].method})
        else:
            pending.append(t)

    if not pending:
        return results

    is_gcdc = group["kind"] == "gcdc_family"
    if is_gcdc:
        posthoc_res = _try_posthoc_from_saved_checkpoints(group, pending)
        if posthoc_res is not None:
            return results + posthoc_res

    t_start = time.perf_counter()
    base = group["base"]
    exec_cfg = group["execution"]
    device = resolve_device(str(exec_cfg["device"]), int(exec_cfg["num_threads"]))
    ctx = _setup_federated_context(base, device)

    n_users, n_classes = ctx["n_users"], ctx["n_classes"]
    data_distributions, tv_matrix = ctx["data_distributions"], ctx["tv_matrix"]
    train_cls_counts, rho, q_train = ctx["train_cls_counts"], ctx["rho"], ctx["q_train"]
    train_loaders, test_loader = ctx["train_loaders"], ctx["test_loader"]
    init_model, init_state, model_bytes = ctx["init_model"], ctx["init_state"], ctx["model_bytes"]

    seed = int(base["seed"])
    comm_rounds, local_epochs = int(base["comm_rounds"]), int(base["local_epochs"])
    opt_name = str(base["optimizer"])
    lr, momentum, weight_decay = float(base["lr"]), float(base["momentum"]), float(base["weight_decay"])
    eval_every = int(exec_cfg["eval_every"])
    ckpt_every = int(exec_cfg["checkpoint_every"])
    ckpt_rounds = {int(r) for r in exec_cfg["checkpoint_rounds"]}
    mat_rounds = {int(r) for r in exec_cfg["save_matrix_rounds"] if int(r) <= comm_rounds}

    work_net = copy.deepcopy(init_model).to(device)
    eval_net = copy.deepcopy(init_model).to(device)
    res_head = make_zero_residual_head(int(init_model.classifier.in_features), n_classes).to(device)
    init_res = {k: v.detach().cpu().clone() for k, v in res_head.state_dict().items()}
    res_bytes = sum(t.numel() * t.element_size() for t in init_res.values()) if is_gcdc else 0

    can_sync_resume = (
        all(t["action"] == "resume" for t in pending)
        and len({int(t["resume_round"]) for t in pending}) == 1
    )
    if not can_sync_resume:
        for t in pending:
            if t["action"] == "resume":
                t["output_dir"] = allocate_unique_dir(t["output_dir"], t["spec"].config_signature())
                t["resume_from"] = None
                t["action"] = "run"

    global_bal_state = copy.deepcopy(init_state)
    res_states = [copy.deepcopy(init_res) for _ in range(n_users)] if is_gcdc else []
    start_round_idx = 0

    trackers: List[Dict[str, Any]] = []
    for t in pending:
        sp: RunSpec = t["spec"]
        r_dir, c_dir = init_run_directory(
            sp, t["output_dir"], device, ctx["total_counts"], ctx["train_counts"],
            rho, q_train, resume_from=t["resume_from"],
        )
        uses_res = sp.method in ("gcdc_js", "gcdc_js_prior_corrected")
        init_up = (n_users * n_classes * 8) if uses_res else 0
        eps = float(sp.method_params.get("gcdc", {}).get("prior_epsilon", 0.1))
        tau = float(sp.method_params.get("gcdc", {}).get("prior_tau", 1.0))
        lps = (
            np.stack([compute_laplace_log_prior(train_cls_counts[i], epsilon=eps, tau=tau) for i in range(n_users)])
            if sp.method == "balanced_plus_local_prior"
            else None
        )
        trackers.append({
            "spec": sp,
            "output_dir": t["output_dir"],
            "rounds_dir": r_dir,
            "ckpt_dir": c_dir,
            "resume_from": t["resume_from"],
            "uses_res": uses_res,
            "eps": eps,
            "tau": tau,
            "log_priors": lps,
            "best_pers": np.zeros(n_users, dtype=np.float64),
            "best_gen": np.zeros(n_users, dtype=np.float64),
            "cum_comm_bytes": init_up + n_users * model_bytes,
            "rows": [],
            "prior_elapsed": 0.0,
        })

    if can_sync_resume:
        ck0 = torch.load(trackers[0]["resume_from"], map_location="cpu", weights_only=False)
        start_round_idx = int(ck0["completed_round"])
        global_bal_state = ck0["global_bal_state"]
        res_states = ck0.get("res_states", res_states)
        for tr in trackers:
            ckt = torch.load(tr["resume_from"], map_location="cpu", weights_only=False)
            tr["best_pers"] = np.asarray(ckt["best_pers"], dtype=np.float64)
            tr["best_gen"] = np.asarray(ckt["best_gen"], dtype=np.float64)
            tr["cum_comm_bytes"] = int(ckt["cum_comm_bytes"])
            tr["rows"] = list(ckt["rows"])
            tr["prior_elapsed"] = float(ckt.get("elapsed_time_sec", 0.0))
        restore_rng_state(ck0["rng_state"], device)
        print(f"[RESUME GROUP] {[tr['spec'].method_id for tr in trackers]} from round {start_round_idx}/{comm_rounds}")
    else:
        print(f"[RUN GROUP] {group['setting_id']} :: {[tr['spec'].method_id for tr in trackers]} on {device}")

    nan6, nan7 = (float("nan"),) * 6, (float("nan"),) * 7
    has_gcdc_target = any(tr["uses_res"] for tr in trackers)

    for round_idx in range(start_round_idx, comm_rounds):
        r_num = round_idx + 1
        t_round = time.perf_counter()
        do_eval = (r_num % eval_every == 0) or (r_num == comm_rounds)

        bal_locals: List[dict] = []
        res_locals: List[dict] = []
        steps_list: List[int] = []
        for cid in range(n_users):
            set_seed(seed + round_idx * 1000 + cid)
            work_net.load_state_dict(global_bal_state)
            if is_gcdc:
                res_head.load_state_dict(res_states[cid])
                wb, wr, stp = train_client_fedrod_epochs(
                    work_net, res_head, train_loaders[cid], train_cls_counts[cid],
                    device, local_epochs, lr, momentum, weight_decay, optimizer_name=opt_name,
                )
                bal_locals.append(wb)
                res_locals.append(wr)
            else:
                wb, stp = train_client_balanced_epochs(
                    work_net, train_loaders[cid], train_cls_counts[cid],
                    device, local_epochs, lr, momentum, weight_decay, optimizer_name=opt_name,
                )
                bal_locals.append(wb)
            steps_list.append(stp)

        t_ev = time.perf_counter()
        gcdc_pre_arrs: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
        gcdc_pre_stats = nan6
        if do_eval and has_gcdc_target:
            pre_col = collapse_fedrod_models(bal_locals, res_locals)
            gcdc_pre_arrs = evaluate_all_clients(
                eval_net, pre_col, test_loader, data_distributions, train_cls_counts, device, n_classes
            )
            gcdc_pre_stats = _summarize_client_arrays(*gcdc_pre_arrs)

        pre_by_idx: Dict[int, Tuple[Tuple[float, ...], Optional[np.ndarray], Optional[np.ndarray]]] = {}
        if do_eval:
            for idx_t, tr in enumerate(trackers):
                if tr["uses_res"]:
                    assert gcdc_pre_arrs is not None
                    pre_by_idx[idx_t] = (gcdc_pre_stats, gcdc_pre_arrs[0], gcdc_pre_arrs[1])
                else:
                    pre_b_col = collapse_balanced_prior_models(bal_locals, tr["log_priors"])
                    bp, bg, bea, bep = evaluate_all_clients(
                        eval_net, pre_b_col, test_loader, data_distributions, train_cls_counts, device, n_classes
                    )
                    pre_by_idx[idx_t] = (_summarize_client_arrays(bp, bg, bea, bep), bp, bg)

        t_agg = time.perf_counter()
        if is_gcdc:
            global_bal_state, res_states, W_res, alpha_t = gcdc_aggregate(
                bal_locals, res_locals, q_train, rho, data_distributions, round_idx, group["pfedccg"]
            )
        else:
            global_bal_state = weighted_average(bal_locals, q_train)
            W_res, alpha_t = None, float("nan")
        agg_sec = time.perf_counter() - t_agg

        if W_res is not None and r_num in mat_rounds:
            for tr in trackers:
                if tr["uses_res"]:
                    np.save(os.path.join(tr["rounds_dir"], f"W_round_{r_num:03d}.npy"), W_res)
        H_sh: Optional[torch.Tensor] = None
        Y_np: Optional[np.ndarray] = None
        glob_acc = float("nan")
        if do_eval:
            H_sh, Y_np, glob_acc = extract_shared_backbone_features(eval_net, global_bal_state, test_loader, device)

        eval_sec = time.perf_counter() - t_ev - agg_sec
        round_sec = time.perf_counter() - t_round
        g_stats_res = _graph_stats(W_res, tv_matrix)
        g_stats_none = _graph_stats(None, tv_matrix)
        rng_snap = capture_rng_state(device)

        for idx_t, tr in enumerate(trackers):
            sp = tr["spec"]
            if do_eval:
                assert H_sh is not None and Y_np is not None
                pre_st, pp_arr, pg_arr = pre_by_idx[idx_t]
                tr["best_pers"] = np.maximum(tr["best_pers"], pp_arr)
                tr["best_gen"] = np.maximum(tr["best_gen"], pg_arr)

                if sp.method == "gcdc_js":
                    po_p, po_g, po_ea, po_ep = evaluate_heads_from_cached_features(
                        H_sh, Y_np, global_bal_state, data_distributions, train_cls_counts, n_classes,
                        res_states=res_states,
                    )
                elif sp.method == "gcdc_js_prior_corrected":
                    assert W_res is not None
                    shifts = compute_gcdc_prior_shifts(train_cls_counts, W_res, epsilon=tr["eps"], tau=tr["tau"])
                    po_p, po_g, po_ea, po_ep = evaluate_heads_from_cached_features(
                        H_sh, Y_np, global_bal_state, data_distributions, train_cls_counts, n_classes,
                        res_states=res_states, bias_offsets=shifts,
                    )
                else:
                    po_p, po_g, po_ea, po_ep = evaluate_heads_from_cached_features(
                        H_sh, Y_np, global_bal_state, data_distributions, train_cls_counts, n_classes,
                        bias_offsets=tr["log_priors"],
                    )
                tr["best_pers"] = np.maximum(tr["best_pers"], po_p)
                tr["best_gen"] = np.maximum(tr["best_gen"], po_g)
                s6 = _summarize_client_arrays(po_p, po_g, po_ea, po_ep)
                post_st = (*s6[:4], glob_acc, s6[4], s6[5])
            else:
                pre_st, pp_arr, pg_arr = nan6, None, None
                post_st = nan7

            aux_b = (2 * n_users * res_bytes) if tr["uses_res"] else 0
            up_b = down_b = n_users * model_bytes + (n_users * res_bytes if tr["uses_res"] else 0)
            row = _build_metric_row(
                r_num, sp.method, device, pre_st, post_st, tr["best_pers"], tr["best_gen"], do_eval,
                (alpha_t if tr["uses_res"] else float("nan")),
                (g_stats_res if tr["uses_res"] else g_stats_none),
                steps_list, up_b, down_b, aux_b, model_bytes, n_users,
                tr["cum_comm_bytes"], round_sec, agg_sec, eval_sec,
            )
            tr["rows"].append(row)
            tr["cum_comm_bytes"] += up_b + down_b
            if do_eval:
                print(
                    f"  Round {r_num:3d}/{comm_rounds} [{sp.method_id}] | "
                    f"Pre={pre_st[0]:5.2f} | Post={post_st[0]:5.2f}±{post_st[1]:4.2f} "
                    f"(min={post_st[2]:5.2f}, eAbs={post_st[5]:4.2f}) | "
                    f"Best={row['official_best_pers_mean']:5.2f} | Glob={glob_acc:5.2f}% | t={round_sec:.1f}s"
                )

            if (ckpt_every > 0 and r_num % ckpt_every == 0) or (r_num in ckpt_rounds):
                save_configured_checkpoints(tr["ckpt_dir"], r_num, ckpt_every, ckpt_rounds, {
                    "completed_round": r_num,
                    "comm_rounds": comm_rounds,
                    "method": sp.method,
                    "global_bal_state": global_bal_state,
                    "res_states": res_states if tr["uses_res"] else [],
                    "W_res": W_res,
                    "alpha_t": alpha_t,
                    "pre_pers_arr": pp_arr,
                    "pre_gen_arr": pg_arr,
                    "pre_stats": pre_st,
                    "steps_list": steps_list,
                    "best_pers": tr["best_pers"],
                    "best_gen": tr["best_gen"],
                    "cum_comm_bytes": tr["cum_comm_bytes"],
                    "rows": tr["rows"],
                    "elapsed_time_sec": tr["prior_elapsed"] + (time.perf_counter() - t_start),
                    "rng_state": rng_snap,
                })

    for tr in trackers:
        tot_sec = tr["prior_elapsed"] + (time.perf_counter() - t_start)
        rb = res_bytes if tr["uses_res"] else 0
        summ = finalize_run_directory(tr["spec"], tr["output_dir"], device, tr["rows"], tot_sec, model_bytes, res_bytes=rb)
        print(f"[DONE] {tr['spec'].method_id} -> {tr['output_dir']} (PostAgg={summ['post_agg_pers_mean']:.2f}%)")
        results.append({"status": "completed", "output_dir": tr["output_dir"], "summary": summ})
    return results


def execute_runs(runs: Sequence[RunSpec], dry_run: bool = False) -> List[Dict[str, Any]]:
    plan = build_execution_plan(runs)
    if dry_run:
        preview: List[Dict[str, Any]] = []
        print(f"[DRY-RUN] Expanded {len(runs)} run(s) across {len(plan)} execution group(s):")
        for idx, grp in enumerate(plan, start=1):
            print(f"  Group {idx} ({grp['kind']} | setting={grp['setting_id']}):")
            for sp in grp["runs"]:
                tgt = resolve_run_target(sp)
                print(f"    - {sp.method_id:34s} | action={tgt['action']:6s} | dir={tgt['output_dir']}")
                preview.append({"method_id": sp.method_id, **tgt})
        return preview

    all_results: List[Dict[str, Any]] = []
    for grp in plan:
        if grp["kind"] == "single":
            all_results.append(_execute_single_run(grp["runs"][0]))
        else:
            all_results.extend(_execute_coupled_group(grp))
    return all_results


def execute_config_file(config_path: str = "config.yaml", dry_run: bool = False) -> List[Dict[str, Any]]:
    runs = load_and_expand_config(config_path)
    return execute_runs(runs, dry_run=dry_run)



