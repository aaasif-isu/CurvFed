import argparse
import contextlib
import copy
import json
import os
import random
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs.default_config import (
    CONFIG,
    DEFAULT_YAML_PATH,
    ExperimentConfig,
    _validate,
    get_smoke_test_config,
    load_config_from_yaml,
    save_config_to_yaml,
)
from src.core.client import Client
from src.core.server import Server
from src.core.train_utils import flatten_model_params
from src.data.dataset import load_configured_datasets
from src.data.partition import (
    DatasetSplit,
    build_generalized_test_indices,
    compute_label_histograms_and_tv,
    partition_client_indices,
    partition_personalized_test_indices,
)
from src.methods.pfedccg import (
    build_S_from_1_minus_js,
    optimize_W_l2,
    pfedccg_aggregate_models,
    pfedccg_alpha_schedule,
)
from src.methods.tca import (
    build_cost_matrix,
    build_variance_vector,
    compute_tca_diagnostics,
    estimate_q,
    lazy_calibrate,
    plan_curvature,
    solve_tca_plan,
    tca_aggregate_models,
)

from src.models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@contextlib.contextmanager
def _preserve_rng_state():
    """Save and restore Python, NumPy, and PyTorch RNG states around evaluation/test-set setup."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _save_generalized_test_indices(
    out_folder: str,
    gen_test_indices: List[int],
    test_labels: np.ndarray,
    config: ExperimentConfig,
) -> np.ndarray:
    """Save the shared generalized test subset indices and class counts for verification."""
    os.makedirs(out_folder, exist_ok=True)
    idx_arr = np.asarray(gen_test_indices, dtype=np.int64)
    lbl_arr = np.asarray(test_labels, dtype=np.int64)[idx_arr]
    cls_counts = np.bincount(lbl_arr, minlength=config.num_classes)

    np.save(os.path.join(out_folder, "generalized_test_indices.npy"), idx_arr)
    pd.DataFrame(
        {
            "sample_index": idx_arr.tolist(),
            "label": lbl_arr.tolist(),
        }
    ).to_csv(os.path.join(out_folder, "generalized_test_indices.csv"), index=False)

    payload = {
        "dataset": config.dataset,
        "seed": int(config.seed),
        "max_test_samples": config.max_test_samples,
        "num_samples": int(len(idx_arr)),
        "class_counts": {str(c): int(cls_counts[c]) for c in range(config.num_classes)},
        "indices": idx_arr.tolist(),
    }
    with open(
        os.path.join(out_folder, "generalized_test_indices.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(payload, f, indent=2)
    return payload, cls_counts


def _evaluate_round_models(
    server: Server,
    method: str,
    config: ExperimentConfig,
    device: torch.device,
    eval_test_dataset,
    pers_test_datasets: Dict[int, DatasetSplit],
    gen_test_dataset: DatasetSplit,
    compute_global_norm_when_local_only: bool = False,
) -> dict:
    """Evaluate global and per-client models on personalized and shared generalized test sets.

    Runs strictly in inference mode on cloned models while preserving all RNG states.
    """
    with _preserve_rng_state():
        if method == "local_only":
            global_acc, global_loss, global_pred_hist = float("nan"), float("nan"), []
            global_gen_acc, global_gen_loss = float("nan"), float("nan")
            glob_tot_norm = (
                _module_param_l2_norm(server.global_model)
                if compute_global_norm_when_local_only
                else float("nan")
            )
        else:
            global_acc, global_loss, global_pred_hist = _evaluate_model(
                server.global_model,
                eval_test_dataset,
                config.batch_size,
                device,
                num_classes=config.num_classes,
                return_pred_hist=True,
            )
            global_gen_acc, global_gen_loss = _evaluate_model(
                server.global_model,
                gen_test_dataset,
                config.batch_size,
                device,
            )
            glob_tot_norm = _module_param_l2_norm(server.global_model)

        pers_client_accs = []
        pers_client_losses = []
        pers_client_log_items = []
        pers_client_norm_items = []
        per_client_pers_acc_map = {}
        per_client_pers_loss_map = {}
        per_client_test_size_map = {}

        gen_client_accs = []
        gen_client_losses = []
        gen_client_log_items = []
        per_client_gen_acc_map = {}
        per_client_gen_loss_map = {}

        eval_net = copy.deepcopy(server.global_model).to(device)
        for idx_int in range(config.num_users):
            if method in ("tca", "local_only", "pfedccg"):
                eval_net.load_state_dict(copy.deepcopy(server.personalized_states[idx_int]))
            else:
                eval_net.load_state_dict(copy.deepcopy(server.global_state))

            split_ds = pers_test_datasets[idx_int]
            split_n = len(split_ds)
            c_acc, c_loss = _evaluate_model(eval_net, split_ds, config.batch_size, device)
            pers_client_accs.append(float(c_acc))
            pers_client_losses.append(float(c_loss))
            per_client_pers_acc_map[idx_int] = float(c_acc)
            per_client_pers_loss_map[idx_int] = float(c_loss)
            per_client_test_size_map[idx_int] = int(split_n)
            pers_client_log_items.append(f"c{idx_int}: {c_acc:.2f}% (n={split_n})")

            g_acc, g_loss = _evaluate_model(
                eval_net, gen_test_dataset, config.batch_size, device
            )
            gen_client_accs.append(float(g_acc))
            gen_client_losses.append(float(g_loss))
            per_client_gen_acc_map[idx_int] = float(g_acc)
            per_client_gen_loss_map[idx_int] = float(g_loss)
            gen_client_log_items.append(f"c{idx_int}: {g_acc:.2f}% (loss={g_loss:.4f})")

            p_tot_norm = _module_param_l2_norm(eval_net)
            pers_client_norm_items.append(f"c{idx_int}: {p_tot_norm:.4f}")

    return {
        "global_acc_test": float(global_acc),
        "global_loss_test": float(global_loss),
        "global_pred_hist": global_pred_hist,
        "global_generalized_acc": float(global_gen_acc),
        "global_generalized_loss": float(global_gen_loss),
        "glob_tot_norm": float(glob_tot_norm),
        "personalized_mean_acc": float(np.mean(pers_client_accs)) if pers_client_accs else 0.0,
        "personalized_min_acc": float(np.min(pers_client_accs)) if pers_client_accs else 0.0,
        "personalized_std_acc": float(np.std(pers_client_accs)) if pers_client_accs else 0.0,
        "personalized_mean_loss": float(np.mean(pers_client_losses)) if pers_client_losses else 0.0,
        "per_client_pers_acc_map": per_client_pers_acc_map,
        "per_client_pers_loss_map": per_client_pers_loss_map,
        "per_client_test_size_map": per_client_test_size_map,
        "pers_client_log_items": pers_client_log_items,
        "pers_client_norm_items": pers_client_norm_items,
        "generalized_mean_acc": float(np.mean(gen_client_accs)) if gen_client_accs else 0.0,
        "generalized_min_acc": float(np.min(gen_client_accs)) if gen_client_accs else 0.0,
        "generalized_std_acc": float(np.std(gen_client_accs)) if gen_client_accs else 0.0,
        "generalized_mean_loss": float(np.mean(gen_client_losses)) if gen_client_losses else 0.0,
        "per_client_gen_acc_map": per_client_gen_acc_map,
        "per_client_gen_loss_map": per_client_gen_loss_map,
        "gen_client_log_items": gen_client_log_items,
        "generalized_test_size": int(len(gen_test_dataset)),
    }


def _init_best_tracker(num_users: int) -> dict:
    return {
        "best_personalized_mean_acc": float("-inf"),
        "best_personalized_min_acc": float("-inf"),
        "best_generalized_mean_acc": float("-inf"),
        "best_generalized_min_acc": float("-inf"),
        "best_per_client_pers_acc": {i: float("-inf") for i in range(num_users)},
        "best_per_client_gen_acc": {i: float("-inf") for i in range(num_users)},
    }


def _update_best_tracker(best_tracker: dict, eval_res: dict) -> dict:
    """Update running best-so-far metrics (both round-level and pFedCCG client-wise running max)
    without overwriting current-round post-aggregation metrics."""
    best_tracker["best_personalized_mean_acc"] = max(
        float(best_tracker["best_personalized_mean_acc"]),
        float(eval_res["personalized_mean_acc"]),
    )
    best_tracker["best_personalized_min_acc"] = max(
        float(best_tracker["best_personalized_min_acc"]),
        float(eval_res["personalized_min_acc"]),
    )
    best_tracker["best_generalized_mean_acc"] = max(
        float(best_tracker["best_generalized_mean_acc"]),
        float(eval_res["generalized_mean_acc"]),
    )
    best_tracker["best_generalized_min_acc"] = max(
        float(best_tracker["best_generalized_min_acc"]),
        float(eval_res["generalized_min_acc"]),
    )
    for cid, acc in eval_res["per_client_pers_acc_map"].items():
        cid_int = int(cid)
        best_tracker["best_per_client_pers_acc"][cid_int] = max(
            float(best_tracker["best_per_client_pers_acc"].get(cid_int, float("-inf"))),
            float(acc),
        )
    for cid, acc in eval_res["per_client_gen_acc_map"].items():
        cid_int = int(cid)
        best_tracker["best_per_client_gen_acc"][cid_int] = max(
            float(best_tracker["best_per_client_gen_acc"].get(cid_int, float("-inf"))),
            float(acc),
        )

    cw_pers_vals = list(best_tracker["best_per_client_pers_acc"].values())
    cw_gen_vals = list(best_tracker["best_per_client_gen_acc"].values())
    eval_res["best_personalized_mean_acc"] = float(best_tracker["best_personalized_mean_acc"])
    eval_res["best_personalized_min_acc"] = float(best_tracker["best_personalized_min_acc"])
    eval_res["best_generalized_mean_acc"] = float(best_tracker["best_generalized_mean_acc"])
    eval_res["best_generalized_min_acc"] = float(best_tracker["best_generalized_min_acc"])
    eval_res["best_clientwise_personalized_mean_acc"] = (
        float(np.mean(cw_pers_vals)) if cw_pers_vals else 0.0
    )
    eval_res["best_clientwise_generalized_mean_acc"] = (
        float(np.mean(cw_gen_vals)) if cw_gen_vals else 0.0
    )
    eval_res["best_per_client_pers_acc_map"] = dict(best_tracker["best_per_client_pers_acc"])
    eval_res["best_per_client_gen_acc_map"] = dict(best_tracker["best_per_client_gen_acc"])
    return eval_res


def _make_round_row(
    method: str,
    config: ExperimentConfig,
    round_num: int,
    active_user_ids: List[int],
    last_updated_round: Dict[int, int],
    eval_res: dict,
    round_time: float,
    pfedccg_alpha: float = float("nan"),
    kappa_min: float = float("nan"),
    kappa_mean: float = float("nan"),
    sparsity: float = float("nan"),
    inequality_violations: float = float("nan"),
    metric_violations: float = float("nan"),
    spearman_update_tv_rho: float = float("nan"),
    spearman_update_tv_pval: float = float("nan"),
    spearman_weight_tv_rho: float = float("nan"),
    spearman_weight_tv_pval: float = float("nan"),
    spearman_weight_label_sim_rho: float = float("nan"),
    mean_offdiag_tv: float = float("nan"),
    weighted_offdiag_tv: float = float("nan"),
    high_weight_similar_labels="N/A",
    q_half_raw: Optional[dict] = None,
    per_client_q: Optional[dict] = None,
    median_q: float = float("nan"),
    beta_val: float = float("nan"),
) -> dict:
    return {
        "method": method,
        "config": config.experiment_tag,
        "tca_mode": config.tca_mode if method == "tca" else "N/A",
        "tca_cost": config.tca_cost if method == "tca" else "N/A",
        "tca_marginal": config.tca_marginal if method == "tca" else "N/A",
        "tca_var_scale": float(config.tca_var_scale) if method == "tca" else float("nan"),
        "tca_calibrate": bool(config.tca_calibrate) if method == "tca" else False,
        "pfedccg_alpha": float(pfedccg_alpha) if method == "pfedccg" else float("nan"),
        "round": int(round_num),
        "active_clients": json.dumps(active_user_ids),
        "client_last_updated_round": json.dumps(
            {str(k): int(last_updated_round[k]) for k in range(config.num_users)}
        ),
        "global_acc_test": eval_res["global_acc_test"],
        "global_loss_test": eval_res["global_loss_test"],
        "global_generalized_acc": eval_res["global_generalized_acc"],
        "global_generalized_loss": eval_res["global_generalized_loss"],
        "personalized_mean_acc": eval_res["personalized_mean_acc"],
        "personalized_min_acc": eval_res["personalized_min_acc"],
        "personalized_std_acc": eval_res["personalized_std_acc"],
        "personalized_mean_loss": eval_res["personalized_mean_loss"],
        "per_client_pers_acc": json.dumps(eval_res["per_client_pers_acc_map"]),
        "per_client_pers_loss": json.dumps(eval_res["per_client_pers_loss_map"]),
        "per_client_test_size": json.dumps(eval_res["per_client_test_size_map"]),
        "generalized_mean_acc": eval_res["generalized_mean_acc"],
        "generalized_min_acc": eval_res["generalized_min_acc"],
        "generalized_std_acc": eval_res["generalized_std_acc"],
        "generalized_mean_loss": eval_res["generalized_mean_loss"],
        "per_client_generalized_acc": json.dumps(eval_res["per_client_gen_acc_map"]),
        "per_client_generalized_loss": json.dumps(eval_res["per_client_gen_loss_map"]),
        "generalized_test_size": eval_res["generalized_test_size"],
        "best_personalized_mean_acc": eval_res.get(
            "best_personalized_mean_acc", eval_res["personalized_mean_acc"]
        ),
        "best_personalized_min_acc": eval_res.get(
            "best_personalized_min_acc", eval_res["personalized_min_acc"]
        ),
        "best_generalized_mean_acc": eval_res.get(
            "best_generalized_mean_acc", eval_res["generalized_mean_acc"]
        ),
        "best_generalized_min_acc": eval_res.get(
            "best_generalized_min_acc", eval_res["generalized_min_acc"]
        ),
        "best_clientwise_personalized_mean_acc": eval_res.get(
            "best_clientwise_personalized_mean_acc", eval_res["personalized_mean_acc"]
        ),
        "best_clientwise_generalized_mean_acc": eval_res.get(
            "best_clientwise_generalized_mean_acc", eval_res["generalized_mean_acc"]
        ),
        "best_per_client_pers_acc": json.dumps(
            eval_res.get("best_per_client_pers_acc_map", eval_res["per_client_pers_acc_map"])
        ),
        "best_per_client_generalized_acc": json.dumps(
            eval_res.get("best_per_client_gen_acc_map", eval_res["per_client_gen_acc_map"])
        ),
        "kappa_min": kappa_min,
        "kappa_mean": kappa_mean,
        "sparsity": sparsity,
        "inequality_violations": inequality_violations,
        "metric_violations": metric_violations,
        "spearman_update_tv_rho": spearman_update_tv_rho,
        "spearman_update_tv_pval": spearman_update_tv_pval,
        "spearman_weight_tv_rho": spearman_weight_tv_rho,
        "spearman_weight_tv_pval": spearman_weight_tv_pval,
        "spearman_weight_label_sim_rho": spearman_weight_label_sim_rho,
        "mean_offdiag_tv": mean_offdiag_tv,
        "weighted_offdiag_tv": weighted_offdiag_tv,
        "high_weight_similar_labels": high_weight_similar_labels,
        "q_half_raw": json.dumps(q_half_raw or {}),
        "per_client_q": json.dumps(per_client_q or {}),
        "median_q": median_q,
        "beta": beta_val,
        "round_time_sec": round_time,
    }



def _save_label_histograms_and_tv(
    out_folder: str,
    dict_users: Dict[int, List[int]],
    train_labels: np.ndarray,
    num_users: int,
    num_classes: int,
) -> np.ndarray:
    os.makedirs(out_folder, exist_ok=True)
    counts, histograms, tv_matrix = compute_label_histograms_and_tv(
        dict_users, train_labels, num_users, num_classes
    )

    hist_rows = []
    for cid in range(num_users):
        row = {"client_id": cid, "total_samples": int(counts[cid].sum())}
        for c in range(num_classes):
            row[f"count_class_{c}"] = int(counts[cid, c])
        for c in range(num_classes):
            row[f"prob_class_{c}"] = float(histograms[cid, c])
        hist_rows.append(row)

    pd.DataFrame(hist_rows).to_csv(
        os.path.join(out_folder, "client_label_histograms.csv"), index=False
    )

    tv_df = pd.DataFrame(
        tv_matrix,
        index=[f"client_{i}" for i in range(num_users)],
        columns=[f"client_{j}" for j in range(num_users)],
    )
    tv_df.to_csv(os.path.join(out_folder, "pairwise_label_tv_matrix.csv"))
    np.save(os.path.join(out_folder, "pairwise_label_tv_matrix.npy"), tv_matrix)
    return tv_matrix


def _module_param_l2_norm(module: torch.nn.Module) -> float:
    sq_sum = 0.0
    for p in module.parameters():
        if p.is_floating_point():
            v = p.detach().to(dtype=torch.float64)
            sq_sum += float(torch.sum(v * v).item())
    return float(np.sqrt(sq_sum))


def _evaluate_model(
    model: torch.nn.Module,
    dataset,
    batch_size: int,
    device: torch.device,
    num_classes: Optional[int] = None,
    return_pred_hist: bool = False,
):
    model.eval()
    correct, total, total_loss = 0, 0, 0.0
    pred_list: List[np.ndarray] = []
    inferred_classes: Optional[int] = num_classes
    criterion = torch.nn.CrossEntropyLoss()
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            if inferred_classes is None:
                inferred_classes = int(logits.size(1))
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            preds = logits.max(1, keepdim=True)[1]
            correct += preds.eq(labels.view_as(preds)).sum().item()
            total += labels.size(0)
            if return_pred_hist:
                pred_list.append(preds.view(-1).detach().cpu().numpy())
    if total == 0:
        empty_hist = [0] * int(inferred_classes or 10)
        return (0.0, 0.0, empty_hist) if return_pred_hist else (0.0, 0.0)
    acc = 100.0 * correct / total
    avg_loss = total_loss / total
    if return_pred_hist:
        all_preds = np.concatenate(pred_list, axis=0) if pred_list else np.empty(0, dtype=np.int64)
        pred_hist = np.bincount(all_preds, minlength=int(inferred_classes or 10)).astype(int).tolist()
        return acc, avg_loss, pred_hist
    return acc, avg_loss


def _canonicalize_method(method: str) -> str:
    m = method.strip().lower()
    if m == "fedavg":
        return "baseline"
    return m


def run_experiment(
    config: ExperimentConfig = CONFIG,
    method: Optional[str] = None,
    save_excel: Optional[bool] = None,
    output_dir: Optional[str] = None,
):
    raw_method = (method or config.method or "baseline").strip().lower()
    canonical_method = _canonicalize_method(raw_method)
    if canonical_method not in ("baseline", "local_only", "tca", "pfedccg"):
        raise ValueError(f"Unsupported method: {raw_method}")
    method = canonical_method

    if save_excel is None:
        save_excel = config.save_excel
    resolved_output_dir = output_dir or config.output_dir

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if config.experiment and config.experiment.strip().lower() not in ("", "none", "null"):
        exp_name = config.experiment.strip()
    elif method == "baseline":
        exp_name = "fedavg"
    elif method == "local_only":
        exp_name = "local_only"
    elif method == "pfedccg":
        exp_name = "pfedccg"
    else:
        cal_tag = "_cal" if config.tca_calibrate else ("_uncal" if config.tca_mode == "feedback" else "")
        tau_tag = f"_tau{config.tca_tau:g}" if config.tca_marginal == "unbalanced" else ""
        exp_name = f"tca_{config.tca_mode}_{config.tca_cost}_{config.tca_marginal}{tau_tag}{cal_tag}"

    alpha_tag = "iid" if config.iid_like else str(config.alpha)
    frac_tag = f"_frac{config.frac:g}" if config.frac < 1.0 else ""
    vs_tag = f"_vs{config.tca_var_scale:g}" if method == "tca" else ""
    default_sub = f"{exp_name}_{alpha_tag}{frac_tag}{vs_tag}_seed{config.seed}"
    out_folder = resolved_output_dir or os.path.join("results", default_sub)
    rounds_csv_dir = os.path.join(out_folder, "rounds")
    os.makedirs(rounds_csv_dir, exist_ok=True)



    resolved_cfg = replace(
        config,
        experiment=exp_name,
        method=method,
        save_excel=bool(save_excel),
        output_dir=out_folder,
    )
    save_config_to_yaml(resolved_cfg, os.path.join(out_folder, "resolved_config.yaml"))

    print(f"Experiment: {exp_name}")
    print(f"Final merged config: {json.dumps(resolved_cfg.to_dict(), indent=2)}")
    print(
        f"Using device: {device} | Running {method.upper()} "
        f"(model={config.model}, dataset={config.dataset}, "
        f"clients={config.num_users}, frac={config.frac}, alpha={config.alpha}, "
        f"rounds={config.global_rounds}, lr={config.learning_rate:g}, batch_size={config.batch_size}, "
        f"tca_mode={config.tca_mode}, tca_cost={config.tca_cost}, "
        f"tca_marginal={config.tca_marginal}, tca_var_scale={config.tca_var_scale:g}, "
        f"tca_calibrate={config.tca_calibrate})"
    )



    dataset_train, dataset_test, train_labels, test_labels = load_configured_datasets(config)
    dict_users = partition_client_indices(config, dataset_train, train_labels)
    tv_matrix = _save_label_histograms_and_tv(
        out_folder, dict_users, train_labels, config.num_users, config.num_classes
    )
    _, client_histograms, _ = compute_label_histograms_and_tv(
        dict_users, train_labels, config.num_users, config.num_classes
    )
    if method == "pfedccg":
        full_s_js = build_S_from_1_minus_js(client_histograms)
        s_df = pd.DataFrame(
            full_s_js,
            index=[f"client_{i}" for i in range(config.num_users)],
            columns=[f"client_{j}" for j in range(config.num_users)],
        )
        s_df.to_csv(os.path.join(out_folder, "pfedccg_similarity_matrix.csv"))
        np.save(os.path.join(out_folder, "pfedccg_similarity_matrix.npy"), full_s_js)


    for cid in range(config.num_users):
        cls_counts = np.bincount(train_labels[list(dict_users[cid])], minlength=config.num_classes)
        print(f"Client {cid:2d} | samples={len(dict_users[cid]):4d} | class_counts={cls_counts.tolist()}")

    if config.max_test_samples is not None and len(dataset_test) > config.max_test_samples:
        test_rng = np.random.default_rng(config.seed + 777)
        test_indices = sorted(
            test_rng.choice(len(dataset_test), size=config.max_test_samples, replace=False).tolist()
        )
        eval_test_dataset = DatasetSplit(dataset_test, test_indices)
    else:
        test_indices = list(range(len(dataset_test)))
        eval_test_dataset = dataset_test

    eval_test_labels = test_labels[test_indices]
    pers_test_idcs = partition_personalized_test_indices(
        dict_users,
        train_labels,
        eval_test_labels,
        config.num_users,
        config.num_classes,
        seed=config.seed,
    )
    pers_test_datasets = {
        i: DatasetSplit(eval_test_dataset, pers_test_idcs[i]) for i in range(config.num_users)
    }
    for cid in range(config.num_users):
        test_cls_counts = np.bincount(
            eval_test_labels[list(pers_test_idcs[cid])], minlength=config.num_classes
        )
        print(
            f"Client {cid:2d} held-out test | samples={len(pers_test_idcs[cid]):4d} | "
            f"class_counts={test_cls_counts.tolist()}"
        )

    with _preserve_rng_state():
        gen_test_indices = build_generalized_test_indices(
            test_labels,
            num_classes=config.num_classes,
            seed=config.seed,
            max_test_samples=config.max_test_samples,
        )
        gen_test_dataset = DatasetSplit(dataset_test, gen_test_indices)
        _, gen_cls_counts = _save_generalized_test_indices(
            out_folder, gen_test_indices, test_labels, config
        )
    print(
        f"Shared generalized test | samples={len(gen_test_indices):4d} | "
        f"class_counts={gen_cls_counts.tolist()}"
    )

    set_seed(config.seed)
    base_model = build_model(config)

    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        base_model = torch.nn.DataParallel(base_model)
    base_model = base_model.to(device)

    server = Server(
        global_model=base_model,
        device=device,
        num_users=config.num_users,
    )

    # --- Round 0 evaluation before any training ---
    r0_start_time = time.perf_counter()
    r0_eval = _evaluate_round_models(
        server=server,
        method=method,
        config=config,
        device=device,
        eval_test_dataset=eval_test_dataset,
        pers_test_datasets=pers_test_datasets,
        gen_test_dataset=gen_test_dataset,
        compute_global_norm_when_local_only=True,
    )
    r0_time = time.perf_counter() - r0_start_time

    r0_glob_acc = r0_eval["global_acc_test"]
    r0_glob_loss = r0_eval["global_loss_test"]
    r0_pred_hist = r0_eval["global_pred_hist"]
    r0_glob_norm = r0_eval["glob_tot_norm"]
    r0_glob_acc_str = "N/A" if np.isnan(r0_glob_acc) else f"{r0_glob_acc:.2f}%"
    r0_glob_loss_str = "N/A" if np.isnan(r0_glob_loss) else f"{r0_glob_loss:.4f}"
    print(
        f"Round 0/{config.global_rounds} (Init) | Global Acc: {r0_glob_acc_str} | "
        f"Global Loss: {r0_glob_loss_str} | "
        f"Pers Mean/Min/Std: {r0_eval['personalized_mean_acc']:.2f}%/"
        f"{r0_eval['personalized_min_acc']:.2f}%/{r0_eval['personalized_std_acc']:.2f}% "
        f"(Pers Loss: {r0_eval['personalized_mean_loss']:.4f}) | "
        f"Gen Mean/Min/Std: {r0_eval['generalized_mean_acc']:.2f}%/"
        f"{r0_eval['generalized_min_acc']:.2f}%/{r0_eval['generalized_std_acc']:.2f}% "
        f"(Gen Loss: {r0_eval['generalized_mean_loss']:.4f})"
    )
    print(f"  [Round 0] Initial Param L2 Norm: total={r0_glob_norm:.4f}")
    if method != "local_only":
        print(f"  [Round 0] Global Test Pred Histogram ({len(r0_pred_hist)} classes): {r0_pred_hist}")
    print(
        f"  [Round 0] Per-client Pers Acc (held-out split): "
        + " | ".join(r0_eval["pers_client_log_items"])
    )
    print(
        f"  [Round 0] Per-client Gen Acc (shared balanced, n={r0_eval['generalized_test_size']}): "
        + " | ".join(r0_eval["gen_client_log_items"])
    )
    print(
        f"  [Round 0] Per-client Pers Param L2 Norm: "
        + " | ".join(r0_eval["pers_client_norm_items"])
    )

    best_tracker = _init_best_tracker(config.num_users)
    r0_eval = _update_best_tracker(best_tracker, r0_eval)
    r0_row = _make_round_row(
        method=method,
        config=config,
        round_num=0,
        active_user_ids=[],
        last_updated_round=server.last_updated_round,
        eval_res=r0_eval,
        round_time=r0_time,
    )
    pd.DataFrame([r0_row]).to_csv(
        os.path.join(rounds_csv_dir, "round_000.csv"), index=False
    )

    metrics = {
        "global_acc_test": [],
        "global_loss_test": [],
        "personalized_mean_acc": [],
        "personalized_min_acc": [],
        "personalized_std_acc": [],
        "personalized_mean_loss": [],
        "per_client_generalized_acc": [],
        "per_client_generalized_loss": [],
        "generalized_mean_acc": [],
        "generalized_min_acc": [],
        "generalized_std_acc": [],
        "generalized_mean_loss": [],
        "round_time_sec": [],
        "round_0": r0_row,
        "round_rows": [r0_row],
    }


    for round_idx in range(config.global_rounds):
        round_start_time = time.perf_counter()

        rng = np.random.default_rng(config.seed + round_idx)
        active_users = rng.choice(range(config.num_users), config.num_active_clients, replace=False)
        active_users = np.array(sorted(int(x) for x in active_users), dtype=np.int64)

        w_locals: List[dict] = []
        active_sample_counts: List[int] = []
        active_deltas: List[np.ndarray] = []
        norm_v1_list: List[float] = []
        norm_v2_list: List[float] = []

        for idx in active_users:
            idx_int = int(idx)
            set_seed(config.seed + round_idx * 1000 + idx_int)
            local = Client(
                idx=idx_int,
                lr=config.learning_rate,
                device=device,
                batch_size=config.batch_size,
                local_ep=config.local_epochs,
                dataset_train=dataset_train,
                idxs=dict_users[idx_int],
            )


            net = copy.deepcopy(server.global_model).to(device)
            init_state = server.get_client_init_state(
                idx_int, method=method, tca_mode=config.tca_mode
            )
            net.load_state_dict(init_state)

            start_vec = flatten_model_params(net)
            w_client = local.train(net)
            mid_vec = local.mid_param_vec if local.mid_param_vec is not None else start_vec
            end_vec = flatten_model_params(net)

            v1 = mid_vec - start_vec
            v2 = end_vec - mid_vec
            norm_v1_list.append(float(np.linalg.norm(v1)))
            norm_v2_list.append(float(np.linalg.norm(v2)))
            active_deltas.append(end_vec - start_vec)
            active_sample_counts.append(len(dict_users[idx_int]))

            w_locals.append(copy.deepcopy(w_client))

        q_arr, median_q, q_half_raw_arr = estimate_q(norm_v1_list, norm_v2_list, return_raw=True)
        per_client_q = {int(cid): float(qv) for cid, qv in zip(active_users, q_arr)}
        q_half_raw = {int(cid): float(rv) for cid, rv in zip(active_users, q_half_raw_arr)}

        pfedccg_alpha = float("nan")
        kappa_min = float("nan")
        kappa_mean = float("nan")
        sparsity = float("nan")
        inequality_violations = float("nan")
        metric_violations = float("nan")
        beta_val = float("nan")
        spearman_update_tv_rho = float("nan")
        spearman_update_tv_pval = float("nan")
        spearman_weight_tv_rho = float("nan")
        spearman_weight_tv_pval = float("nan")
        spearman_weight_label_sim_rho = float("nan")
        mean_offdiag_tv = float("nan")
        weighted_offdiag_tv = float("nan")
        high_weight_similar_labels: object = "N/A"

        active_user_ids = [int(u) for u in active_users]
        round_num = round_idx + 1

        if method == "baseline":
            server.aggregate_fedavg(
                w_locals,
                active_sample_counts,
                round_num=round_num,
            )
        elif method == "local_only":
            active_local_states = {
                cid_int: w_locals[pos] for pos, cid_int in enumerate(active_user_ids)
            }
            server.update_from_local_only(active_local_states, round_num=round_num)
        elif method == "tca":
            rho = np.asarray(active_sample_counts, dtype=np.float64)
            rho = rho / max(float(rho.sum()), 1e-12)
            v_vec = build_variance_vector(active_sample_counts, var_scale=config.tca_var_scale)
            D_norm, D_raw = build_cost_matrix(
                config.tca_cost, deltas=active_deltas, return_raw=True
            )
            C = D_norm ** 2
            A_plan = solve_tca_plan(
                C,
                v_vec,
                rho=rho,
                marginal=config.tca_marginal,
                tau=config.tca_tau,
            )
            curv_stats = plan_curvature(A_plan, D_norm)

            if config.tca_calibrate:
                A_plan, beta_val, _ = lazy_calibrate(
                    A_plan,
                    median_q=median_q,
                    kappa_target=config.tca_kappa_target,
                    D=D_norm,
                    curv_stats=curv_stats,
                )
                curv_stats = plan_curvature(A_plan, D_norm)


            kappa_min = float(curv_stats["kappa_min"])
            kappa_mean = float(curv_stats["kappa_mean"])
            sparsity = float(curv_stats["sparsity"])
            inequality_violations = int(curv_stats["inequality_violations"])
            metric_violations = int(curv_stats["metric_violations"])

            tv_active = tv_matrix[np.ix_(active_user_ids, active_user_ids)]
            diag_stats = compute_tca_diagnostics(
                D_raw=D_raw,
                D_norm=D_norm,
                tv_active=tv_active,
                A=A_plan,
                active_users=active_user_ids,
            )
            spearman_update_tv_rho = float(diag_stats["spearman_update_tv_rho"])
            spearman_update_tv_pval = float(diag_stats["spearman_update_tv_pval"])
            spearman_weight_tv_rho = float(diag_stats["spearman_weight_tv_rho"])
            spearman_weight_tv_pval = float(diag_stats["spearman_weight_tv_pval"])
            spearman_weight_label_sim_rho = float(diag_stats["spearman_weight_label_sim_rho"])
            mean_offdiag_tv = float(diag_stats["mean_offdiag_tv"])
            weighted_offdiag_tv = float(diag_stats["weighted_offdiag_tv"])
            high_weight_similar_labels = diag_stats["high_weight_similar_labels"]

            client_labels = [f"client_{cid}" for cid in active_user_ids]
            np.save(os.path.join(rounds_csv_dir, f"A_round_{round_num:03d}.npy"), A_plan)
            pd.DataFrame(A_plan, index=client_labels, columns=client_labels).to_csv(
                os.path.join(rounds_csv_dir, f"A_round_{round_num:03d}.csv")
            )
            np.save(os.path.join(rounds_csv_dir, f"D_raw_round_{round_num:03d}.npy"), D_raw)
            pd.DataFrame(D_raw, index=client_labels, columns=client_labels).to_csv(
                os.path.join(rounds_csv_dir, f"D_raw_round_{round_num:03d}.csv")
            )
            np.save(os.path.join(rounds_csv_dir, f"D_norm_round_{round_num:03d}.npy"), D_norm)
            pd.DataFrame(D_norm, index=client_labels, columns=client_labels).to_csv(
                os.path.join(rounds_csv_dir, f"D_norm_round_{round_num:03d}.csv")
            )
            np.save(os.path.join(rounds_csv_dir, f"TV_round_{round_num:03d}.npy"), tv_active)
            pd.DataFrame(tv_active, index=client_labels, columns=client_labels).to_csv(
                os.path.join(rounds_csv_dir, f"TV_round_{round_num:03d}.csv")
            )
            diag_payload = {"round": round_num, **diag_stats}
            with open(
                os.path.join(rounds_csv_dir, f"diagnostics_round_{round_num:03d}.json"),
                "w",
                encoding="utf-8",
            ) as diag_f:
                json.dump(diag_payload, diag_f, indent=2)

            if config.num_users <= 10:
                a_str = np.array2string(
                    np.round(A_plan, 3),
                    formatter={"float_kind": lambda x: f"{x:6.3f}"},
                    separator=" ",
                )
                print(
                    f"  [Round {round_num}] Plan matrix A "
                    f"(shape={A_plan.shape}, active_users={active_user_ids}):\n{a_str}"
                )
            upd_tv_str = (
                f"{spearman_update_tv_rho:+.4f} (p={spearman_update_tv_pval:.3g})"
                if np.isfinite(spearman_update_tv_rho)
                else f"undefined ({diag_stats['spearman_update_tv_status']})"
            )
            wt_sim_str = (
                f"{spearman_weight_label_sim_rho:+.4f} (rho_A_TV={spearman_weight_tv_rho:+.4f})"
                if np.isfinite(spearman_weight_label_sim_rho)
                else f"undefined ({diag_stats['spearman_weight_tv_status']})"
            )
            print(
                f"  [Round {round_num} TCA Diagnostics] "
                f"Spearman(update_dist, label_TV)={upd_tv_str} | "
                f"Spearman(collab_weight, label_sim)={wt_sim_str} | "
                f"offdiag_TV(weighted={weighted_offdiag_tv:.4f} vs mean={mean_offdiag_tv:.4f}) | "
                f"high_weight_similar_labels={high_weight_similar_labels}"
            )

            w_glob, active_pers = tca_aggregate_models(
                w_locals,
                A_plan,
                rho,
                active_user_ids,
            )
            server.update_from_tca(w_glob, active_pers, round_num=round_num)
        elif method == "pfedccg":
            q_active = np.asarray(active_sample_counts, dtype=np.float64)
            q_active = q_active / max(float(q_active.sum()), 1e-12)
            d_active = client_histograms[active_user_ids]
            pfedccg_alpha = pfedccg_alpha_schedule(
                round_idx,
                alpha_base=config.pfedccg_alpha_base,
                alpha_amp=config.pfedccg_alpha_amp,
                tau0=config.pfedccg_tau0,
                tau_scale=config.pfedccg_tau_scale,
            )
            W_mat = optimize_W_l2(
                q_active,
                d_active,
                pfedccg_alpha,
                max_iters=config.pfedccg_max_iters,
                proj_iters=config.pfedccg_proj_iters,
                tol=config.pfedccg_tol,
            )
            D_norm, D_raw = build_cost_matrix(
                "update", deltas=active_deltas, return_raw=True
            )
            curv_stats = plan_curvature(W_mat, D_norm)
            kappa_min = float(curv_stats["kappa_min"])
            kappa_mean = float(curv_stats["kappa_mean"])
            sparsity = float(curv_stats["sparsity"])
            inequality_violations = int(curv_stats["inequality_violations"])
            metric_violations = int(curv_stats["metric_violations"])

            tv_active = tv_matrix[np.ix_(active_user_ids, active_user_ids)]
            diag_stats = compute_tca_diagnostics(
                D_raw=D_raw,
                D_norm=D_norm,
                tv_active=tv_active,
                A=W_mat,
                active_users=active_user_ids,
            )
            spearman_update_tv_rho = float(diag_stats["spearman_update_tv_rho"])
            spearman_update_tv_pval = float(diag_stats["spearman_update_tv_pval"])
            spearman_weight_tv_rho = float(diag_stats["spearman_weight_tv_rho"])
            spearman_weight_tv_pval = float(diag_stats["spearman_weight_tv_pval"])
            spearman_weight_label_sim_rho = float(diag_stats["spearman_weight_label_sim_rho"])
            mean_offdiag_tv = float(diag_stats["mean_offdiag_tv"])
            weighted_offdiag_tv = float(diag_stats["weighted_offdiag_tv"])
            high_weight_similar_labels = diag_stats["high_weight_similar_labels"]

            client_labels = [f"client_{cid}" for cid in active_user_ids]
            np.save(os.path.join(rounds_csv_dir, f"W_round_{round_num:03d}.npy"), W_mat)
            pd.DataFrame(W_mat, index=client_labels, columns=client_labels).to_csv(
                os.path.join(rounds_csv_dir, f"W_round_{round_num:03d}.csv")
            )
            if config.num_users <= 10:
                w_str = np.array2string(
                    np.round(W_mat, 3),
                    formatter={"float_kind": lambda x: f"{x:6.3f}"},
                    separator=" ",
                )
                print(
                    f"  [Round {round_num}] pFedCCG collaboration matrix W "
                    f"(alpha={pfedccg_alpha:.4f}, shape={W_mat.shape}, active_users={active_user_ids}):\n{w_str}"
                )

            w_glob, active_pers = pfedccg_aggregate_models(
                w_locals,
                W_mat,
                q_active,
                active_user_ids,
            )
            server.update_from_pfedccg(w_glob, active_pers, round_num=round_num)


        round_eval = _evaluate_round_models(
            server=server,
            method=method,
            config=config,
            device=device,
            eval_test_dataset=eval_test_dataset,
            pers_test_datasets=pers_test_datasets,
            gen_test_dataset=gen_test_dataset,
            compute_global_norm_when_local_only=False,
        )
        round_eval = _update_best_tracker(best_tracker, round_eval)
        global_acc = round_eval["global_acc_test"]
        global_loss = round_eval["global_loss_test"]
        global_pred_hist = round_eval["global_pred_hist"]
        glob_tot_norm = round_eval["glob_tot_norm"]
        pers_mean_acc = round_eval["personalized_mean_acc"]
        pers_min_acc = round_eval["personalized_min_acc"]
        pers_std_acc = round_eval["personalized_std_acc"]
        pers_mean_loss = round_eval["personalized_mean_loss"]
        gen_mean_acc = round_eval["generalized_mean_acc"]
        gen_min_acc = round_eval["generalized_min_acc"]
        gen_std_acc = round_eval["generalized_std_acc"]
        gen_mean_loss = round_eval["generalized_mean_loss"]

        if method != "local_only":
            print(f"  [Round {round_idx + 1}] Global Param L2 Norm: total={glob_tot_norm:.4f}")
            print(
                f"  [Round {round_idx + 1}] Global Test Pred Histogram ({len(global_pred_hist)} classes): "
                f"{global_pred_hist}"
            )
        print(
            f"  [Round {round_idx + 1}] Per-client Pers Acc (held-out split): "
            + " | ".join(round_eval["pers_client_log_items"])
        )
        print(
            f"  [Round {round_idx + 1}] Per-client Gen Acc (shared balanced, n={round_eval['generalized_test_size']}): "
            + " | ".join(round_eval["gen_client_log_items"])
        )
        print(
            f"  [Round {round_idx + 1}] Per-client Pers Param L2 Norm: "
            + " | ".join(round_eval["pers_client_norm_items"])
        )

        round_time = time.perf_counter() - round_start_time

        round_row = _make_round_row(
            method=method,
            config=config,
            round_num=round_idx + 1,
            active_user_ids=active_user_ids,
            last_updated_round=server.last_updated_round,
            eval_res=round_eval,
            round_time=round_time,
            pfedccg_alpha=pfedccg_alpha,
            kappa_min=kappa_min,
            kappa_mean=kappa_mean,
            sparsity=sparsity,
            inequality_violations=inequality_violations,
            metric_violations=metric_violations,
            spearman_update_tv_rho=spearman_update_tv_rho,
            spearman_update_tv_pval=spearman_update_tv_pval,
            spearman_weight_tv_rho=spearman_weight_tv_rho,
            spearman_weight_tv_pval=spearman_weight_tv_pval,
            spearman_weight_label_sim_rho=spearman_weight_label_sim_rho,
            mean_offdiag_tv=mean_offdiag_tv,
            weighted_offdiag_tv=weighted_offdiag_tv,
            high_weight_similar_labels=high_weight_similar_labels,
            q_half_raw=q_half_raw,
            per_client_q=per_client_q,
            median_q=median_q,
            beta_val=beta_val,
        )

        pd.DataFrame([round_row]).to_csv(
            os.path.join(rounds_csv_dir, f"round_{round_idx + 1:03d}.csv"), index=False
        )
        metrics["round_rows"].append(round_row)
        metrics["global_acc_test"].append(global_acc)
        metrics["global_loss_test"].append(global_loss)
        metrics["personalized_mean_acc"].append(pers_mean_acc)
        metrics["personalized_min_acc"].append(pers_min_acc)
        metrics["personalized_std_acc"].append(pers_std_acc)
        metrics["personalized_mean_loss"].append(pers_mean_loss)
        metrics["per_client_generalized_acc"].append(round_eval["per_client_gen_acc_map"])
        metrics["per_client_generalized_loss"].append(round_eval["per_client_gen_loss_map"])
        metrics["generalized_mean_acc"].append(gen_mean_acc)
        metrics["generalized_min_acc"].append(gen_min_acc)
        metrics["generalized_std_acc"].append(gen_std_acc)
        metrics["generalized_mean_loss"].append(gen_mean_loss)
        metrics["round_time_sec"].append(round_time)

        tca_info = (
            f" | kappa(min/mean): {kappa_min:.3f}/{kappa_mean:.3f} | "
            f"sparsity: {sparsity:.3f} | q_med: {median_q:.3f} | beta: {beta_val:.3f}"
            if method == "tca"
            else (
                f" | alpha: {pfedccg_alpha:.4f} | kappa(min/mean): {kappa_min:.3f}/{kappa_mean:.3f}"
                if method == "pfedccg"
                else ""
            )
        )
        glob_acc_str = "N/A" if np.isnan(global_acc) else f"{global_acc:.2f}%"
        print(
            f"Round {round_idx + 1}/{config.global_rounds} | "
            f"Method: {method.upper()} | Global Acc: {glob_acc_str} | "
            f"Pers Mean/Min/Std: {pers_mean_acc:.2f}%/{pers_min_acc:.2f}%/{pers_std_acc:.2f}% "
            f"(Best Pers: {round_eval['best_personalized_mean_acc']:.2f}%, "
            f"CW-Best: {round_eval['best_clientwise_personalized_mean_acc']:.2f}%) | "
            f"Gen Mean/Min/Std: {gen_mean_acc:.2f}%/{gen_min_acc:.2f}%/{gen_std_acc:.2f}% "
            f"(Best Gen: {round_eval['best_generalized_mean_acc']:.2f}%, "
            f"CW-Best: {round_eval['best_clientwise_generalized_mean_acc']:.2f}%){tca_info} | "
            f"Time: {round_time:.2f}s"
        )


    full_df = pd.DataFrame(metrics["round_rows"])
    full_df.to_csv(os.path.join(out_folder, "round_metrics.csv"), index=False)
    tca_df = full_df[full_df["round"] >= 1] if "round" in full_df.columns else full_df
    if method == "tca" and not tca_df.empty:
        diag_cols = [
            "round",
            "active_clients",
            "spearman_update_tv_rho",
            "spearman_update_tv_pval",
            "spearman_weight_tv_rho",
            "spearman_weight_tv_pval",
            "spearman_weight_label_sim_rho",
            "mean_offdiag_tv",
            "weighted_offdiag_tv",
            "high_weight_similar_labels",
        ]
        tca_df[diag_cols].to_csv(os.path.join(out_folder, "tca_diagnostics.csv"), index=False)

        upd_rhos = pd.to_numeric(full_df["spearman_update_tv_rho"], errors="coerce").dropna()
        wt_sim_rhos = pd.to_numeric(full_df["spearman_weight_label_sim_rho"], errors="coerce").dropna()
        w_tvs = pd.to_numeric(full_df["weighted_offdiag_tv"], errors="coerce").dropna()
        m_tvs = pd.to_numeric(full_df["mean_offdiag_tv"], errors="coerce").dropna()
        bool_flags = [
            v for v in full_df["high_weight_similar_labels"].tolist() if isinstance(v, bool)
        ]
        pos_rounds = int(sum(1 for v in bool_flags if v))
        total_valid_rounds = len(bool_flags)
        mean_upd_rho = float(upd_rhos.mean()) if not upd_rhos.empty else float("nan")
        mean_wt_sim_rho = float(wt_sim_rhos.mean()) if not wt_sim_rhos.empty else float("nan")
        mean_w_tv = float(w_tvs.mean()) if not w_tvs.empty else float("nan")
        mean_u_tv = float(m_tvs.mean()) if not m_tvs.empty else float("nan")
        print(
            f"[TCA Distance & Collaboration Diagnostics] "
            f"mean Spearman(update_dist, label_TV)={mean_upd_rho:+.4f} | "
            f"mean Spearman(collab_weight, label_sim)={mean_wt_sim_rho:+.4f} | "
            f"mean offdiag TV (collab-weighted={mean_w_tv:.4f} vs uniform={mean_u_tv:.4f}) | "
            f"high_weight_similar_labels in {pos_rounds}/{total_valid_rounds} valid rounds"
        )

    if save_excel:
        full_df.to_excel(
            os.path.join(out_folder, f"metrics_{config.experiment_tag}.xlsx"), index=False
        )


    print(f"Training finished. Results written to: {out_folder}")
    return metrics, server.global_model



def resolve_cli_config(argv: Optional[List[str]] = None) -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description="Run CurvFed Federated Learning experiment (reads config.yaml by default)."
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=None,
        help=f"Path to YAML configuration file (defaults to {DEFAULT_YAML_PATH}).",
    )
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        choices=[
            "baseline",
            "fedavg",
            "local_only",
            "tca",
            "pfedccg",
        ],
        help="Aggregation method to run (overrides 'method' in YAML).",
    )

    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        help="Named preset from config.yaml, or 'none' to ignore preset and use base/CLI parameters.",
    )
    parser.add_argument(
        "--smoke-test",
        dest="smoke_test",
        action="store_true",
        default=None,
        help="Use CPU smoke-test config.",
    )
    parser.add_argument(
        "--no-smoke-test",
        dest="smoke_test",
        action="store_false",
        help="Explicitly disable smoke_test mode and sample caps.",
    )
    parser.add_argument(
        "--max-samples-per-client",
        type=str,
        default=None,
        help="Max training samples per client, or 'none'/'null' for full dataset.",
    )
    parser.add_argument(
        "--max-test-samples",
        type=str,
        default=None,
        help="Max test samples, or 'none'/'null' for full test set.",
    )
    parser.add_argument("--tca-mode", type=str, default=None, choices=["decoupled", "feedback"])
    parser.add_argument("--tca-cost", type=str, default=None, choices=["update"])
    parser.add_argument("--tca-marginal", type=str, default=None, choices=["hard", "unbalanced", "none"])
    parser.add_argument("--tca-calibrate", type=int, default=None, choices=[0, 1])
    parser.add_argument("--tca-kappa-target", type=str, default=None)
    parser.add_argument("--tca-var-scale", type=float, default=None)
    parser.add_argument("--tca-tau", type=float, default=None)
    parser.add_argument("--tca-reg", type=float, default=None, help="Deprecated alias for --tca-var-scale.")
    parser.add_argument("--pfedccg-alpha-base", type=float, default=None)
    parser.add_argument("--pfedccg-alpha-amp", type=float, default=None)
    parser.add_argument("--pfedccg-tau0", type=float, default=None)
    parser.add_argument("--pfedccg-tau-scale", type=float, default=None)
    parser.add_argument("--pfedccg-max-iters", type=int, default=None)
    parser.add_argument("--pfedccg-proj-iters", type=int, default=None)
    parser.add_argument("--pfedccg-tol", type=float, default=None)
    parser.add_argument("--dataset", type=str, default=None, choices=["cifar10", "mnist", "shakespeare"])
    parser.add_argument("--model", type=str, default=None, choices=["resnet18", "smallcnn", "charlstm"])
    parser.add_argument("--num-users", type=int, default=None)
    parser.add_argument("--frac", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args(argv)

    cli_benchmark_overridden = any(
        val is not None
        for val in (
            args.experiment,
            args.method,
            args.tca_mode,
            args.tca_cost,
            args.tca_marginal,
            args.tca_calibrate,
            args.tca_kappa_target,
            args.tca_reg,
            args.tca_var_scale,
            args.tca_tau,
            args.pfedccg_alpha_base,
            args.pfedccg_alpha_amp,
            args.pfedccg_tau0,
            args.pfedccg_tau_scale,
            args.pfedccg_max_iters,
            args.pfedccg_proj_iters,
            args.pfedccg_tol,
            args.dataset,
            args.model,
            args.num_users,
            args.frac,
            args.alpha,
            args.rounds,
            args.local_epochs,
            args.batch_size,
            args.lr,
            args.max_samples_per_client,
            args.max_test_samples,
        )
    ) or (args.smoke_test is False)

    active_yaml = Path(args.config) if args.config is not None else DEFAULT_YAML_PATH
    if args.smoke_test is True:
        cfg = get_smoke_test_config()
    elif cli_benchmark_overridden and active_yaml.exists():
        exp_override = args.experiment if args.experiment is not None else "none"
        cfg = load_config_from_yaml(active_yaml, experiment_override=exp_override)
    elif args.config is not None:
        cfg = load_config_from_yaml(args.config, experiment_override=args.experiment)
    else:
        cfg = CONFIG

    overrides = {}
    if args.experiment is not None:
        overrides["experiment"] = args.experiment
    if args.smoke_test is False or (cli_benchmark_overridden and args.smoke_test is not True and (args.experiment is None or args.experiment.strip().lower() in ("", "none", "null"))):
        overrides["smoke_test"] = False
        overrides["max_samples_per_client"] = None
        overrides["max_test_samples"] = None
    if args.max_samples_per_client is not None:
        ms_str = str(args.max_samples_per_client).strip().lower()
        overrides["max_samples_per_client"] = None if ms_str in ("", "none", "null") else int(ms_str)
    if args.max_test_samples is not None:
        mt_str = str(args.max_test_samples).strip().lower()
        overrides["max_test_samples"] = None if mt_str in ("", "none", "null") else int(mt_str)
    if args.method is not None:
        overrides["method"] = args.method
    if args.tca_mode is not None:
        overrides["tca_mode"] = args.tca_mode
    if args.tca_cost is not None:
        overrides["tca_cost"] = args.tca_cost
    if args.tca_marginal is not None:
        overrides["tca_marginal"] = args.tca_marginal
    if args.tca_calibrate is not None:
        overrides["tca_calibrate"] = bool(args.tca_calibrate)
    if args.tca_kappa_target is not None:
        kt_str = args.tca_kappa_target.strip().lower()
        overrides["tca_kappa_target"] = "auto" if kt_str == "auto" else float(kt_str)
    if args.tca_reg is not None:
        overrides["tca_var_scale"] = float(args.tca_reg)
    if args.tca_var_scale is not None:
        overrides["tca_var_scale"] = float(args.tca_var_scale)
    if args.tca_tau is not None:
        overrides["tca_tau"] = float(args.tca_tau)
    if args.pfedccg_alpha_base is not None:
        overrides["pfedccg_alpha_base"] = float(args.pfedccg_alpha_base)
    if args.pfedccg_alpha_amp is not None:
        overrides["pfedccg_alpha_amp"] = float(args.pfedccg_alpha_amp)
    if args.pfedccg_tau0 is not None:
        overrides["pfedccg_tau0"] = float(args.pfedccg_tau0)
    if args.pfedccg_tau_scale is not None:
        overrides["pfedccg_tau_scale"] = float(args.pfedccg_tau_scale)
    if args.pfedccg_max_iters is not None:
        overrides["pfedccg_max_iters"] = int(args.pfedccg_max_iters)
    if args.pfedccg_proj_iters is not None:
        overrides["pfedccg_proj_iters"] = int(args.pfedccg_proj_iters)
    if args.pfedccg_tol is not None:
        overrides["pfedccg_tol"] = float(args.pfedccg_tol)
    if args.dataset is not None:
        overrides["dataset"] = args.dataset
    if args.model is not None:
        overrides["model"] = args.model
    if args.num_users is not None:
        overrides["num_users"] = args.num_users
    if args.frac is not None:
        overrides["frac"] = args.frac
    if args.alpha is not None:
        overrides["alpha"] = args.alpha
    if args.rounds is not None:
        overrides["global_rounds"] = args.rounds
    if args.local_epochs is not None:
        overrides["local_epochs"] = args.local_epochs
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.lr is not None:
        overrides["learning_rate"] = args.lr
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir

    method_or_tca_overridden = any(
        val is not None
        for val in (
            args.method,
            args.tca_mode,
            args.tca_cost,
            args.tca_marginal,
            args.tca_calibrate,
            args.tca_kappa_target,
            args.tca_reg,
            args.tca_var_scale,
            args.tca_tau,
            args.pfedccg_alpha_base,
            args.pfedccg_alpha_amp,
            args.pfedccg_tau0,
            args.pfedccg_tau_scale,
            args.pfedccg_max_iters,
            args.pfedccg_proj_iters,
            args.pfedccg_tol,
        )
    )
    if method_or_tca_overridden:
        overrides["experiment"] = "none"

    if overrides:
        cfg = replace(cfg, **overrides)
        _validate(cfg)

    return cfg


def main():
    cfg = resolve_cli_config()
    run_experiment(
        config=cfg,
        method=cfg.method,
        save_excel=cfg.save_excel,
        output_dir=cfg.output_dir,
    )



if __name__ == "__main__":
    main()
