"""Deterministic seeding, device resolution, non-overwriting output paths, and checkpoint I/O."""

import copy
import json
import os
import random
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

from .config import DEFAULT_METHOD_BLOCKS, RunSpec


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device_pref: str, num_threads: int = 4) -> torch.device:
    pref = str(device_pref).strip().lower()
    if pref == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device='cuda', but CUDA is unavailable.")
        dev = torch.device("cuda")
    elif pref == "cpu":
        dev = torch.device("cpu")
    else:
        raise ValueError(f"Unsupported device '{device_pref}'.")
    if dev.type == "cpu" and int(num_threads) > 0:
        torch.set_num_threads(int(num_threads))
    return dev


def capture_rng_state(device: torch.device) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, Any], device: torch.device) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if device.type == "cuda" and torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_torch_save(payload: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _comparable_spec_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    keys = {
        "method", "dataset", "partition", "beta", "train_val_ratio", "model",
        "num_users", "frac", "comm_rounds", "local_epochs", "batch_size",
        "optimizer", "lr", "momentum", "weight_decay", "seed",
    } | set(DEFAULT_METHOD_BLOCKS.keys())
    return {k: d[k] for k in keys if k in d}


def existing_config_matches(dir_path: str, spec: RunSpec) -> bool:
    cfg_path = os.path.join(dir_path, "resolved_config.yaml")
    if not os.path.isfile(cfg_path):
        return False
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
    except Exception:
        return False
    return _comparable_spec_dict(loaded) == _comparable_spec_dict(spec.to_resolved_dict())


def allocate_unique_dir(base_dir: str, sig: str) -> str:
    cand_hash = f"{base_dir}__{sig}"
    if not os.path.exists(cand_hash):
        return cand_hash
    idx = 2
    while True:
        cand = f"{base_dir}__run{idx}"
        if not os.path.exists(cand):
            return cand
        idx += 1


def find_resumable_checkpoint(dir_path: str, comm_rounds: int) -> Optional[Tuple[str, int]]:
    ckpt_dir = os.path.join(dir_path, "checkpoints")
    if not os.path.isdir(ckpt_dir):
        return None
    candidates: List[Tuple[int, str]] = []
    for fname in os.listdir(ckpt_dir):
        if not fname.endswith(".pt"):
            continue
        fpath = os.path.join(ckpt_dir, fname)
        try:
            meta = torch.load(fpath, map_location="cpu", weights_only=False)
            r = int(meta.get("completed_round", -1))
            if 0 < r < comm_rounds:
                candidates.append((r, fpath))
        except Exception:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1], candidates[0][0]


def resolve_run_target(spec: RunSpec) -> Dict[str, Any]:
    """Determine `skip`, `resume`, or collision-free `run` path without overwriting existing files."""
    cdir = spec.canonical_output_dir
    skip_completed = bool(spec.execution["skip_completed"])
    auto_resume = bool(spec.execution["auto_resume"])
    comm_rounds = int(spec.base["comm_rounds"])

    if not os.path.exists(cdir) or len(os.listdir(cdir)) == 0:
        return {"spec": spec, "action": "run", "output_dir": cdir, "resume_from": None, "resume_round": 0}

    completed_flag = os.path.isfile(os.path.join(cdir, "COMPLETED"))
    cfg_matches = existing_config_matches(cdir, spec)

    if completed_flag:
        if cfg_matches and skip_completed:
            return {"spec": spec, "action": "skip", "output_dir": cdir, "resume_from": None, "resume_round": comm_rounds}
        fresh = allocate_unique_dir(cdir, spec.config_signature())
        return {"spec": spec, "action": "run", "output_dir": fresh, "resume_from": None, "resume_round": 0}

    if cfg_matches and auto_resume:
        found = find_resumable_checkpoint(cdir, comm_rounds)
        if found is not None:
            return {"spec": spec, "action": "resume", "output_dir": cdir, "resume_from": found[0], "resume_round": found[1]}
        has_metrics = any(
            os.path.exists(os.path.join(cdir, fn)) for fn in ("round_metrics.csv", "summary.json")
        )
        if not has_metrics:
            return {"spec": spec, "action": "run", "output_dir": cdir, "resume_from": None, "resume_round": 0}

    fresh = allocate_unique_dir(cdir, spec.config_signature())
    return {"spec": spec, "action": "run", "output_dir": fresh, "resume_from": None, "resume_round": 0}


def init_run_directory(
    spec: RunSpec,
    output_dir: str,
    device: torch.device,
    total_counts: np.ndarray,
    train_counts: np.ndarray,
    rho: np.ndarray,
    q_train: np.ndarray,
    resume_from: Optional[str] = None,
) -> Tuple[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    rounds_dir = os.path.join(output_dir, "rounds")
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(rounds_dir, exist_ok=True)

    resolved = spec.to_resolved_dict()
    resolved["execution"] = copy.deepcopy(spec.execution)
    resolved["resolved_device"] = str(device)
    resolved["output_dir"] = output_dir
    resolved["resume_from"] = resume_from
    with open(os.path.join(output_dir, "resolved_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)

    pd.DataFrame({
        "client_id": np.arange(len(total_counts)),
        "total_samples": total_counts.astype(int),
        "train_samples": train_counts.astype(int),
        "rho": rho,
        "q_train": q_train,
    }).to_csv(os.path.join(output_dir, "client_sample_counts.csv"), index=False)
    return rounds_dir, ckpt_dir


def save_configured_checkpoints(
    ckpt_dir: str,
    r_num: int,
    checkpoint_every: int,
    checkpoint_rounds: Set[int],
    payload: Dict[str, Any],
) -> List[str]:
    saved: List[str] = []
    if int(checkpoint_every) > 0 and (r_num % int(checkpoint_every) == 0):
        latest_path = os.path.join(ckpt_dir, "latest.pt")
        atomic_torch_save(payload, latest_path)
        saved.append(latest_path)
    if r_num in checkpoint_rounds:
        milestone_path = os.path.join(ckpt_dir, f"checkpoint_round_{r_num:03d}.pt")
        atomic_torch_save(payload, milestone_path)
        saved.append(milestone_path)
    return saved


def finalize_run_directory(
    spec: RunSpec,
    output_dir: str,
    device: torch.device,
    rows: List[dict],
    total_time_sec: float,
    model_bytes: int,
    res_bytes: int = 0,
    extra_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "round_metrics.csv"), index=False)
    last = rows[-1]
    comm_rounds = int(spec.base["comm_rounds"])
    summary: Dict[str, Any] = {
        "method": spec.method,
        "setting_id": spec.setting_id,
        "method_id": spec.method_id,
        "device": str(device),
        "horizon_rounds": comm_rounds,
        "completed_rounds": int(last["round"]),
        "pre_agg_pers_mean": last["pre_agg_pers_mean"],
        "pre_agg_pers_std": last["pre_agg_pers_std"],
        "pre_agg_pers_min": last["pre_agg_pers_min"],
        "pre_agg_gen_mean": last["pre_agg_gen_mean"],
        "pre_agg_err_abs_mean": last["pre_agg_err_abs_mean"],
        "pre_agg_err_pre_mean": last["pre_agg_err_pre_mean"],
        "post_agg_pers_mean": last["post_agg_pers_mean"],
        "post_agg_pers_std": last["post_agg_pers_std"],
        "post_agg_pers_min": last["post_agg_pers_min"],
        "post_agg_gen_mean": last["post_agg_gen_mean"],
        "post_agg_global_acc": last["post_agg_global_acc"],
        "post_agg_err_abs_mean": last["post_agg_err_abs_mean"],
        "post_agg_err_pre_mean": last["post_agg_err_pre_mean"],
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
    if spec.method_params:
        summary["method_params"] = copy.deepcopy(spec.method_params)
    if extra_summary:
        summary.update(copy.deepcopy(extra_summary))
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if int(last["round"]) >= comm_rounds:
        with open(os.path.join(output_dir, "COMPLETED"), "w", encoding="utf-8") as f:
            f.write(f"method={spec.method}\nrounds={comm_rounds}\n")
    return summary

