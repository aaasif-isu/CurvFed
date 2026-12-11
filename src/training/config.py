"""Configuration schema, strict validation, method-scoped sweep expansion, and execution grouping."""

import copy
import hashlib
import itertools
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import yaml

from ..data.datasets import DATASET_SPECS, get_dataset_spec
from ..data.partition import SUPPORTED_PARTITIONS
from ..methods import SUPPORTED_METHODS
from ..models import SUPPORTED_MODELS, validate_model_compatibility


# Methods whose mathematical formulation requires full client participation (frac == 1.0)
FULL_PARTICIPATION_METHODS = frozenset({
    "fedrep",
    "fedamp",
    "cfl",
    "fedcollab",
    "pfedgraph",
    "graphrx",
    "cflgp",
    "pfedcs",
    "fedaghn",
    "fedpac",
    "pfedccg_js",
    "pfedccg_cos",
    "fedrod",
    "balanced_plus_local_prior",
    "gcdc_js",
    "gcdc_js_prior_corrected",
})

# Explicit map of which method-specific parameter blocks apply to each method
METHOD_RELEVANT_BLOCKS: Dict[str, Tuple[str, ...]] = {
    "local_only": (),
    "fedavg": (),
    "fedavg_ft": ("fedavg_ft",),
    "fedprox_ft": ("fedprox_ft",),
    "fedrep": (),
    "fedamp": ("fedamp",),
    "cfl": ("cfl",),
    "fedcollab": ("fedcollab",),
    "pfedgraph": ("pfedgraph",),
    "graphrx": ("graphrx",),
    "fedgwc": ("fedgwc",),
    "cflgp": ("cflgp",),
    "pfedcs": ("pfedcs",),
    "fedaghn": ("fedaghn",),
    "fedpac": ("fedpac",),
    "pfedccg_js": ("pfedccg",),
    "pfedccg_cos": ("pfedccg",),
    "fedrod": (),
    "balanced_plus_local_prior": ("gcdc",),
    "gcdc_js": ("pfedccg",),
    "gcdc_js_prior_corrected": ("pfedccg", "gcdc"),
}

DEFAULT_METHOD_BLOCKS: Dict[str, Dict[str, Any]] = {
    "pfedccg": {
        "alpha_base": 0.2,
        "alpha_amp": 0.2,
        "tau0": 25.0,
        "tau_scale": 7.0,
        "max_iters": 2000,
        "proj_iters": 5,
        "tol": 1.0e-10,
    },
    "gcdc": {
        "prior_epsilon": 0.1,
        "prior_tau": 1.0,
    },
    "pfedgraph": {
        "alpha": 0.8,
        "lam": 0.01,
    },
    "fedavg_ft": {
        "ft_epochs": 1,
    },
    "fedprox_ft": {
        "mu": 0.01,
        "ft_epochs": 1,
    },
    "fedamp": {
        "variant": "standard",
        "alpha_k": 0.01,
        "lam": 0.01,
        "sigma": 1.0,
        "self_weight": 0.5,
    },
    "cfl": {
        "eps_1": 0.4,
        "eps_2": 1.6,
        "split_warmup_rounds": 20,
    },
    "fedcollab": {
        "c_gen": 10.0,
        "disc_type": "C",
        "disc_model": "mlp",
        "disc_rounds": 100,
        "disc_iters": 1,
        "disc_batch_size": 32,
        "disc_lr": 0.01,
        "eval_rounds": 10,
        "early_stop": 10,
        "use_valid": True,
        "solver_restarts": 100,
    },
    "graphrx": {
        "hyper_c": 0.6,
        "dist_metric": "l2",
        "directed_graph": True,
    },
    "fedgwc": {
        "interaction_alpha": 0.1,
        "rbf_beta": 1.0,
        "epsilon": 1.0e-3,
        "max_clusters": 5,
        "min_cluster_size": 2,
        "aggregation": "fedavg",
    },
    "cflgp": {
        "num_clusters": 4,
        "clustering_period": 2,
        "clustering_stop_round": 40,
        "last_layer_only": True,
        "compression_ratio": 100,
        "unknown_k": False,
        "warmup_rounds": 10,
        "max_clusters": 6,
    },
    "pfedcs": {
        "lam": 0.5,
        "kl_weight": 1.0,
        "ft_epochs": 1,
    },
    "fedaghn": {
        "hn_lr": 0.005,
        "beta_init": 0.5,
        "gamma_init": 0.03,
        "gamma_threshold": 0.0,
    },
    "fedpac": {
        "lam": 1.0,
        "head_epochs": 1,
        "head_lr": 0.1,
    },
}

DEFAULT_BASE_PARAMS: Dict[str, Any] = {
    "method": "gcdc_js_prior_corrected",
    "dataset": "cifar10",
    "data_root": "data",
    "partition": "capped_dirichlet",
    "beta": 0.2,
    "train_val_ratio": 0.8,
    "model": "resnet10_gn",
    "num_users": 50,
    "frac": 1.0,
    "comm_rounds": 50,
    "local_epochs": 10,
    "batch_size": 64,
    "optimizer": "sgd",
    "lr": 0.01,
    "momentum": 0.9,
    "weight_decay": 1.0e-5,
    "seed": 42,
}

DEFAULT_EXECUTION: Dict[str, Any] = {
    "output_root": "results/runs",
    "device": "auto",
    "num_threads": 4,
    "eval_every": 1,
    "checkpoint_every": 0,
    "checkpoint_rounds": [],
    "save_matrix_rounds": [1, 5, 10, 15, 25, 50],
    "skip_completed": True,
    "auto_resume": True,
}

SWEEPABLE_BASE_KEYS = (
    "dataset",
    "partition",
    "beta",
    "train_val_ratio",
    "model",
    "num_users",
    "frac",
    "comm_rounds",
    "local_epochs",
    "batch_size",
    "optimizer",
    "lr",
    "momentum",
    "weight_decay",
    "seed",
)

NON_SWEEP_BASE_KEYS = ("data_root",)
ORDINARY_LIST_EXEC_KEYS = frozenset({"checkpoint_rounds", "save_matrix_rounds"})
ALLOWED_TOP_KEYS = (
    frozenset({"method", "execution"})
    | frozenset(SWEEPABLE_BASE_KEYS)
    | frozenset(NON_SWEEP_BASE_KEYS)
    | frozenset(DEFAULT_METHOD_BLOCKS.keys())
)


@dataclass(frozen=True)
class RunSpec:
    """Resolved, validated single-experiment specification."""

    method: str
    base: Dict[str, Any]
    method_params: Dict[str, Dict[str, Any]]
    execution: Dict[str, Any]
    setting_id: str
    method_id: str

    @property
    def canonical_output_dir(self) -> str:
        return os.path.join(str(self.execution["output_root"]), self.setting_id, self.method_id)

    def to_resolved_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"method": self.method, **copy.deepcopy(self.base)}
        for blk_name in sorted(self.method_params.keys()):
            payload[blk_name] = copy.deepcopy(self.method_params[blk_name])
        return payload

    def config_signature(self) -> str:
        raw = json.dumps(self.to_resolved_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _as_sweep_values(raw_val: Any, key_name: str) -> List[Any]:
    """Normalize a scalar, sweep array `[v1, v2]`, or explicit `{'sweep': [...]}` into a list."""
    if isinstance(raw_val, dict):
        if set(raw_val.keys()) != {"sweep"} or not isinstance(raw_val["sweep"], list):
            raise ValueError(
                f"Invalid mapping for '{key_name}': expected scalar, list, or {{'sweep': [...]}}."
            )
        vals = raw_val["sweep"]
    elif isinstance(raw_val, list):
        vals = raw_val
    else:
        return [raw_val]

    if len(vals) == 0:
        raise ValueError(f"Sweep list for '{key_name}' cannot be empty.")
    for item in vals:
        if isinstance(item, (list, dict)):
            raise ValueError(
                f"Sweep parameter '{key_name}' expects scalar elements, got nested {type(item).__name__}."
            )
    seen = []
    for item in vals:
        norm_item = item.strip().lower() if isinstance(item, str) else item
        if any((norm_item == s and type(norm_item) is type(s)) or norm_item == s for s in seen):
            raise ValueError(f"Duplicate sweep values in '{key_name}': {vals}.")
        seen.append(norm_item)
    return list(vals)


def _parse_ordinary_int_list(raw_val: Any, key_name: str) -> List[int]:
    if raw_val is None:
        return []
    if not isinstance(raw_val, list):
        raise ValueError(
            f"'{key_name}' must be an ordinary list of integers (e.g. [25, 50] or []), got {type(raw_val).__name__}."
        )
    out: List[int] = []
    for item in raw_val:
        if isinstance(item, (list, dict)) or not _is_int(item):
            raise ValueError(
                f"'{key_name}' is an ordinary list of round integers for a single run (not a sweep); invalid element {item!r}."
            )
        out.append(int(item))
    return sorted(set(out))


def _parse_execution_block(raw_exec: Any) -> Dict[str, Any]:
    if raw_exec is None:
        raw_exec = {}
    if not isinstance(raw_exec, dict):
        raise ValueError(f"'execution' must be a mapping, got {type(raw_exec).__name__}.")
    unknown = set(raw_exec.keys()) - set(DEFAULT_EXECUTION.keys())
    if unknown:
        raise ValueError(f"Unknown keys in 'execution': {sorted(unknown)}.")

    merged = copy.deepcopy(DEFAULT_EXECUTION)
    for k, v in raw_exec.items():
        if k in ORDINARY_LIST_EXEC_KEYS:
            merged[k] = _parse_ordinary_int_list(v, f"execution.{k}")
        else:
            if isinstance(v, (list, dict)):
                raise ValueError(
                    f"'execution.{k}' is a runtime setting, not an experiment sweep parameter."
                )
            merged[k] = v

    if not isinstance(merged["output_root"], str) or not merged["output_root"].strip():
        raise ValueError("'execution.output_root' must be a non-empty string.")
    dev = str(merged["device"]).strip().lower()
    if dev not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Unsupported execution.device '{merged['device']}'. Use 'auto', 'cpu', or 'cuda'.")
    merged["device"] = dev

    if not _is_int(merged["num_threads"]) or int(merged["num_threads"]) < 1:
        raise ValueError("'execution.num_threads' must be an integer >= 1.")
    if not _is_int(merged["eval_every"]) or int(merged["eval_every"]) < 1:
        raise ValueError("'execution.eval_every' must be an integer >= 1.")
    if not _is_int(merged["checkpoint_every"]) or int(merged["checkpoint_every"]) < 0:
        raise ValueError("'execution.checkpoint_every' must be an integer >= 0.")
    if not isinstance(merged["skip_completed"], bool):
        raise ValueError("'execution.skip_completed' must be a boolean.")
    if not isinstance(merged["auto_resume"], bool):
        raise ValueError("'execution.auto_resume' must be a boolean.")
    for r in merged["checkpoint_rounds"]:
        if r < 1:
            raise ValueError(f"'execution.checkpoint_rounds' entries must be >= 1, got {r}.")
    for r in merged["save_matrix_rounds"]:
        if r < 1:
            raise ValueError(f"'execution.save_matrix_rounds' entries must be >= 1, got {r}.")
    return merged


def _validate_method_block_values(block_name: str, combo: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(combo)
    if block_name == "pfedccg":
        for fk in ("alpha_base", "alpha_amp", "tau0", "tau_scale", "tol"):
            if not _is_num(out[fk]):
                raise ValueError(f"'pfedccg.{fk}' must be numeric, got {out[fk]!r}.")
            out[fk] = float(out[fk])
        for ik in ("max_iters", "proj_iters"):
            if not _is_int(out[ik]) or int(out[ik]) < 1:
                raise ValueError(f"'pfedccg.{ik}' must be an integer >= 1, got {out[ik]!r}.")
            out[ik] = int(out[ik])
        if out["alpha_base"] < 0.0 or out["alpha_amp"] < 0.0:
            raise ValueError("'pfedccg.alpha_base' and 'pfedccg.alpha_amp' must be >= 0.")
        if out["tau_scale"] <= 0.0 or out["tol"] <= 0.0:
            raise ValueError("'pfedccg.tau_scale' and 'pfedccg.tol' must be > 0.")
    elif block_name == "gcdc":
        if not _is_num(out["prior_epsilon"]) or float(out["prior_epsilon"]) <= 0.0:
            raise ValueError(f"'gcdc.prior_epsilon' must be > 0, got {out['prior_epsilon']!r}.")
        if not _is_num(out["prior_tau"]) or float(out["prior_tau"]) < 0.0:
            raise ValueError(f"'gcdc.prior_tau' must be >= 0, got {out['prior_tau']!r}.")
        out["prior_epsilon"] = float(out["prior_epsilon"])
        out["prior_tau"] = float(out["prior_tau"])
    elif block_name == "pfedgraph":
        if not _is_num(out["alpha"]) or float(out["alpha"]) <= 0.0:
            raise ValueError(f"'pfedgraph.alpha' must be > 0, got {out['alpha']!r}.")
        if not _is_num(out["lam"]) or float(out["lam"]) < 0.0:
            raise ValueError(f"'pfedgraph.lam' must be >= 0, got {out['lam']!r}.")
        out["alpha"] = float(out["alpha"])
        out["lam"] = float(out["lam"])
    elif block_name == "fedavg_ft":
        if not _is_int(out["ft_epochs"]) or int(out["ft_epochs"]) < 1:
            raise ValueError(f"'fedavg_ft.ft_epochs' must be an integer >= 1, got {out['ft_epochs']!r}.")
        out["ft_epochs"] = int(out["ft_epochs"])
    elif block_name == "fedprox_ft":
        if not _is_num(out["mu"]) or float(out["mu"]) < 0.0:
            raise ValueError(f"'fedprox_ft.mu' must be >= 0, got {out['mu']!r}.")
        if not _is_int(out["ft_epochs"]) or int(out["ft_epochs"]) < 1:
            raise ValueError(f"'fedprox_ft.ft_epochs' must be an integer >= 1, got {out['ft_epochs']!r}.")
        out["mu"] = float(out["mu"])
        out["ft_epochs"] = int(out["ft_epochs"])
    elif block_name == "fedamp":
        var = str(out["variant"]).strip().lower()
        if var not in ("standard", "heuristic"):
            raise ValueError(f"'fedamp.variant' must be 'standard' or 'heuristic', got {out['variant']!r}.")
        out["variant"] = var
        for pk in ("alpha_k", "sigma"):
            if not _is_num(out[pk]) or float(out[pk]) <= 0.0:
                raise ValueError(f"'fedamp.{pk}' must be > 0, got {out[pk]!r}.")
            out[pk] = float(out[pk])
        if not _is_num(out["lam"]) or float(out["lam"]) < 0.0:
            raise ValueError(f"'fedamp.lam' must be >= 0, got {out['lam']!r}.")
        out["lam"] = float(out["lam"])
        if not _is_num(out["self_weight"]) or not (0.0 <= float(out["self_weight"]) <= 1.0):
            raise ValueError(f"'fedamp.self_weight' must be in [0, 1], got {out['self_weight']!r}.")
        out["self_weight"] = float(out["self_weight"])
    elif block_name == "cfl":
        for fk in ("eps_1", "eps_2"):
            if not _is_num(out[fk]) or float(out[fk]) < 0.0:
                raise ValueError(f"'cfl.{fk}' must be >= 0, got {out[fk]!r}.")
            out[fk] = float(out[fk])
        if not _is_int(out["split_warmup_rounds"]) or int(out["split_warmup_rounds"]) < 0:
            raise ValueError(f"'cfl.split_warmup_rounds' must be >= 0, got {out['split_warmup_rounds']!r}.")
        out["split_warmup_rounds"] = int(out["split_warmup_rounds"])
    elif block_name == "fedcollab":
        if not _is_num(out["c_gen"]) or float(out["c_gen"]) < 0.0:
            raise ValueError(f"'fedcollab.c_gen' must be >= 0, got {out['c_gen']!r}.")
        out["c_gen"] = float(out["c_gen"])
        dt = str(out["disc_type"]).strip().upper()
        if dt not in ("C", "H"):
            raise ValueError(f"'fedcollab.disc_type' must be 'C' or 'H', got {out['disc_type']!r}.")
        out["disc_type"] = dt
        dm = str(out["disc_model"]).strip().lower()
        if dm not in ("mlp", "linear"):
            raise ValueError(f"'fedcollab.disc_model' must be 'mlp' or 'linear', got {out['disc_model']!r}.")
        out["disc_model"] = dm
        if not _is_int(out["disc_rounds"]) or int(out["disc_rounds"]) < 0:
            raise ValueError(f"'fedcollab.disc_rounds' must be an integer >= 0, got {out['disc_rounds']!r}.")
        out["disc_rounds"] = int(out["disc_rounds"])
        for ik in ("disc_iters", "disc_batch_size", "eval_rounds", "solver_restarts"):
            if not _is_int(out[ik]) or int(out[ik]) < 1:
                raise ValueError(f"'fedcollab.{ik}' must be an integer >= 1, got {out[ik]!r}.")
            out[ik] = int(out[ik])
        if not _is_int(out["early_stop"]) or int(out["early_stop"]) < 0:
            raise ValueError(f"'fedcollab.early_stop' must be an integer >= 0, got {out['early_stop']!r}.")
        out["early_stop"] = int(out["early_stop"])
        if not _is_num(out["disc_lr"]) or float(out["disc_lr"]) <= 0.0:
            raise ValueError(f"'fedcollab.disc_lr' must be > 0, got {out['disc_lr']!r}.")
        out["disc_lr"] = float(out["disc_lr"])
        if not isinstance(out["use_valid"], bool):
            raise ValueError(f"'fedcollab.use_valid' must be a boolean, got {out['use_valid']!r}.")
    elif block_name == "graphrx":
        if not _is_num(out["hyper_c"]) or float(out["hyper_c"]) < 0.0:
            raise ValueError(f"'graphrx.hyper_c' must be >= 0, got {out['hyper_c']!r}.")
        out["hyper_c"] = float(out["hyper_c"])
        dm = str(out["dist_metric"]).strip().lower()
        if dm not in ("l2", "cosine", "l1"):
            raise ValueError(f"'graphrx.dist_metric' must be 'l2', 'cosine', or 'l1', got {out['dist_metric']!r}.")
        out["dist_metric"] = dm
        if not isinstance(out["directed_graph"], bool):
            raise ValueError(f"'graphrx.directed_graph' must be a boolean, got {out['directed_graph']!r}.")
    elif block_name == "fedgwc":
        if not _is_num(out["interaction_alpha"]) or not (0.0 < float(out["interaction_alpha"]) < 1.0):
            raise ValueError(f"'fedgwc.interaction_alpha' must be strictly in (0, 1), got {out['interaction_alpha']!r}.")
        out["interaction_alpha"] = float(out["interaction_alpha"])
        for fk in ("rbf_beta", "epsilon"):
            if not _is_num(out[fk]) or float(out[fk]) <= 0.0:
                raise ValueError(f"'fedgwc.{fk}' must be > 0, got {out[fk]!r}.")
            out[fk] = float(out[fk])
        if not _is_int(out["max_clusters"]) or int(out["max_clusters"]) < 2:
            raise ValueError(f"'fedgwc.max_clusters' must be an integer >= 2, got {out['max_clusters']!r}.")
        out["max_clusters"] = int(out["max_clusters"])
        if not _is_int(out["min_cluster_size"]) or int(out["min_cluster_size"]) < 1:
            raise ValueError(f"'fedgwc.min_cluster_size' must be an integer >= 1, got {out['min_cluster_size']!r}.")
        out["min_cluster_size"] = int(out["min_cluster_size"])
        agg = str(out["aggregation"]).strip().lower()
        if agg not in ("fedavg", "gaussian_weighted"):
            raise ValueError(f"'fedgwc.aggregation' must be 'fedavg' or 'gaussian_weighted', got {out['aggregation']!r}.")
        out["aggregation"] = agg
    elif block_name == "cflgp":
        if not _is_int(out["num_clusters"]) or int(out["num_clusters"]) < 2:
            raise ValueError(f"'cflgp.num_clusters' must be an integer >= 2, got {out['num_clusters']!r}.")
        out["num_clusters"] = int(out["num_clusters"])
        for ik, min_v in (("clustering_period", 1), ("clustering_stop_round", 0), ("compression_ratio", 1), ("warmup_rounds", 0), ("max_clusters", 2)):
            if not _is_int(out[ik]) or int(out[ik]) < min_v:
                raise ValueError(f"'cflgp.{ik}' must be an integer >= {min_v}, got {out[ik]!r}.")
            out[ik] = int(out[ik])
        for bk in ("last_layer_only", "unknown_k"):
            if not isinstance(out[bk], bool):
                raise ValueError(f"'cflgp.{bk}' must be a boolean, got {out[bk]!r}.")
    elif block_name == "pfedcs":
        if not _is_num(out["lam"]) or not (0.0 <= float(out["lam"]) <= 1.0):
            raise ValueError(f"'pfedcs.lam' must be in [0, 1], got {out['lam']!r}.")
        out["lam"] = float(out["lam"])
        if not _is_num(out["kl_weight"]) or float(out["kl_weight"]) < 0.0:
            raise ValueError(f"'pfedcs.kl_weight' must be >= 0, got {out['kl_weight']!r}.")
        out["kl_weight"] = float(out["kl_weight"])
        if not _is_int(out["ft_epochs"]) or int(out["ft_epochs"]) < 0:
            raise ValueError(f"'pfedcs.ft_epochs' must be an integer >= 0, got {out['ft_epochs']!r}.")
        out["ft_epochs"] = int(out["ft_epochs"])
    elif block_name == "fedaghn":
        if not _is_num(out["hn_lr"]) or float(out["hn_lr"]) <= 0.0:
            raise ValueError(f"'fedaghn.hn_lr' must be > 0, got {out['hn_lr']!r}.")
        out["hn_lr"] = float(out["hn_lr"])
        for fk in ("beta_init", "gamma_init", "gamma_threshold"):
            if not _is_num(out[fk]):
                raise ValueError(f"'fedaghn.{fk}' must be numeric, got {out[fk]!r}.")
            out[fk] = float(out[fk])
        if out["gamma_threshold"] < 0.0 or out["gamma_init"] < 0.0:
            raise ValueError("'fedaghn.gamma_init' and 'fedaghn.gamma_threshold' must be >= 0.")
    elif block_name == "fedpac":
        if not _is_num(out["lam"]) or float(out["lam"]) < 0.0:
            raise ValueError(f"'fedpac.lam' must be >= 0, got {out['lam']!r}.")
        out["lam"] = float(out["lam"])
        if not _is_int(out["head_epochs"]) or int(out["head_epochs"]) < 1:
            raise ValueError(f"'fedpac.head_epochs' must be an integer >= 1, got {out['head_epochs']!r}.")
        out["head_epochs"] = int(out["head_epochs"])
        if not _is_num(out["head_lr"]) or float(out["head_lr"]) <= 0.0:
            raise ValueError(f"'fedpac.head_lr' must be > 0, got {out['head_lr']!r}.")
        out["head_lr"] = float(out["head_lr"])
    return out


def _validate_base_values(method: str, raw_base: Dict[str, Any], exec_cfg: Dict[str, Any]) -> Dict[str, Any]:
    b = dict(raw_base)
    ds_name = str(b["dataset"]).strip().lower()
    if ds_name not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset '{b['dataset']}'. Supported: {sorted(DATASET_SPECS.keys())}.")
    b["dataset"] = ds_name
    ds_spec = get_dataset_spec(ds_name)

    if not isinstance(b["data_root"], str) or not b["data_root"].strip():
        raise ValueError("'data_root' must be a non-empty path string.")

    part = str(b["partition"]).strip().lower()
    if part not in SUPPORTED_PARTITIONS:
        raise ValueError(f"Unsupported partition '{b['partition']}'. Supported: {list(SUPPORTED_PARTITIONS)}.")
    b["partition"] = part

    if not _is_num(b["beta"]):
        raise ValueError(f"'beta' must be numeric, got {b['beta']!r}.")
    b["beta"] = float(b["beta"])
    if part in ("capped_dirichlet", "dirichlet") and b["beta"] <= 0.0:
        raise ValueError(f"'beta' must be > 0 for partition='{part}', got {b['beta']}.")

    if not _is_num(b["train_val_ratio"]) or not (0.0 < float(b["train_val_ratio"]) <= 1.0):
        raise ValueError(f"'train_val_ratio' must be in (0, 1], got {b['train_val_ratio']!r}.")
    b["train_val_ratio"] = float(b["train_val_ratio"])

    model_name = str(b["model"]).strip().lower()
    validate_model_compatibility(model_name, int(ds_spec["input_channels"]))
    b["model"] = model_name

    for ik, min_v in (("num_users", 2), ("comm_rounds", 1), ("local_epochs", 1), ("batch_size", 1)):
        if not _is_int(b[ik]) or int(b[ik]) < min_v:
            raise ValueError(f"'{ik}' must be an integer >= {min_v}, got {b[ik]!r}.")
        b[ik] = int(b[ik])

    if not _is_int(b["seed"]):
        raise ValueError(f"'seed' must be an integer, got {b['seed']!r}.")
    b["seed"] = int(b["seed"])

    if not _is_num(b["frac"]) or not (0.0 < float(b["frac"]) <= 1.0):
        raise ValueError(f"'frac' must be in (0, 1], got {b['frac']!r}.")
    b["frac"] = float(b["frac"])
    if method in FULL_PARTICIPATION_METHODS and abs(b["frac"] - 1.0) > 1e-12:
        raise ValueError(
            f"Method '{method}' requires full client participation (frac=1.0), got frac={b['frac']}."
        )
    if int(b["num_users"] * b["frac"]) < 1:
        raise ValueError(f"Active client count int(num_users * frac) must be >= 1 (N={b['num_users']}, frac={b['frac']}).")

    opt = str(b["optimizer"]).strip().lower()
    if opt not in ("sgd", "adam"):
        raise ValueError(f"Unsupported optimizer '{b['optimizer']}'. Supported: ['sgd', 'adam'].")
    b["optimizer"] = opt

    if not _is_num(b["lr"]) or float(b["lr"]) <= 0.0:
        raise ValueError(f"'lr' must be > 0, got {b['lr']!r}.")
    b["lr"] = float(b["lr"])
    if not _is_num(b["momentum"]) or not (0.0 <= float(b["momentum"]) < 1.0):
        raise ValueError(f"'momentum' must be in [0, 1), got {b['momentum']!r}.")
    b["momentum"] = float(b["momentum"])
    if not _is_num(b["weight_decay"]) or float(b["weight_decay"]) < 0.0:
        raise ValueError(f"'weight_decay' must be >= 0, got {b['weight_decay']!r}.")
    b["weight_decay"] = float(b["weight_decay"])

    for ck_r in exec_cfg["checkpoint_rounds"]:
        if ck_r > b["comm_rounds"]:
            raise ValueError(
                f"execution.checkpoint_rounds contains round {ck_r} > comm_rounds={b['comm_rounds']}."
            )
    return b

def build_setting_id(base: Dict[str, Any]) -> str:
    part = base["partition"]
    if part == "capped_dirichlet":
        ptag = f"cdir{base['beta']:g}"
    elif part == "dirichlet":
        ptag = f"dir{base['beta']:g}"
    else:
        ptag = "iid"

    parts = [
        str(base["dataset"]),
        str(base["model"]),
        f"n{base['num_users']}",
        ptag,
        f"r{base['comm_rounds']}",
        f"ep{base['local_epochs']}",
        f"bs{base['batch_size']}",
        str(base["optimizer"]),
        f"lr{base['lr']:g}",
        f"wd{base['weight_decay']:g}",
    ]
    if base["optimizer"] == "sgd" and abs(float(base["momentum"]) - 0.9) > 1e-12:
        parts.append(f"mom{base['momentum']:g}")
    if abs(float(base["frac"]) - 1.0) > 1e-12:
        parts.append(f"fr{base['frac']:g}")
    if abs(float(base["train_val_ratio"]) - 0.8) > 1e-12:
        parts.append(f"tvr{base['train_val_ratio']:g}")
    parts.append(f"s{base['seed']}")
    return "_".join(parts)


def build_method_id(method: str, method_params: Dict[str, Dict[str, Any]]) -> str:
    tags = [method]
    abbrev = {
        "alpha_base": "ab", "alpha_amp": "aa", "tau0": "t0", "tau_scale": "ts",
        "max_iters": "mi", "proj_iters": "pi", "tol": "tol",
        "prior_epsilon": "eps", "prior_tau": "tau",
        "alpha": "a", "lam": "lam", "ft_epochs": "ft", "mu": "mu",
        "variant": "var", "alpha_k": "ak", "sigma": "sig", "self_weight": "sw",
        "eps_1": "e1", "eps_2": "e2", "split_warmup_rounds": "swr",
        "c_gen": "cg", "disc_type": "dt", "disc_model": "dm", "disc_rounds": "dr",
        "hyper_c": "hc", "dist_metric": "dm", "directed_graph": "dir",
        "interaction_alpha": "ia", "rbf_beta": "rb", "epsilon": "eps", "max_clusters": "mc",
        "num_clusters": "nc", "clustering_period": "cp", "last_layer_only": "llo",
        "kl_weight": "kl", "hn_lr": "hlr", "head_epochs": "hep", "head_lr": "hlr",
    }
    for blk in METHOD_RELEVANT_BLOCKS[method]:
        defaults = DEFAULT_METHOD_BLOCKS[blk]
        cur = method_params.get(blk, {})
        for k, def_v in defaults.items():
            v = cur[k]
            is_flt = isinstance(def_v, float) and not isinstance(def_v, bool)
            changed = (abs(float(v) - float(def_v)) > 1e-13) if is_flt else (v != def_v)
            if changed:
                short_k = abbrev.get(k, k)
                if isinstance(v, bool):
                    tags.append(f"{short_k}{int(v)}")
                elif isinstance(v, float):
                    tags.append(f"{short_k}{v:g}")
                else:
                    tags.append(f"{short_k}{v}")
    return "_".join(tags)


def _expand_block_combos(block_name: str, raw_blk: Any) -> List[Dict[str, Any]]:
    defaults = DEFAULT_METHOD_BLOCKS[block_name]
    if raw_blk is None:
        raw_blk = {}
    if not isinstance(raw_blk, dict):
        raise ValueError(f"Method block '{block_name}' must be a mapping, got {type(raw_blk).__name__}.")
    unknown = set(raw_blk.keys()) - set(defaults.keys())
    if unknown:
        raise ValueError(f"Unknown keys in '{block_name}': {sorted(unknown)}.")

    keys = list(defaults.keys())
    value_lists = [
        _as_sweep_values(raw_blk.get(k, defaults[k]), f"{block_name}.{k}")
        for k in keys
    ]
    combos: List[Dict[str, Any]] = []
    for prod in itertools.product(*value_lists):
        combo = dict(zip(keys, prod))
        combos.append(_validate_method_block_values(block_name, combo))
    return combos


def expand_config_dict(raw_cfg: Dict[str, Any]) -> List[RunSpec]:
    """Validate a raw YAML dictionary and expand method-scoped sweeps into `RunSpec`s."""
    if not isinstance(raw_cfg, dict):
        raise ValueError("Top-level configuration must be a YAML mapping.")
    unknown_top = set(raw_cfg.keys()) - ALLOWED_TOP_KEYS
    if unknown_top:
        raise ValueError(f"Unknown top-level config keys: {sorted(unknown_top)}.")

    exec_cfg = _parse_execution_block(raw_cfg.get("execution"))

    for ns_k in NON_SWEEP_BASE_KEYS:
        if isinstance(raw_cfg.get(ns_k), (list, dict)):
            raise ValueError(f"'{ns_k}' is a path setting, not a sweep parameter.")
    data_root = str(raw_cfg.get("data_root", DEFAULT_BASE_PARAMS["data_root"]))

    raw_methods = _as_sweep_values(raw_cfg.get("method", DEFAULT_BASE_PARAMS["method"]), "method")
    methods: List[str] = []
    for m in raw_methods:
        m_str = str(m).strip().lower()
        if m_str not in SUPPORTED_METHODS:
            raise ValueError(f"Unsupported method '{m}'. Supported: {list(SUPPORTED_METHODS)}.")
        methods.append(m_str)

    # Validate all method blocks up front even if a block is unused by the active method list
    expanded_blocks: Dict[str, List[Dict[str, Any]]] = {
        blk_name: _expand_block_combos(blk_name, raw_cfg.get(blk_name))
        for blk_name in DEFAULT_METHOD_BLOCKS
    }

    base_value_lists: Dict[str, List[Any]] = {
        k: _as_sweep_values(raw_cfg.get(k, DEFAULT_BASE_PARAMS[k]), k)
        for k in SWEEPABLE_BASE_KEYS
    }
    norm_parts = [str(p).strip().lower() for p in base_value_lists["partition"]]
    if "iid" in norm_parts and len(base_value_lists["beta"]) > 1:
        raise ValueError("Cannot sweep multiple 'beta' values when partition includes 'iid'.")
    norm_opts = [str(o).strip().lower() for o in base_value_lists["optimizer"]]
    if "adam" in norm_opts and len(base_value_lists["momentum"]) > 1:
        raise ValueError("Cannot sweep multiple 'momentum' values when optimizer includes 'adam'.")

    base_keys = list(SWEEPABLE_BASE_KEYS)
    runs: List[RunSpec] = []
    for base_prod in itertools.product(*(base_value_lists[k] for k in base_keys)):
        raw_base = {"data_root": data_root, **dict(zip(base_keys, base_prod))}
        for m in methods:
            valid_base = _validate_base_values(m, raw_base, exec_cfg)
            setting_id = build_setting_id(valid_base)
            rel_blks = METHOD_RELEVANT_BLOCKS[m]
            if not rel_blks:
                runs.append(RunSpec(
                    method=m,
                    base=valid_base,
                    method_params={},
                    execution=copy.deepcopy(exec_cfg),
                    setting_id=setting_id,
                    method_id=build_method_id(m, {}),
                ))
            else:
                for blk_prod in itertools.product(*(expanded_blocks[bname] for bname in rel_blks)):
                    m_params = {
                        bname: copy.deepcopy(bval)
                        for bname, bval in zip(rel_blks, blk_prod)
                    }
                    if m == "cflgp" and int(m_params["cflgp"]["num_clusters"]) > int(valid_base["num_users"]):
                        raise ValueError(
                            f"cflgp.num_clusters ({m_params['cflgp']['num_clusters']}) cannot exceed num_users ({valid_base['num_users']})."
                        )
                    runs.append(RunSpec(
                        method=m,
                        base=valid_base,
                        method_params=m_params,
                        execution=copy.deepcopy(exec_cfg),
                        setting_id=setting_id,
                        method_id=build_method_id(m, m_params),
                    ))
    return runs


def load_and_expand_config(config_path: str) -> List[RunSpec]:
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if raw is None:
        raw = {}
    return expand_config_dict(raw)


def build_execution_plan(runs: Sequence[RunSpec]) -> List[Dict[str, Any]]:
    """Group coupled GCDC & Balanced+Prior runs so training is never duplicated."""
    plan: List[Dict[str, Any]] = []
    gcdc_groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
    first_gcdc_for_setting: Dict[str, Dict[str, Any]] = {}
    pending_bal_prior: Dict[str, List[RunSpec]] = {}

    for r in runs:
        if r.method in ("gcdc_js", "gcdc_js_prior_corrected"):
            pf_json = json.dumps(r.method_params["pfedccg"], sort_keys=True)
            gkey = (r.setting_id, pf_json)
            if gkey not in gcdc_groups:
                grp = {
                    "kind": "gcdc_family",
                    "setting_id": r.setting_id,
                    "base": r.base,
                    "pfedccg": copy.deepcopy(r.method_params["pfedccg"]),
                    "execution": r.execution,
                    "runs": [],
                }
                gcdc_groups[gkey] = grp
                if r.setting_id not in first_gcdc_for_setting:
                    first_gcdc_for_setting[r.setting_id] = grp
                plan.append(grp)
            gcdc_groups[gkey]["runs"].append(r)
        elif r.method == "balanced_plus_local_prior":
            pending_bal_prior.setdefault(r.setting_id, []).append(r)
        else:
            plan.append({
                "kind": "single",
                "setting_id": r.setting_id,
                "base": r.base,
                "pfedccg": r.method_params.get("pfedccg"),
                "execution": r.execution,
                "runs": [r],
            })

    for sid, bal_runs in pending_bal_prior.items():
        if sid in first_gcdc_for_setting:
            first_gcdc_for_setting[sid]["runs"].extend(bal_runs)
        else:
            r0 = bal_runs[0]
            plan.append({
                "kind": "balanced_prior_family",
                "setting_id": sid,
                "base": r0.base,
                "pfedccg": None,
                "execution": r0.execution,
                "runs": list(bal_runs),
            })
    return plan



