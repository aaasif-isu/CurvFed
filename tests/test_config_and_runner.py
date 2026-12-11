"""Unit and CPU smoke tests for config validation, sweep rules, checkpoint/resume, and GCDC deduplication."""

import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import pytest
import yaml

import src.training.runner as runner_mod
from src.methods.fedrod import train_client_fedrod_epochs as real_train_fedrod
from src.training.config import build_execution_plan, expand_config_dict
from src.training.runner import execute_config_file, execute_runs


def _fake_load_raw_dataset(dataset_name: str, data_root: str = "data", download: bool = True):
    from src.data.datasets import get_dataset_spec, get_dataset_transforms

    spec = get_dataset_spec(dataset_name)
    c = int(spec["input_channels"])
    n_cls = int(spec["num_classes"])
    rng = np.random.default_rng(123)
    if c == 3:
        tr_x = rng.integers(0, 256, size=(160, 32, 32, 3), dtype=np.uint8)
        te_x = rng.integers(0, 256, size=(48, 32, 32, 3), dtype=np.uint8)
    else:
        tr_x = rng.integers(0, 256, size=(160, 28, 28), dtype=np.uint8)
        te_x = rng.integers(0, 256, size=(48, 28, 28), dtype=np.uint8)
    tr_y = np.tile(np.arange(n_cls, dtype=np.int64), (160 + n_cls - 1) // n_cls)[:160]
    te_y = np.tile(np.arange(n_cls, dtype=np.int64), (48 + n_cls - 1) // n_cls)[:48]
    tf_tr, tf_te = get_dataset_transforms(dataset_name)
    return tr_x, tr_y, te_x, te_y, tf_tr, tf_te


def test_method_scoped_sweeps_and_ordinary_lists():
    cfg = {
        "method": ["fedavg", "fedrod", "pfedccg_js", "gcdc_js", "gcdc_js_prior_corrected"],
        "dataset": "cifar10",
        "model": "smallcnn",
        "num_users": 4,
        "comm_rounds": 4,
        "local_epochs": 1,
        "seed": [42, 43],
        "pfedccg": {"tau0": [15.0, 25.0]},
        "gcdc": {"prior_epsilon": [0.05, 0.1], "prior_tau": [0.5, 1.0]},
        "pfedgraph": {"alpha": [0.4, 0.8]},  # unused by listed methods -> 0 extra runs
        "execution": {
            "checkpoint_every": 0,
            "checkpoint_rounds": [2, 4],     # ordinary list -> NOT a sweep!
            "save_matrix_rounds": [1, 4],    # ordinary list -> NOT a sweep!
        },
    }
    runs = expand_config_dict(cfg)
    counts = {}
    for r in runs:
        counts[r.method] = counts.get(r.method, 0) + 1
        assert r.execution["checkpoint_rounds"] == [2, 4]
        if r.method in ("fedavg", "fedrod"):
            assert r.method_params == {}

    # Per seed (2 seeds): fedavg=1, fedrod=1, pfedccg_js=2, gcdc_js=2, gcdc_js_prior_corrected=2*4=8
    assert counts == {
        "fedavg": 2,
        "fedrod": 2,
        "pfedccg_js": 4,
        "gcdc_js": 4,
        "gcdc_js_prior_corrected": 16,
    }
    # Execution plan groups gcdc_js + 4 gcdc_js_prior_corrected per (seed, tau0) -> only 4 GCDC training groups!
    plan = build_execution_plan(runs)
    gcdc_groups = [g for g in plan if g["kind"] == "gcdc_family"]
    assert len(gcdc_groups) == 4
    assert all(len(g["runs"]) == 5 for g in gcdc_groups)


def test_strict_validation_rejects_unsupported_configurations():
    # 1. resnet10_gn on 1-channel MNIST
    with pytest.raises(ValueError, match="requires 3-channel"):
        expand_config_dict({"method": "fedavg", "dataset": "mnist", "model": "resnet10_gn"})
    # 2. Partial participation on graph / decoupled-head method
    with pytest.raises(ValueError, match="requires full client participation"):
        expand_config_dict({"method": "gcdc_js_prior_corrected", "frac": 0.5})
    # 3. Sweeping runtime execution scalar
    with pytest.raises(ValueError, match="runtime setting"):
        expand_config_dict({"method": "fedavg", "execution": {"checkpoint_every": [1, 2]}})
    # 4. Sweeping beta under IID partition
    with pytest.raises(ValueError, match="Cannot sweep multiple 'beta'"):
        expand_config_dict({"method": "fedavg", "partition": "iid", "beta": [0.1, 0.5]})
    # 5. Milestone checkpoint round exceeding comm_rounds
    with pytest.raises(ValueError, match="checkpoint_rounds"):
        expand_config_dict({"method": "fedavg", "comm_rounds": 3, "execution": {"checkpoint_rounds": [5]}})
    # 6. Unknown top-level key
    with pytest.raises(ValueError, match="Unknown top-level"):
        expand_config_dict({"method": "fedavg", "unknown_knob": 123})


def test_zero_duplicate_gcdc_training_and_posthoc_checkpoint_reuse(tmp_path):
    call_counter = {"n": 0}

    def counting_train_fedrod(*args, **kwargs):
        call_counter["n"] += 1
        return real_train_fedrod(*args, **kwargs)

    out_root = str(tmp_path / "runs")
    cfg = {
        "method": ["fedrod", "gcdc_js", "gcdc_js_prior_corrected", "balanced_plus_local_prior"],
        "dataset": "cifar10",
        "model": "smallcnn",
        "num_users": 4,
        "beta": 0.5,
        "comm_rounds": 2,
        "local_epochs": 1,
        "batch_size": 16,
        "seed": 42,
        "gcdc": {"prior_epsilon": [0.05, 0.1], "prior_tau": 1.0},
        "execution": {
            "output_root": out_root,
            "device": "cpu",
            "num_threads": 1,
            "eval_every": 1,
            "checkpoint_every": 0,
            "checkpoint_rounds": [1, 2],
        },
    }

    with patch.object(runner_mod, "load_raw_dataset", _fake_load_raw_dataset), patch.object(
        runner_mod, "train_client_fedrod_epochs", counting_train_fedrod
    ):
        res = execute_runs(expand_config_dict(cfg))

    assert len(res) == 6
    assert call_counter["n"] == 2 * 2 * 4

    by_dir = {os.path.basename(r["output_dir"]): r["output_dir"] for r in res}
    df_fedrod = pd.read_csv(os.path.join(by_dir["fedrod"], "round_metrics.csv"))
    df_gcdc = pd.read_csv(os.path.join(by_dir["gcdc_js"], "round_metrics.csv"))
    assert np.isclose(df_fedrod.loc[0, "pre_agg_pers_mean"], df_gcdc.loc[0, "pre_agg_pers_mean"], atol=1e-12)

    # New prior_tau=0.5 reuses saved gcdc_js checkpoints with 0 training calls
    call_counter["n"] = 0
    cfg_posthoc = {
        **cfg,
        "method": "gcdc_js_prior_corrected",
        "gcdc": {"prior_epsilon": 0.1, "prior_tau": 0.5},
    }
    with patch.object(runner_mod, "load_raw_dataset", _fake_load_raw_dataset), patch.object(
        runner_mod, "train_client_fedrod_epochs", counting_train_fedrod
    ):
        res_ph = execute_runs(expand_config_dict(cfg_posthoc))
    assert len(res_ph) == 1
    assert res_ph[0]["status"] == "completed_posthoc"
    assert call_counter["n"] == 0

    # Verify post-hoc metrics match live co-training metrics identically
    cfg_live_check = {
        **cfg,
        "method": "gcdc_js_prior_corrected",
        "gcdc": {"prior_epsilon": 0.1, "prior_tau": 0.5},
        "execution": {**cfg["execution"], "output_root": str(tmp_path / "live_check")},
    }
    with patch.object(runner_mod, "load_raw_dataset", _fake_load_raw_dataset):
        res_live = execute_runs(expand_config_dict(cfg_live_check))
    df_ph = pd.read_csv(os.path.join(res_ph[0]["output_dir"], "round_metrics.csv"))
    df_lv = pd.read_csv(os.path.join(res_live[0]["output_dir"], "round_metrics.csv"))
    for col in ("pre_agg_pers_mean", "post_agg_pers_mean", "post_agg_err_abs_mean", "official_best_pers_mean"):
        assert np.allclose(df_ph[col].to_numpy(), df_lv[col].to_numpy(), atol=1e-12)

def test_checkpoint_frequency_resume_skip_and_non_overwrite(tmp_path):
    import shutil

    out_no_ckpt = str(tmp_path / "no_ckpt")
    cfg_base = {
        "method": "pfedccg_js",
        "dataset": "mnist",
        "model": "smallcnn",
        "num_users": 3,
        "beta": 0.5,
        "comm_rounds": 2,
        "local_epochs": 1,
        "batch_size": 16,
        "seed": 11,
        "pfedccg": {"max_iters": 200},
        "execution": {
            "output_root": out_no_ckpt,
            "device": "cpu",
            "num_threads": 1,
            "checkpoint_every": 0,
            "checkpoint_rounds": [],
            "skip_completed": True,
            "auto_resume": True,
        },
    }
    with patch.object(runner_mod, "load_raw_dataset", _fake_load_raw_dataset):
        r_full = execute_runs(expand_config_dict(cfg_base))[0]
        assert not os.path.exists(os.path.join(r_full["output_dir"], "checkpoints"))

        r_skip = execute_runs(expand_config_dict(cfg_base))[0]
        assert r_skip["status"] == "skipped"

        cfg_noskip = {
            **cfg_base,
            "execution": {**cfg_base["execution"], "skip_completed": False},
        }
        r_dup = execute_runs(expand_config_dict(cfg_noskip))[0]
        assert r_dup["status"] == "completed"
        assert r_dup["output_dir"] != r_full["output_dir"]
        assert os.path.isfile(os.path.join(r_full["output_dir"], "COMPLETED"))
        assert os.path.isfile(os.path.join(r_dup["output_dir"], "COMPLETED"))

    # Bit-for-bit stop-at-round-1 + auto-resume-to-round-2 parity
    out_res = str(tmp_path / "resume_check")
    cfg_r1 = {
        **cfg_base,
        "comm_rounds": 1,
        "execution": {**cfg_base["execution"], "output_root": out_res, "checkpoint_every": 1},
    }
    with patch.object(runner_mod, "load_raw_dataset", _fake_load_raw_dataset):
        r1 = execute_runs(expand_config_dict(cfg_r1))[0]
        cfg_r2 = {
            **cfg_base,
            "comm_rounds": 2,
            "execution": {**cfg_base["execution"], "output_root": out_res, "checkpoint_every": 1},
        }
        spec_r2 = expand_config_dict(cfg_r2)[0]
        os.makedirs(os.path.join(spec_r2.canonical_output_dir, "checkpoints"), exist_ok=True)
        with open(os.path.join(spec_r2.canonical_output_dir, "resolved_config.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(spec_r2.to_resolved_dict(), f, sort_keys=False)
        shutil.copy2(
            os.path.join(r1["output_dir"], "checkpoints", "latest.pt"),
            os.path.join(spec_r2.canonical_output_dir, "checkpoints", "latest.pt"),
        )
        r2 = execute_runs([spec_r2])[0]

    df_full = pd.read_csv(os.path.join(r_full["output_dir"], "round_metrics.csv"))
    df_resumed = pd.read_csv(os.path.join(r2["output_dir"], "round_metrics.csv"))
    for col in ("pre_agg_pers_mean", "post_agg_pers_mean", "post_agg_global_acc", "official_best_pers_mean", "cum_comm_mb"):
        assert np.allclose(df_full[col].to_numpy(), df_resumed[col].to_numpy(), atol=1e-12)


def test_all_remaining_published_baselines_and_yaml_entrypoint_cpu_smoke(tmp_path):
    yaml_path = tmp_path / "smoke.yaml"
    cfg = {
        "method": ["local_only", "fedavg", "fedavg_ft", "fedrep", "pfedgraph", "pfedccg_cos", "balanced_plus_local_prior"],
        "dataset": "fashion_mnist",
        "partition": "dirichlet",
        "beta": 0.5,
        "model": "smallcnn",
        "num_users": 3,
        "comm_rounds": 2,
        "local_epochs": 1,
        "batch_size": 16,
        "seed": 7,
        "pfedccg": {"max_iters": 150},
        "execution": {
            "output_root": str(tmp_path / "baseline_runs"),
            "device": "cpu",
            "num_threads": 1,
            "checkpoint_every": 0,
            "checkpoint_rounds": [],
        },
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    preview = execute_config_file(str(yaml_path), dry_run=True)
    assert len(preview) == 7

    with patch.object(runner_mod, "load_raw_dataset", _fake_load_raw_dataset):
        res = execute_config_file(str(yaml_path), dry_run=False)
    assert len(res) == 7
    assert all(r["status"] == "completed" for r in res)
    for r in res:
        assert os.path.isfile(os.path.join(r["output_dir"], "COMPLETED"))
        assert os.path.isfile(os.path.join(r["output_dir"], "summary.json"))
        assert os.path.isfile(os.path.join(r["output_dir"], "round_metrics.csv"))


def test_all_10_new_baselines_cpu_smoke_and_stateful_resume(tmp_path):
    import json
    import shutil

    yaml_path = tmp_path / "new_baselines.yaml"
    new_methods = [
        "fedprox_ft", "fedamp", "cfl", "fedcollab", "graphrx",
        "fedgwc", "cflgp", "pfedcs", "fedaghn", "fedpac",
    ]
    cfg = {
        "method": new_methods,
        "dataset": "cifar10",
        "partition": "dirichlet",
        "beta": 0.5,
        "model": "smallcnn",
        "num_users": 4,
        "comm_rounds": 2,
        "local_epochs": 1,
        "batch_size": 16,
        "seed": 19,
        "fedcollab": {"disc_rounds": 4, "eval_rounds": 2, "solver_restarts": 5},
        "cflgp": {"num_clusters": 2, "clustering_period": 1},
        "cfl": {"split_warmup_rounds": 0, "eps_1": 100.0, "eps_2": 0.0},
        "execution": {
            "output_root": str(tmp_path / "new_runs"),
            "device": "cpu",
            "num_threads": 1,
            "checkpoint_every": 0,
            "checkpoint_rounds": [],
        },
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    preview = execute_config_file(str(yaml_path), dry_run=True)
    assert len(preview) == 10

    with patch.object(runner_mod, "load_raw_dataset", _fake_load_raw_dataset):
        res = execute_config_file(str(yaml_path), dry_run=False)
    assert len(res) == 10
    assert all(r["status"] == "completed" for r in res)

    by_method = {r["summary"]["method"]: r for r in res}
    # Verify FedCollab explicitly recorded preprocessing communication & timing in summary.json and cum_comm_mb
    fc_sum_path = os.path.join(by_method["fedcollab"]["output_dir"], "summary.json")
    with open(fc_sum_path, "r", encoding="utf-8") as f:
        fc_sum = json.load(f)
    assert fc_sum["preproc_disc_rounds_total"] > 0
    assert fc_sum["preproc_comm_mb"] > 0.0
    assert fc_sum["cum_comm_mb"] > fc_sum["preproc_comm_mb"]

    # Verify HeurFedAMP variant also runs cleanly via method-scoped sweep
    cfg_heur = {
        **cfg,
        "method": "fedamp",
        "fedamp": {"variant": "heuristic"},
        "execution": {**cfg["execution"], "output_root": str(tmp_path / "heur_runs")},
    }
    with patch.object(runner_mod, "load_raw_dataset", _fake_load_raw_dataset):
        res_h = execute_runs(expand_config_dict(cfg_heur))
    assert len(res_h) == 1 and res_h[0]["status"] == "completed"

    # Bit-for-bit checkpoint/resume parity for stateful hypernetwork baseline (fedaghn)
    ag_full_df = pd.read_csv(os.path.join(by_method["fedaghn"]["output_dir"], "round_metrics.csv"))
    out_ag_res = str(tmp_path / "aghn_resume")
    cfg_ag_1 = {
        **cfg,
        "method": "fedaghn",
        "comm_rounds": 1,
        "execution": {**cfg["execution"], "output_root": out_ag_res, "checkpoint_every": 1},
    }
    cfg_ag_2 = {
        **cfg,
        "method": "fedaghn",
        "comm_rounds": 2,
        "execution": {**cfg["execution"], "output_root": out_ag_res, "checkpoint_every": 1},
    }
    with patch.object(runner_mod, "load_raw_dataset", _fake_load_raw_dataset):
        r_ag1 = execute_runs(expand_config_dict(cfg_ag_1))[0]
        sp_ag2 = expand_config_dict(cfg_ag_2)[0]
        os.makedirs(os.path.join(sp_ag2.canonical_output_dir, "checkpoints"), exist_ok=True)
        with open(os.path.join(sp_ag2.canonical_output_dir, "resolved_config.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(sp_ag2.to_resolved_dict(), f, sort_keys=False)
        shutil.copy2(
            os.path.join(r_ag1["output_dir"], "checkpoints", "latest.pt"),
            os.path.join(sp_ag2.canonical_output_dir, "checkpoints", "latest.pt"),
        )
        r_ag2 = execute_runs([sp_ag2])[0]
    ag_res_df = pd.read_csv(os.path.join(r_ag2["output_dir"], "round_metrics.csv"))
    for col in ("pre_agg_pers_mean", "post_agg_pers_mean", "W_diag_med", "cum_comm_mb"):
        assert np.allclose(ag_full_df[col].to_numpy(), ag_res_df[col].to_numpy(), atol=1e-12)


