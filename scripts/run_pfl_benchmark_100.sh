#!/usr/bin/env bash
# =====================================================================
# Experiment A: CIFAR-10 Personalized FL Benchmark (100 Rounds, 1 GPU)
# =====================================================================
# Runs sequentially on one GPU:
#   1. FedAvg (fedavg)
#   2. pFedCCG (pfedccg)
#   3. TCA feedback, uncalibrated (tca_calibrate=0)
#   4. TCA feedback, calibrated (tca_calibrate=1, kappa_target=auto)
#
# Usage:
#   bash scripts/run_pfl_benchmark_100.sh
# =====================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "${REPO_ROOT}/curvfed/bin/python" ]; then
        PYTHON_BIN="${REPO_ROOT}/curvfed/bin/python"
    elif [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
        PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi

ROUNDS="${ROUNDS:-100}"
if [ -z "${RESULTS_ROOT:-}" ]; then
    if [ "${ROUNDS}" = "100" ]; then
        RESULTS_ROOT="results/cifar10_pfl_100"
    else
        RESULTS_ROOT="results/cifar10_pfl_timing_${ROUNDS}r"
    fi
fi
LOG_DIR="${RESULTS_ROOT}/logs"
FORCE_OVERWRITE="${FORCE_OVERWRITE:-0}"
SKIP_COMPLETED="${SKIP_COMPLETED:-0}"

DATASET="cifar10"
MODEL="resnet18"
NUM_USERS=20
ALPHA=0.1
LOCAL_EPOCHS=1
BATCH_SIZE=64
LR=0.001
SEED=42
FRAC=1.0

COMMON_ARGS=(
    --experiment none
    --no-smoke-test
    --max-samples-per-client none
    --max-test-samples none
    --dataset "${DATASET}"
    --model "${MODEL}"
    --num-users "${NUM_USERS}"
    --frac "${FRAC}"
    --alpha "${ALPHA}"
    --rounds "${ROUNDS}"
    --local-epochs "${LOCAL_EPOCHS}"
    --batch-size "${BATCH_SIZE}"
    --lr "${LR}"
    --seed "${SEED}"
)

FEDAVG_ARGS=(--method fedavg)
PFEDCCG_ARGS=(
    --method pfedccg
    --pfedccg-alpha-base 0.2
    --pfedccg-alpha-amp 0.2
    --pfedccg-tau0 25.0
    --pfedccg-tau-scale 7.0
    --pfedccg-max-iters 2000
    --pfedccg-proj-iters 5
    --pfedccg-tol 1e-10
)
TCA_UNCAL_ARGS=(
    --method tca
    --tca-mode feedback
    --tca-cost update
    --tca-marginal hard
    --tca-var-scale 1.0
    --tca-calibrate 0
)
TCA_CAL_ARGS=(
    --method tca
    --tca-mode feedback
    --tca-cost update
    --tca-marginal hard
    --tca-var-scale 1.0
    --tca-calibrate 1
    --tca-kappa-target auto
)

mkdir -p "${LOG_DIR}"

verify_config_and_outputs() {
    local mode="$1"      # "preflight" or "postrun"
    local run_name="$2"
    local out_dir="$3"
    shift 3
    "${PYTHON_BIN}" - "${mode}" "${run_name}" "${out_dir}" "${ROUNDS}" "${COMMON_ARGS[@]}" "$@" --output-dir "${out_dir}" <<'PYEOF'
import os, sys, pandas as pd
from configs.default_config import load_config_from_yaml
from scripts.run_experiment import resolve_cli_config

mode, run_name, out_dir, exp_r = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
cli_args = sys.argv[5:]

def check_cfg(cfg, source):
    assert cfg.smoke_test is False, f"[{source}] smoke_test must be False, got {cfg.smoke_test}"
    assert cfg.max_samples_per_client is None, f"[{source}] max_samples_per_client must be None, got {cfg.max_samples_per_client}"
    assert cfg.max_test_samples is None, f"[{source}] max_test_samples must be None, got {cfg.max_test_samples}"
    assert cfg.dataset == "cifar10", f"[{source}] dataset mismatch: {cfg.dataset}"
    assert cfg.model == "resnet18", f"[{source}] model mismatch: {cfg.model}"
    assert cfg.num_users == 20, f"[{source}] num_users mismatch: {cfg.num_users}"
    assert abs(cfg.alpha - 0.1) < 1e-9, f"[{source}] alpha mismatch: {cfg.alpha}"
    assert cfg.global_rounds == exp_r, f"[{source}] global_rounds mismatch: {cfg.global_rounds} != {exp_r}"
    assert cfg.local_epochs == 1, f"[{source}] local_epochs mismatch: {cfg.local_epochs}"
    assert cfg.batch_size == 64, f"[{source}] batch_size mismatch: {cfg.batch_size}"
    assert abs(cfg.learning_rate - 0.001) < 1e-12, f"[{source}] lr mismatch: {cfg.learning_rate}"
    assert cfg.seed == 42, f"[{source}] seed mismatch: {cfg.seed}"
    assert abs(cfg.frac - 1.0) < 1e-9, f"[{source}] frac mismatch: {cfg.frac}"
    if run_name == "fedavg":
        assert cfg.method in ("fedavg", "baseline"), f"[{source}] fedavg method mismatch: {cfg.method}"
    elif run_name == "pfedccg":
        assert cfg.method == "pfedccg", f"[{source}] pfedccg method mismatch: {cfg.method}"
        assert abs(cfg.pfedccg_alpha_base - 0.2) < 1e-9 and abs(cfg.pfedccg_alpha_amp - 0.2) < 1e-9
        assert abs(cfg.pfedccg_tau0 - 25.0) < 1e-9 and abs(cfg.pfedccg_tau_scale - 7.0) < 1e-9
        assert cfg.pfedccg_max_iters == 2000 and cfg.pfedccg_proj_iters == 5 and abs(cfg.pfedccg_tol - 1e-10) < 1e-18
    elif run_name == "tca_feedback_uncal":
        assert (cfg.method, cfg.tca_mode, cfg.tca_cost, cfg.tca_marginal, cfg.tca_calibrate) == ("tca", "feedback", "update", "hard", False)
        assert abs(cfg.tca_var_scale - 1.0) < 1e-9
    elif run_name == "tca_feedback_cal":
        assert (cfg.method, cfg.tca_mode, cfg.tca_cost, cfg.tca_marginal, cfg.tca_calibrate) == ("tca", "feedback", "update", "hard", True)
        assert abs(cfg.tca_var_scale - 1.0) < 1e-9 and str(cfg.tca_kappa_target).lower() == "auto"
    else:
        raise ValueError(f"Unknown run_name: {run_name}")

if mode == "preflight":
    resolved = resolve_cli_config(cli_args)
    check_cfg(resolved, f"preflight:{run_name}")
elif mode == "postrun":
    cfg_path = os.path.join(out_dir, "resolved_config.yaml")
    csv_path = os.path.join(out_dir, "round_metrics.csv")
    gen_path = os.path.join(out_dir, "generalized_test_indices.json")
    assert os.path.isfile(cfg_path) and os.path.isfile(csv_path) and os.path.isfile(gen_path)
    saved_cfg = load_config_from_yaml(cfg_path, experiment_override="none")
    check_cfg(saved_cfg, f"postrun:{run_name}")
    df = pd.read_csv(csv_path)
    assert int(df["round"].max()) == exp_r and len(df) == exp_r + 1
PYEOF
}

echo "====================================================================="
echo "CIFAR-10 Personalized FL Benchmark — ${ROUNDS} Global Rounds (Sequential)"
echo "Dataset: ${DATASET} | Model: ${MODEL} | Clients: ${NUM_USERS} | Alpha: ${ALPHA}"
echo "Rounds: ${ROUNDS} | Local Epochs: ${LOCAL_EPOCHS} | Batch Size: ${BATCH_SIZE} | LR: ${LR}"
echo "Seed: ${SEED} | Frac: ${FRAC} | smoke_test: false | Sample caps: none"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES} | Python: ${PYTHON_BIN}"
echo "Results Root: ${RESULTS_ROOT}"
echo "====================================================================="

echo "[PREFLIGHT] Verifying resolved configurations for all 4 methods before training..."
verify_config_and_outputs "preflight" "fedavg" "${RESULTS_ROOT}/fedavg" "${FEDAVG_ARGS[@]}"
verify_config_and_outputs "preflight" "pfedccg" "${RESULTS_ROOT}/pfedccg" "${PFEDCCG_ARGS[@]}"
verify_config_and_outputs "preflight" "tca_feedback_uncal" "${RESULTS_ROOT}/tca_feedback_uncal" "${TCA_UNCAL_ARGS[@]}"
verify_config_and_outputs "preflight" "tca_feedback_cal" "${RESULTS_ROOT}/tca_feedback_cal" "${TCA_CAL_ARGS[@]}"
echo "[PREFLIGHT] All 4 method configurations verified successfully."

run_method() {
    local step_label="$1"
    local run_name="$2"
    shift 2
    local out_dir="${RESULTS_ROOT}/${run_name}"
    local log_file="${LOG_DIR}/${run_name}.log"
    local marker_file="${out_dir}/COMPLETED"

    verify_config_and_outputs "preflight" "${run_name}" "${out_dir}" "$@"

    if [ -d "${out_dir}" ] && [ -n "$(ls -A "${out_dir}" 2>/dev/null || true)" ]; then
        if [ "${FORCE_OVERWRITE}" = "1" ]; then
            echo "[OVERWRITE] FORCE_OVERWRITE=1 set; removing existing ${out_dir}..."
            rm -rf "${out_dir}"
        elif [ "${SKIP_COMPLETED}" = "1" ]; then
            if [ -f "${marker_file}" ] && verify_config_and_outputs "postrun" "${run_name}" "${out_dir}" "$@" >/dev/null 2>&1; then
                echo "[SKIP] ${step_label} (${run_name}) has valid COMPLETED marker and verified ${ROUNDS}-round config at ${out_dir}"
                return 0
            else
                echo "[ERROR] Directory '${out_dir}' exists but lacks a valid COMPLETED marker or matching ${ROUNDS}-round configuration." >&2
                echo "        Refusing to skip or overwrite partial/mismatched run. Inspect '${out_dir}' or set FORCE_OVERWRITE=1." >&2
                exit 1
            fi
        else
            echo "[ERROR] Output directory '${out_dir}' already exists and is non-empty." >&2
            echo "        Set SKIP_COMPLETED=1 to skip verified completed runs or FORCE_OVERWRITE=1 to overwrite." >&2
            exit 1
        fi
    fi

    mkdir -p "${out_dir}"
    echo "---------------------------------------------------------------------"
    echo "${step_label} Starting ${run_name} at $(date)"
    echo "  Output directory: ${out_dir} | Log file: ${log_file}"
    echo "---------------------------------------------------------------------"

    "${PYTHON_BIN}" -u scripts/run_experiment.py \
        "${COMMON_ARGS[@]}" \
        "$@" \
        --output-dir "${out_dir}" 2>&1 | tee "${log_file}"

    verify_config_and_outputs "postrun" "${run_name}" "${out_dir}" "$@"
    printf "method=%s\nrounds=%s\ncompleted_at=%s\n" "${run_name}" "${ROUNDS}" "$(date -Iseconds)" > "${marker_file}"
    echo "${step_label} Completed and verified ${run_name} at $(date)"
}

run_method "[1/4]" "fedavg" "${FEDAVG_ARGS[@]}"
run_method "[2/4]" "pfedccg" "${PFEDCCG_ARGS[@]}"
run_method "[3/4]" "tca_feedback_uncal" "${TCA_UNCAL_ARGS[@]}"
run_method "[4/4]" "tca_feedback_cal" "${TCA_CAL_ARGS[@]}"

echo "---------------------------------------------------------------------"
echo "Generating summary table across all 4 methods in ${RESULTS_ROOT}..."
"${PYTHON_BIN}" scripts/summarize.py --results-root "${RESULTS_ROOT}" 2>&1 | tee "${LOG_DIR}/summary.log"
echo "All 4 experiments in ${RESULTS_ROOT} completed successfully at $(date)."
