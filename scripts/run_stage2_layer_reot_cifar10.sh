#!/usr/bin/env bash
# =====================================================================
# Short CIFAR-10 / ResNet-18 Benchmark for Layer-ReOT (chi^2)
# 20 clients, alpha=0.1, 10 rounds, 20 local steps, eval_every=5, seed=42
# =====================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "${REPO_ROOT}/curvfed/bin/python" ]; then
        PYTHON_BIN="${REPO_ROOT}/curvfed/bin/python"
    elif [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
        PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi

DEVICE="${DEVICE:-cuda}"
RESULTS_ROOT="${RESULTS_ROOT:-results/stage2_layer_reot_cifar10_r10_seed42}"
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"
LOG_DIR="${RESULTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"

PRESETS=(
    "fedavg"
    "local_only"
    "pfedgraph"
    "pfedccg"
    "chi2_ot"
    "rev_entropic_ot"
    "layer_reot"
)

echo "====================================================================="
echo "Layer-ReOT (chi^2) CIFAR-10 Benchmark | device=${DEVICE} | rounds=10"
echo "Results Root: ${RESULTS_ROOT}"
echo "====================================================================="

for preset in "${PRESETS[@]}"; do
    out_dir="${RESULTS_ROOT}/${preset}"
    log_file="${LOG_DIR}/${preset}.log"
    if [ "${SKIP_COMPLETED}" = "1" ] && [ -f "${out_dir}/COMPLETED" ]; then
        echo "[SKIP] ${preset} already completed at ${out_dir}"
        continue
    fi
    mkdir -p "${out_dir}"
    echo "--- Starting ${preset} at $(date) ---"
    "${PYTHON_BIN}" -u scripts/run_stage2.py \
        --config configs/stage2_layer_reot_cifar10.yaml \
        --preset "${preset}" \
        --device "${DEVICE}" \
        --output-dir "${out_dir}" 2>&1 | tee "${log_file}"
    echo "--- Finished ${preset} at $(date) ---"
done

"${PYTHON_BIN}" - "${RESULTS_ROOT}" <<'PYEOF'
import json, os, sys, pandas as pd
root = sys.argv[1]
rows = []
for name in sorted(os.listdir(root)):
    sp = os.path.join(root, name, "summary.json")
    if os.path.isfile(sp):
        with open(sp, encoding="utf-8") as f:
            rows.append(json.load(f))
if rows:
    df = pd.DataFrame(rows)
    out = os.path.join(root, "summary.csv")
    df.to_csv(out, index=False)
    print("\n=== LAYER-REOT CIFAR-10 SUMMARY (10 ROUNDS, EVAL_EVERY=5) ===")
    cols = [
        "run_name", "method", "gamma", "eps_reg", "final_global_acc",
        "final_pers_mean_acc", "final_pers_min_acc", "best_pers_mean_acc",
        "final_gen_mean_acc", "total_time_sec", "mean_agg_time_sec", "cum_comm_mb",
    ]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].round(3).to_string(index=False))
    print(f"Saved summary table to: {out}")
PYEOF
