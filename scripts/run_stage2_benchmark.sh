#!/usr/bin/env bash
# =====================================================================
# Stage 2 Controlled Benchmark Suite (FedAvg, Local-Only, pFedGraph,
# pFedCCG, and Reversible chi^2-OT for gamma in {0.02, 0.05, 0.1, 0.2})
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

DEVICE="${DEVICE:-auto}"
ROUNDS="${ROUNDS:-100}"
SEED="${SEED:-42}"
RESULTS_ROOT="${RESULTS_ROOT:-results/stage2_cifar10_r${ROUNDS}_seed${SEED}}"
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"
LOG_DIR="${RESULTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"

PRESETS=(
    "fedavg"
    "local_only"
    "pfedgraph"
    "pfedccg"
    "chi2_ot_g0.02"
    "chi2_ot_g0.05"
    "chi2_ot_g0.1"
    "chi2_ot_g0.2"
)

echo "====================================================================="
echo "Stage 2 Controlled Benchmark | device=${DEVICE} | rounds=${ROUNDS} | seed=${SEED}"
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
        --config configs/stage2_config.yaml \
        --preset "${preset}" \
        --device "${DEVICE}" \
        --rounds "${ROUNDS}" \
        --seed "${SEED}" \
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
    print("\n=== STAGE 2 BENCHMARK SUMMARY ===")
    cols = [
        "run_name", "method", "gamma", "final_global_acc",
        "final_pers_mean_acc", "final_pers_min_acc", "best_pers_mean_acc",
        "final_gen_mean_acc", "total_time_sec", "cum_comm_mb",
    ]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].round(3).to_string(index=False))
    print(f"Saved summary table to: {out}")
PYEOF
