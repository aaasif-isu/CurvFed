#!/usr/bin/env bash
# =====================================================================
# Comprehensive 50-Round CIFAR-10 / ResNet-18 Baseline Validation
# Reuses already-completed pfedccg (pFedCCG-JS) and head_reot_eps0.25
# in results/stage2_layer_reot_cifar10_r50_seed42/ and runs the 6
# missing baselines: local_only, fedavg, fedavg_ft, fedrep, pfedgraph,
# pfedccg_cosine.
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
RESULTS_ROOT="${RESULTS_ROOT:-results/stage2_layer_reot_cifar10_r50_seed42}"
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"
LOG_DIR="${RESULTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"

# Only the 6 missing methods (pfedccg and head_reot_eps0.25 already completed)
MISSING_PRESETS=(
    "local_only"
    "fedavg"
    "fedavg_ft"
    "fedrep"
    "pfedgraph"
    "pfedccg_cosine"
)

echo "====================================================================="
echo "Comprehensive Baseline Validation (CIFAR-10 / ResNet-18, R=50, N=20)"
echo "Device: ${DEVICE} | Results Root: ${RESULTS_ROOT}"
echo "====================================================================="

for preset in "${MISSING_PRESETS[@]}"; do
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
        --rounds 50 \
        --eval-every 10 \
        --seed 42 \
        --device "${DEVICE}" \
        --output-dir "${out_dir}" 2>&1 | tee "${log_file}"
    echo "--- Finished ${preset} at $(date) ---"
done

"${PYTHON_BIN}" - "${RESULTS_ROOT}" <<'PYEOF'
import json, os, sys, pandas as pd
root = sys.argv[1]
target_runs = [
    ("local_only", "Local-Only"),
    ("fedavg", "FedAvg"),
    ("fedavg_ft", "FedAvg-FT"),
    ("fedrep", "FedRep"),
    ("pfedgraph", "pFedGraph"),
    ("pfedccg_cosine", "pFedCCG-Cosine"),
    ("pfedccg", "pFedCCG-JS"),
    ("head_reot_eps0.25", "Head-ReOT (eps=0.25)"),
]
rows = []
for folder, label in target_runs:
    sp = os.path.join(root, folder, "summary.json")
    csv = os.path.join(root, folder, "round_metrics.csv")
    if not os.path.isfile(sp):
        continue
    with open(sp, encoding="utf-8") as f:
        s = json.load(f)
    pers_std = float("nan")
    if os.path.isfile(csv):
        df = pd.read_csv(csv)
        ev = df[df["pers_std_acc"].notna()]
        if len(ev) > 0:
            pers_std = float(ev.iloc[-1]["pers_std_acc"])
    rows.append({
        "Method": label,
        "Pers_Mean": s.get("final_pers_mean_acc"),
        "Pers_Std": pers_std,
        "Pers_Min": s.get("final_pers_min_acc"),
        "Global_Acc": s.get("final_global_acc"),
        "Gen_Mean": s.get("final_gen_mean_acc"),
        "Comm_MB": s.get("cum_comm_mb"),
        "Time_s": s.get("total_time_sec"),
        "Agg_s": s.get("mean_agg_time_sec"),
    })
if rows:
    out_df = pd.DataFrame(rows)
    out_csv = os.path.join(root, "baseline_validation_summary.csv")
    out_df.to_csv(out_csv, index=False)
    print("\n=== COMPREHENSIVE 8-METHOD BASELINE VALIDATION (R=50, CIFAR-10 / RESNET-18) ===")
    print(out_df.round(3).to_string(index=False))
    print(f"Saved summary to: {out_csv}")
PYEOF
