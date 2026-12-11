#!/bin/bash
#SBATCH --job-name=curvfed_stage1
#SBATCH --account=jannesar-lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/stage1_cost_diagnostic/slurm_%x_%j.out
#SBATCH --error=results/stage1_cost_diagnostic/slurm_%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-/lustre/hdd/LAS/jannesar-lab/aaasif/CurvFed}"
mkdir -p results/stage1_cost_diagnostic

if [ -d "curvfed/bin" ]; then
    source curvfed/bin/activate
elif [ -d ".venv/bin" ]; then
    source .venv/bin/activate
fi

COND="${1:-all}"
ROUNDS="${2:-10}"
echo "Job ID: ${SLURM_JOB_ID:-N/A} | Node: $(hostname) | Cond: ${COND} | Rounds: ${ROUNDS} | Started: $(date)"
python -u scripts/stage1_cost_diagnostic.py --condition "${COND}" --rounds "${ROUNDS}" --threads 16
echo "Finished: $(date)"

