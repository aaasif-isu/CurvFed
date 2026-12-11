#!/bin/bash
#SBATCH --job-name=curvfed_full
#SBATCH --account=bioh-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#
# Delta Slurm batch script for CurvFed full training using `config.yaml`.
#
# Notes:
#   - Account: `bioh-delta-gpu` (or override at submit time: `sbatch --account=bhot-delta-gpu submit_slurm.sh`)
#   - Partition: `gpuA100x4` (max 48:00:00; 4x A100/node, 64G = 1-GPU proportional RAM share)
#   - Checkpointing & auto-resume: `config.yaml` has `checkpoint_every: 1`, `skip_completed: true`,
#     and `auto_resume: true`. If the job hits the 48h wall-time limit, simply re-run
#     `sbatch submit_slurm.sh` — completed methods are skipped and the interrupted method resumes
#     from `checkpoints/latest.pt` in the same output directory.
#   - Before first submission, ensure `logs/` exists: `mkdir -p logs`

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-/work/hdd/bioh/aalasif/CurvFed}"
cd "${REPO_DIR}"
mkdir -p logs

CONFIG_FILE="${CONFIG_FILE:-config.yaml}"
PYTHON_BIN="${REPO_DIR}/curvfed/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "ERROR: Expected Python environment at ${PYTHON_BIN}" >&2
    exit 1
fi

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "====================================================================="
echo "CurvFed Slurm Batch Run"
echo "  Job ID:       ${SLURM_JOB_ID:-N/A}"
echo "  Job Name:     ${SLURM_JOB_NAME:-N/A}"
echo "  Account:      ${SLURM_JOB_ACCOUNT:-N/A}"
echo "  Partition:    ${SLURM_JOB_PARTITION:-N/A}"
echo "  Node:         $(hostname)"
echo "  CPUs:         ${SLURM_CPUS_PER_TASK:-N/A}"
echo "  Started at:   $(date)"
echo "  Repo Dir:     ${REPO_DIR}"
echo "  Config File:  ${CONFIG_FILE}"
echo "====================================================================="

nvidia-smi || true
"${PYTHON_BIN}" -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

echo "----- Execution Plan Preview (skip / resume / run) -----"
"${PYTHON_BIN}" -u run.py --config "${CONFIG_FILE}" --dry-run

echo "----- Starting Training -----"
"${PYTHON_BIN}" -u run.py --config "${CONFIG_FILE}"

echo "====================================================================="
echo "CurvFed Slurm Batch Run finished cleanly at $(date)"
echo "====================================================================="
