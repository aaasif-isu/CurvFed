#!/bin/bash
#SBATCH --job-name=curvfed_stage2
#SBATCH --account=jannesar-lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=results/stage2_cifar10_r100_seed42/logs/slurm_%j.out
#SBATCH --error=results/stage2_cifar10_r100_seed42/logs/slurm_%j.err
#
# Pre-submission requirement:
#   mkdir -p results/stage2_cifar10_r100_seed42/logs
#   sbatch scripts/submit_stage2_benchmark.slurm

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-/lustre/hdd/LAS/jannesar-lab/aaasif/CurvFed}"
mkdir -p results/stage2_cifar10_r100_seed42/logs

if [ -d "curvfed/bin" ]; then
    source curvfed/bin/activate
elif [ -d ".venv/bin" ]; then
    source .venv/bin/activate
fi

echo "Job ID: ${SLURM_JOB_ID:-N/A} | Node: $(hostname) | Started: $(date)"
nvidia-smi || true

DEVICE=cuda ROUNDS=100 SEED=42 bash scripts/run_stage2_benchmark.sh

echo "Finished: $(date)"
