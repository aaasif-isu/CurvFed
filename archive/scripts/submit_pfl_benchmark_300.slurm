#!/bin/bash
#SBATCH --job-name=curvfed_pfl_300
#SBATCH --account=jannesar-lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=30:00:00
#SBATCH --output=results/cifar10_pfl_300/logs/slurm_%j.out
#SBATCH --error=results/cifar10_pfl_300/logs/slurm_%j.err
#
# Pre-submission requirement:
#   Ensure `results/cifar10_pfl_300/logs` exists before calling `sbatch` so Slurm
#   can open `--output` and `--error` when the job starts:
#     mkdir -p results/cifar10_pfl_300/logs && sbatch scripts/submit_pfl_benchmark_300.slurm
#
# Optional Nova cluster directives (uncomment and fill only if required by your allocation policy):
# #SBATCH --partition=<YOUR_PARTITION>
# #SBATCH --qos=<YOUR_QOS>
# #SBATCH --constraint=<YOUR_GPU_CONSTRAINT>

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-/lustre/hdd/LAS/jannesar-lab/aaasif/CurvFed}"
mkdir -p results/cifar10_pfl_300/logs logs

if [ -d "curvfed/bin" ]; then
    source curvfed/bin/activate
elif [ -d ".venv/bin" ]; then
    source .venv/bin/activate
fi

echo "====================================================================="
echo "Slurm Job ID: ${SLURM_JOB_ID:-N/A}"
echo "Node:         $(hostname)"
echo "Started at:   $(date)"
echo "Working Dir:  $(pwd)"
echo "====================================================================="

bash scripts/run_pfl_benchmark_300.sh

echo "====================================================================="
echo "Job finished at $(date)"
echo "====================================================================="

