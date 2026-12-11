#!/usr/bin/env bash
# S1 yield part (RESEARCH_LOG 120): Stage 1 only, bigger decoder
# ([256, 256, 256], L2 1e-6), one surface per array task.
# Submit from the repository root:
#   Arrhenius: sbatch -A naiss2026-4-599-gpu -p gpu --gpus=1 --array=1-6 cluster/s1_bigdec_yield.sbatch
#   Vera GPU:   IG_SIF=$HOME/containers/invariant-generator-gpu.sif PYTHON=cluster/vera/python sbatch \
#               -A C3SE2026-1-12 -p vera --gpus-per-node=A40:1 -c 16 -t 12:00:00 --array=1-6 cluster/s1_bigdec_yield.sbatch
#   Vera (CPU): PYTHON=cluster/vera/python sbatch -A C3SE2026-1-12 -p vera -c 8 -t 2-00:00:00 \
#               --array=1-6 cluster/s1_bigdec_yield.sbatch
# Output: experiments/outputs/s1_bigdec_yield/<name>.json (+ results/stage1_bigdec/,
# results/yield_benchmarks/stage1_bigdec/ checkpoints).
#SBATCH -J s1-bigdec-yield
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 08:00:00
#SBATCH --mem=32G
#SBATCH -o cluster/logs/%x-%A_%a.out
set -euo pipefail

NAMES=(vm25 vm100 hill rh2 rh3 cb2001 yld2004)
NAME="${NAMES[$((SLURM_ARRAY_TASK_ID - 1))]}"
ARCH="$(uname -m)"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-$ARCH"
PYTHON="${PYTHON:-$UV_PROJECT_ENVIRONMENT/bin/python}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
echo "task ${SLURM_ARRAY_TASK_ID}: ${NAME} ($(hostname), $(git rev-parse --short HEAD))"
"$PYTHON" experiments/probes/s1_bigdec_yield.py "$NAME"
