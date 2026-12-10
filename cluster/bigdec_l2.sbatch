#!/usr/bin/env bash
# BIGDEC-L2 (RESEARCH_LOG 123): bigger decoder, n = 1, 4 decoder L2 values x
# 5 random starts x 3 surfaces = 60 single trainings (Stage 1 only, CPU).
# Submit from the repository root on Vera (CPU only; do NOT use a GPU):
#   PYTHON=cluster/vera/python sbatch -A C3SE2026-1-12 -p vera --array=1-60 cluster/bigdec_l2.sbatch
# Output: experiments/outputs/bigdec_l2/*.json, checkpoints in results/bigdec_l2/.
#SBATCH -J bigdec-l2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 03:00:00
#SBATCH --mem=8G
#SBATCH -o cluster/logs/%x-%A_%a.out
set -euo pipefail

read -r SURFACE L2 SEED < <(sed -n "${SLURM_ARRAY_TASK_ID}p" cluster/tasks_bigdec_l2.txt)
ARCH="$(uname -m)"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-$ARCH"
PYTHON="${PYTHON:-$UV_PROJECT_ENVIRONMENT/bin/python}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
echo "task ${SLURM_ARRAY_TASK_ID}: ${SURFACE} L2 ${L2} seed ${SEED} ($(hostname), $(git rev-parse --short HEAD))"
"$PYTHON" experiments/probes/bigdec_l2_probe.py "$SURFACE" "$L2" "$SEED"
