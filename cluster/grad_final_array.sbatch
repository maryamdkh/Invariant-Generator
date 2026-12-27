#!/usr/bin/env bash
# GRAD-FINAL (RESEARCH_LOG 144): one array task = one line "LEVEL EQUATION N SEED" of $TASKS.
# Gradient directions instead of the trained encoder, at the paper's final setting.
# Submitted by cluster/grad_final.sh. Leaves one file per task; the log is kept only on failure.
#SBATCH -J grad-final
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 03:00:00
#SBATCH --mem=16G
#SBATCH -o cluster/logs/%x-%A_%a.out
set -euo pipefail

ARCH="$(uname -m)"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-$ARCH"
PYTHON="${PYTHON:-$UV_PROJECT_ENVIRONMENT/bin/python}"  # Vera: PYTHON=cluster/vera/python
export OMP_NUM_THREADS=1  # as feynman_array.sbatch (the ladder)

read -r LEVEL EQUATION N SEED < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS")
echo "task ${SLURM_ARRAY_TASK_ID}: ${LEVEL} ${EQUATION} n=${N} seed ${SEED} ($(hostname), $(git rev-parse --short HEAD))"
"$PYTHON" experiments/probes/grad_subspace.py "$LEVEL" "$EQUATION" "$N" --seed "$SEED" --final
rm -f "cluster/logs/${SLURM_JOB_NAME}-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
