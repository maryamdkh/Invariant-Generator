#!/usr/bin/env bash
# GRAD-SUB (RESEARCH_LOG 138): one array task = one line "LEVEL EQUATION N" of
# cluster/tasks_gradsub.txt (made by experiments/probes/paper_runs_make.py).
# Gradient-subspace rows at ours' n, snap Stage 2, PySR 1 h on 8 processes,
# as the seed-42 ladder (8 cores, one torch thread). Needs data/feynman_all
# and data/feynman_redundant on Vera (already there from the ladder).
# Writes results/gradsub/<level>/<equation>/result.json.
# Submit from the repository root:
#   PYTHON=cluster/vera/python sbatch -A C3SE2026-1-12 -p vera \
#     --array=1-$(wc -l < cluster/tasks_gradsub.txt)%40 cluster/gradsub_array.sbatch
#SBATCH -J gradsub
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 02:00:00
#SBATCH --mem=16G
#SBATCH -o cluster/logs/%x-%A_%a.out
set -euo pipefail

ARCH="$(uname -m)"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-$ARCH"
PYTHON="${PYTHON:-$UV_PROJECT_ENVIRONMENT/bin/python}"  # Vera: PYTHON=cluster/vera/python
export OMP_NUM_THREADS=1  # as feynman_array.sbatch (the ladder)
TASKS="${TASKS:-cluster/tasks_gradsub.txt}"

read -r LEVEL EQUATION N < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS")
echo "task ${SLURM_ARRAY_TASK_ID}: ${LEVEL} ${EQUATION} n=${N} ($(hostname), $(git rev-parse --short HEAD))"
"$PYTHON" experiments/probes/grad_subspace.py "$LEVEL" "$EQUATION" "$N"
