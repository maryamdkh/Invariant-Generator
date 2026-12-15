#!/usr/bin/env bash
# PYSR-DIFF (RESEARCH_LOG 131): one array task = one line "LEVEL EQUATION CELL N"
# of cluster/tasks_pysrdiff.txt (made by experiments/probes/pysr_diff.py
# --make-tasks). N = int: Stage 1 at N + Stage 2 (as VARCHECK) + Stage 3 PySR
# (as run_pipeline); N = none: PySR alone. Needs results/varcheck on Vera.
# Writes results/pysrdiff/<LEVEL>/<EQUATION>/<CELL>_n<N>/result.json.
# Submit from the repository root:
#   PYTHON=cluster/vera/python sbatch -A C3SE2026-1-12 -p vera \
#     --array=1-$(wc -l < cluster/tasks_pysrdiff.txt)%40 cluster/pysrdiff_array.sbatch
#SBATCH -J pysrdiff
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH -t 04:00:00
#SBATCH --mem=16G
#SBATCH -o cluster/logs/%x-%A_%a.out
set -euo pipefail

ARCH="$(uname -m)"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-$ARCH"
PYTHON="${PYTHON:-$UV_PROJECT_ENVIRONMENT/bin/python}"  # Vera: PYTHON=cluster/vera/python
# Torch threads as in DEC-CMP / VARCHECK, so Stage 1 reproduces; PySR uses the
# config's numprocs (8 Feynman, 10 set a) Julia threads.
export OMP_NUM_THREADS="${THREADS:-4}"
TASKS="${TASKS:-cluster/tasks_pysrdiff.txt}"

read -r LEVEL EQUATION CELL N < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS")
echo "task ${SLURM_ARRAY_TASK_ID}: ${LEVEL} ${EQUATION} ${CELL} n=${N} ($(hostname))"
"$PYTHON" experiments/probes/pysr_diff.py --level "$LEVEL" --equation "$EQUATION" --cell "$CELL" --n "$N"
