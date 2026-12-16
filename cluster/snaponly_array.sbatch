#!/usr/bin/env bash
# SNAP-ONLY (RESEARCH_LOG 132): one array task = one line "PART CASE ARM" of
# cluster/tasks_snaponly.txt (made by experiments/probes/snap_only.py
# --make-tasks). hill: Stage 3 PySR (1 h) on the gated or the snap Stage 2 of
# the saved seed-42 ladder run; needs the ladder's stage1/n01 and
# stage2_sparse folders on Vera (rsync, see cluster/README.md). sa: Stage 1
# at VARCHECK's S-ours n, then graded and snap Stage 2, each + PySR (0.25 h);
# needs results/varcheck on Vera.
# Writes results/snaponly/<part>/<case>/[<arm>/]result.json.
# Submit from the repository root:
#   PYTHON=cluster/vera/python sbatch -A C3SE2026-1-12 -p vera \
#     --array=1-$(wc -l < cluster/tasks_snaponly.txt)%40 cluster/snaponly_array.sbatch
#SBATCH -J snaponly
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
# Torch threads as in VARCHECK / PYSR-DIFF, so set a Stage 1 reproduces.
export OMP_NUM_THREADS="${THREADS:-4}"
TASKS="${TASKS:-cluster/tasks_snaponly.txt}"

read -r PART CASE ARM < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS")
echo "task ${SLURM_ARRAY_TASK_ID}: ${PART} ${CASE} ${ARM} ($(hostname))"
"$PYTHON" experiments/probes/snap_only.py "$PART" "$CASE" "$ARM"
