#!/usr/bin/env bash
# VARCHECK (RESEARCH_LOG 130): one array task = one equation of one DEC-CMP
# cell (S = [64, 64] + equal start, B = bigger + equal start) and level
# (orig, L1, L2, L3, sa). Retrains Stage 1 at the n each rule picked (ours,
# utol) and runs Stage 2; writes results/varcheck/$CELL/$LEVEL/<eq>/varcheck.json.
# No PySR. Submit all ten arrays with cluster/varcheck_submit.sh.
#SBATCH -J varcheck
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 04:00:00
#SBATCH --mem=8G
#SBATCH -o cluster/logs/%x-%A_%a.out
set -euo pipefail

: "${CELL:?S or B}" "${LEVEL:?orig, L1, L2, L3 or sa}"
ARCH="$(uname -m)"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-$ARCH"
PYTHON="${PYTHON:-$UV_PROJECT_ENVIRONMENT/bin/python}"  # Vera: PYTHON=cluster/vera/python
export OMP_NUM_THREADS="${THREADS:-4}"  # same as the DEC-CMP sweeps, so Stage 1 reproduces

if [ "$CELL" = S ]; then
    TAG=small_equal; UTOL=0.031623
    CONFIG=configs/s1_bigdec/feynman_small_equal.toml; SA_CONFIG=configs/s1_bigdec/sa_small_equal.toml
else
    TAG=bigdec_equal; UTOL=0.019953
    CONFIG=configs/s1_bigdec/feynman_l1_bigdec_equal.toml; SA_CONFIG=configs/s1_bigdec/sa_bigdec_equal.toml
fi
GATE=0.04
case "$LEVEL" in
    orig) TASKS=cluster/tasks_fey.txt; DATA_DIR=data/feynman_all; SWEEP=fey_orig_s1_$TAG ;;
    L1)   TASKS=cluster/tasks_s1_l1.txt; DATA_DIR=data/feynman_redundant/L1; SWEEP=fey_l1_s1_$TAG ;;
    L2)   TASKS=cluster/tasks_l2.txt; DATA_DIR=data/feynman_redundant/L2; SWEEP=fey_l2_s1_$TAG ;;
    L3)   TASKS=cluster/tasks_l3.txt; DATA_DIR=data/feynman_redundant/L3; SWEEP=fey_l3_s1_$TAG ;;
    sa)   TASKS=cluster/tasks_s1_sa.txt; DATA_DIR=data/synthetic/sa; SWEEP=sa_s1_$TAG
          CONFIG=$SA_CONFIG; GATE=none ;;
    *) echo "unknown LEVEL $LEVEL"; exit 1 ;;
esac

read -r EQUATION SEED < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS")
OUT="results/varcheck/${CELL}/${LEVEL}/${EQUATION}"
echo "task ${SLURM_ARRAY_TASK_ID}: ${CELL} ${LEVEL} ${EQUATION} -> ${OUT} ($(hostname))"
"$PYTHON" experiments/probes/varcheck_fey.py \
    --config "$CONFIG" \
    --sweep "results/feynman_benchmark/${SWEEP}/seed${SEED}/${EQUATION}/stage1_sweep.json" \
    --manifest "${DATA_DIR}/manifest.json" --data-dir "$DATA_DIR" \
    --results-dir "$OUT" --equation "$EQUATION" --seed "$SEED" \
    --utol "$UTOL" --gate "$GATE"
