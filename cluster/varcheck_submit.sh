#!/usr/bin/env bash
# VARCHECK: submit the ten arrays (2 cells x 5 levels) on Vera. Run from the repo root:
#   bash cluster/varcheck_submit.sh
set -euo pipefail
export PYTHON="${PYTHON:-cluster/vera/python}" THREADS=4
mkdir -p cluster/logs
for CELL in S B; do
    for LEVEL in orig L1 L2 L3 sa; do
        case "$LEVEL" in orig) T=cluster/tasks_fey.txt ;; L1) T=cluster/tasks_s1_l1.txt ;;
            L2) T=cluster/tasks_l2.txt ;; L3) T=cluster/tasks_l3.txt ;; sa) T=cluster/tasks_s1_sa.txt ;; esac
        CELL=$CELL LEVEL=$LEVEL sbatch -A C3SE2026-1-12 -p vera --array=1-$(wc -l < "$T")%40 \
            cluster/varcheck_array.sbatch
    done
done
