#!/usr/bin/env bash
# PAPER-RUNS (RESEARCH_LOG 138): submit the paper runs on Vera, from the repo root.
#   bash cluster/paper_runs_submit.sh yield     # PAPER-YIELD: ours seeds 42-46 + PySR alone 43-46
#   bash cluster/paper_runs_submit.sh gradsub   # GRAD-SUB: gradient-subspace baseline, 322 tasks
#   bash cluster/paper_runs_submit.sh seeds1    # PAPER-SEEDS: Feynman ladder seeds 43-44, both arms
#   bash cluster/paper_runs_submit.sh seeds2    # PAPER-SEEDS: Feynman ladder seeds 45-46, both arms
# Task lists and configs: experiments/probes/paper_runs_make.py. Settings as the
# seed-42 runs: 8 cores, PySR 1 h, one torch thread.
set -euo pipefail
ACCOUNT="-A C3SE2026-1-12 -p vera"
export PYTHON=cluster/vera/python

feynman() {  # level, line range
    local level=$1 range=$2 manifest data
    if [ "$level" = orig ]; then data=data/feynman_all; else data=data/feynman_redundant/$level; fi
    manifest=$data/manifest.json
    CONFIG=configs/feynman_redundant_linear_knee_signed_gate.toml RUN=seeds_${level}_a ARMS=pipeline \
        TIMEOUT_MINUTES=60 MANIFEST=$manifest DATA_DIR=$data TASKS=cluster/tasks_seeds_$level.txt \
        sbatch $ACCOUNT -J seeds-$level-a -c 8 -t 02:00:00 --array=$range%40 cluster/feynman_array.sbatch
    CONFIG=configs/feynman_pysr_paper.toml RUN=seeds_${level}_b ARMS=baseline \
        TIMEOUT_MINUTES=60 MANIFEST=$manifest DATA_DIR=$data TASKS=cluster/tasks_seeds_$level.txt \
        sbatch $ACCOUNT -J seeds-$level-b -c 8 -t 02:00:00 --array=$range%40 cluster/feynman_array.sbatch
}

case "${1:-}" in
    yield)
        # Separate RUN folders: both arms write benchmark_summary.json for the same seed.
        RUN=paper_yield_a ARMS=pipeline TIMEOUT_MINUTES=60 KEEP_ARTIFACTS=full TASKS=cluster/tasks_yield_paper.txt \
            sbatch $ACCOUNT -J paper-yield-a -c 8 -t 12:00:00 --array=1-20 cluster/yield_array.sbatch
        RUN=paper_yield_b ARMS=baseline TIMEOUT_MINUTES=60 TASKS=cluster/tasks_yield_paper_b.txt \
            sbatch $ACCOUNT -J paper-yield-b -c 8 -t 02:00:00 --array=1-16 cluster/yield_array.sbatch
        ;;
    gradsub)
        sbatch $ACCOUNT --array=1-$(wc -l < cluster/tasks_gradsub.txt | tr -d " ")%40 cluster/gradsub_array.sbatch
        ;;
    seeds1) for level in orig L1 L2 L3; do feynman $level 1-238; done ;;    # seeds 43, 44
    seeds2) for level in orig L1 L2 L3; do feynman $level 239-476; done ;;  # seeds 45, 46
    *) echo "usage: bash cluster/paper_runs_submit.sh yield | gradsub | seeds1 | seeds2" >&2; exit 1 ;;
esac
