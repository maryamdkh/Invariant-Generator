#!/usr/bin/env bash
# Unified Stage 1 rule on synthetic set a, Stage 1 only, on the Mac
# (RESEARCH_LOG 114). 6 problems at a time, CPU.
#   bash experiments/probes/run_unified_sa.sh
set -u
export OMP_NUM_THREADS=1
mkdir -p results/feynman_benchmark/unify_sa/seed42
one() {
    out="results/feynman_benchmark/unify_sa/seed42/$1"
    uv run python scripts/run_feynman_benchmark.py --config configs/unified_rule_sa.toml \
        --manifest data/synthetic/sa/manifest.json --data-dir data/synthetic/sa \
        --results-dir "$out" --equations "$1" --arms stage1 --seed 42 > "$out.log" 2>&1 \
        && echo "done $1" || echo "FAILED $1"
}
export -f one
python3 -c "import json;[print(e['equation_id']) for e in json.load(open('data/synthetic/sa/manifest.json'))]" \
    | xargs -P 6 -I{} bash -c 'one "$@"' _ {}
