#!/usr/bin/env bash
# Local check (RESEARCH_LOG 111): do reference restarts (3) lift the
# reference-fit gate on the equations it blocked? Stage 1 only, no PySR.
#   bash experiments/probes/run_ref3_gate_check.sh
set -u
run() {  # level data_dir manifest equation
    out="results/feynman_benchmark/fey_s2_check/$1/seed42/$4"
    uv run python scripts/run_feynman_benchmark.py --config configs/feynman_redundant_gate_ref3.toml \
        --manifest "$3" --data-dir "$2" --results-dir "$out" --equations "$4" --arms stage1 --seed 42 \
        > "$out.log" 2>&1 || echo "FAILED $1 $4"
    echo "done $1 $4"
}
mkdir -p results/feynman_benchmark/fey_s2_check/{original,L1,L2}/seed42
R=data/feynman_redundant
for eq in I_12_11 I_29_16 test_6 II_6_15b I_40_1 test_19; do run L2 $R/L2 $R/L2/manifest.json feynman_$eq; done
for eq in I_30_3 I_29_16 test_19 test_20; do run L1 $R/L1 $R/L1/manifest.json feynman_$eq; done
for eq in III_8_54 I_29_16 test_19 test_5; do run original data/feynman_all data/feynman_all/manifest.json feynman_$eq; done
