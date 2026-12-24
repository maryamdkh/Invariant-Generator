#!/usr/bin/env bash
# PAPER-FINAL (RESEARCH_LOG 141): ours with the single final setting, on Vera.
# Run from the repository root:
#   bash cluster/paper_final.sh pack        # zip finished PAPER-RUNS results (already on the Mac) to free files
#   bash cluster/paper_final.sh packold     # also zip every older Feynman run folder (all but final_*); safe while final jobs run
#   bash cluster/paper_final.sh yield       # step 1: ours on vm25, vm100, hill, rh3, seeds 42-46 (20 tasks)
#   bash cluster/paper_final.sh feynman     # step 2: ours on L1, L2, L3, original, seeds 42-46 (2380 tasks)
#   bash cluster/paper_final.sh baseline42  # step 3: PySR alone, seed 42, original/L1/L2 (357 tasks; was on Arrhenius)
#   bash cluster/paper_final.sh check       # unfinished tasks per run (waiting and running tasks count too)
# yield / feynman / baseline42 submit only tasks without a finished result, so
# after a crash: wait for an empty queue, then run the same command again.
set -euo pipefail
command -v squeue > /dev/null || { echo "Run this on Vera, not on the Mac (no SLURM here). Nothing was changed."; exit 1; }
ACCOUNT="-A C3SE2026-1-12 -p vera"
export PYTHON=cluster/vera/python
LISTS=cluster/tasks_rerun/final
FEY=results/feynman_benchmark
YLD=results/yield_benchmark/paper_final_a

done_ok() { [ -f "$1/benchmark_summary.json" ] && ! grep -q -E '"error"|Errno 122' "$1/benchmark_summary.json"; }

todo() {  # run name -> task lines without a finished result
    local run=$1 a seed out
    case "$run" in
        yield) while read -r a seed; do
                   done_ok "$YLD/seed$seed/$(basename "$a" .toml)" || echo "$a $seed"
               done < cluster/tasks_final_yield.txt ;;
        final_*_a) while read -r a seed; do
                   done_ok "$FEY/$run/seed$seed/$a" || echo "$a $seed"
               done < cluster/tasks_final_fey_"$(echo "$run" | cut -d_ -f2)".txt ;;
        final_*_b) while read -r a seed; do
                   [ "$seed" = 42 ] || continue
                   done_ok "$FEY/$run/seed$seed/$a" || echo "$a $seed"
               done < cluster/tasks_final_fey_"$(echo "$run" | cut -d_ -f2)".txt ;;
    esac
}

no_queue() {  # refuse to submit twice
    if [ -n "$(squeue -h -u "$USER" -n "$1")" ]; then
        echo "$1 is still in the queue: wait until it is empty"; return 1
    fi
}

submit_fey() {  # level, arm, running tasks at once, wall time
    local level=$1 arm=$2 max=$3 wall=$4 run=final_$1_$2 n data config arms
    no_queue "$run" || return 0
    mkdir -p "$LISTS"; todo "$run" > "$LISTS/$run.txt"; n=$(wc -l < "$LISTS/$run.txt" | tr -d " ")
    [ "$n" -gt 0 ] || { echo "$run: nothing to do"; return 0; }
    if [ "$level" = orig ]; then data=data/feynman_all; else data=data/feynman_redundant/$level; fi
    if [ "$arm" = a ]; then config=configs/paper/final/feynman.toml arms=pipeline
    else config=configs/feynman_pysr_paper.toml arms=baseline; fi
    CONFIG=$config RUN=$run ARMS=$arms TIMEOUT_MINUTES=60 MANIFEST=$data/manifest.json DATA_DIR=$data TASKS=$LISTS/$run.txt \
        sbatch $ACCOUNT -J "$run" -c 8 -t "$wall" --array=1-$n%$max cluster/feynman_array.sbatch
}

case "${1:-}" in
    yield)
        no_queue final-yield || exit 0
        mkdir -p "$LISTS"; todo yield > "$LISTS/yield.txt"; n=$(wc -l < "$LISTS/yield.txt" | tr -d " ")
        [ "$n" -gt 0 ] || { echo "yield: nothing to do"; exit 0; }
        RUN=paper_final_a ARMS=pipeline TIMEOUT_MINUTES=60 KEEP_ARTIFACTS=full TASKS=$LISTS/yield.txt \
            sbatch $ACCOUNT -J final-yield -c 8 -t 20:00:00 --array=1-$n cluster/yield_array.sbatch ;;
    feynman) for level in L1 L2 L3 orig; do submit_fey $level a 14 06:00:00; done ;;
    baseline42) for level in orig L1 L2; do submit_fey $level b 6 02:00:00; done ;;
    check)
        for run in yield final_L1_a final_L2_a final_L3_a final_orig_a final_orig_b final_L1_b final_L2_b; do
            printf "%-14s %5d not finished\n" "$run" "$(todo "$run" | wc -l)"
        done ;;
    pack)
        [ -z "$(squeue -h -u "$USER")" ] || { echo "jobs are still in the queue: pack only when it is empty"; exit 1; }
        mkdir -p archive_vera; stamp=$(date +%Y%m%d_%H%M)
        # Every folder becomes one .tar.gz (nothing is lost); removed only after the archive reads back.
        for d in $FEY/seeds_*_[ab] results/gradsub results/yield_benchmark/paper_yield_[ab] cluster/logs; do
            [ -d "$d" ] && [ -n "$(ls -A "$d")" ] || continue
            t=archive_vera/$(basename "$d")_$stamp.tar.gz
            tar czf "$t" "$d" && tar tzf "$t" > /dev/null && rm -rf "$d" && echo "packed $d -> $t"
        done
        mkdir -p cluster/logs ;;
    packold)
        mkdir -p archive_vera; stamp=$(date +%Y%m%d_%H%M)
        for d in $FEY/*/; do
            d=${d%/}
            case "$(basename "$d")" in final_*|splits) continue ;; esac
            t=archive_vera/$(basename "$d")_$stamp.tar.gz; n=$(find "$d" | wc -l | tr -d " ")
            tar czf "$t" "$d" && tar tzf "$t" > /dev/null && rm -rf "$d" && echo "packed $d ($n files) -> $t"
        done ;;
    *) echo "usage: bash cluster/paper_final.sh pack | packold | yield | feynman | baseline42 | check" >&2; exit 1 ;;
esac
