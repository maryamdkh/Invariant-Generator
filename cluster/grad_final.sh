#!/usr/bin/env bash
# GRAD-FINAL (RESEARCH_LOG 144): gradient baseline at the final setting, on Vera.
# Run from the repository root:
#   bash cluster/grad_final.sh pack    # zip finished PAPER-FINAL results (already on the Mac) to free files
#   bash cluster/grad_final.sh run     # submit every unfinished task (again after a crash)
#   bash cluster/grad_final.sh check   # finished / not finished
set -euo pipefail
command -v squeue > /dev/null || { echo "Run this on Vera, not on the Mac (no SLURM here). Nothing was changed."; exit 1; }
LIST=cluster/tasks_grad_final.txt
OUT=results/grad_final

todo() {
    local level eq n seed
    while read -r level eq n seed; do
        [ -s "$OUT/seed$seed/$level/$eq.json" ] || echo "$level $eq $n $seed"
    done < "$LIST"
}

case "${1:-}" in
    pack)
        [ -z "$(squeue -h -u "$USER")" ] || { echo "jobs are still in the queue: pack only when it is empty"; exit 1; }
        mkdir -p archive_vera; stamp=$(date +%Y%m%d_%H%M)
        # Each folder becomes one .tar.gz (nothing is lost); removed only after the archive reads back.
        for d in results/feynman_benchmark/final_*_[ab] cluster/logs; do
            [ -d "$d" ] && [ -n "$(ls -A "$d")" ] || continue
            t=archive_vera/$(basename "$d")_$stamp.tar.gz
            tar czf "$t" "$d" && tar tzf "$t" > /dev/null && rm -rf "$d" && echo "packed $d -> $t"
        done
        mkdir -p cluster/logs ;;
    run)
        [ -z "$(squeue -h -u "$USER" -n grad-final)" ] || { echo "grad-final is still in the queue: wait until it is empty"; exit 1; }
        mkdir -p cluster/tasks_rerun cluster/logs
        file=cluster/tasks_rerun/grad_final_$(date +%Y%m%d_%H%M%S).txt
        todo > "$file"; n=$(wc -l < "$file" | tr -d " ")
        [ "$n" -gt 0 ] || { echo "nothing to do, all finished"; exit 0; }
        # Clusters limit the array size (often 1000): equal blocks of at most 900 that run side by side, 60 tasks at once in all.
        blocks=$(( (n + 899) / 900 )); size=$(( (n + blocks - 1) / blocks )); at_once=$(( 60 / blocks ))
        for ((b = 0; b < blocks; b++)); do
            part=${file%.txt}_$b.txt
            sed -n "$((b * size + 1)),$(((b + 1) * size))p" "$file" > "$part"
            PYTHON=cluster/vera/python TASKS=$part sbatch -A C3SE2026-1-12 -p vera \
                --array=1-$(wc -l < "$part" | tr -d " ")%$at_once cluster/grad_final_array.sbatch
        done ;;
    check)
        left=$(todo | wc -l | tr -d " "); total=$(wc -l < "$LIST" | tr -d " ")
        echo "$((total - left)) of $total finished, $left not finished"
        todo | awk '{c[$4]++} END {for (s in c) print "  seed " s ": " c[s] " left"}' | sort ;;
    *) echo "usage: bash cluster/grad_final.sh pack | run | check" >&2; exit 1 ;;
esac
