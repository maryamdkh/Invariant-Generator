#!/usr/bin/env bash
# PAPER-RUNS rerun after the Vera home file quota (60,000 files) filled and
# about 3,400 tasks failed with "Disk quota exceeded" (RESEARCH_LOG 139).
# Run from the repository root, in this order:
#   bash cluster/paper_runs_rerun.sh check    # count failed tasks and the files they left (changes nothing)
#   bash cluster/paper_runs_rerun.sh clean    # delete ONLY the output folders of failed tasks
#   bash cluster/paper_runs_rerun.sh pack     # zip cluster/logs and 3 old result folders (already on the Mac)
#   bash cluster/paper_runs_rerun.sh submit   # resubmit only the failed tasks, MAXRUN per array at once
# A task counts as done when its benchmark_summary.json (gradsub: result.json)
# exists and does not mention the quota error. Finished tasks are never touched.
set -euo pipefail
MODE=${1:-}
MAXRUN=${MAXRUN:-8}    # running tasks per array; ~10 arrays x 8 x ~100 files = ~8,000 files at peak
ACCOUNT="-A C3SE2026-1-12 -p vera"
export PYTHON=cluster/vera/python
LISTS=cluster/tasks_rerun

tasks() {  # one line per task: list|output folder|task-file line|done marker
    local level arm eq seed cfg n
    for level in orig L1 L2 L3; do
        for arm in a b; do
            while read -r eq seed; do
                echo "seeds_${level}_${arm}|results/feynman_benchmark/seeds_${level}_${arm}/seed${seed}/${eq}|${eq} ${seed}|summary"
            done < cluster/tasks_seeds_$level.txt
        done
    done
    while read -r cfg seed; do
        echo "paper_yield_a|results/yield_benchmark/paper_yield_a/seed${seed}/$(basename "$cfg" .toml)|${cfg} ${seed}|summary"
    done < cluster/tasks_yield_paper.txt
    while read -r cfg seed; do
        echo "paper_yield_b|results/yield_benchmark/paper_yield_b/seed${seed}/$(basename "$cfg" .toml)|${cfg} ${seed}|summary"
    done < cluster/tasks_yield_paper_b.txt
    while read -r level eq n; do
        echo "gradsub|results/gradsub/${level}/${eq}|${level} ${eq} ${n}|result"
    done < cluster/tasks_gradsub.txt
}

is_done() {  # output folder, marker
    if [ "$2" = result ]; then
        [ -f "$1/result.json" ]
    else
        [ -f "$1/benchmark_summary.json" ] && ! grep -q -E "Errno 122|quota exceeded" "$1/benchmark_summary.json"
    fi
}

failed() {  # list|output folder|line, for every failed task
    tasks | while IFS='|' read -r list out line marker; do
        is_done "$out" "$marker" || echo "$list|$out|$line"
    done
}

submit_list() {  # list name, file with its failed task lines
    local list=$1 file=$2 n level arm data
    n=$(wc -l < "$file" | tr -d " ")
    [ "$n" -gt 0 ] || return 0
    case "$list" in
        seeds_*)
            level=${list#seeds_}; arm=${level##*_}; level=${level%_*}
            if [ "$level" = orig ]; then data=data/feynman_all; else data=data/feynman_redundant/$level; fi
            if [ "$arm" = a ]; then
                CONFIG=configs/feynman_redundant_linear_knee_signed_gate.toml ARMS=pipeline
            else
                CONFIG=configs/feynman_pysr_paper.toml ARMS=baseline
            fi
            CONFIG=$CONFIG RUN=$list ARMS=$ARMS TIMEOUT_MINUTES=60 MANIFEST=$data/manifest.json DATA_DIR=$data \
                TASKS=$file sbatch $ACCOUNT -J seeds-$level-$arm -c 8 -t 02:00:00 --array=1-$n%$MAXRUN \
                cluster/feynman_array.sbatch
            ;;
        paper_yield_a)
            RUN=paper_yield_a ARMS=pipeline TIMEOUT_MINUTES=60 KEEP_ARTIFACTS=full TASKS=$file \
                sbatch $ACCOUNT -J paper-yield-a -c 8 -t 12:00:00 --array=1-$n%$MAXRUN cluster/yield_array.sbatch
            ;;
        paper_yield_b)
            RUN=paper_yield_b ARMS=baseline TIMEOUT_MINUTES=60 TASKS=$file \
                sbatch $ACCOUNT -J paper-yield-b -c 8 -t 02:00:00 --array=1-$n%$MAXRUN cluster/yield_array.sbatch
            ;;
        gradsub)
            TASKS=$file sbatch $ACCOUNT --array=1-$n%$MAXRUN cluster/gradsub_array.sbatch
            ;;
    esac
    echo "  submitted $list: $n tasks"
}

case "$MODE" in
    check)
        failed | while IFS='|' read -r list out line; do
            n=0; [ -d "$out" ] && n=$(find "$out" | wc -l)
            echo "$list $n"
        done | awk '{c[$1]++; f[$1]+=$2; tc++; tf+=$2}
            END {for (k in c) printf "%-16s %5d failed tasks, %7d files left behind\n", k, c[k], f[k];
                 printf "TOTAL            %5d failed tasks, %7d files left behind\n", tc, tf}' | sort
        echo "log files in cluster/logs: $(find cluster/logs -type f | wc -l)"
        ;;
    clean)
        removed=0
        while IFS='|' read -r list out line; do
            if [ -d "$out" ]; then rm -rf "$out"; removed=$((removed + 1)); fi
        done < <(failed)
        echo "removed $removed output folders of failed tasks (finished tasks untouched)"
        ;;
    pack)
        # Each folder becomes one .tar.gz (contents kept); the folder is removed only
        # after the archive reads back. pysrdiff, varcheck, snaponly are already on the Mac.
        stamp=$(date +%Y%m%d_%H%M)
        mkdir -p archive_vera
        logs=(cluster/logs/*.out)
        if [ -e "${logs[0]}" ]; then
            tar czf archive_vera/logs_$stamp.tar.gz "${logs[@]}" && tar tzf archive_vera/logs_$stamp.tar.gz > /dev/null \
                && rm -f "${logs[@]}" && echo "packed ${#logs[@]} log files -> archive_vera/logs_$stamp.tar.gz"
        fi
        for d in results/pysrdiff results/varcheck results/snaponly; do
            [ -d "$d" ] || continue
            n=$(find "$d" | wc -l)
            tar czf archive_vera/$(basename "$d").tar.gz "$d" && tar tzf archive_vera/$(basename "$d").tar.gz > /dev/null \
                && rm -rf "$d" && echo "packed $n files of $d -> archive_vera/$(basename "$d").tar.gz"
        done
        ;;
    submit)
        rm -rf "$LISTS"; mkdir -p "$LISTS"
        failed | while IFS='|' read -r list out line; do echo "$line" >> "$LISTS/$list.txt"; done
        for file in "$LISTS"/*.txt; do
            [ -e "$file" ] || { echo "nothing to rerun"; exit 0; }
            submit_list "$(basename "$file" .txt)" "$file"
        done
        ;;
    *) echo "usage: bash cluster/paper_runs_rerun.sh check | clean | pack | submit" >&2; exit 1 ;;
esac
