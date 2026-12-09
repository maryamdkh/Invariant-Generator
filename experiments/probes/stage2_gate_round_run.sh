#!/usr/bin/env bash
# S2 runner (RESEARCH_LOG 120): gate_round on the yield cases, 22 Feynman L1
# dev equations (every 5th reduced equation of fey_l1_s1) and 14 set a
# problems (2 per input size), plus the current method ("old") on the
# Feynman and set a cases. Logs: experiments/outputs/stage2_gate_round_logs/.
#   bash experiments/probes/stage2_gate_round_run.sh [PARALLEL]
set -u
cd "$(dirname "$0")/../.."
PAR="${1:-4}"
LOGS=experiments/outputs/stage2_gate_round_logs
mkdir -p "$LOGS"
PROBE=experiments/probes/stage2_gate_round_probe.py

uv run python "$PROBE" --list > "$LOGS/all_cases.txt"
{
  for c in vm25 vm100 hill rh2 rh3 cb2001; do echo "$c gate_round"; done
  grep '^fey:' "$LOGS/all_cases.txt" | awk 'NR % 5 == 1 {print $1}' > "$LOGS/fey_cases.txt"
  grep '^sa:' "$LOGS/all_cases.txt" | awk '{split($1, a, "_"); if (++seen[a[2]] <= 2) print $1}' > "$LOGS/sa_cases.txt"
  for c in $(cat "$LOGS/fey_cases.txt" "$LOGS/sa_cases.txt"); do echo "$c gate_round"; echo "$c old"; done
} > "$LOGS/jobs.txt"

run_one() {
  case_name="$1"; variant="$2"
  log="$LOGS/${case_name/:/_}_${variant}.log"
  if uv run python "$PROBE" "$case_name" "$variant" > "$log" 2>&1; then
    echo "ok   $case_name $variant" >> "$LOGS/done.txt"
  else
    echo "FAIL $case_name $variant" >> "$LOGS/done.txt"
  fi
}
export -f run_one
export LOGS PROBE
xargs -P "$PAR" -L 1 bash -c 'run_one "$0" "$1"' < "$LOGS/jobs.txt"
uv run python "$PROBE" --report > /dev/null
echo "all done" >> "$LOGS/done.txt"
