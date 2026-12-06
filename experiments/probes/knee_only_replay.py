"""Replay: knee rule alone (no 2x-reference acceptance) vs the frozen rule.

Knee-only = start at n = 1, accept the first n whose next size (n + 1, or the
reference for the last n) improves the fit by <= 1.25x. Implemented as the
frozen replay with the acceptance factor set to infinity. Reads the same seed-42
Stage 1 summaries as stage1_rule_replay.py (original / L1 / L2).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stage1_rule_replay as r  # noqa: E402

FROZEN = dict(factor=2.0, floor=1e-3, knee=1.25, last_check=True, gate=None)
KNEE_ONLY = dict(FROZEN, factor=1e12)

for level, spec in r.LEVELS.items():
    data = r.load_level(*spec)
    diff = []
    for eq, d in sorted(data.items()):
        s1, n_max = d["s1"], d["entry"]["n_inputs"] - 1
        a, b = r.replay(s1, n_max, **FROZEN), r.replay(s1, n_max, **KNEE_ONLY)
        if a == b:
            continue
        runs = {x["n"]: x for x in s1["runs"]}
        ref = float(s1["reference"]["test_metrics"]["nrmse"])
        ratio = float(runs[b]["test_metrics"]["nrmse"]) / ref if b in runs else float("nan")
        curve = [round(float(runs[n]["test_metrics"]["nrmse"]), 4) for n in sorted(runs)]
        diff.append(f"  {eq.removeprefix('feynman_'):10s} frozen n {a}  knee-only n {b}  "
                    f"knee-only error / reference {ratio:5.1f}  curve {curve}")
    print(f"{level}: {len(data)} equations, knee-only differs on {len(diff)}")
    print("\n".join(diff))
