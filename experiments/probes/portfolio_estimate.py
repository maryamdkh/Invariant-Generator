"""Estimate a 50/50 portfolio (PySR on the encoded groups and PySR on the raw
inputs, 30 min each, keep the lower validation RMSE) from existing 1 h runs.

An equation counts as recovered by an arm at half budget if that arm's 1 h
run recovered it within the half budget (pysr_seconds <= limit). Recovery
means relative L2 < 1e-6, which fits far better than any non-recovered
candidate, so validation would pick it. Upper-bound caveats: PySR is not
deterministic across budgets; a 30 min search is not the first 30 min of a
1 h search. No-reduction rows: groups = raw, so the whole hour goes to raw.

    uv run python experiments/probes/portfolio_estimate.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RESULTS = Path("results/feynman_benchmark")
LEVELS = {
    "original": (["fey_a"], "feyb_paper"),
    "L1": (["fey_l1_a2", "fey_l1_a3"], "fey_l1_b"),
    "L2": (["fey_l2_a"], "fey_l2_b"),
}


def load(run: str, arm: str) -> dict[str, dict]:
    out = {}
    for path in sorted((RESULTS / run / "seed42").glob("*/benchmark_summary.json")):
        e = json.loads(path.read_text())[0]
        out[e["equation_id"]] = e.get(arm, {})
    return out


def ok(r: dict, limit: float) -> bool:
    return bool(r.get("numerical_recovery")) and float(r.get("pysr_seconds", 1e9)) <= limit


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--half", type=float, default=1800.0)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    lines = []
    for level, (ours_runs, base_run) in LEVELS.items():
        ours: dict[str, dict] = {}
        for r in ours_runs:  # later runs override (A3 over A2)
            ours.update(load(r, "pipeline"))
        base = load(base_run, "baseline")
        eqs = sorted(base)
        n_ours = n_base = n_port = 0
        for e in eqs:
            g, b = ours.get(e, {}), base[e]
            if not g.get("reduction"):
                g_full = b  # pipeline hands the problem to PySR unchanged
                port = ok(b, 3600)
            else:
                g_full = g
                port = ok(g, a.half) or ok(b, a.half)
            n_ours += bool(g_full.get("numerical_recovery"))
            n_base += bool(b.get("numerical_recovery"))
            n_port += port
        lines.append(f"{level:8s} PySR alone {n_base:3d}  ours (pipeline) {n_ours:3d}  "
                     f"portfolio 50/50 estimate {n_port:3d}   (of {len(eqs)})")
    text = "\n".join(lines)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
