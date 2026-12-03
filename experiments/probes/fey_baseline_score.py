"""Score a PySR-alone run on a redundant Feynman level against other PySR-alone runs.

Recovery = numerical (fresh relative L2 < 1e-6), as in the benchmark summaries.
Equations whose task produced no summary (e.g. a crashed task) are reported
as missing, not as lost. d = number of original variables.

    uv run python experiments/probes/fey_baseline_score.py \
        --run fey_l3_b --compare fey_l1_b feyb_paper --level L3 \
        --out experiments/outputs/fey_l3_b_score.txt
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path("results/feynman_benchmark")
DATA = Path("data/feynman_redundant")


def load(run: str) -> dict[str, dict]:
    out = {}
    for path in sorted((RESULTS / run / "seed42").glob("*/benchmark_summary.json")):
        entry = json.loads(path.read_text())[0]
        out[entry["equation_id"]] = entry.get("baseline", {})
    return out


def rec(res: dict | None) -> bool:
    return bool(res and res.get("numerical_recovery"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="fey_l3_b")
    p.add_argument("--compare", nargs="+", default=["fey_l1_b", "feyb_paper"])
    p.add_argument("--level", default="L3")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    manifest = json.loads((DATA / a.level / "manifest.json").read_text())
    eqs = [m["equation_id"] for m in manifest]
    d_of = {m["equation_id"]: len(m["original_variables"]) for m in manifest}
    run = load(a.run)
    others = {name: load(name) for name in a.compare}
    lines: list[str] = []
    say = lines.append

    have = [e for e in eqs if e in run]
    missing = [e for e in eqs if e not in run]
    n_rec = sum(rec(run[e]) for e in have)
    say(f"{a.run} ({a.level}): {len(have)}/{len(eqs)} tasks with results, missing: {missing}")
    say(f"Recovered: {n_rec}/{len(have)} scored ({n_rec}/{len(eqs)} counting missing as not recovered)")
    for name, o in others.items():
        both = [e for e in have if e in o]
        ro = sum(rec(o[e]) for e in both)
        gained = [e for e in both if rec(run[e]) and not rec(o[e])]
        lost = [e for e in both if rec(o[e]) and not rec(run[e])]
        say(f"  vs {name} on the same {len(both)}: {name} {ro}, {a.run} {sum(rec(run[e]) for e in both)}; "
            f"gained {len(gained)} {gained}, lost {len(lost)}")
        ro_all = sum(rec(o.get(e)) for e in eqs)
        say(f"    {name} on all {len(eqs)}: {ro_all}")

    say("\nBy d (original variables): " + " / ".join([a.run, *a.compare]) + "  [n scored]")
    by_d: dict[int, list[str]] = defaultdict(list)
    for e in have:
        by_d[d_of[e]].append(e)
    for d in sorted(by_d):
        es = by_d[d]
        cells = [str(sum(rec(run[e]) for e in es))] + [str(sum(rec(o.get(e)) for e in es)) for o in others.values()]
        say(f"  d={d}: {' / '.join(cells)}  [{len(es)}]")

    t = np.array([run[e].get("pysr_seconds", np.nan) for e in have], dtype=float)
    say(f"\nTime: {int(np.sum(t >= 3500))} of {len(have)} searches ran the full hour (>= 3500 s)")
    for name, o in others.items():
        to = np.array([o[e].get("pysr_seconds", np.nan) for e in have if e in o], dtype=float)
        say(f"  {name}: {int(np.sum(to >= 3500))} full-hour on the same equations")
    kept = [e for e in have if rec(run[e])]
    if kept:
        say(f"  median time on the {len(kept)} recovered: {np.median([run[e]['pysr_seconds'] for e in kept]):.0f} s")

    err = np.array([run[e].get("fresh_sample_relative_l2", np.nan) for e in have if not rec(run[e])], dtype=float)
    err = err[np.isfinite(err)]
    if err.size:
        say(f"Not recovered ({err.size}): median fresh error {np.median(err):.1e}; "
            f"near misses (< 1e-3): {int(np.sum(err < 1e-3))}")
    sym = sum(bool(run[e].get("symbolic_recovery")) for e in have)
    say(f"Symbolic check passes on {sym}")

    text = "\n".join(lines)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
