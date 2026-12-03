"""Score FEY-A (ours on the original Feynman inputs) against FEY-B.

Stage 1 searches n = 1 .. d-1 (a reduction needs fewer encoded variables than
inputs). With no reduction the pipeline has nothing to add and hands the
problem to PySR unchanged, so, as in experiment_summary.py and
merge_feynman_benchmark.py, that row reports the PySR-alone result (FEY-B,
same split, budget and seed).

    uv run python experiments/probes/fey_a_score.py --out experiments/outputs/fey_a_score.txt
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

RESULTS = Path("results/feynman_benchmark")


def load(run: str) -> dict[str, dict]:
    out = {}
    for path in sorted((RESULTS / run / "seed42").glob("*/benchmark_summary.json")):
        entry = json.loads(path.read_text())[0]
        out[entry["equation_id"]] = entry
    return out


def rec(r: dict) -> bool:
    return bool(r.get("numerical_recovery"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="fey_a")
    p.add_argument("--baseline", default="feyb_paper")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    ours, base = load(a.run), load(a.baseline)
    lines: list[str] = []
    say = lines.append

    red = [e for e in ours if ours[e]["pipeline"].get("reduction")]
    nored = [e for e in ours if e not in red]
    final = {e: (ours[e]["pipeline"] if e in red else base[e]["baseline"]) for e in ours}
    n_ours = sum(rec(final[e]) for e in ours)
    n_base = sum(rec(base[e]["baseline"]) for e in ours)
    say(f"{a.run}: {len(ours)} equations; Stage 1 reduced (n < d) on {len(red)}, no reduction on {len(nored)}")
    say(f"Recovered: ours {n_ours}/{len(ours)} (no-reduction rows = PySR alone), PySR alone {n_base}/{len(ours)}")
    say(f"Target used by Stage 1: {Counter(ours[e]['pipeline'].get('stage1_target_choice', {}).get('stage1_target') for e in ours)}")

    say(f"\nThe {len(red)} reduced equations: ours {sum(rec(final[e]) for e in red)}, "
        f"PySR alone {sum(rec(base[e]['baseline']) for e in red)}")
    say("  equation  d  n  ours (err, PySR s)  PySR alone (err, s)")
    for e in sorted(red):
        o, b = ours[e]["pipeline"], base[e]["baseline"]
        d = ours[e]["n_inputs"]
        say(f"  {e.removeprefix('feynman_'):12s} {d} {o.get('selected_n')}  "
            f"{'yes' if rec(o) else 'no '} ({o.get('fresh_sample_relative_l2', float('nan')):.1e}, {o.get('pysr_seconds', float('nan')):.0f})  "
            f"{'yes' if rec(b) else 'no '} ({b.get('fresh_sample_relative_l2', float('nan')):.1e}, {b.get('pysr_seconds', float('nan')):.0f})")
        rows = o.get("exponents") or o.get("rows")
        if rows:
            say(f"      rows: {rows}")
    gained = [e for e in red if rec(final[e]) and not rec(base[e]["baseline"])]
    lost = [e for e in red if rec(base[e]["baseline"]) and not rec(final[e])]
    say(f"Gained {gained}; lost {lost}")
    s1 = [ours[e]["pipeline"].get("stage1_seconds", np.nan) for e in ours]
    say(f"\nStage 1 time: median {np.nanmedian(s1):.0f} s (spent even when it finds no reduction)")

    text = "\n".join(lines)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
