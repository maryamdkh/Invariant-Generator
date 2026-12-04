"""Where does ours (frozen Stage 1 rule) still lose to FEY-B (PySR alone on the
original inputs, the ceiling for an encoder that undoes the redundancy)?

For each level, every equation FEY-B recovers and ours does not is put in one
bucket, in this order:

    gated      reference-fit gate: no reduction, PySR on the redundant inputs
    n<d / n>d  Stage 1 chose the wrong number of encoded variables
    rows       n = d but Stage 2 rows are not the true sums (span / other)
    pysr-cap   n = d, rows exact, PySR hit the 1 h cap
    pysr-near  n = d, rows exact, finished, fresh error < 1e-3 (near miss)
    pysr-other n = d, rows exact, PySR finished with a wrong formula

Original/L1/L2 use the replayed frozen rule (stage1_rule_replay.py; gated
rows = PySR alone on the same inputs), L3 the actual run.

    uv run python experiments/probes/fey_ladder_gap.py > experiments/outputs/fey_ladder_gap.txt
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fey_redundant_score import row_class  # noqa: E402
from stage1_rule_replay import load_level, replay  # noqa: E402

RESULTS = Path("results/feynman_benchmark")
FROZEN = dict(factor=2.0, floor=1e-3, knee=1.25, last_check=True, gate=0.04)
LEVELS = {
    "original": (["fey_a"], "feyb_paper", None),
    "L1": (["fey_l1_a2", "fey_l1_a3"], "fey_l1_b", "data/feynman_redundant/L1"),
    "L2": (["fey_l2_a"], "fey_l2_b", "data/feynman_redundant/L2"),
    "L3": (["fey_l3_a"], "fey_l3_b", "data/feynman_redundant/L3"),
}


def load_base(run: str) -> dict[str, dict]:
    out = {}
    for p in (RESULTS / run / "seed42").glob("*/benchmark_summary.json"):
        e = json.loads(p.read_text())[0]
        out[e["equation_id"]] = e.get("baseline", {})
    return out


def main() -> None:
    feyb = load_base("feyb_paper")
    rec = lambda r: bool(r and r.get("numerical_recovery"))
    for name, (runs, base_run, data_dir) in LEVELS.items():
        level = load_level(runs, base_run)
        base = load_base(base_run)
        buckets: dict[str, list[str]] = {}
        total = 0
        for eq, d in sorted(level.items()):
            e, s1 = d["entry"], d["s1"]
            pipe = e.get("pipeline", {})
            n_sel = replay(s1, e["n_inputs"] - 1, **FROZEN) if name != "L3" else s1.get("selected_n")
            ours = rec(base.get(eq)) if n_sel is None else rec(pipe)
            total += ours
            if ours or not rec(feyb.get(eq)):
                continue
            short = eq.removeprefix("feynman_")
            if data_dir is None:
                dvar = e["n_inputs"]
                cls = "pure"
            else:
                meta = json.loads((Path(data_dir) / f"{eq}.json").read_text())
                dvar = len(meta["original_variables"])
                cls = row_class(pipe["exponents"], meta) if pipe.get("snapped") and pipe.get("exponents") else "other"
            if n_sel is None:
                b = "gated"
            elif n_sel < dvar:
                b = "n<d"
            elif n_sel > dvar:
                b = "n>d"
            elif cls != "pure":
                b = f"rows ({cls})"
            elif (pipe.get("pysr_seconds") or 0) >= 3500:
                b = "pysr-cap"
            elif (pipe.get("fresh_sample_relative_l2") or 1) < 1e-3:
                b = "pysr-near"
            else:
                b = "pysr-other"
            tb = feyb[eq].get("pysr_seconds", float("nan"))
            buckets.setdefault(b, []).append(f"{short}(d{dvar},FEY-B {tb:.0f}s)")
        gap = sum(len(v) for v in buckets.values())
        print(f"== {name}: ours {total}, FEY-B-recovered but ours not: {gap}")
        for b, eqs in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
            print(f"   {b:14s} {len(eqs):2d}  {' '.join(eqs)}")
        print()


if __name__ == "__main__":
    main()
