"""Read the unified-rule Stage 1 check on synthetic set a (run_unified_sa.sh,
RESEARCH_LOG 114): selected n under the unified rule vs SA-A's rule
(absolute NRMSE < 0.005) vs the true number of groups (manifest n_true_groups).

    uv run python experiments/probes/unified_rule_sa_read.py \
        > experiments/outputs/unified_rule_sa.txt
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path("results/feynman_benchmark")


def selected(run: str, eq: str, arm: str) -> tuple[bool, int | None]:
    p = ROOT / run / "seed42" / eq / "benchmark_summary.json"
    if not p.exists():
        return False, None
    r = json.loads(p.read_text())[0].get(arm, {})
    if "error" in r:
        return False, None
    return True, r.get("selected_n")


def main() -> None:
    manifest = json.loads(Path("data/synthetic/sa/manifest.json").read_text())
    rows = []
    for m in manifest:
        eq, true = m["equation_id"], m["n_true_groups"]
        d = len(m["variables"])
        ok_new, new = selected("unify_sa", eq, "stage1")
        ok_old, old = selected("sa_A", eq, "pipeline")
        # n_max = d - 1: a true n equal to d means "nothing to reduce" (None is right).
        want = true if true < d else None
        rows.append((eq, d, true, want, old if ok_old else "missing", new if ok_new else "missing"))
    tally = Counter()
    print("equation     d  true  old(SA-A)  new(unified)")
    for eq, d, true, want, old, new in rows:
        tally["old correct"] += old == want
        tally["new correct"] += new == want
        tally["same"] += old == new
        tally["new missing"] += new == "missing"
        flag = "" if old == new else "  <-- changed"
        print(f"{eq:11s} {d:2d}  {true:4d}  {str(old):9s}  {str(new):9s}{flag}")
    print(f"\n{len(rows)} problems: correct n (true groups; None if nothing to reduce) "
          f"old {tally['old correct']}, new {tally['new correct']}; same choice {tally['same']}; "
          f"new missing {tally['new missing']}")


if __name__ == "__main__":
    main()
