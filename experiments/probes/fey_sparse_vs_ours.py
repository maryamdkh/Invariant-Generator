"""FEY-D vs PAPER-FINAL, per equation: which equations sparse regression recovers and ours does not.

    uv run python experiments/probes/fey_sparse_vs_ours.py > experiments/outputs/fey_sparse_vs_ours.txt
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from paper_final_score import NAMES, baseline  # noqa: E402
from paper_runs_score import SEEDS, read  # noqa: E402

R = json.loads(Path("experiments/outputs/fey_sparse_linear.json").read_text())
for lv in NAMES:
    S = {r["eq"]: min(x for x in (r["poly"], r["high"], r["power"]) if x is not None) < 1e-6 for r in R if r["level"] == lv}
    n = dict.fromkeys(S, 0)
    for s in SEEDS:
        B = baseline(lv, s)
        for eq, p in read(f"final_{lv}_a", s, "pipeline").items():
            n[eq[8:]] += bool((p if p["reduction"] else B[eq])["numerical_recovery"])
    sp = [e for e in S if S[e]]
    print(f"{lv}: sparse {len(sp)}; of these ours recovers in >= 3 of 5 seeds {sum(n[e] >= 3 for e in sp)}; "
          f"ours >= 3 of 5 and sparse not {sum(n[e] >= 3 and not S[e] for e in S)}; "
          f"sparse only (ours < 3): {[(e, n[e]) for e in sp if n[e] < 3]}")
