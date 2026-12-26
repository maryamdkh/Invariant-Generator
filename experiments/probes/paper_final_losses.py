"""What still goes wrong in Stage 1 of PAPER-FINAL, and old vs new on the same seeds (RESEARCH_LOG 142).

    uv run python experiments/probes/paper_final_losses.py > experiments/outputs/paper_final_losses.txt
"""
from __future__ import annotations
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from fey_redundant_score import row_class  # noqa: E402
from paper_final_score import baseline  # noqa: E402
from paper_runs_score import SEEDS, read  # noqa: E402

for lv in ["L1", "L2", "L3"]:
    c, pairs, tot = Counter(), Counter(), Counter()
    print(f"== {lv}")
    for s in SEEDS:
        new, B, T = read(f"final_{lv}_a", s, "pipeline"), baseline(lv, s), baseline("orig", s)
        old = read(f"seeds_{lv}_a", s, "pipeline") if s > 42 else {}
        for eq, p in sorted(new.items()):
            meta = json.loads(Path(f"data/feynman_redundant/{lv}/{eq}.json").read_text()); d = len(meta["original_variables"])
            alone = bool(B[eq]["numerical_recovery"]); f = lambda q: bool(q["numerical_recovery"]) if q["reduction"] else alone
            right = lambda q: bool(q["reduction"] and q["selected_n"] == d and q.get("snapped") and row_class(q["exponents"], meta) == "pure")
            if eq in old:
                tot["eqs"] += 1; tot["old"] += f(old[eq]); tot["new"] += f(new[eq]); tot["ceiling"] += bool(T[eq]["numerical_recovery"])
                tot["old right"] += right(old[eq]); tot["new right"] += right(new[eq])
            if not right(p):
                curve = {r["n"]: round(r["val_metric"], 4) for r in p["stage1_runs"]}
                n = p["selected_n"] if p["reduction"] else None
                lost = bool(T[eq]["numerical_recovery"]) and not f(p)
                kind = "none" if n is None else "n>d" if n > d else "n<d" if n < d else "rows"
                pairs[eq[8:], kind] += 1
                if lost: print(f"   lost s{s} {eq[8:]:10s} d {d} n {n} {kind:4s} curve {curve} snapped {p.get('snapped')}")
    print("  seeds 43-46:", dict(tot)); print("  not right, by equation:", {f"{e} {k}": v for (e, k), v in pairs.most_common(30)})
