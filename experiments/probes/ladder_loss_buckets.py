"""Where are the L1-L3 equations lost that PySR alone recovers on the original inputs?

Seeds 43-46 (Vera, same machine and budget in all arms). Ceiling = PySR alone on
the ORIGINAL inputs with the same seed. Every (equation, seed) the ceiling
recovers and ours does not goes in one bucket:
    no-reduction  Stage 1 kept all inputs (gate or rule), PySR on redundant inputs
    n<d, n>d      wrong number of encoded variables
    rows          n = d, rows are not the true sums
    pysr-cap      n = d, exact rows, PySR stopped by the 1 h cap
    pysr-other    n = d, exact rows, PySR finished without the formula

    uv run python experiments/probes/ladder_loss_buckets.py > experiments/outputs/ladder_loss_buckets.txt
"""
from __future__ import annotations
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from fey_redundant_score import row_class  # noqa: E402

FEY = Path("results/feynman_benchmark"); SEEDS = [43, 44, 45, 46]


def entries(run, seed):
    return {e["equation_id"]: e for p in (FEY / run / f"seed{seed}").glob("*/benchmark_summary.json")
            for e in [json.loads(p.read_text())[0]]}


def main():
    ceil = {s: {k: e["baseline"] for k, e in entries("seeds_orig_b", s).items()} for s in SEEDS}
    for lv in ["L1", "L2", "L3"]:
        lost, gain, n_all, detail = Counter(), Counter(), Counter(), defaultdict(list)
        rec_by, tot_by = Counter(), Counter()
        for s in SEEDS:
            A, B = entries(f"seeds_{lv}_a", s), entries(f"seeds_{lv}_b", s)
            for eq, e in A.items():
                p = e["pipeline"]; meta = json.loads(Path(f"data/feynman_redundant/{lv}/{eq}.json").read_text())
                d, n = len(meta["original_variables"]), p.get("selected_n")
                red = bool(p["reduction"])
                ours = bool(p["numerical_recovery"]) if red else bool(B[eq]["baseline"]["numerical_recovery"])
                if not red: b = "no-reduction"
                elif n != d: b = "n<d" if n < d else "n>d"
                elif not (p.get("snapped") and row_class(p["exponents"], meta) == "pure"): b = "rows"
                else: b = "right"
                top = bool(ceil[s][eq]["numerical_recovery"])
                tot_by[b] += 1; rec_by[b] += ours; n_all[b] += top
                if top and not ours:
                    if b == "right":
                        b = "pysr-cap" if (p.get("pysr_seconds") or 0) >= 3500 else "pysr-other"
                    lost[b] += 1; detail[b].append(eq[8:])
                if ours and not top: gain[b] += 1
        print(f"== {lv} ({sum(tot_by.values())} equation-seeds): ours {sum(rec_by.values())}, ceiling {sum(n_all.values())}, lost {sum(lost.values())}, gained {sum(gain.values())}")
        for b in tot_by: print(f"   stage 1/2 {b:13s} {tot_by[b]:4d}: ours {rec_by[b]:4d}  ceiling {n_all[b]:4d}")
        for b, c in lost.most_common(): print(f"   lost {b:13s} {c:3d}  {dict(Counter(detail[b]))}")
        print("   gained", dict(gain))


main()
