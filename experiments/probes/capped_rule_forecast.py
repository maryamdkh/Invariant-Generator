"""Forecast of ladder recovery for the capped Stage 1 rule (RESEARCH_LOG 141). Not a result.

Per equation, from the real seeds 43-46: right n -> rate of PySR alone on the
ORIGINAL inputs (with the right variables ours equals it: 295/297, 279/284,
285/289); no reduction -> rate of PySR alone on the redundant inputs;
n > want -> original-input rate; n < want -> 0 (pessimistic).
First line per level = same recipe on the frozen rule, against the real mean.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import dec_cmp_replay as D  # noqa: E402
from capped_rule_replay import capped, cls  # noqa: E402

FEY = Path("results/feynman_benchmark")


def rates(run, arm):
    out = {}
    for s in (43, 44, 45, 46):
        for p in (FEY / run / f"seed{s}").glob("*/benchmark_summary.json"):
            e = json.loads(p.read_text())[0]; out.setdefault(e["equation_id"], []).append(bool(e[arm].get("numerical_recovery")))
    return {k: np.mean(v) for k, v in out.items()}


orig = rates("seeds_orig_b", "baseline")
print(f"ceiling (PySR alone, original inputs, seeds 43-46): {100 * np.mean(list(orig.values())):.1f}%")
real = {"L1": (336, 475), "L2": (308, 476), "L3": (326, 476)}
for k in ("orig", "L1", "L2", "L3"):
    red = orig if k == "orig" else rates(f"seeds_{k}_b", "baseline")
    if k in real: print(f"{k}: real ours seeds 43-46 {100 * real[k][0] / real[k][1]:.1f}%, PySR alone {100 * np.mean(list(red.values())):.1f}%")
    for c, lab in (("S", "[64,64]"), ("B", "[256]*3")):
        data = D.load_sweeps(D.FEY[k][c], k)
        for r, f in (("frozen", lambda d: D.ours(d, .04)), ("capped", lambda d: capped(d, .04))):
            tot = sum({"ok": orig[e], "n>want": orig[e], "none": red[e], "unknown": red[e], "n<want": 0, "reduced": 0}[cls(d, f(d))]
                      if d["want"] is not None or f(d) is not None else red[e] for e, d in data.items())
            print(f"   {lab} {r}: forecast {100 * tot / len(data):.1f}%")
