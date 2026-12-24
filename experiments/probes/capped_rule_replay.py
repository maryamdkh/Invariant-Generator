"""Stage 1 rule without the reference-fit gate: cap the threshold instead (RESEARCH_LOG 141).

Frozen rule:  give up when the reference is poor (NRMSE > 0.04), else pass n if
              e_n <= max(2 e_ref, 1e-3), knee 1.25.
Capped rule:  never give up on the reference; pass n if
              e_n <= max(min(2 e_ref, CAP), 1e-3), same knee, same last-n check.
A poor reference then only means that n must fit well by itself. Replayed on
the full DEC-CMP sweeps (seed 42, equal start; S = [64, 64], B = [256, 256, 256]).
The sweeps end at about n* + 2, so 'none' for a capped rule means none up to there.

    uv run python experiments/probes/capped_rule_replay.py > experiments/outputs/capped_rule_replay.txt
"""
from __future__ import annotations
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import dec_cmp_replay as D  # noqa: E402


def capped(d, cap, factor=2.0, floor=1e-3, knee=1.25):
    s1 = d["s1"]; m = s1["metric"]; ref = s1["reference"]
    rv = ref["test_metrics"][m]; att = max(ref["train_metrics"][m], rv)
    thr = max(min(factor * att, cap), floor)
    runs = {r["n"]: (r["train_metrics"][m], r["test_metrics"][m]) for r in s1["runs"]}
    cand = None
    for n in range(1, d["n_max"] + 1):
        if n not in runs:
            return "unknown"
        tr, va = runs[n]
        if cand is not None and runs[cand][1] <= knee * va:
            return D.no_red(d, cand)
        cand = n if max(tr, va) <= thr else None
    # last n: the reference plays n + 1, only when the sweep really reached inputs - 1
    if cand is not None and (d["n_max"] < d["inputs"] - 1 or runs[cand][1] <= knee * rv):
        return D.no_red(d, cand)
    return None


def cls(d, n):
    w = d["want"]
    return ("ok" if n == w else "none" if n is None else "unknown" if n == "unknown"
            else "reduced" if w is None else "n<want" if n < w else "n>want")


if __name__ == "__main__":
    for c, lab in (("S", "[64, 64]"), ("B", "[256, 256, 256]")):
        data = {k: D.load_sweeps(D.FEY[k][c], k) for k in D.FEY} | {"sa": D.load_sweeps(D.SA[c], "sa")}
        print(f"== {lab}: right n")
        rules = {"frozen (gate .04)": lambda d: D.ours(d, None if d["sa"] else 0.04)}
        rules |= {f"capped {cap}": (lambda d, cap=cap: capped(d, cap)) for cap in (0.02, 0.03, 0.04, 0.05, 0.07, 0.1)}
        for k in data:
            for d in data[k].values(): d["sa"] = k == "sa"
        for r, f in rules.items():
            print(f"  {r:18s}", " | ".join(f"{k} {c0['ok']:3d}/{len(v)} " + ",".join(f"{a} {b}" for a, b in sorted(c0.items()) if a != "ok")
                  for k, v in data.items() for c0 in [Counter(cls(d, f(d)) for d in v.values())]))
        for k, v in data.items():
            ch = [(e.replace("feynman_", ""), rules["frozen (gate .04)"](d), capped(d, .04), d["want"]) for e, d in v.items() if rules["frozen (gate .04)"](d) != capped(d, .04)]
            print(f"  {k}: changed by cap 0.04 (old, new, want):", ch)
