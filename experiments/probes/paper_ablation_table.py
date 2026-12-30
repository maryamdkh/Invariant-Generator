"""Paper section 5.3: Stage 1 variants at the final setting, right n of 119 per Feynman level (RESEARCH_LOG 148).

Replay of the saved full sweeps (DEC-CMP, seed 42, equal start). No training. The sweeps end at about n* + 2.

    uv run python experiments/probes/paper_ablation_table.py > experiments/outputs/paper_ablation_table.txt
"""
from __future__ import annotations
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import dec_cmp_replay as D  # noqa: E402
from capped_rule_replay import capped, cls  # noqa: E402

INF = math.inf
data = {c: {k: D.load_sweeps(D.FEY[k][c], k) for k in D.FEY} for c in ("B", "S")}
u, tied, best = D.dev_utol(data["B"]["L1"])
rules = {
    "ours": ("B", lambda d: capped(d, .04)),
    "without test 4": ("B", lambda d: capped(d, .04, knee=INF)),
    "without test 3": ("B", lambda d: capped(d, INF, factor=INF)),
    "without the 0.04 cap": ("B", lambda d: capped(d, INF)),
    f"one fixed tolerance ({u}, chosen on L1 dev)": ("B", lambda d: D.utol_pick(d, u)),
    "[64, 64] decoder": ("S", lambda d: capped(d, .04)),
}
for name, (c, f) in rules.items():
    n = {k: [cls(d, f(d)) for d in v.values()] for k, v in data[c].items()}
    ok = [x.count("ok") for x in n.values()]
    print(f"{name:48s}", *(f"{k} {o}/{len(n[k])}" for k, o in zip(n, ok)), "| total", sum(ok),
          "| too small", sum(x.count("n<want") + x.count("reduced") for x in n.values()), "too large", sum(x.count("n>want") for x in n.values()),
          "none", sum(x.count("none") for x in n.values()), "unknown", sum(x.count("unknown") for x in n.values()))
hind = [D.best_utol(v) for v in data["B"].values()]
print("best tolerance per level in hindsight:", [h[0] for h in hind], sum(h[0] for h in hind), [D.rng(h[1]) for h in hind])
