"""Score GRAD-FINAL (RESEARCH_LOG 144): gradient directions vs the trained encoder, final setting.

Runs that ours does not reduce count as PySR alone for both, as in paper_final_score.py.
"same inputs" = Stage 2 gives PySR the same rows (up to order) and the same n.

    uv run python experiments/probes/grad_final_score.py > experiments/outputs/grad_final_score.txt
    (--partial scores only the finished tasks)
"""
from __future__ import annotations
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from paper_final_score import NAMES, baseline  # noqa: E402
from paper_runs_score import SEEDS, read  # noqa: E402

partial = "--partial" in sys.argv
rng = np.random.default_rng(0)
for lv in NAMES:
    A, O, G = ([], [], []); per = defaultdict(list); same = [0, 0, 0]; diff = [0, 0, 0]; right = missing = reduced = 0
    for s in SEEDS:
        P, B = read(f"final_{lv}_a", s, "pipeline"), baseline(lv, s)
        a = o = g = 0
        for eq, p in P.items():
            alone = bool(B[eq]["numerical_recovery"])
            if not p["reduction"]:
                a += alone; o += alone; g += alone; per[eq].append(0); continue
            reduced += 1
            f = Path(f"results/grad_final/seed{s}/{lv}/{eq}.json")
            r = json.loads(f.read_text()) if f.exists() else None
            if r is None or r.get("smoke"):
                missing += 1; continue
            assert r["n"] == p["selected_n"] and r["seed"] == s and r["config"].endswith("final/feynman.toml"), f
            mine, theirs = bool(p["numerical_recovery"]), bool(r["numerical_recovery"])
            a += alone; o += mine; g += theirs; per[eq].append(mine - theirs)
            right += r["sin_vs_truth"] is not None and r["sin_vs_truth"] < 1e-6
            eqal = bool(p.get("snapped")) and bool(r["snapped"]) and sorted(p["exponents"]) == sorted(r["exponents"])
            box = same if eqal else diff
            box[0] += 1; box[1] += mine; box[2] += theirs
        A.append(a / 1.19); O.append(o / 1.19); G.append(g / 1.19)
    if missing and not partial:
        sys.exit(f"{lv}: {missing} of {reduced} results missing (use --partial to look anyway)")
    v = np.array([np.mean(x) for x in per.values()]); idx = rng.integers(0, len(v), (20000, len(v)))
    lo, hi = np.percentile(v[idx].mean(1) * 100, [2.5, 97.5]); sd = lambda x: f"{np.mean(x):.1f} +- {np.std(x, ddof=1):.1f}%"
    print(f"{lv}: alone {sd(A)}  gradient {sd(G)}  ours {sd(O)}  ours - gradient {v.mean() * 100:+.1f} [{lo:+.1f}, {hi:+.1f}]" + (f"  MISSING {missing}/{reduced}" if missing else ""))
    print(f"    same PySR inputs {same[0]}: ours {same[1]}, gradient {same[2]} | different inputs {diff[0]}: ours {diff[1]}, gradient {diff[2]} | gradient rows exactly right {right}")
