"""How often does a bottleneck network fit better than the full-input reference?

For each equation: is the best validation NRMSE over the swept n lower than
the reference's, and the median of reference / best (RESEARCH_LOG 117).
Same saved Stage 1 summaries as utol_rule_replay.py.

    uv run python experiments/probes/reference_vs_bottleneck.py \
        > experiments/outputs/reference_vs_bottleneck.txt
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stage1_rule_replay as r  # noqa: E402
from utol_rule_replay import LEVELS, ROOT  # noqa: E402


def stats(name, items):
    better, ratios = 0, []
    for s1 in items:
        m = s1["metric"]
        if not s1["runs"]:
            continue
        ref = float(s1["reference"]["test_metrics"][m])
        best = min(float(x["test_metrics"][m]) for x in s1["runs"])
        better += best < ref
        ratios.append(ref / best)
    ratios.sort()
    print(f"{name:9s} swept {len(ratios):3d}  bottleneck beats reference {better:3d}  "
          f"median reference/best {ratios[len(ratios) // 2]:.2f}")


for lv, spec in LEVELS.items():
    stats(lv, [v["s1"] for v in r.load_level(*spec).values()])
sa = []
for m in json.loads(Path("data/synthetic/sa/manifest.json").read_text()):
    eq = m["equation_id"]
    for run in ("unify_sa_nogate", "unify_sa"):
        p = ROOT / run / "seed42" / eq / eq / "stage1" / "adaptive_stage1_summary.json"
        if p.exists():
            sa.append(json.loads(p.read_text()))
            break
stats("set a", sa)
