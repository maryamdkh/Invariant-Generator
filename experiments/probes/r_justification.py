"""Why r = 2 in test 1 (e_n <= max(r e_ref, floor)) (RESEARCH_LOG 118).

1. Error ratio e_n / e_ref for sizes n that have ENOUGH variables vs sizes
   that are MISSING one or more. Feynman: enough = n >= gradient rank of the
   formula (number of linear input combinations y depends on); set a:
   enough = n >= true number of groups. e = max(train, val) NRMSE, as the
   rule uses. Only equations whose reference passes the 0.04 gate.
2. Replay of the frozen rule with r in {1.25, 1.5, 2, 3, 5, 10} (knee 1.25,
   largest-size check, floor 1e-3, gate as today), scored as in
   utol_rule_replay.py.

    uv run python experiments/probes/r_justification.py \
        > experiments/outputs/r_justification.txt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import stage1_rule_replay as r  # noqa: E402
from utol_rule_replay import LEVELS, ROOT, grad_rank  # noqa: E402

RS = [1.25, 1.5, 2.0, 3.0, 5.0, 10.0]


def fit(x: dict, m: str) -> float:
    return max(float(x["train_metrics"][m]), float(x["test_metrics"][m]))


def pct(v: list[float]) -> str:
    if not v:
        return "none"
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return f"n={len(v):4d}  5% {q[0]:6.2f}  25% {q[1]:6.2f}  median {q[2]:6.2f}  75% {q[3]:6.2f}  95% {q[4]:7.2f}"


def ratios(items):
    """items: (s1, k) with k = smallest sufficient n. Returns (enough, missing)."""
    enough, missing = [], []
    for s1, k in items:
        m = s1["metric"]
        ref = fit(s1["reference"], m)
        if ref > 0.04:
            continue
        for x in s1["runs"]:
            (enough if x["n"] >= k else missing).append(fit(x, m) / ref)
    return enough, missing


def set_a_items():
    out = []
    for m in json.loads(Path("data/synthetic/sa/manifest.json").read_text()):
        eq, d = m["equation_id"], len(m["variables"])
        for run in ("unify_sa_nogate", "unify_sa"):
            p = ROOT / run / "seed42" / eq / eq / "stage1" / "adaptive_stage1_summary.json"
            if p.exists():
                out.append((d, m["n_true_groups"] if m["n_true_groups"] < d else None, json.loads(p.read_text())))
                break
    return out


def main() -> None:
    data = {lv: r.load_level(*spec) for lv, spec in LEVELS.items()}
    sa = set_a_items()

    print("1. e_n / e_ref (e = max(train, val) NRMSE), references <= 0.04 only")
    all_e, all_m = [], []
    for lv, v in data.items():
        e, mi = ratios([(d["s1"], grad_rank(lv, eq)) for eq, d in v.items()])
        all_e += e
        all_m += mi
        print(f"  {lv:8s} enough   {pct(e)}")
        print(f"  {'':8s} missing  {pct(mi)}")
    e, mi = ratios([(s1, w if w is not None else d) for d, w, s1 in sa])
    print(f"  {'set a':8s} enough   {pct(e)}")
    print(f"  {'':8s} missing  {pct(mi)}")
    all_e += e
    all_m += mi
    print(f"  {'all':8s} enough   {pct(all_e)}")
    print(f"  {'':8s} missing  {pct(all_m)}")
    for t in RS:
        print(f"  r = {t:<5g} passes {100 * np.mean(np.array(all_e) <= t):5.1f}% of 'enough' sizes, "
              f"{100 * np.mean(np.array(all_m) <= t):5.1f}% of 'missing' sizes")

    print("\n2. Replay with other r (knee 1.25, largest-size check, floor 1e-3, gate as today)")
    print("   Feynman recovered low-high (orig / L1 / L2 / L3) | below rank | set a correct | yield n")
    surf = []
    for p in sorted(Path("experiments/outputs/unified_rule_yield").glob("*.json")):
        y = json.loads(p.read_text())
        mk = lambda v: {"train_metrics": {"nrmse": v}, "test_metrics": {"nrmse": v}}  # noqa: E731
        surf.append((4 if y["surface"] == "yld2004" else 5,
                     {"metric": "nrmse", "reference": mk(y["reference_nrmse"]),
                      "runs": [dict(n=int(n), **mk(v)) for n, v in y["curve"]]}))
    for t in RS:
        rule = dict(factor=t, floor=1e-3, knee=1.25, last_check=True)
        cells, bads = [], []
        for lv, v in data.items():
            rec = unk = bad = 0
            for eq, d in v.items():
                e_, s1 = d["entry"], d["s1"]
                new = r.replay(s1, e_["n_inputs"] - 1, **rule, gate=0.04)
                if isinstance(new, int) and new < grad_rank(lv, eq):
                    bad += 1
                elif new == "unknown" or (new is not None and new != s1.get("selected_n")):
                    unk += 1
                elif new is None:
                    rec += bool(d.get("base_rec", False))
                else:
                    rec += bool(e_.get("pipeline", {}).get("numerical_recovery"))
            cells.append(f"{rec}-{rec + unk}")
            bads.append(str(bad))
        sa_ok = sum(r.replay(s1, d - 1, **rule, gate=None) == w for d, w, s1 in sa)
        sa_unk = sum(r.replay(s1, d - 1, **rule, gate=None) == "unknown" for d, w, s1 in sa)
        yn = [str(r.replay(s1, nm, **rule, gate=None)) for nm, s1 in surf]
        print(f"  r = {t:<5g} {' / '.join(cells):28s} | {'/'.join(bads):9s} | {sa_ok} (+{sa_unk} unknown) | {' '.join(yn)}")


if __name__ == "__main__":
    main()
