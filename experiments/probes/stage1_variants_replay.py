"""Replay candidate simplifications of the unified Stage 1 rule (RESEARCH_LOG 117).

Variants discussed with the author after the supervisor's utol comment:
  - floor = utol      : test 1 passes if e_n <= max(2 e_ref, utol) (utol in
                        place of the fixed floor 1e-3)
  - one ratio rho     : the 2x factor and the 1.25 knee replaced by one ratio
                        (factor = knee = rho)
  - best-fit gate     : no compression only if NO network in the sweep
                        (reference or any n) reaches NRMSE 0.04; applied to
                        every dataset instead of Feynman only
All other settings as the frozen rule. Offline, on saved curves; no
retraining. Scoring as utol_rule_replay.py (Feynman: same n -> run result,
no compression -> PySR alone, n below the gradient rank -> not recovered,
other n -> unknown; set a: correct n; yield: chosen n).

    uv run python experiments/probes/stage1_variants_replay.py \
        > experiments/outputs/stage1_variants_replay.txt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stage1_rule_replay as r  # noqa: E402
from utol_rule_replay import LEVELS, ROOT, grad_rank  # noqa: E402

BASE = dict(factor=2.0, floor=1e-3, knee=1.25, last_check=True)


def best_fit(s1: dict) -> float:
    m = s1["metric"]
    fits = [max(float(x["train_metrics"][m]), float(x["test_metrics"][m])) for x in [s1["reference"], *s1["runs"]]]
    return min(fits)


def make(rule: dict, gate: str | None):
    """gate: None (off), 'ref' (reference <= 0.04), 'best' (best fit in sweep
    <= 0.04), 'chosen' (the chosen n itself must fit to 0.04)."""
    def f(s1, n_max):
        if gate == "best" and best_fit(s1) > 0.04:
            return None
        n = r.replay(s1, n_max, **rule, gate=0.04 if gate == "ref" else None)
        if gate == "chosen" and isinstance(n, int):
            m = s1["metric"]
            x = next(x for x in s1["runs"] if x["n"] == n)
            if max(float(x["train_metrics"][m]), float(x["test_metrics"][m])) > 0.04:
                return None
        return n
    return f


def variants(feynman: bool):
    """(name, rule-fn). Gate as today: 'ref' on Feynman, off elsewhere."""
    g = "ref" if feynman else None
    out = [("frozen (today)", make(BASE, g))]
    for u in (5e-3, 1e-2, 2e-2):
        out.append((f"floor = utol {u:g}", make(dict(BASE, floor=u), g)))
    for rho in (1.25, 1.5, 2.0):
        out.append((f"one ratio {rho:g}", make(dict(BASE, factor=rho, knee=rho), g)))
    out.append(("best-fit gate, all data", make(BASE, "best")))
    out.append(("chosen-n gate, all data", make(BASE, "chosen")))
    out.append(("chosen-n gate + floor 0.01", make(dict(BASE, floor=1e-2), "chosen")))
    for u in (5e-3, 1e-2):
        out.append((f"best gate + floor {u:g}", make(dict(BASE, floor=u), "best")))
    out.append(("best gate + floor .01 + ratio 1.5", make(dict(BASE, floor=1e-2, factor=1.5, knee=1.5), "best")))
    return out


def feynman(say) -> None:
    say("FEYNMAN: recovered low-high (high adds unknowns) | choices below gradient rank, per level")
    data = {lv: r.load_level(*spec) for lv, spec in LEVELS.items()}
    say(f"  {'PySR alone':34s} " + "  ".join(
        f"{lv} {sum(d.get('base_rec', False) for d in v.values()):3d}    " for lv, v in data.items()))
    for name, rule in variants(True):
        cells, ranks, diffs = [], [], []
        for lv, v in data.items():
            rec = unk = bad = 0
            for eq, d in v.items():
                e, s1 = d["entry"], d["s1"]
                actual = s1.get("selected_n")
                new = rule(s1, e["n_inputs"] - 1)
                if isinstance(new, int) and new < grad_rank(lv, eq):
                    bad += 1
                    continue
                if new == "unknown" or (new is not None and new != actual):
                    unk += 1
                elif new is None:
                    rec += bool(d.get("base_rec", False))
                else:
                    rec += bool(e.get("pipeline", {}).get("numerical_recovery"))
            cells.append(f"{lv} {rec:3d}-{rec + unk:<3d}")
            if name.startswith(("floor = utol 0.01", "chosen-n gate, all")):
                diffs.extend(f"{lv}:{eq.removeprefix('feynman_')} run {d['s1'].get('selected_n')} -> "
                             f"{rule(d['s1'], d['entry']['n_inputs'] - 1)}"
                             for eq, d in v.items()
                             if rule(d["s1"], d["entry"]["n_inputs"] - 1)
                             != make(BASE, "ref")(d["s1"], d["entry"]["n_inputs"] - 1))
            ranks.append(str(bad))
        say(f"  {name:34s} " + "  ".join(cells) + "  | below rank " + "/".join(ranks))
        if diffs:
            say("      differs from frozen: " + "; ".join(diffs))


def set_a(say) -> None:
    say("\nSET A (70): correct n / unknown (beyond sweep)")
    manifest = json.loads(Path("data/synthetic/sa/manifest.json").read_text())
    have = []
    for m in manifest:
        eq, d = m["equation_id"], len(m["variables"])
        want = m["n_true_groups"] if m["n_true_groups"] < d else None
        for run in ("unify_sa_nogate", "unify_sa"):
            p = ROOT / run / "seed42" / eq / eq / "stage1" / "adaptive_stage1_summary.json"
            if p.exists():
                have.append((d, want, json.loads(p.read_text())))
                break
    for name, rule in variants(False):
        picks = [(rule(s1, d - 1), w) for d, w, s1 in have]
        ok = sum(n == w for n, w in picks)
        unk = sum(n == "unknown" for n, _ in picks)
        say(f"  {name:34s} correct {ok:2d}  unknown {unk:2d}")


def yield_surfaces(say) -> None:
    say("\nYIELD: chosen n (validation NRMSE only; train taken = validation)")
    surf = []
    for p in sorted(Path("experiments/outputs/unified_rule_yield").glob("*.json")):
        y = json.loads(p.read_text())
        mk = lambda v: {"train_metrics": {"nrmse": v}, "test_metrics": {"nrmse": v}}  # noqa: E731
        s1 = {"metric": "nrmse", "reference": mk(y["reference_nrmse"]),
              "runs": [dict(n=int(n), **mk(v)) for n, v in y["curve"]]}
        surf.append((y["surface"], 4 if y["surface"] == "yld2004" else 5, s1))
    say(f"  {'':34s} " + " ".join(f"{s:>8s}" for s, _, _ in surf))
    for name, rule in variants(False):
        say(f"  {name:34s} " + " ".join(f"{str(rule(s1, nm)):>8s}" for _, nm, s1 in surf))


def main() -> None:
    lines: list[str] = []
    feynman(lines.append)
    set_a(lines.append)
    yield_surfaces(lines.append)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
