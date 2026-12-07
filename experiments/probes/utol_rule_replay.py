"""Replay the supervisor's absolute-tolerance rule on saved Stage 1 curves.

Supervisor's rule (2026-12-07): the user gives a tolerance utol on NRMSE.
  - If the full-input reference cannot reach utol, do not compress (give PySR
    all inputs).
  - Otherwise n* = the smallest n whose train and validation NRMSE are both
    <= utol. No reference ratio, no knee, no largest-size check.

Compared with the frozen unified rule (2x reference with floor 1e-3, knee
1.25, largest-size check; gate 0.04 on Feynman only). No retraining: reads
the curves the runs already saved.

Scoring (same as stage1_rule_replay.py):
  Feynman: same n as the run      -> the run's recovery result
           no compression          -> PySR alone on the same inputs
           another n               -> UNKNOWN (needs a rerun; not guessed)
           n beyond what was swept -> UNKNOWN (the sweep stopped at its choice)
  Set a:   correct if n = number of true groups (None if that equals d).
  Yield:   chosen n per surface (yield JSONs hold validation NRMSE only).

    uv run python experiments/probes/utol_rule_replay.py \
        > experiments/outputs/utol_rule_replay.txt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stage1_rule_replay as r  # noqa: E402

UTOLS = [1e-3, 3e-3, 5e-3, 1e-2, 2e-2, 4e-2]
FROZEN_FEY = dict(factor=2.0, floor=1e-3, knee=1.25, last_check=True, gate=0.04)
FROZEN_NOGATE = dict(FROZEN_FEY, gate=None)
LEVELS = dict(r.LEVELS, L3=(["fey_l3_a"], "fey_l3_b"))
ROOT = Path("results/feynman_benchmark")


def utol_rule(s1: dict, n_max: int, utol: float, ref_check: bool = True):
    """Selected n, None (no compression) or 'unknown' (n beyond the sweep).

    ref_check=True : reading A, no compression if the reference misses utol.
    ref_check=False: reading B, only "smallest n that reaches utol"."""
    m = s1["metric"]
    ref = s1["reference"]
    if ref_check and max(float(ref["train_metrics"][m]), float(ref["test_metrics"][m])) > utol:
        return None
    runs = {x["n"]: x for x in s1["runs"]}
    for n in range(1, n_max + 1):
        if n not in runs:
            return "unknown"
        x = runs[n]
        if float(x["train_metrics"][m]) <= utol and float(x["test_metrics"][m]) <= utol:
            return n
    return None


_RANK: dict = {}


def grad_rank(level: str, eq: str) -> int:
    """Number of linear combinations of the inputs the formula really needs:
    rank of the gradient matrix over the training samples. A linear encoder
    with fewer rows cannot represent y exactly, so no exact recovery."""
    key = (level, eq)
    if key in _RANK:
        return _RANK[key]
    import h5py
    import numpy as np
    import sympy as sp
    base = Path("data/feynman_all") if level == "original" else Path("data/feynman_redundant") / level
    meta = json.loads((base / f"{eq}.json").read_text())
    with h5py.File(base / f"{eq}.h5") as f:
        X = np.asarray(f["X"][:2000], dtype=float)
    syms = sp.symbols(meta["variables"])
    expr = sp.sympify(meta["formula"], locals=dict(zip(meta["variables"], syms)))
    cols = []
    for v in syms:
        g = sp.lambdify(syms, sp.diff(expr, v), "numpy")(*X.T)
        cols.append(np.broadcast_to(np.asarray(g, dtype=float), (len(X),)))
    G = np.stack(cols, axis=1) * X.std(axis=0)
    G = G[np.isfinite(G).all(axis=1)]
    sv = np.linalg.svd(G, compute_uv=False)
    _RANK[key] = int((sv > 1e-6 * sv[0]).sum())
    return _RANK[key]


def curve(s1: dict) -> list[float]:
    m = s1["metric"]
    return [round(float(x["test_metrics"][m]), 4) for x in sorted(s1["runs"], key=lambda x: x["n"])]


def feynman(say) -> None:
    say("=" * 78)
    say("FEYNMAN LADDER (seed 42). Recovered [compressed, unknown] per level")
    data = {lv: r.load_level(*spec) for lv, spec in LEVELS.items()}
    say("  PySR alone: " + ", ".join(
        f"{lv} {sum(d.get('base_rec', False) for d in v.values())}" for lv, v in data.items()))

    def score(level: dict, rule, lv: str = "") -> tuple[int, int, int, list[str]]:
        """recovered, compressed, unknown, notes. A choice below the formula's
        gradient rank is counted as not recovered (impossible), not unknown."""
        rec = comp = unk = 0
        notes = []
        for eq, d in level.items():
            e, s1 = d["entry"], d["s1"]
            actual = s1.get("selected_n")
            new = rule(s1, e["n_inputs"] - 1)
            if new == "unknown" or (new is not None and new != actual):
                k = grad_rank(lv, eq) if lv else None
                comp += new != "unknown"
                ref = float(s1["reference"]["test_metrics"][s1["metric"]])
                impossible = new != "unknown" and k is not None and new < k
                unk += not impossible
                notes.append(f"{eq.removeprefix('feynman_'):10s} d {e['n_inputs']:2d} rank {k}  run n {str(actual):4s} "
                             f"utol n {str(new):7s} {'IMPOSSIBLE' if impossible else 'unknown   '} "
                             f"ref {ref:.4f} curve {curve(s1)}")
                continue
            if new is None:
                rec += bool(d.get("base_rec", False))
            else:
                comp += 1
                rec += bool(e.get("pipeline", {}).get("numerical_recovery"))
        return rec, comp, unk, notes

    frozen = lambda s1, n_max: r.replay(s1, n_max, **FROZEN_FEY)  # noqa: E731
    say("  frozen rule (gate 0.04):   " + "  ".join(
        f"{lv} {s[0]:3d} [{s[1]:3d},{s[2]:2d}]" for lv, s in ((lv, score(v, frozen)) for lv, v in data.items())))
    say("  (a choice below the formula's gradient rank counts as not recovered;"
        " 'unknown' = could still go either way)")
    details = {}
    for ref_check, name in ((True, "A: reference must reach utol"), (False, "B: no reference check")):
        say(f"  Reading {name}")
        for u in UTOLS:
            rule = lambda s1, n_max, u=u, rc=ref_check: utol_rule(s1, n_max, u, rc)  # noqa: E731
            res = {lv: score(v, rule, lv) for lv, v in data.items()}
            details[(ref_check, u)] = res
            say(f"  utol {u:<6g}               " + "  ".join(
                f"{lv} {s[0]:3d} [{s[1]:3d},{s[2]:2d}]" for lv, s in res.items()))

    say("\n  Agreement with the frozen rule (same decision on how many of 119)")
    for u in UTOLS:
        cells = []
        for lv, v in data.items():
            same = sum(utol_rule(d["s1"], d["entry"]["n_inputs"] - 1, u)
                       == r.replay(d["s1"], d["entry"]["n_inputs"] - 1, **FROZEN_FEY) for d in v.values())
            cells.append(f"{lv} {same:3d}")
        say(f"  utol {u:<6g} " + "  ".join(cells))

    say("\n  Choices below the formula's gradient rank (exact recovery impossible), per level")
    rules = [("frozen", frozen)] + [
        (f"{'A' if rc else 'B'} utol {u:g}", lambda s1, n_max, u=u, rc=rc: utol_rule(s1, n_max, u, rc))
        for rc in (True, False) for u in UTOLS]
    for name, rule in rules:
        cells = []
        for lv, v in data.items():
            bad = 0
            for eq, d in v.items():
                n = rule(d["s1"], d["entry"]["n_inputs"] - 1)
                bad += isinstance(n, int) and n < grad_rank(lv, eq)
            cells.append(f"{lv} {bad:3d}")
        say(f"  {name:16s} " + "  ".join(cells))
    say("  frozen-rule cases below rank: " + "; ".join(
        f"{lv}: " + ", ".join(eq.removeprefix("feynman_") + f" (n {r.replay(d['s1'], d['entry']['n_inputs'] - 1, **FROZEN_FEY)}, rank {grad_rank(lv, eq)})"
                              for eq, d in sorted(v.items())
                              if isinstance(r.replay(d["s1"], d["entry"]["n_inputs"] - 1, **FROZEN_FEY), int)
                              and r.replay(d["s1"], d["entry"]["n_inputs"] - 1, **FROZEN_FEY) < grad_rank(lv, eq))
        for lv, v in data.items()))

    say("\n  Sanity: runs that recovered never used n below the gradient rank: " + str(all(
        d["s1"].get("selected_n") is None or not d["entry"].get("pipeline", {}).get("numerical_recovery")
        or d["s1"]["selected_n"] >= grad_rank(lv, eq) for lv, v in data.items() for eq, d in v.items())))
    for key in ((True, 1e-2), (False, 1e-2)):
        say(f"\n  Changed decisions, reading {'A' if key[0] else 'B'}, utol {key[1]:g} (utol n differs from the run)")
        for lv, s in details[key].items():
            say(f"   {lv}: {len(s[3])}")
            for line in s[3]:
                say("     " + line)


def set_a(say) -> None:
    say("\n" + "=" * 78)
    say("SYNTHETIC SET A (70 problems; correct n = true groups, None if = d)")
    manifest = json.loads(Path("data/synthetic/sa/manifest.json").read_text())
    rows = []
    for m in manifest:
        eq = m["equation_id"]
        d = len(m["variables"])
        want = m["n_true_groups"] if m["n_true_groups"] < d else None
        p = ROOT / "unify_sa_nogate" / "seed42" / eq / eq / "stage1" / "adaptive_stage1_summary.json"
        if not p.exists():
            p = ROOT / "unify_sa" / "seed42" / eq / eq / "stage1" / "adaptive_stage1_summary.json"
        if not p.exists():
            rows.append((eq, d, want, None, "missing"))
            continue
        rows.append((eq, d, want, json.loads(p.read_text()), None))
    have = [x for x in rows if x[3] is not None]
    say(f"  {len(have)} curves found")
    say("  frozen rule (gate off):   correct "
        f"{sum(r.replay(s1, d - 1, **FROZEN_NOGATE) == w for _, d, w, s1, _ in have)}")
    wrong_lists = {}
    for ref_check in (True, False):
        say(f"  Reading {'A: reference must reach utol' if ref_check else 'B: no reference check'}")
        for u in UTOLS:
            ok = unk = 0
            wrong = []
            for eq, d, w, s1, _ in have:
                n = utol_rule(s1, d - 1, u, ref_check)
                if n == "unknown":
                    unk += 1
                elif n == w:
                    ok += 1
                else:
                    ref = float(s1["reference"]["test_metrics"][s1["metric"]])
                    wrong.append(f"{eq} d {d} true {w} utol n {n} ref {ref:.4f} curve {curve(s1)}")
            wrong_lists[(ref_check, u)] = wrong
            say(f"  utol {u:<6g}  correct {ok:2d}  wrong {len(wrong):2d}  unknown (beyond sweep) {unk:2d}")
    for key in ((True, 1e-2), (False, 1e-2)):
        say(f"\n  Wrong, reading {'A' if key[0] else 'B'}, utol {key[1]:g}:")
        for line in wrong_lists[key]:
            say("    " + line)


def yield_surfaces(say) -> None:
    say("\n" + "=" * 78)
    say("YIELD SURFACES (validation NRMSE only; Hill family and CB2001 swept to n*+1)")
    say("  reading A (reference must reach utol); reading B differs only where the"
        " reference misses utol, shown as 'none|B-choice'")
    say("  surface  ref     frozen n  " + "  ".join(f"utol {u:g}" for u in UTOLS) + "   curve")
    for p in sorted(Path("experiments/outputs/unified_rule_yield").glob("*.json")):
        y = json.loads(p.read_text())
        ref = y["reference_nrmse"]
        cv = {int(n): v for n, v in y["curve"]}
        picks = []
        for u in UTOLS:
            n = next((k for k in sorted(cv) if cv[k] <= u), None)
            b = str(n) if n is not None else "beyond"
            picks.append(f"none|{b}" if ref > u else b)
        say(f"  {y['surface']:8s} {ref:.4f}  {str(y['new_n']):8s}  " + "  ".join(f"{x:>9s}" for x in picks)
            + f"   {[round(v, 4) for v in cv.values()]}")


def main() -> None:
    lines: list[str] = []
    say = lines.append
    say(__doc__.split("\n\n")[1])
    feynman(say)
    set_a(say)
    yield_surfaces(say)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
