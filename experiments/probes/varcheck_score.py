"""VARCHECK scoring (RESEARCH_LOG 130): right variables, not only right n. No training.

Reads results/varcheck/<cell>/<level>/<eq>/varcheck.json (varcheck_fey.py, Vera)
and experiments/outputs/varcheck_yield/*.json (varcheck_yield.py, Hill ladder).

True variables
  Feynman (original, L1, L2, L3): the encoder rows are linear in the inputs, so
    y = g(R u) exactly iff every input gradient of the formula lies in the row
    space of R. True space T = span of the formula's gradients on 400 data rows
    (SVD, singular values > 1e-6 of the largest; its dimension is n*).
  set a: T = span of the true quadratic forms (q1, q2) written over the
    encoder features [x_i, x_i x_j] (forms from sa_row_mixing.true_forms).
  Hill ladder: I11 only, with e_A < 0.02 (varcheck_yield.py).

Per equation, cell (S = [64, 64], B = bigger; both equal start) and rule (ours,
utol), the outcome is one of
  ok_none    no reduction wanted and none made
  ok_exact   right n and the Stage 2 rows span exactly T (sin of the largest
             principal angle < 1e-3); with snapped = exact exponents / forms
  ok_approx  right n, rows not exact but within sin < 0.05 of T
  wrong_var  right n, rows NOT spanning T
  wrong_n    n differs from n* (or reduced / not reduced wrongly)
"right variables" = ok_none + ok_exact.

    uv run python experiments/probes/varcheck_score.py > experiments/outputs/varcheck_score.txt
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).parent))
from sa_row_mixing import true_forms  # noqa: E402

ROOT = Path("results/varcheck")
LEVELS = {"orig": ("data/feynman_all", "Feynman original"), "L1": ("data/feynman_redundant/L1", "Feynman L1"),
          "L2": ("data/feynman_redundant/L2", "Feynman L2"), "L3": ("data/feynman_redundant/L3", "Feynman L3"),
          "sa": ("data/synthetic/sa", "set a")}
CELLS = {"S": "[64,64]", "B": "bigger"}
EXACT, APPROX = 1e-3, 0.05
NSTAR = {x["eq"]: x for x in json.loads(Path("experiments/outputs/fey_l1_s1_analysis.json").read_text())["rows"]}
_cache: dict = {}


def orth(A: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Orthonormal basis (columns) of the row space of A."""
    if A.size == 0:
        return np.zeros((A.shape[1] if A.ndim == 2 else 0, 0))
    u, s, vt = np.linalg.svd(np.atleast_2d(A), full_matrices=False)
    keep = s > tol * max(s[0], 1e-300)
    return vt[keep].T


def sin_max(A: np.ndarray, B: np.ndarray) -> float:
    """sin of the largest principal angle between two equal-dimension spaces (column bases)."""
    if A.shape[1] != B.shape[1] or A.shape[1] == 0:
        return float("nan")
    c = np.linalg.svd(A.T @ B, compute_uv=False)
    return float(np.sqrt(max(0.0, 1.0 - min(c.min(), 1.0) ** 2)))


def truth(level: str, eq: str, features: list[str]) -> np.ndarray:
    key = (level, eq)
    if key in _cache:
        return _cache[key]
    data_dir = Path(LEVELS[level][0])
    meta = json.loads((data_dir / f"{eq}.json").read_text())
    names = meta["variables"]
    syms = sp.symbols(names)
    loc = dict(zip(names, syms))
    if level == "sa":
        forms = true_forms(meta["formula"], names, meta["outer_form"])
        rows = []
        for form in forms:
            poly = sp.Poly(sp.expand(form), *syms)
            rows.append([float(poly.coeff_monomial(sp.sympify(f, locals=loc))) for f in features])
        T = orth(np.array(rows))
    else:
        assert features == names, (features, names)
        expr = sp.sympify(meta["formula"], locals=loc)
        grad = sp.lambdify(syms, [sp.diff(expr, s) for s in syms], "numpy")
        X = h5py.File(data_dir / f"{eq}.h5")["X"][:400]
        with np.errstate(all="ignore"):
            G = np.array([np.broadcast_to(np.asarray(g, dtype=float), (len(X),)) for g in grad(*X.T)]).T
        G = G[np.all(np.isfinite(G), axis=1)]
        G = G[np.linalg.norm(G, axis=1) > 0]
        G = G / np.linalg.norm(G, axis=1, keepdims=True)
        _, s, vt = np.linalg.svd(G, full_matrices=False)
        T = vt[s / s[0] > 1e-6].T
    _cache[key] = T
    return T


def want_n(level: str, eq: str, rec: dict) -> int | None:
    if level == "sa":
        meta = json.loads((Path(LEVELS["sa"][0]) / f"{eq}.json").read_text())
        g, d = meta["n_true_groups"], len(meta["variables"])
        return g if g < d else None
    n = NSTAR[eq]["n_star"]
    if level == "orig" and n >= NSTAR[eq]["d"]:
        return None
    return n


def outcome(level: str, eq: str, rec: dict, rule: str) -> tuple[str, dict]:
    want = want_n(level, eq, rec)
    pick = rec["picks"].get(rule)
    info: dict = {"want": want, "pick": pick}
    if pick is None or pick == "unknown":
        return ("ok_none" if want is None and pick is None else "wrong_n"), info
    run = rec["runs"][str(pick)]
    T = truth(level, eq, run["feature_names"])
    R2 = orth(np.array(run["stage2_rows"], dtype=float))
    R1 = orth(np.array(run["dense_rows"], dtype=float))
    info.update(true_dim=T.shape[1], snapped=run["snapped"], s2_val=run["stage2_val"],
                s1_val=run["stage1_val"], sweep_val=run["sweep_val"])
    if pick != want:
        if isinstance(want, int) and R2.shape[1] > T.shape[1]:
            info["contains_T"] = float(np.linalg.norm(T - R2 @ (R2.T @ T), axis=0).max()) < EXACT
        return "wrong_n", info
    info["sin_stage2"] = sin_max(R2, T)
    info["sin_stage1"] = sin_max(R1, T)
    if T.shape[1] != pick:
        info["note"] = f"true dim at this level {T.shape[1]} != n* {pick}"
    s = info["sin_stage2"]
    if s < EXACT:
        return "ok_exact", info
    if s < APPROX:
        return "ok_approx", info
    return "wrong_var", info


def main() -> None:
    say = print
    say("VARCHECK: right variables (ok_none + ok_exact) vs right n only. Equal start; ours / utol per cell.")
    say(f"{'dataset':17s} {'cell':8s} {'rule':5s} {'N':>4s} {'right n':>8s} {'right var':>10s}  "
        "ok_exact ok_none ok_approx wrong_var wrong_n | Stage 1 rows right (of right n)")
    detail = []
    repro = []
    for level, (_, label) in LEVELS.items():
        for cell, cname in CELLS.items():
            recs = {p.parent.name: json.loads(p.read_text()) for p in sorted((ROOT / cell / level).glob("*/varcheck.json"))}
            if not recs:
                continue
            for rule in ("ours", "utol"):
                c = Counter()
                s1_right = 0
                for eq, rec in recs.items():
                    o, info = outcome(level, eq, rec, rule)
                    c[o] += 1
                    if o.startswith("ok_") and o != "ok_none" and info.get("sin_stage1", 1) < APPROX:
                        s1_right += 1
                    if o in ("wrong_var", "ok_approx"):
                        detail.append((label, cname, rule, eq.removeprefix("feynman_"), o, info))
                    if rule == "ours":
                        for n, run in rec["runs"].items():
                            if run["sweep_val"]:
                                repro.append(abs(run["stage1_val"] / run["sweep_val"] - 1))
                right_n = c["ok_none"] + c["ok_exact"] + c["ok_approx"] + c["wrong_var"]
                right_var = c["ok_none"] + c["ok_exact"]
                n_red = right_n - c["ok_none"]
                say(f"{label:17s} {cname:8s} {rule:5s} {len(recs):4d} {right_n:8d} {right_var:10d}  "
                    f"{c['ok_exact']:8d} {c['ok_none']:7d} {c['ok_approx']:9d} {c['wrong_var']:9d} {c['wrong_n']:7d} | "
                    f"{s1_right}/{n_red}")
    yield_dir = Path("experiments/outputs/varcheck_yield")
    for cell, cname in CELLS.items():
        rs = [json.loads(p.read_text()) for p in sorted(yield_dir.glob(f"{cell}_*.json"))]
        if rs:
            say(f"{'Hill ladder':17s} {cname:8s} {'both':5s} {len(rs):4d} {sum(r['n'] == 1 for r in rs):8d} "
                f"{sum(r['right'] for r in rs):10d}  " + ", ".join(
                    f"{r['surface']} {r['terms']} e_A {r['e_A']:.3f}" for r in rs))
    if repro:
        say(f"\nStage 1 rerun vs saved sweep val: median rel diff {np.median(repro):.2e}, "
            f"> 1%: {sum(v > 0.01 for v in repro)}/{len(repro)}")
    say("\nRight n but not exactly the right variables:")
    for label, cname, rule, eq, o, info in detail:
        say(f"  {label:17s} {cname:8s} {rule:5s} {eq:12s} {o:9s} n {info['pick']} sin stage1 "
            f"{info.get('sin_stage1', float('nan')):.3f} stage2 {info.get('sin_stage2', float('nan')):.3f} "
            f"snapped {info.get('snapped')} {info.get('note', '')}")


if __name__ == "__main__":
    main()
