"""FEY-D: sparse linear regression (STLSQ, SINDy-style) on the Feynman ladder, no PySR.

poly   y^m = polynomial of degree <= 3 in the raw inputs, m = 1, 2, 3; same library, thresholds,
       hold-out choice and refit as supervised_baselines.run_sparse_linear (only the normal
       equations are formed once instead of at every step, and SymPy checks are skipped).
power  log|y| = sparse linear in log(x_i): any product of powers; a steelman for formulas with
       division. Only where all inputs are > 0 and y keeps one sign.
high   as poly, but also degrees 4, 5, 6 (each up to 1500 terms, m = 1, 2, 3); degree by hold-out error.
Recovered = relative L2 < 1e-6 on the same fresh samples as every other arm.

    uv run python experiments/probes/fey_sparse_linear.py > experiments/outputs/fey_sparse_linear.txt
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
import json, time, warnings
from math import comb
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import sympy as sp

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
DATA = {"orig": "data/feynman_all", "L1": "data/feynman_redundant/L1",
        "L2": "data/feynman_redundant/L2", "L3": "data/feynman_redundant/L3"}
THRESHOLDS = 10.0 ** np.arange(-8, 0)
TOL = 1e-6


def path(G, b, threshold, scale, ridge=1e-10, iterations=20):
    active = np.ones(len(b), bool); xi = np.zeros(len(b))
    for _ in range(iterations):
        if not active.any():
            break
        idx = np.flatnonzero(active)
        xi = np.zeros(len(b))
        xi[idx] = np.linalg.solve(G[np.ix_(idx, idx)] + ridge * np.eye(len(idx)), b[idx])
        small = np.abs(xi) < threshold * np.max(np.abs(xi))
        if not (active & small).any():
            break
        active &= ~small
    return xi / scale


def fit(Theta, targets, inverse, y, holdout):
    """Best (hold-out error, terms) over target powers and thresholds, then refit on all rows."""
    def normal(T):
        s = np.linalg.norm(T, axis=0); s[s == 0] = 1.0
        return T / s, s
    T, s = normal(Theta[~holdout]); G = T.T @ T; best = None
    for m, t in targets.items():
        b = T.T @ t[~holdout]
        for th in THRESHOLDS:
            xi = path(G, b, th, s)
            e = np.linalg.norm(inverse(Theta[holdout] @ xi, m) - y[holdout]) / np.linalg.norm(y[holdout])
            c = (e, int(np.count_nonzero(xi)), m, th)
            if best is None or c[:2] < best[:2]:
                best = c
    T, s = normal(Theta); e, _, m, th = best
    return path(T.T @ T, T.T @ targets[m], th, s), m, e


def one(job):
    from invariant_generator.adaptive_symbolic import load_known_formula
    from invariant_generator.config import load_config
    from invariant_generator.data import prepare_training_data
    from invariant_generator.yield_benchmark import _inverse_power, _polynomial_library
    level, entry = job; t0 = time.time()
    c = load_config("configs/feynman_pysr_paper.toml")
    c.data.data_dir = ROOT / DATA[level]; c.data.dataset_name = entry["equation_id"]
    c.data.feature_names = list(entry["variables"]); c.data.target_transform = "identity"
    c.input_transform.kind = "pairwise"; c.input_transform.include_ratios = False
    c.train.use_saved_split = c.train.save_split_if_missing = False  # same deterministic split, nothing written
    data = prepare_training_data(c); X, y = data.X_train, data.y_train
    truth, info = load_known_formula(c, fallback_X=data.X_test); F = info["X_fresh"]
    f = sp.lambdify([info["symbols"][n] for n in c.data.feature_names], truth, "numpy")
    yf = np.broadcast_to(np.asarray(f(*F.T), float), len(F))
    ok = np.isfinite(yf); F, yf = F[ok], yf[ok]
    err = lambda p: float(np.linalg.norm(p - yf) / np.linalg.norm(yf))
    holdout = np.random.default_rng(42).random(len(X)) < 0.1
    Theta, terms = _polynomial_library(X, 3)
    targets = {m: y ** m for m in (1, 2, 3) if m % 2 or np.all(y >= 0)}
    xi, m, e3 = fit(Theta, targets, _inverse_power, y, holdout)
    out = {"level": level, "eq": entry["equation_id"][8:], "d": X.shape[1], "library": len(terms), "rows": len(X),
           "power_m": m, "terms": int(np.count_nonzero(xi)), "poly": err(_inverse_power(_polynomial_library(F, 3)[0] @ xi, m)),
           "power": None, "degree": 3}
    out["high"] = out["poly"]
    for degree in (4, 5, 6):
        if comb(X.shape[1] + degree, degree) > 1500:
            break
        xi, m, e = fit(_polynomial_library(X, degree)[0], targets, _inverse_power, y, holdout)
        if e < e3:
            e3 = e; out["degree"] = degree; out["high_terms"] = int(np.count_nonzero(xi))
            out["high"] = err(_inverse_power(_polynomial_library(F, degree)[0] @ xi, m))
    if np.all(X > 0) and np.all(F > 0) and (np.all(y > 0) or np.all(y < 0)):
        sign = np.sign(y[0]); L = lambda A: np.column_stack([np.ones(len(A)), np.log(A)])
        xi, _, _ = fit(L(X), {1: np.log(np.abs(y))}, lambda v, m: sign * np.exp(np.clip(v, -700, 700)), y, holdout)
        out["power"] = err(sign * np.exp(np.clip(L(F) @ xi, -700, 700)))
    out["seconds"] = time.time() - t0
    return out


def main():
    jobs = [(lv, e) for lv, p in DATA.items() for e in json.loads((ROOT / p / "manifest.json").read_text())]
    jobs.sort(key=lambda j: -len(j[1]["variables"]))
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(one, jobs))
    (ROOT / "experiments/outputs/fey_sparse_linear.json").write_text(json.dumps(rows, indent=1))
    print("Recovered (fresh relative L2 < 1e-6) of 119; deterministic apart from the hold-out split")
    for lv in DATA:
        R = [r for r in rows if r["level"] == lv]; assert len(R) == 119, (lv, len(R))
        P = {r["eq"] for r in R if r["poly"] < TOL}; Q = {r["eq"] for r in R if r["power"] is not None and r["power"] < TOL}
        H = {r["eq"] for r in R if r["high"] < TOL}
        print(f"{lv:5s} ANY VARIANT {len(P|Q|H)} ({len(P|Q|H)/1.19:.1f}%)  high degree {len(H)}  poly {len(P)} ({len(P)/1.19:.1f}%)  power law {len(Q)} ({len(Q)/1.19:.1f}%)  either {len(P|Q)} ({len(P|Q)/1.19:.1f}%)"
              f"  | library median {int(np.median([r['library'] for r in R]))}, max {max(r['library'] for r in R)}, library > rows: {sum(r['library'] > r['rows'] for r in R)}"
              f"  | terms kept when poly recovers: median {np.median([r['terms'] for r in R if r['poly'] < TOL]):.0f}, max {max([r['terms'] for r in R if r['poly'] < TOL], default=0)}")
        print("      poly:", " ".join(sorted(P)))
        print("      poly misses, median error:", f"{np.median([r['poly'] for r in R if not r['poly'] < TOL]):.1e}", "| near misses (< 1e-5):", [r["eq"] for r in R if TOL <= r["poly"] < 1e-5])
    print("seconds per task: max", round(max(r["seconds"] for r in rows)))


if __name__ == "__main__":
    main()
