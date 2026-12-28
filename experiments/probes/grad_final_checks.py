"""GRAD-FINAL follow-up checks (RESEARCH_LOG 145). No training, no PySR.

1. Independent recount of ours / gradient, and exact rows of both against the formula.
2. Could the slopes pick n themselves? Largest gap, and the best single cutoff chosen WITH the answers
   (so it favours the baseline), on the runs ours reduces (which favours ours).
3. Yield: y^2 = s'Ms fitted on the data. rank(M) = the fewest LINEAR combinations of the 6 stresses that
   determine y, so no linear front end (gradient, PCA) can go below it. Also how simple y^2 is in the
   exact gradient directions (off-diagonal share; 0 = a plain weighted sum of squares).

    uv run python experiments/probes/grad_final_checks.py feynman|yield > experiments/outputs/grad_final_checks_<part>.txt
"""
from __future__ import annotations
import json, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
import h5py
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import varcheck_score as v  # noqa: E402

DATA = {"orig": "data/feynman_all", "L1": "data/feynman_redundant/L1",
        "L2": "data/feynman_redundant/L2", "L3": "data/feynman_redundant/L3"}
SEEDS = range(42, 47)

def level(lv):
    c, per_seed, spectra = Counter(), [], {}
    for s in SEEDS:
        ps = Counter()
        for f in sorted(Path(f"results/feynman_benchmark/final_{lv}_a/seed{s}").glob("*/benchmark_summary.json")):
            e = json.loads(f.read_text())[0]; p, eq = e["pipeline"], e["equation_id"]
            if not p["reduction"]:
                continue
            g = json.loads(Path(f"results/grad_final/seed{s}/{lv}/{eq}.json").read_text())
            names = json.loads(Path(DATA[lv], f"{eq}.json").read_text())["variables"]
            T = v.truth(lv, eq, names); n = p["selected_n"]
            assert g["n"] == n and not g.get("smoke")
            both = []
            for rows in (p["exponents"], g["exponents"]):
                R = v.orth(np.array([[float(Fraction(x)) for x in r] for r in rows])) if rows else np.zeros((len(names), 0))
                both.append(R.shape[1] == T.shape[1] and v.sin_max(R, T) < 1e-6)
            for who, r in (("ours", p), ("gradient", g)):
                ps[who] += r["fresh_sample_relative_l2"] is not None and r["fresh_sample_relative_l2"] < 1e-6
            ps["runs"] += 1
            c["true n"] += T.shape[1] == n; c["ours rows"] += both[0]; c["gradient rows"] += both[1]; c["both"] += both[0] and both[1]
            spectra[lv, s, eq] = (np.array(g["gradient_spectrum"]), T.shape[1], n)
        per_seed.append(ps)
    t = sum(per_seed, Counter())
    return spectra, (f"{lv:4s} runs {t['runs']}: ours {t['ours']}, gradient {t['gradient']} | per seed ours {[x['ours'] for x in per_seed]} gradient {[x['gradient'] for x in per_seed]}\n"
                     f"     n is the true n {c['true n']}; rows exactly right: ours {c['ours rows']}, gradient {c['gradient rows']}, both {c['both']}")


def feynman():
    with ProcessPoolExecutor(4) as pool:
        out = list(pool.map(level, DATA))
    print("== 1. Recount on the runs ours reduces"); spectra = {}
    for sp, text in out:
        spectra.update(sp); print(text)
    print("\n== 2. n from the slopes alone")
    gap = lambda s: int(np.argmax(s[:-1] / np.maximum(s[1:], 1e-12))) + 1 if len(s) > 1 else 1
    count = lambda t, x: sum(int((s > t).sum()) == k for s, k, _ in x)
    best = max(np.logspace(-4, -0.5, 60), key=lambda t: count(t, spectra.values()))
    for lv in DATA:
        x = [spectra[k] for k in spectra if k[0] == lv]
        print(f"{lv:4s} {len(x)} runs, right n: ours {sum(n == k for _, k, n in x)}, largest gap {sum(gap(s) == k for s, k, _ in x)}, best cutoff ({best:.1e}) {count(best, x)}")


def yields():
    print("\n== 3. Yield: how far can linear combinations of the stresses go?")
    iu = np.triu_indices(6)
    for name, f in [("vm25", "vonMises25_full"), ("vm100", "vonMises100_full"), ("hill", "hill_full"), ("rh3", "rotatedhill_full")]:
        with h5py.File(f"data/hill_ladder_full/{f}.hdf") as h:
            d = {}
            h.visititems(lambda k, x: d.__setitem__(k, x[()]) if isinstance(x, h5py.Dataset) else None)
        kx = next(k for k, a in d.items() if a.ndim == 2 and 6 in a.shape)
        X = d[kx].astype(float); X = X if X.shape[1] == 6 else X.T
        ys = {"1 (points lie on the yield surface)": np.ones(len(X))}
        for ky, y in ys.items():
            Q = X[:, iu[0]] * X[:, iu[1]]
            w, *_ = np.linalg.lstsq(Q, y**2, rcond=None)
            err = np.linalg.norm(Q @ w - y**2) / np.linalg.norm(y**2)
            M = np.zeros((6, 6)); M[iu] = w / 2; M = M + M.T
            ev = np.linalg.eigvalsh(M); ev = np.sort(abs(ev))[::-1] / abs(ev).max()
            G = X @ M / y[:, None]; G /= np.linalg.norm(G, axis=1, keepdims=True)
            _, sg, V = np.linalg.svd(G, full_matrices=False); D = V @ M @ V.T
            print(f"{name}: target {ky}: quadratic fit error {err:.1e}; eigenvalues of M {np.round(ev, 5)}; rank {(ev > 1e-4).sum()}; "
                  f"gradient spectrum {np.round(sg / sg[0], 4)}; off-diagonal share {np.linalg.norm(D - np.diag(np.diag(D))) / np.linalg.norm(D):.3f}")


if __name__ == "__main__":
    {"feynman": feynman, "yield": yields}[sys.argv[1]]()
