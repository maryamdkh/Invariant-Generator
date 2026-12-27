"""PCA-SUB: does PCA of the inputs find the variables the equation needs? (no network, no PySR)

True variables = row space of the formula's gradients (varcheck_score.truth), n of them; only
problems with n < number of inputs. PCA gets the true n for free. Compared: the top-n principal
components of the inputs, plain or standardized; as a steelman also the bottom n. Reported:
  right     sin(largest angle to the true space) < 1e-2 (the network rows pass far below this)
  explained worst true variable: share of its variance the kept components explain
  needed    smallest number of components that contains the true variables

    uv run python experiments/probes/pca_subspace.py > experiments/outputs/pca_subspace.txt
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import h5py
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import varcheck_score as v  # noqa: E402

DATA = {"orig": "data/feynman_all", "L1": "data/feynman_redundant/L1",
        "L2": "data/feynman_redundant/L2", "L3": "data/feynman_redundant/L3"}


def pcs(X, standardize):
    s = X.std(0) if standardize else np.ones(X.shape[1])
    _, _, vt = np.linalg.svd((X - X.mean(0)) / s, full_matrices=False)
    return vt / s  # rows act on the raw inputs


def explained(X, W, T):
    Z = X @ W.T; Z = np.column_stack([np.ones(len(Z)), Z]); V = X @ T
    r = V - Z @ np.linalg.lstsq(Z, V, rcond=None)[0]
    C = np.cov((V - V.mean(0)).T).reshape(T.shape[1], -1); R = np.cov(r.T).reshape(T.shape[1], -1)
    L = np.linalg.inv(np.linalg.cholesky(C))  # worst direction inside the true space
    return 1 - np.linalg.eigvalsh(L @ R @ L.T).max()


for lv, p in DATA.items():
    out = {k: [] for k in ("top", "top, standardized", "bottom", "bottom, standardized")}; need, dims = [], []
    for e in json.loads(Path(p, "manifest.json").read_text()):
        eq = e["equation_id"]; X = h5py.File(f"{p}/{eq}.h5")["X"][:].astype(float); T = v.truth(lv, eq, e["variables"]); n = T.shape[1]
        if n >= X.shape[1]:
            continue
        for name in out:
            W = pcs(X, "standardized" in name); W = W[:n] if name.startswith("top") else W[-n:]
            out[name].append((v.sin_max(v.orth(W), T), explained(X, W, T)))
        W = pcs(X, False)
        need.append(next(k for k in range(n, X.shape[1] + 1)
                         if np.linalg.norm(T - v.orth(W[:k]) @ (v.orth(W[:k]).T @ T), 2) < 1e-2)); dims.append(X.shape[1])
    print(f"{lv}: {len(need)} problems with n < inputs; components needed = all inputs in {sum(a == b for a, b in zip(need, dims))}")
    for name, r in out.items():
        r = np.array(r)
        print(f"   {name:22s} right variables {int((r[:, 0] < 1e-2).sum()):3d}/{len(r)}  smallest sin {r[:, 0].min():.2f}  explained: median {np.median(r[:, 1]):.2f}, best {r[:, 1].max():.2f}")

print("Yield, 6 stresses: share of variance per principal component")
for name, f in [("vm25", "vonMises25_full"), ("vm100", "vonMises100_full"), ("hill", "hill_full"), ("rh3", "rotatedhill_full")]:
    with h5py.File(f"data/hill_ladder_full/{f}.hdf") as h:
        found = []
        h.visititems(lambda k, d: found.append((k, d[()])) if isinstance(d, h5py.Dataset) and d.ndim == 2 and 6 in d.shape else None)
    k, X = found[0]; X = X if X.shape[1] == 6 else X.T
    s = np.linalg.svd(X - X.mean(0), compute_uv=False) ** 2
    print(f"   {name:6s} [{k}, {len(X)} rows]", np.round(s / s.sum(), 3))
