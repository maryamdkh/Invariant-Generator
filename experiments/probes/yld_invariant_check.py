"""Can Yld2004-18p (a = 8) be written compactly in the invariants of its two
transformed stresses? Offline check before extending the library (RESEARCH_LOG 109).

Yld2004: phi = sum_ij (S'_i - S''_j)^8, S', S'' = principal values of
X' = C' s, X'' = C'' s (s = deviator). With P1 = tr, P2 = sum of principal
minors, P3 = det of each, phi is a polynomial in the six numbers
(P1', P2', P3', P1'', P2'', P3''), homogeneous of weighted degree 8
(weights 1, 2, 3).

1. Exact form (sympy): expand phi via power sums and Newton's identities,
   count its terms in the six invariants.
2. Data: least squares of phi on all weighted-degree-8 monomials of the six
   TRUE invariants, then sequential thresholding; fresh-point error, terms.
3. Library: is each invariant a linear combination of the orthotropic
   library (degree 2-3), and with degree-1 terms added?

    uv run python experiments/probes/yld_invariant_check.py \
        > experiments/outputs/yld_invariant_check.txt
"""

from __future__ import annotations

import itertools

import numpy as np
import sympy as sp

from invariant_generator.config import load_config
from invariant_generator.data import prepare_training_data
from invariant_generator.input_features import orthotropic_polynomial_terms
from invariant_generator.yield_benchmark import _relative_l2, fresh_points, load_truth
from invariant_generator.yield_criteria import CRITERIA, Yld2004_18p

NAMES = ["P1a", "P2a", "P3a", "P1b", "P2b", "P3b"]
WEIGHTS = [1, 2, 3, 1, 2, 3]


def invariants(crit: Yld2004_18p, X: np.ndarray) -> np.ndarray:
    s = X.copy()
    s[:, :3] -= X[:, :3].mean(axis=1, keepdims=True)
    cols = []
    for c in (crit.c1, crit.c2):
        lam = crit._principal(s @ crit._matrix(c).T)
        cols += [lam.sum(1), lam[:, 0] * lam[:, 1] + lam[:, 0] * lam[:, 2] + lam[:, 1] * lam[:, 2], lam.prod(1)]
    return np.stack(cols, axis=1)


def exact_form() -> sp.Expr:
    a1, a2, a3 = sp.symbols("e1a e2a e3a")
    b1, b2, b3 = sp.symbols("e1b e2b e3b")

    def power_sums(e1, e2, e3, kmax):
        # Newton: p_k = e1 p_{k-1} - e2 p_{k-2} + e3 p_{k-3}, p_0 = 3
        p = [sp.Integer(3), e1, e1**2 - 2 * e2]
        for k in range(3, kmax + 1):
            p.append(sp.expand(e1 * p[k - 1] - e2 * p[k - 2] + e3 * p[k - 3]))
        return p

    pa, pb = power_sums(a1, a2, a3, 8), power_sums(b1, b2, b3, 8)
    phi = sum(sp.binomial(8, k) * (-1) ** k * pa[8 - k] * pb[k] for k in range(9))
    return sp.Poly(sp.expand(phi), a1, a2, a3, b1, b2, b3)


def monomials():
    out = []
    for exps in itertools.product(*[range(8 // w + 1) for w in WEIGHTS]):
        if sum(e * w for e, w in zip(exps, WEIGHTS)) == 8:
            out.append(exps)
    return out


def design(P: np.ndarray, mons) -> np.ndarray:
    return np.stack([np.prod(P ** np.array(e), axis=1) for e in mons], axis=1)


def stlsq(A, b, thr, iters=20):
    scale = np.linalg.norm(A, axis=0)
    An = A / scale
    xi = np.linalg.lstsq(An, b, rcond=None)[0]
    for _ in range(iters):
        small = np.abs(xi) * scale / np.abs(b).mean() < thr  # relative contribution
        xi[small] = 0
        big = ~small
        if not big.any():
            break
        xi[big] = np.linalg.lstsq(An[:, big], b, rcond=None)[0]
    return xi / scale


def main() -> None:
    crit = CRITERIA["yld2004_2090T3"]
    config = load_config("configs/yld/yld2004_2090T3.toml")
    data = prepare_training_data(config)
    X_fresh, y_fresh = fresh_points(config, *load_truth(config))
    ref = crit._phi(np.array([[1.0, 0, 0, 0, 0, 0]]))[0]

    poly = exact_form()
    print(f"1. Exact form: phi has {len(poly.terms())} terms in the six invariants "
          f"(of {len(monomials())} possible weighted-degree-8 monomials)")
    print("   largest coefficients:")
    for mon, coef in sorted(poly.terms(), key=lambda t: -abs(t[1]))[:8]:
        print("     ", coef, "*", " ".join(f"{n}^{e}" for n, e in zip(NAMES, mon) if e))

    mons = monomials()
    P_tr, P_fr = invariants(crit, data.X_train), invariants(crit, X_fresh)
    A_tr, A_fr = design(P_tr, mons), design(P_fr, mons)
    target = data.y_train**8 * ref
    print("\n2. Fit phi on the six true invariants (train rows, fresh-point error):")
    for thr in (0.0, 1e-6, 1e-4, 1e-3, 1e-2):
        xi = stlsq(A_tr, target, thr) if thr else np.linalg.lstsq(A_tr, target, rcond=None)[0]
        pred = np.clip(A_fr @ xi / ref, 0, None) ** (1 / 8)
        print(f"   threshold {thr:g}: {int(np.sum(xi != 0))} terms, fresh relative L2 {_relative_l2(pred, y_fresh):.2e}")

    print("\n3. Each invariant as a linear combination of library features (train rows):")
    terms = orthotropic_polynomial_terms()
    lib = np.stack([np.prod(data.X_train[:, list(t)], axis=1) for _, t in terms], axis=1)
    lib1 = np.concatenate([data.X_train[:, :3], lib], axis=1)
    for name, col in zip(NAMES, P_tr.T):
        r = []
        for L in (lib, lib1):
            coef = np.linalg.lstsq(L, col, rcond=None)[0]
            r.append(np.linalg.norm(L @ coef - col) / np.linalg.norm(col))
        print(f"   {name}: current library (29) rel. residual {r[0]:.1e}; + degree 1 (32) {r[1]:.1e}")


if __name__ == "__main__":
    main()
