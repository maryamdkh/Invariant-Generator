"""PYSR-DIFF scoring (RESEARCH_LOG 131): recovered equations where decoders or n rules differ.

Recovery = numerical (fresh relative L2 < 1e-6), as in the benchmark summaries;
symbolic recovery is reported next to it. Only the equations whose PySR input
differs are counted (the same lists as pysr_diff.py --make-tasks); everywhere
else both sides have the same PySR input. One seed: +-2 is noise.

    uv run python experiments/probes/pysr_diff_score.py > experiments/outputs/pysr_diff_score.txt
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import varcheck_score as v  # noqa: E402
from pysr_diff import LEVELS, ROOT, SAME, varcheck  # noqa: E402

NAMES = {"orig": "Feynman original", "L1": "Feynman L1", "L2": "Feynman L2", "L3": "Feynman L3", "sa": "set a"}
CELL = {"S": "[64,64]", "B": "bigger"}


def pick(rec: dict, rule: str):
    n = rec["picks"].get(rule)
    if not isinstance(n, int):
        return None, None
    return n, v.orth(np.array(rec["runs"][str(n)]["stage2_rows"], dtype=float))


def same(a, b) -> bool:
    if a[0] is None or b[0] is None:
        return a[0] is None and b[0] is None
    return a[0] == b[0] and v.sin_max(a[1], b[1]) < SAME


def result(level: str, eq: str, cell: str, n) -> dict | None:
    key = f"S_nnone" if n is None else f"{cell}_n{n}"
    f = ROOT / f"results/pysrdiff/{level}/{eq}/{key}/result.json"
    return json.loads(f.read_text()) if f.exists() else None


def main() -> None:
    rows, missing, details = [], 0, []
    print(__doc__.splitlines()[0])
    print("Recovered = numerical (sym = symbolic). Counted only over equations whose PySR input differs.")
    print(f"{'question':28s} {'dataset':17s} {'differ':>6s} | {'A':>10s} {'B':>10s} | {'A rec':>5s} {'B rec':>5s} "
          f"{'both':>4s} {'A only':>6s} {'B only':>6s} | {'A sym':>5s} {'B sym':>5s} | missing")
    for question in ("Q1 decoder (our rule)", "Q2 rule [64,64]", "Q2 rule bigger"):
        tot = np.zeros(7, dtype=int)
        for level in LEVELS:
            eqs = sorted(Path(p).parent.name for p in glob.glob(str(ROOT / f"results/varcheck/S/{level}/*/varcheck.json")))
            c = np.zeros(7, dtype=int)  # differ, A rec, B rec, both, A sym, B sym, missing
            for eq in eqs:
                rec = {cell: varcheck(cell, level, eq) for cell in "SB"}
                if question.startswith("Q1"):
                    sides = [("S", "ours"), ("B", "ours")]
                else:
                    cell = "S" if "[64,64]" in question else "B"
                    sides = [(cell, "ours"), (cell, "utol")]
                sp = [pick(rec[cell], rule) for cell, rule in sides]
                if same(*sp):
                    continue
                res = [result(level, eq, cell, s[0]) for (cell, _), s in zip(sides, sp)]
                c[0] += 1
                if any(r is None for r in res):
                    c[6] += 1
                    continue
                a, b = (bool(r.get("numerical_recovery")) for r in res)
                c[1] += a; c[2] += b; c[3] += a and b
                c[4] += bool(res[0].get("symbolic_recovery")); c[5] += bool(res[1].get("symbolic_recovery"))
                if a != b:
                    details.append(f"  {question:24s} {level:4s} {eq:22s} {'A' if a else 'B'} only: "
                                   f"A n={sp[0][0]} B n={sp[1][0]}")
            tot += c
            rows.append((question, NAMES[level], c))
        rows.append((question, "total", tot))
        missing += tot[6]
    for question, name, c in rows:
        A, B = ("[64,64]", "bigger") if question.startswith("Q1") else ("ours", "utol")
        print(f"{question:28s} {name:17s} {c[0]:6d} | {A:>10s} {B:>10s} | {c[1]:5d} {c[2]:5d} {c[3]:4d} "
              f"{c[1] - c[3]:6d} {c[2] - c[3]:6d} | {c[4]:5d} {c[5]:5d} | {c[6]}")
    print(f"\nComparisons with a missing result: {missing}")
    print("\nEquations recovered by one side only:")
    print("\n".join(details))


if __name__ == "__main__":
    main()
