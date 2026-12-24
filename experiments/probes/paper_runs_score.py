"""Score PAPER-RUNS (RESEARCH_LOG 138-140): Feynman seeds, yield seeds, GRAD-SUB.

Feynman recovered = relative L2 < 1e-6 on fresh samples. Ours without a
reduction = PySR alone on the same inputs with the same seed. Seed 42 = the
published ladder (stage1_rule_replay for original/L1/L2, the run for L3).
A missing result (Julia crash) is missing, never "not recovered"; that
equation is left out of both arms for that seed.
Equation-level test: the unit is the equation (its recovery rate over the
seeds), so repeated seeds are not counted as independent equations: 95%
bootstrap over equations and an exact sign test on the rate difference.

    uv run python experiments/probes/paper_runs_score.py > experiments/outputs/paper_runs_score.txt
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fey_ladder_gap import FROZEN, LEVELS, load_base  # noqa: E402
from fey_redundant_score import row_class  # noqa: E402
from stage1_rule_replay import load_level, replay  # noqa: E402

FEY = Path("results/feynman_benchmark")
YIELD = Path("results/yield_benchmark")
SEEDS = [42, 43, 44, 45, 46]
NAMES = {"original": "orig", "L1": "L1", "L2": "L2", "L3": "L3"}


def binom_two_sided(a: int, b: int) -> float:
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def read(run: str, seed: int, arm: str) -> dict[str, dict]:
    out = {}
    for p in (FEY / run / f"seed{seed}").glob("*/benchmark_summary.json"):
        e = json.loads(p.read_text())[0]
        assert "error" not in e[arm], p
        out[e["equation_id"]] = e[arm]
    return out


def feynman() -> dict:
    data: dict = {}
    for name, (runs, base_run, _) in LEVELS.items():
        lv = load_level(runs, base_run)
        base = load_base(base_run)
        ours, alone, reduced = {}, {}, {}
        for eq, d in lv.items():
            n = replay(d["s1"], d["entry"]["n_inputs"] - 1, **FROZEN) if name != "L3" else d["s1"].get("selected_n")
            alone[eq] = bool(base[eq].get("numerical_recovery"))
            reduced[eq] = n is not None
            ours[eq] = alone[eq] if n is None else bool(d["entry"]["pipeline"].get("numerical_recovery"))
        data[name] = {42: (ours, alone, reduced)}
        for s in SEEDS[1:]:
            a, b = read(f"seeds_{NAMES[name]}_a", s, "pipeline"), read(f"seeds_{NAMES[name]}_b", s, "baseline")
            alone = {eq: bool(r["numerical_recovery"]) for eq, r in b.items()}
            reduced = {eq: bool(r["reduction"]) for eq, r in a.items()}
            ours = {eq: bool(r["numerical_recovery"]) if reduced[eq] else alone[eq] for eq, r in a.items()}
            missing = set(alone) - set(ours)
            if missing:
                print(f"  MISSING {name} seed {s} ours: {sorted(missing)}")
            data[name][s] = (ours, alone, reduced)
    print("\n== Feynman ladder, 119 equations, seeds 42-46 (recovered: PySR alone / ours)")
    for name, per in data.items():
        cells, O, A = [], [], []
        for s, (o, a, r) in per.items():
            eqs = sorted(o)
            oo, aa = sum(o.values()), sum(a[e] for e in eqs)
            only_o, only_a = sum(o[e] and not a[e] for e in eqs), sum(a[e] and not o[e] for e in eqs)
            O.append(100 * oo / len(eqs)); A.append(100 * aa / len(eqs))
            cells.append(f"    seed {s}: {aa:3d} / {oo:3d} of {len(eqs)}  ours only {only_o:2d}, alone only {only_a:2d}, "
                         f"McNemar p {binom_two_sided(only_o, only_a):.1e}, compressed {sum(r.values())}")
        eqs = sorted(per[42][0])
        ro = np.array([np.mean([per[s][0][e] for s in SEEDS if e in per[s][0]]) for e in eqs])
        ra = np.array([np.mean([per[s][1][e] for s in SEEDS if e in per[s][0]]) for e in eqs])
        diff = ro - ra
        rng = np.random.default_rng(0)
        boot = diff[rng.integers(0, len(diff), (20000, len(diff)))].mean(1) * 100
        up, down = int((diff > 0).sum()), int((diff < 0).sum())
        print(f"  {name}: alone {np.mean(A):.1f} +- {np.std(A, ddof=1):.1f}%  ours {np.mean(O):.1f} +- {np.std(O, ddof=1):.1f}%  "
              f"diff {np.mean(diff) * 100:+.1f} points [{np.percentile(boot, 2.5):+.1f}, {np.percentile(boot, 97.5):+.1f}]")
        print(f"     equations better / worse / same {up} / {down} / {len(eqs) - up - down}, sign test p {binom_two_sided(up, down):.1e}; "
              f"all five seeds: alone {(ra == 1).sum()}, ours {(ro == 1).sum()}; no seed: alone {(ra == 0).sum()}, ours {(ro == 0).sum()}")
        print("\n".join(cells))
    return data


def gradsub(data: dict) -> None:
    print("\n== GRAD-SUB (seed 42, ours' n given to the baseline), equations ours compresses")
    tot = Counter()
    for name, short in NAMES.items():
        runs, base_run, ddir = LEVELS[name]
        lv = load_level(runs, base_run)
        ours, alone, _ = data[name][42]
        c = Counter()
        for p in sorted(Path("results/gradsub", short).glob("*/result.json")):
            g = json.loads(p.read_text())
            eq = g["equation_id"]
            gr, o = bool(g["numerical_recovery"]), ours[eq]
            c["n"] += 1; c["grad"] += gr; c["ours"] += o; c["alone"] += alone[eq]
            c["o_only"] += o and not gr; c["g_only"] += gr and not o
            if ddir:
                meta = json.loads((Path(ddir) / f"{eq}.json").read_text())
                pipe = lv[eq]["entry"]["pipeline"]
                right = g["n"] == len(meta["original_variables"])
                c["right_n"] += right
                if right:
                    c["grad_rows"] += bool(g["snapped"]) and row_class(g["exponents"], meta) == "pure"
                    c["ours_rows"] += bool(pipe.get("snapped")) and row_class(pipe["exponents"], meta) == "pure"
        tot.update(c)
        print(f"  {name}: {c['n']} eqs, recovered alone {c['alone']}, GRAD-SUB {c['grad']}, ours {c['ours']}; ours only {c['o_only']}, "
              f"GRAD-SUB only {c['g_only']}, McNemar p {binom_two_sided(c['o_only'], c['g_only']):.2g}; "
              f"exact true rows (n right, {c['right_n']}): GRAD-SUB {c['grad_rows']}, ours {c['ours_rows']}")
    print(f"  total: {dict(tot)}, McNemar p {binom_two_sided(tot['o_only'], tot['g_only']):.2g}")


def yields() -> None:
    print("\n== Yield, final setting ([64,64], random encoder start, snap, PySR 1 h); recovered = fresh L2 < 3.2e-4")
    for case in ["vm25", "vm100", "hill", "rh3"]:
        print(f"  {case}")
        for s in SEEDS:
            o = json.loads((YIELD / f"paper_yield_a/seed{s}/{case}/benchmark_summary.json").read_text())[0]["pipeline"]
            folder = next((YIELD / f"paper_yield_a/seed{s}/{case}").glob("*/stage2_sparse/adaptive_stage2_sparsify.json"))
            rows = json.loads(folder.read_text())["exact_raw_coefficients"]
            only = o["selected_n"] == 1 and [i for i, c in enumerate(rows[0]) if c != "0"] == [10]
            p = YIELD / f"paper_yield_b/seed{s}/{case}/benchmark_summary.json"
            b = json.loads(p.read_text())[0]["baseline"] if p.exists() else None
            alone = f"{b['fresh_sample_relative_l2']:.1e} {'yes' if b['numerical_recovery'] else 'no '}" if b else "(earlier run)"
            print(f"    seed {s}: ours n {o['selected_n']}, L2 {o['fresh_sample_relative_l2']:.1e} "
                  f"{'yes' if o['numerical_recovery'] else 'no '}, row = I11 only: {'yes' if only else 'no '} | PySR alone {alone}")


if __name__ == "__main__":
    d = feynman()
    gradsub(d)
    yields()
