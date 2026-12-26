"""Score PAPER-FINAL (RESEARCH_LOG 141-142): ours with one setting for all data, 5 seeds.

Feynman recovered = relative L2 < 1e-6 on fresh samples. Ours without a reduction
= PySR alone on the same inputs with the same seed. PySR alone: seed 42 from
final_{orig,L1,L2}_b and fey_ladder L3 run, seeds 43-46 from seeds_*_b (all Vera).
Ceiling = PySR alone on the ORIGINAL inputs, same seed. Loss buckets as in
ladder_loss_buckets.py. Yield recovered = fresh relative L2 < 3.2e-4.

    uv run python experiments/probes/paper_final_score.py > experiments/outputs/paper_final_score.txt
"""
from __future__ import annotations
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from fey_ladder_gap import LEVELS, load_base  # noqa: E402
from fey_redundant_score import row_class  # noqa: E402
from paper_runs_score import FEY, SEEDS, YIELD, binom_two_sided, read  # noqa: E402

NAMES = ["orig", "L1", "L2", "L3"]


def baseline(lv: str, s: int) -> dict[str, dict]:
    if s > 42:
        return read(f"seeds_{lv}_b", s, "baseline")
    return load_base(LEVELS["L3"][1]) if lv == "L3" else read(f"final_{lv}_b", s, "baseline")


def yields() -> bool:
    print("== Yield ([256]*3, equal start, cap 0.04, snap + 1% drop), recovered = fresh L2 < 3.2e-4")
    for case in ["vm25", "vm100", "hill", "rh3"]:
        rec = only = 0; L = []; lines = []
        for s in SEEDS:
            root = YIELD / f"paper_final_a/seed{s}/{case}"
            o = json.loads((root / "benchmark_summary.json").read_text())[0]["pipeline"]
            f = list(root.glob("*/stage2_sparse/adaptive_stage2_sparsify.json"))
            rows = json.loads(f[0].read_text())["exact_raw_coefficients"] if f else []
            i11 = o["selected_n"] == 1 and bool(rows) and [i for i, c in enumerate(rows[0]) if c != "0"] == [10]
            rec += bool(o["numerical_recovery"]); only += i11; L.append(o["fresh_sample_relative_l2"])
            lines.append(f"    seed {s}: n {o['selected_n']}, L2 {o['fresh_sample_relative_l2']:.1e} {'yes' if o['numerical_recovery'] else 'NO'}, "
                         f"I11 only {'yes' if i11 else 'NO'}, stage1 {o['stage1_seconds'] / 3600:.1f} h, pysr {o['pysr_seconds'] / 60:.0f} min | {o['best_equation_in_groups'][:110]}")
        print(f"  {case}: recovered {rec}/5, I11 only {only}/5, median L2 {np.median(L):.1e}"); print("\n".join(lines))


def feynman() -> None:
    base = {(lv, s): baseline(lv, s) for lv in NAMES for s in SEEDS}
    for lv in NAMES:
        for s in SEEDS:
            assert len(base[lv, s]) == 119, (lv, s, len(base[lv, s]))
    print("\n== Feynman ladder, 119 equations, seeds 42-46")
    for lv in NAMES:
        O, A, C, cells = [], [], [], []
        ro, ra = defaultdict(list), defaultdict(list)
        lost, gain, tot, rec, top, detail = Counter(), Counter(), Counter(), Counter(), Counter(), defaultdict(list)
        for s in SEEDS:
            P = read(f"final_{lv}_a", s, "pipeline"); B = base[lv, s]; T = base["orig", s]
            assert len(P) == 119, (lv, s, len(P))
            o, a = {}, {}
            for eq, p in P.items():
                a[eq] = bool(B[eq]["numerical_recovery"]); red = bool(p["reduction"])
                o[eq] = bool(p["numerical_recovery"]) if red else a[eq]
                ro[eq].append(o[eq]); ra[eq].append(a[eq])
                if lv == "orig":
                    b = "reduced" if red else "kept"
                else:
                    meta = json.loads(Path(f"data/feynman_redundant/{lv}/{eq}.json").read_text())
                    d, n = len(meta["original_variables"]), p.get("selected_n")
                    b = ("no-reduction" if not red else "n<d" if n < d else "n>d" if n > d else
                         "right" if p.get("snapped") and row_class(p["exponents"], meta) == "pure" else "rows")
                t = bool(T[eq]["numerical_recovery"])
                tot[b] += 1; rec[b] += o[eq]; top[b] += t
                if t and not o[eq]:
                    lost[b] += 1; detail[b].append(eq[8:])
                gain[b] += o[eq] and not t
            O.append(sum(o.values()) / 1.19); A.append(sum(a.values()) / 1.19); C.append(sum(bool(T[e]["numerical_recovery"]) for e in P) / 1.19)
            cells.append(f"    seed {s}: alone {sum(a.values())}, ours {sum(o.values())}, ceiling {round(C[-1] * 1.19)}")
        eqs = sorted(ro); diff = np.array([np.mean(ro[e]) - np.mean(ra[e]) for e in eqs])
        gap = np.array([np.mean(ro[e]) - np.mean([bool(base['orig', s][e]['numerical_recovery']) for s in SEEDS]) for e in eqs])
        rng = np.random.default_rng(0); idx = rng.integers(0, 119, (20000, 119))
        ci = lambda v: "[%+.1f, %+.1f]" % tuple(np.percentile(v[idx].mean(1) * 100, [2.5, 97.5]))
        up, down = int((diff > 0).sum()), int((diff < 0).sum())
        print(f"  {lv}: alone {np.mean(A):.1f} +- {np.std(A, ddof=1):.1f}%  OURS {np.mean(O):.1f} +- {np.std(O, ddof=1):.1f}%  ceiling {np.mean(C):.1f}%")
        print(f"     vs alone {diff.mean() * 100:+.1f} {ci(diff)}, better/worse {up}/{down}, sign p {binom_two_sided(up, down):.1e}; vs ceiling {gap.mean() * 100:+.1f} {ci(gap)}")
        print("\n".join(cells))
        for b in tot:
            print(f"     stage 1/2 {b:13s} {tot[b]:4d}: ours {rec[b]:4d}  ceiling {top[b]:4d}  lost {lost[b]:3d}  gained {gain[b]:3d}  {dict(Counter(detail[b]).most_common(9))}")


if __name__ == "__main__":
    yields(); feynman()
