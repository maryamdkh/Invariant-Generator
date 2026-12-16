"""Score SNAP-ONLY (RESEARCH_LOG 132): results/snaponly -> experiments/outputs/snap_only_score.txt.

Hill ladder: per case and arm, the Stage 2 row, fresh relative L2 and
recovery (< 3.2e-4, the yield criterion). Set a: per arm, recovered at
3.2e-4 and at 1e-6 (fresh relative L2), by outer form; paired wins; how often
snap rounded; sin to the true forms.

    uv run python experiments/probes/snap_only_score.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "snaponly"
REPORT = ROOT / "experiments" / "outputs" / "snap_only_score.txt"
YIELD, STRICT = 10**-3.5, 1e-6


def fmt(x) -> str:
    return "-" if x is None else f"{x:.1e}"


def main() -> None:
    lines = ["SNAP-ONLY (RESEARCH_LOG 132): snap as the only Stage 2 method", ""]
    lines.append("== Hill ladder (Stage 3 PySR 1 h each; recovered = fresh relative L2 < 3.2e-4)")
    lines.append(f"{'case':6} {'arm':6} {'D':>3} {'fresh L2':>9} {'rec':>4}  Stage 2 row")
    for case in ["vm25", "vm100", "hill", "rh2", "rh3"]:
        for arm in ["gated", "snap"]:
            path = OUT / "hill" / case / arm / "result.json"
            if not path.exists():
                lines.append(f"{case:6} {arm:6} missing")
                continue
            r = json.loads(path.read_text())
            s2 = r["stage2"]
            l2 = r.get("fresh_sample_relative_l2")
            row = s2["row_formulas"][0] if s2["row_formulas"] else ""
            if s2.get("exact_rows"):
                row += "   exact: " + " ".join(f"{v}" for v in s2["exact_rows"][0])
            lines.append(f"{case:6} {arm:6} {str(s2.get('denominator') or '-'):>3} {fmt(l2):>9} "
                         f"{'yes' if l2 is not None and l2 < YIELD else 'no':>4}  {row[:150]}")
    lines.append("")

    results = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(OUT / "sa" / "*" / "result.json")))]
    results = [r for r in results if not r.get("smoke")]
    lines.append(f"== Set a ({len(results)} equations with an n from S-ours; PySR 0.25 h per arm)")
    if results:
        def l2(r, arm):
            return r["arms"].get(arm, {}).get("fresh_sample_relative_l2")

        forms = sorted({r["outer_form"] for r in results})
        lines.append(f"{'':22} {'graded':>14} {'snap':>14}")
        for label, thr in (("recovered < 3.2e-4", YIELD), ("recovered < 1e-6", STRICT)):
            for form in [None, *forms]:
                sub = [r for r in results if form is None or r["outer_form"] == form]
                g = sum(1 for r in sub if (l2(r, "graded") or 1) < thr)
                s = sum(1 for r in sub if (l2(r, "snap") or 1) < thr)
                name = label if form is None else f"  {form}"
                lines.append(f"{name:22} {g:>10}/{len(sub):<3} {s:>10}/{len(sub):<3}")
        only_g = [r["case"] for r in results if (l2(r, "graded") or 1) < YIELD <= (l2(r, "snap") or 1)]
        only_s = [r["case"] for r in results if (l2(r, "snap") or 1) < YIELD <= (l2(r, "graded") or 1)]
        better = sum(1 for r in results if l2(r, "snap") is not None and l2(r, "graded") is not None
                     and l2(r, "snap") < l2(r, "graded"))
        snapped = [r for r in results if r["arms"]["snap"]["stage2"]["snapped"]]
        lines += [
            "",
            f"only graded recovers (3.2e-4): {len(only_g)} {' '.join(only_g)}",
            f"only snap recovers (3.2e-4):   {len(only_s)} {' '.join(only_s)}",
            f"snap lower fresh L2 than graded: {better}/{len(results)} (single seed; PySR noise)",
            f"snap rounded (a denominator passed): {len(snapped)}/{len(results)}; "
            f"denominators {sorted(r['arms']['snap']['stage2']['denominator'] for r in snapped)}",
            "rounded but far from the true forms (sin > 0.05): "
            + " ".join(r["case"] for r in snapped if (r["arms"]["snap"]["sin_vs_truth"] or 0) > 0.05),
            "Stage 1 reproduces VARCHECK (|val diff| <= 1%): "
            f"{sum(1 for r in results if abs(r['stage1_val'] - r['varcheck_stage1_val']) <= 0.01 * r['varcheck_stage1_val'])}/{len(results)}",
            "",
            f"{'equation':12} {'n':>2} {'form':14} {'graded L2':>10} {'snap L2':>10} {'D':>3} {'sin snap':>9}",
        ]
        for r in results:
            s = r["arms"]["snap"]
            lines.append(f"{r['case']:12} {r['n']:>2} {r['outer_form']:14} {fmt(l2(r, 'graded')):>10} "
                         f"{fmt(l2(r, 'snap')):>10} {str(s['stage2']['denominator'] or '-'):>3} "
                         f"{fmt(s['sin_vs_truth']):>9}")
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
