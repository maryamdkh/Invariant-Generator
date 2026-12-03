"""Why Stage 1 accepts wrong reductions: read each run's Stage 1 summary
(from artifacts.tar.gz) and print, for the selected n, its validation metric,
the full-input reference metric, and the ratio between them.

The knee rule accepts n when n + 1 improves the fit by less than
knee_ratio (1.25). For the last swept n (n = inputs - 1) the code accepts it
without any comparison, although the full-input reference IS the n + 1 = d
point. This probe shows which selections that skipped comparison decides.

    uv run python experiments/probes/stage1_last_n_check.py --runs fey_a fey_l1_a2 fey_l1_a3 fey_l2_a
"""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

RESULTS = Path("results/feynman_benchmark")


def stage1_summary(task_dir: Path) -> dict | None:
    tar_path = task_dir / "artifacts.tar.gz"
    if not tar_path.exists():
        return None
    with tarfile.open(tar_path) as tar:
        for m in tar.getmembers():
            if m.name.endswith("stage1/adaptive_stage1_summary.json"):
                return json.load(tar.extractfile(m))
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["fey_a"])
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    lines: list[str] = []
    say = lines.append
    for run in a.runs:
        say(f"== {run}")
        say("  equation       inputs n_sel last? val(n)    ref(d)    val/ref  ref_fit  recovered")
        for task in sorted((RESULTS / run / "seed42").iterdir()):
            summ_path = task / "benchmark_summary.json"
            if not summ_path.exists():
                continue
            entry = json.loads(summ_path.read_text())[0]
            pipe = entry.get("pipeline", {})
            s1 = stage1_summary(task)
            if not s1 or s1.get("selected_n") is None:
                continue
            n = s1["selected_n"]
            runs = {r["n"]: r for r in s1["runs"]}
            metric = s1["metric"]
            val = float(runs[n]["test_metrics"][metric])
            ref = s1.get("reference", {})
            ref_val = float(ref.get("test_metrics", {}).get(metric, float("nan")))
            ref_fit = max(float(ref.get("train_metrics", {}).get(metric, float("nan"))), ref_val)
            last = n == entry["n_inputs"] - 1
            say(f"  {entry['equation_id'].removeprefix('feynman_'):14s} {entry['n_inputs']:5d} {n:5d} {'LAST' if last else '    '}  "
                f"{val:.2e}  {ref_val:.2e}  {val / ref_val:6.2f}  {ref_fit:.2e}  {bool(pipe.get('numerical_recovery'))}")
    text = "\n".join(lines)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
