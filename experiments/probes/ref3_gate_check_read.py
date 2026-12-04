"""Read the local reference-restart gate check (run_ref3_gate_check.sh):
old reference (single run, from the saved runs) vs best of 3 restarts, gate
decision, selected n, d, and whether FEY-B recovers the equation.

    uv run python experiments/probes/ref3_gate_check_read.py \
        > experiments/outputs/ref3_gate_check.txt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from stage1_rule_replay import stage1  # noqa: E402

ROOT = Path("results/feynman_benchmark")
OLD = {"original": ["fey_a"], "L1": ["fey_l1_a3", "fey_l1_a2"], "L2": ["fey_l2_a"]}


def old_ref(level: str, eq: str) -> float | None:
    for run in OLD[level]:
        s = stage1(ROOT / run / "seed42" / eq)
        if s:
            m = s["metric"]
            r = s["reference"]
            return max(r["train_metrics"][m], r["test_metrics"][m])
    return None


def main() -> None:
    feyb = {}
    for p in (ROOT / "feyb_paper" / "seed42").glob("*/benchmark_summary.json"):
        e = json.loads(p.read_text())[0]
        feyb[e["equation_id"]] = bool(e["baseline"].get("numerical_recovery"))
    print("level     equation     d  old ref  new ref (restarts)            gated  n   FEY-B")
    for level_dir in sorted((ROOT / "fey_s2_check").iterdir()):
        for task in sorted((level_dir / "seed42").iterdir()):
            if not task.is_dir():
                continue
            summ = list(task.rglob("adaptive_stage1_summary.json"))
            res = json.loads((task / "benchmark_summary.json").read_text())[0]
            row = res["stage1"]
            if not summ:
                print(f"{level_dir.name:8s}  {task.name[8:]:11s} no Stage 1 summary: {str(row)[:80]}")
                continue
            # the chosen target's summary is the one whose reference was used
            s = json.loads(summ[0].read_text()) if len(summ) == 1 else min(
                (json.loads(p.read_text()) for p in summ),
                key=lambda x: x["reference"]["test_metrics"][x["metric"]])
            m = s["metric"]
            r = s["reference"]
            new = max(r["train_metrics"][m], r["test_metrics"][m])
            rs = [round(x["test_metrics"][m], 3) for x in r.get("restarts", [])]
            meta = Path("data/feynman_all" if level_dir.name == "original"
                        else f"data/feynman_redundant/{level_dir.name}") / f"{task.name}.json"
            d = len(json.loads(meta.read_text()).get("original_variables",
                                                     json.loads(meta.read_text()).get("variables", [])))
            o = old_ref(level_dir.name, task.name)
            print(f"{level_dir.name:8s}  {task.name[8:]:11s} {d:2d}  {o:.3f}    {new:.3f} {str(rs):22s} "
                  f"{str(bool(s.get('gated_out'))):5s}  {row.get('selected_n')}   {feyb.get(task.name)}")


if __name__ == "__main__":
    main()
