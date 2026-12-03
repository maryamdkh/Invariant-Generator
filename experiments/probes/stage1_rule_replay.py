"""Replay the Stage 1 selection rule offline with other thresholds.

Every finished task saved its Stage 1 sweep (validation NRMSE per n, plus the
full-input reference) in artifacts.tar.gz. This probe re-runs the selection
logic of adaptive.run_adaptive_sweep on those numbers with other settings and
reports what each setting would have recovered:

  - same n as the actual run -> the actual pipeline result
  - no reduction             -> PySR alone on the same inputs (baseline run)
  - another n < inputs       -> UNKNOWN (needs a rerun; reported, not guessed)

The sweep stopped once it selected (stop_on_first_success), so a stricter rule
that wants a larger n than was swept is also UNKNOWN.

Rule knobs (current config: factor 2, floor 1e-3, knee 1.25, no last-n check,
no gate):
  factor, floor : pass if train and val NRMSE <= max(factor * ref, floor)
  knee          : accept n if val(n) <= knee * val(n + 1)
  last_check    : at the last swept n, compare with the reference (the n + 1 = d
                  point) instead of accepting without comparison
  gate          : reduce only if the full-input reference fits (ref NRMSE <= gate)

    uv run python experiments/probes/stage1_rule_replay.py \
        --out experiments/outputs/stage1_rule_replay.txt
"""

from __future__ import annotations

import argparse
import itertools
import json
import tarfile
from pathlib import Path

RESULTS = Path("results/feynman_benchmark")
# level -> (ours runs, later overriding earlier; PySR-alone run on the same inputs)
LEVELS = {
    "original": (["fey_a"], "feyb_paper"),
    "L1": (["fey_l1_a2", "fey_l1_a3"], "fey_l1_b"),
    "L2": (["fey_l2_a"], "fey_l2_b"),
}


def stage1(task: Path) -> dict | None:
    tar_path = task / "artifacts.tar.gz"
    if not tar_path.exists():
        return None
    with tarfile.open(tar_path) as tar:
        for m in tar.getmembers():
            if m.name.endswith("stage1/adaptive_stage1_summary.json"):
                return json.load(tar.extractfile(m))
    return None


def load_level(runs: list[str], base: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for run in runs:
        for task in sorted((RESULTS / run / "seed42").iterdir()):
            p = task / "benchmark_summary.json"
            if not p.exists():
                continue
            e = json.loads(p.read_text())[0]
            s1 = stage1(task)
            if s1 is None:
                continue
            out[e["equation_id"]] = {"entry": e, "s1": s1}
    for task in (RESULTS / base / "seed42").iterdir():
        p = task / "benchmark_summary.json"
        if p.exists():
            e = json.loads(p.read_text())[0]
            if e["equation_id"] in out:
                out[e["equation_id"]]["base_rec"] = bool(e.get("baseline", {}).get("numerical_recovery"))
    return out


def replay(s1: dict, n_max: int, *, factor, floor, knee, last_check, gate):
    """Selected n, None (no reduction) or 'unknown'."""
    m = s1["metric"]
    ref = s1["reference"]
    ref_val = float(ref["test_metrics"][m])
    attainable = max(float(ref["train_metrics"][m]), ref_val)
    if gate is not None and attainable > gate:
        return None
    thr = max(factor * attainable, floor)
    runs = {r["n"]: r for r in s1["runs"]}
    cand = None
    for n in range(1, n_max + 1):
        if n not in runs:
            return "unknown"
        r = runs[n]
        tr, va = float(r["train_metrics"][m]), float(r["test_metrics"][m])
        if cand is not None and float(cand["test_metrics"][m]) <= knee * va:
            return cand["n"]
        cand = r if (tr <= thr and va <= thr) else None
        if n == n_max and cand is not None:
            if not last_check or va <= knee * ref_val:
                return n
    return None


def score(level: dict, **rule):
    rec = unknown = reduced = 0
    unk_ids, changed = [], []
    for eq, d in level.items():
        e, s1 = d["entry"], d["s1"]
        pipe = e.get("pipeline", {})
        actual = s1.get("selected_n")
        new = replay(s1, e["n_inputs"] - 1, **rule)
        if new == "unknown" or (new is not None and new != actual):
            unknown += 1
            unk_ids.append(f"{eq.removeprefix('feynman_')}(n {actual}->{new})")
            continue
        if new is None:
            r = d.get("base_rec", False)
        else:
            reduced += 1
            r = bool(pipe.get("numerical_recovery"))
        if new != actual:
            changed.append(eq.removeprefix("feynman_"))
        rec += r
    return rec, reduced, unknown, unk_ids, changed


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    lines: list[str] = []
    say = lines.append
    data = {name: load_level(*spec) for name, spec in LEVELS.items()}
    current = dict(factor=2.0, floor=1e-3, knee=1.25, last_check=False, gate=None)

    say("Check: replaying the CURRENT rule must reproduce every selected n")
    for name, level in data.items():
        bad = [eq for eq, d in level.items()
               if replay(d["s1"], d["entry"]["n_inputs"] - 1, **current) != d["s1"].get("selected_n")]
        say(f"  {name}: {len(level)} tasks, mismatches {len(bad)} {bad[:5]}")

    say("\nPySR alone on the same inputs: " + ", ".join(
        f"{n} {sum(d.get('base_rec', False) for d in lv.values())}" for n, lv in data.items()))
    say("\nrule (factor, floor, knee, last_check, gate) -> per level: recovered [reduced, unknown]")
    grid = itertools.product([2.0, 1.5, 1.25], [1e-3, 1e-4], [1.25, 1.1], [False, True], [None, 0.03, 0.01])
    rows = []
    for f, fl, k, lc, g in grid:
        rule = dict(factor=f, floor=fl, knee=k, last_check=lc, gate=g)
        res = {n: score(lv, **rule) for n, lv in data.items()}
        rows.append((rule, res))
        cells = "  ".join(f"{n} {r[0]:3d} [{r[1]:3d},{r[2]:2d}]" for n, r in res.items())
        say(f"  {f:4.2f} {fl:.0e} {k:4.2f} {str(lc):5s} {str(g):5s} | {cells}")

    say("\nDetails for selected rules")
    for rule in [current,
                 dict(current, last_check=True),
                 dict(current, last_check=True, gate=0.01),
                 dict(current, last_check=True, floor=1e-4)]:
        say(f"  {rule}")
        for n, lv in data.items():
            rec, red, unk, ids, ch = score(lv, **rule)
            say(f"    {n}: {rec} recovered, {red} reduced, unknown {unk}: {ids}")
            say(f"       newly no reduction: {ch}")

    text = "\n".join(lines)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
