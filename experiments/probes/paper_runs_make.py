"""PAPER-RUNS (RESEARCH_LOG 138): task lists and configs for the three paper runs.

1. PAPER-SEEDS  Feynman ladder (original, L1, L2, L3), seeds 43-46, both arms
                (ours = frozen config, PySR alone = paper PySR config), exactly
                as the seed-42 ladder. Task files cluster/tasks_seeds_<level>.txt,
                "EQUATION SEED", seed-major (all of seed 43 first), so the
                seeds finish in order if the allocation runs short.
2. PAPER-YIELD  vm25, vm100, hill, rh3 with the paper's final setting:
                unified Stage 1 rule ([64, 64], random start, 3 restarts with
                restart 0 from the reference gradients, NRMSE, 2x reference,
                knee 1.25 with the last-n check, no gate), snap Stage 2
                (SNAP-ONLY settings), PySR 1 h. Configs configs/paper/yield/,
                written from configs/hill_ladder/ by changing only the
                [adaptive], [sparsification] and PySR time keys. Ours seeds
                42-46 (cluster/tasks_yield_paper.txt); PySR alone seeds 43-46
                (cluster/tasks_yield_paper_b.txt; seed 42 exists).
3. GRAD-SUB     gradient-subspace baseline (experiments/probes/grad_subspace.py):
                one task per equation that ours (seed 42, frozen rule) reduces,
                "LEVEL EQUATION N" with ours' n (cluster/tasks_gradsub.txt).

    uv run python experiments/probes/paper_runs_make.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))

NEW_SEEDS = [43, 44, 45, 46]
LEVEL_TASKS = {"orig": "cluster/tasks_fey.txt", "L1": "cluster/tasks_fey.txt",
               "L2": "cluster/tasks_l2.txt", "L3": "cluster/tasks_l3.txt"}
SURFACES = ["vm25", "vm100", "hill", "rh3"]

ADAPTIVE = {
    "metric": '"nrmse"',
    "acceptance": '"relative_to_reference"',
    "relative_factor": "2.0",
    "relative_floor": "1e-3",
    "restarts": "3",
    "reference_init": "true",
    "knee_ratio": "1.25",
    "knee_last_vs_reference": "true",
    "patience": "0",
    "stop_on_first_success": "true",
}
DROP_ADAPTIVE = {"max_generalization_gap"}  # unified rule: no generalization-gap test (None)
SPARSIFICATION = {
    "method": '"snap"',
    "snap_basis": '"rref"',
    "snap_acceptance": '"relative_to_dense"',
    "snap_denominators": "[1, 2, 3, 4, 6]",
    "snap_unit_spread": "true",
    "snap_drop_constant_inputs": "true",
    "masked_refit_epochs": "4000",
    "masked_refit_learning_rate": "3e-3",
    "masked_refit_schedule": '"cosine"',
    "masked_refit_min_learning_rate": "1e-5",
}
SYMBOLIC = {"timeout_hours": "1.0"}
TRAIN = {"device": '"cpu"'}


def patch_section(text: str, section: str, values: dict[str, str], drop: set[str] = frozenset()) -> str:
    """Set keys inside one [section] of a TOML file (comments kept), add missing keys."""
    start = text.index(f"[{section}]\n")
    nxt = re.search(r"^\[", text[start + len(section) + 3:], flags=re.M)
    end = len(text) if nxt is None else start + len(section) + 3 + nxt.start()
    lines = text[start:end].split("\n")
    seen = set()
    out = []
    for line in lines:
        m = re.match(r"^([A-Za-z_]+)\s*=", line)
        if m and m.group(1) in drop:
            continue
        if m and m.group(1) in values:
            out.append(f"{m.group(1)} = {values[m.group(1)]}  # PAPER-RUNS (log 138)")
            seen.add(m.group(1))
        else:
            out.append(line)
    missing = [f"{k} = {v}  # PAPER-RUNS (log 138)" for k, v in values.items() if k not in seen]
    while out and out[-1] == "":
        out.pop()
    return text[:start] + "\n".join(out + missing) + "\n\n" + text[end:]


def yield_configs() -> list[Path]:
    paths = []
    out_dir = ROOT / "configs/paper/yield"
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in SURFACES:
        text = (ROOT / f"configs/hill_ladder/{s}.toml").read_text()
        text = patch_section(text, "adaptive", ADAPTIVE, DROP_ADAPTIVE)
        text = patch_section(text, "sparsification", SPARSIFICATION)
        text = patch_section(text, "symbolic", SYMBOLIC)
        text = patch_section(text, "train", TRAIN)
        header = (f"# PAPER-YIELD (RESEARCH_LOG 138): configs/hill_ladder/{s}.toml with the paper's\n"
                  "# final Stage 1 rule and snap Stage 2. Written by experiments/probes/paper_runs_make.py;\n"
                  "# do not edit by hand.\n")
        path = out_dir / f"{s}.toml"
        path.write_text(header + text)
        paths.append(path)
    return paths


def check_yield_configs(paths: list[Path]) -> None:
    from invariant_generator.config import load_config

    for p in paths:
        c = load_config(p)
        a, sp = c.adaptive, c.sparsification
        assert (a.metric, a.acceptance, a.restarts, a.reference_init, a.knee_ratio) == (
            "nrmse", "relative_to_reference", 3, True, 1.25), p
        assert a.knee_last_vs_reference and a.reference_fit_gate is None and a.max_generalization_gap is None, p
        assert c.encoder.init == "random" and c.model.hidden_dims == [64, 64], p
        assert sp.method == "snap" and sp.snap_unit_spread and sp.snap_drop_constant_inputs, p
        assert sp.masked_refit_epochs == 4000 and c.symbolic.timeout_hours == 1.0, p


def equations(path: str) -> list[str]:
    return [line.split()[0] for line in (ROOT / path).read_text().splitlines() if line.strip()]


def gradsub_tasks() -> list[str]:
    """Equations that ours (seed 42, frozen rule) reduces, with ours' n."""
    import json

    import stage1_rule_replay as r

    final = dict(factor=2.0, floor=1e-3, knee=1.25, last_check=True, gate=0.04)
    lines = []
    levels = {**r.LEVELS, "L3": (["fey_l3_a"], "fey_l3_b")}
    for name, short in (("original", "orig"), ("L1", "L1"), ("L2", "L2"), ("L3", "L3")):
        data = r.load_level(*levels[name])
        for eq, d in sorted(data.items()):
            n = r.replay(d["s1"], d["entry"]["n_inputs"] - 1, **final)
            assert n != "unknown", (name, eq)
            if n is not None:
                assert n == d["s1"].get("selected_n"), (name, eq, n)  # replay is exact (log 106)
                lines.append(f"{short} {eq} {n}")
    return lines


def main() -> None:
    for level, src in LEVEL_TASKS.items():
        eqs = equations(src)
        assert len(eqs) == 119, (level, len(eqs))
        lines = [f"{eq} {seed}" for seed in NEW_SEEDS for eq in eqs]
        (ROOT / f"cluster/tasks_seeds_{level}.txt").write_text("\n".join(lines) + "\n")
        print(f"cluster/tasks_seeds_{level}.txt: {len(lines)} tasks (seeds {NEW_SEEDS})")

    paths = yield_configs()
    check_yield_configs(paths)
    rel = [p.relative_to(ROOT) for p in paths]
    (ROOT / "cluster/tasks_yield_paper.txt").write_text(
        "".join(f"{p} {seed}\n" for seed in [42, *NEW_SEEDS] for p in rel))
    (ROOT / "cluster/tasks_yield_paper_b.txt").write_text(
        "".join(f"{p} {seed}\n" for seed in NEW_SEEDS for p in rel))
    print(f"configs/paper/yield: {len(paths)} configs; tasks_yield_paper.txt {5 * len(paths)}, "
          f"tasks_yield_paper_b.txt {4 * len(paths)}")

    lines = gradsub_tasks()
    (ROOT / "cluster/tasks_gradsub.txt").write_text("\n".join(lines) + "\n")
    per = {lv: sum(line.startswith(lv + " ") for line in lines) for lv in ("orig", "L1", "L2", "L3")}
    print(f"cluster/tasks_gradsub.txt: {len(lines)} tasks {per}")


if __name__ == "__main__":
    main()
