"""VARCHECK, Hill ladder (RESEARCH_LOG 130): right variable, not only right n.

For each DEC-CMP equal-start cell ([64, 64] = "S", bigger = "B") and each
Hill-ladder surface (vm25, vm100, hill, rh2, rh3), runs Stage 2 (the
surface's own config, unchanged) from the saved Stage 1 checkpoint that
Stage 1 selected (n = 1 for every surface and cell; both rules agree), then
checks the variable on the Stage 2 checkpoint:

    terms  invariants with a nonzero Stage 2 weight (true: I11 only)
    e_A    I11 = sigma:A:sigma vs the true quadratic form (relative error after
           the best scale; hill_structure_quality.measure)
    right  terms == [I11] and e_A < 0.02 (the A threshold fixed in entry 128)

No shared code is changed. Stage 1 checkpoints: results/stage1_bigdec_small_equal
(S) and results/stage1_bigdec_equal (B), copied from Vera. Stage 2 output goes
next to them (results/<cell dir>/<surface>/stage2_sparse...).

    uv run python experiments/probes/varcheck_yield.py S hill     # one run
    uv run python experiments/probes/varcheck_yield.py --report   # table
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import hill_structure_quality as hsq  # noqa: E402
import unified_rule_yield as u  # noqa: E402
from s1_bigdec_yield import CONFIGS, SMALL  # noqa: E402

from invariant_generator.adaptive import config_for_adaptive_n  # noqa: E402
from invariant_generator.config import PROJECT_ROOT, load_config  # noqa: E402
from invariant_generator.sparsify import load_model_for_checkpoint, sparsify_encoder_from_checkpoint  # noqa: E402

SURFACES = ["vm25", "vm100", "hill", "rh2", "rh3"]
CELL = {"S": ("stage1_bigdec_small_equal", SMALL), "B": ("stage1_bigdec_equal", CONFIGS)}
OUT = PROJECT_ROOT / "experiments/outputs/varcheck_yield"
E_A_MAX = 0.02


def local(path: str) -> Path:
    """Checkpoint paths in the summaries are Vera paths; map them into this checkout."""
    return PROJECT_ROOT / path[path.index("results/"):]


def run(cell: str, name: str) -> dict:
    subdir, table = CELL[cell]
    config = u.unified(load_config(table[name]), name)
    config.adaptive.results_subdir = f"{subdir}/{name}"
    config.encoder.init = "equal"
    config.train.device = "cpu"
    summary = json.loads((PROJECT_ROOT / config.train.results_dir / subdir / name / "stage1"
                          / "adaptive_stage1_summary.json").read_text())
    n = summary["selected_n"]
    ckpt = local(summary["selected_checkpoint"])
    stage_config = config_for_adaptive_n(config, n)
    started = time.perf_counter()
    sparse = sparsify_encoder_from_checkpoint(stage_config, checkpoint_path=ckpt)
    seconds = time.perf_counter() - started
    s2 = json.loads(Path(sparse.summary_path).read_text())
    model = load_model_for_checkpoint(stage_config, sparse.checkpoint_path)
    names = list(model.invariant_pool.selected)
    S = s2["final_sparse_S"]
    terms = [[names[j] for j, v in enumerate(row) if abs(v) > 0] for row in S]
    m = hsq.measure(name, Path(sparse.checkpoint_path))
    rec = {
        "cell": cell, "surface": name, "n": n, "stage1_checkpoint": str(ckpt.relative_to(PROJECT_ROOT)),
        "stage2_checkpoint": str(Path(sparse.checkpoint_path).relative_to(PROJECT_ROOT)),
        "terms": terms, "e_A": m["e_A"], "e_z": m.get("e_z"),
        "e_A_stage1": hsq.measure(name, ckpt)["e_A"],
        "stage2_val": s2["test_metrics"].get(config.adaptive.metric),
        "stage2_seconds": seconds,
        "right": terms == [["I11"]] and m["e_A"] < E_A_MAX,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{cell}_{name}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)
    return rec


def report() -> None:
    lines = ["VARCHECK yield (Hill ladder): Stage 2 variable vs the true one (I11 only, e_A < 0.02)", ""]
    for cell in CELL:
        for name in SURFACES:
            p = OUT / f"{cell}_{name}.json"
            if not p.exists():
                lines.append(f"  {cell} {name:6s} not run")
                continue
            r = json.loads(p.read_text())
            lines.append(f"  {cell} {name:6s} n {r['n']} terms {r['terms']} e_A stage1 {r['e_A_stage1']:.3f} "
                         f"stage2 {r['e_A']:.3f} val {r['stage2_val']:.4f} right {r['right']} "
                         f"({r['stage2_seconds'] / 60:.0f} min)")
    text = "\n".join(lines)
    print(text)
    (PROJECT_ROOT / "experiments/outputs/varcheck_yield.txt").write_text(text + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--report"]:
        report()
    else:
        cells = [sys.argv[1]] if len(sys.argv) > 1 else list(CELL)
        names = sys.argv[2:] or SURFACES
        for c in cells:
            for s in names:
                run(c, s)
