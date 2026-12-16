"""PYSR-DIFF (RESEARCH_LOG 131): PySR only where decoders or n rules give PySR different inputs.

Question 1 (decoder) and Question 2 (n rule) of DEC-CMP (log 128) end with
"PySR only on equations whose PySR input differs". VARCHECK (log 130) gives the
Stage 2 rows of every pick; two picks give the same PySR input when both are
"no reduction", or both have the same n and the same Stage 2 row space
(sin of the largest principal angle < 1e-3).

  --make-tasks   (Mac or Vera) writes cluster/tasks_pysrdiff.txt from
                 results/varcheck: one line "LEVEL EQUATION CELL N" per distinct
                 PySR input that is needed (N = none: PySR on the raw inputs,
                 the same for both cells, written once with CELL S).
  run (default)  one task: N = int -> Stage 1 retrained at N (exactly as
                 VARCHECK, same config, seed, target), Stage 2, then Stage 3
                 PySR exactly as run_pipeline (same budget and stop condition);
                 N = none -> run_pysr_baseline (PySR alone). Writes result.json
                 (recovery, equations) and keeps only small files.

    uv run python experiments/probes/pysr_diff.py --make-tasks
    uv run python experiments/probes/pysr_diff.py --level L2 --equation feynman_I_12_1 --cell S --n 2
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parents[2]
CONFIG = {
    ("S", "fey"): "configs/s1_bigdec/feynman_small_equal.toml",
    ("B", "fey"): "configs/s1_bigdec/feynman_l1_bigdec_equal.toml",
    ("S", "sa"): "configs/s1_bigdec/sa_small_equal.toml",
    ("B", "sa"): "configs/s1_bigdec/sa_bigdec_equal.toml",
}
DATA = {"orig": "data/feynman_all", "L1": "data/feynman_redundant/L1", "L2": "data/feynman_redundant/L2",
        "L3": "data/feynman_redundant/L3", "sa": "data/synthetic/sa"}
LEVELS = ["orig", "L1", "L2", "L3", "sa"]
SAME = 1e-3


def varcheck(cell: str, level: str, eq: str) -> dict:
    return json.loads((ROOT / f"results/varcheck/{cell}/{level}/{eq}/varcheck.json").read_text())


def make_tasks(path: Path) -> None:
    import varcheck_score as v

    def space(rec: dict, rule: str):
        n = rec["picks"].get(rule)
        if not isinstance(n, int):
            return None, None
        return n, v.orth(np.array(rec["runs"][str(n)]["stage2_rows"], dtype=float))

    def same(a, b) -> bool:
        if a[0] is None or b[0] is None:
            return a[0] is None and b[0] is None
        return a[0] == b[0] and v.sin_max(a[1], b[1]) < SAME

    tasks: set[tuple[str, str, str, str]] = set()
    counts = {}
    for level in LEVELS:
        eqs = sorted(Path(p).parent.name for p in glob.glob(str(ROOT / f"results/varcheck/S/{level}/*/varcheck.json")))
        c = {"Q1": 0, "Q2_S": 0, "Q2_B": 0}
        for eq in eqs:
            rec = {cell: varcheck(cell, level, eq) for cell in "SB"}
            sp = {(cell, rule): space(rec[cell], rule) for cell in "SB" for rule in ("ours", "utol")}
            need = set()
            if not same(sp["S", "ours"], sp["B", "ours"]):
                c["Q1"] += 1
                need |= {("S", "ours"), ("B", "ours")}
            for cell in "SB":
                if not same(sp[cell, "ours"], sp[cell, "utol"]):
                    c[f"Q2_{cell}"] += 1
                    need |= {(cell, "ours"), (cell, "utol")}
            for cell, rule in need:
                n = sp[cell, rule][0]
                tasks.add((level, eq, "S", "none") if n is None else (level, eq, cell, str(n)))
        counts[level] = {"equations": len(eqs), **c}
    lines = sorted(tasks, key=lambda t: (LEVELS.index(t[0]), t[1], t[2], t[3]))
    path.write_text("".join(" ".join(t) + "\n" for t in lines))
    print(json.dumps(counts, indent=1))
    print(f"{len(lines)} tasks ({sum(t[3] == 'none' for t in lines)} PySR alone) -> {path}")


def run(args: argparse.Namespace) -> None:
    from invariant_generator.adaptive import (
        adaptive_sparsification_run_id, config_for_adaptive_n, run_adaptive_sweep,
    )
    from invariant_generator.adaptive_symbolic import train_encoded_symbolic_from_config
    from invariant_generator.config import load_config
    from invariant_generator.data import prepare_training_data
    from invariant_generator.feynman_benchmark import _with_stop_condition, problem_config, run_pysr_baseline
    from invariant_generator.input_features import input_feature_names
    from invariant_generator.sparsify import sparsify_encoder_from_checkpoint
    from invariant_generator.symbolic import transform_symbolic_target
    import varcheck_score as v

    kind = "sa" if args.level == "sa" else "fey"
    data_dir = ROOT / DATA[args.level]
    entry = {e["equation_id"]: e for e in json.loads((data_dir / "manifest.json").read_text())}[args.equation]
    rec = varcheck(args.cell, args.level, args.equation)
    out_dir = ROOT / f"results/pysrdiff/{args.level}/{args.equation}/{args.cell}_n{args.n}"
    work = out_dir / "work"
    base = load_config(ROOT / CONFIG[args.cell, kind])
    base.data.data_dir = data_dir
    base.train.seed = args.seed
    base.symbolic.random_state = args.seed
    if args.pysr_hours is not None:
        base.symbolic.timeout_hours = args.pysr_hours
    if args.epochs:
        base.train.epochs = args.epochs
        base.sparsification.masked_refit_epochs = args.epochs
    result = {"level": args.level, "equation_id": args.equation, "cell": args.cell, "n": args.n,
              "config": CONFIG[args.cell, kind], "formula": entry.get("formula"),
              "picked_by": {f"{c}_{r}": varcheck(c, args.level, args.equation)["picks"].get(r)
                            for c in "SB" for r in ("ours", "utol")},
              "pysr_timeout_hours": base.symbolic.timeout_hours}
    shutil.rmtree(work, ignore_errors=True)  # a rerun after a crash starts clean
    started = time.perf_counter()
    if args.n == "none":
        config = problem_config(base, entry, results_dir=work)
        result.update(run_pysr_baseline(config, work / "baseline_pysr"))
        shutil.copy(work / "baseline_pysr" / "equations.csv", out_dir / "equations.csv") if (
            work / "baseline_pysr" / "equations.csv").exists() else None
    else:
        n = int(args.n)
        target = rec["target"]
        base.data.target_transform = target
        base.symbolic.target_transform = "exp" if target == "log" else "identity"
        config = problem_config(base, entry, results_dir=work)
        assert config.data.target_transform == target
        config.adaptive.n_min = n
        config.adaptive.n_max = n
        config.adaptive.stop_on_first_success = False
        config.adaptive.reference_fit_gate = None
        stage1 = run_adaptive_sweep(config)
        best = stage1.runs[0]
        metric = config.adaptive.metric
        stage_config = config_for_adaptive_n(config, n)
        sparse = sparsify_encoder_from_checkpoint(stage_config, checkpoint_path=best.checkpoint)
        s2 = json.loads(Path(sparse.summary_path).read_text())
        rows = np.array(s2["formulas"]["raw_coefficients"], dtype=float)
        ref_rows = np.array(rec["runs"][str(n)]["stage2_rows"], dtype=float)
        T = v.truth(args.level, args.equation, input_feature_names(stage_config))
        result.update({
            "target": target,
            "stage1_val": best.test_metrics[metric], "varcheck_stage1_val": rec["runs"][str(n)]["stage1_val"],
            "stage2_val": s2["test_metrics"].get(metric), "snapped": s2.get("snapped"),
            "exponents": s2.get("exact_raw_coefficients"), "stage2_rows": rows.tolist(),
            "sin_vs_varcheck_rows": v.sin_max(v.orth(rows), v.orth(ref_rows)),
            "sin_vs_truth": v.sin_max(v.orth(rows), T) if T.shape[1] == n else None,
        })
        # Stage 3 exactly as feynman_benchmark.run_pipeline.
        symbolic_config = config_for_adaptive_n(config, n)
        symbolic_config.train.run_id = adaptive_sparsification_run_id(symbolic_config)
        data = prepare_training_data(symbolic_config)
        pysr_target = transform_symbolic_target(data.y_train, target_transform=symbolic_config.symbolic.target_transform)
        symbolic_config = _with_stop_condition(symbolic_config, pysr_target)
        t3 = time.perf_counter()
        stage3 = train_encoded_symbolic_from_config(symbolic_config, checkpoint_path=sparse.checkpoint_path)
        result["pysr_seconds"] = time.perf_counter() - t3
        result["best_equation_in_groups"] = stage3.best_equation
        result.update(json.loads((stage3.output_dir / "original_input_evaluation.json").read_text()))
        metrics = json.loads(stage3.metrics_path.read_text())
        result["validation_rmse"] = None if metrics.get("validation") is None else metrics["validation"]["rmse"]
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ("equations.csv", "equation_in_original_inputs.txt"):
            if (stage3.output_dir / name).exists():
                shutil.copy(stage3.output_dir / name, out_dir / name)
    result["seconds"] = time.perf_counter() - started
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(result, indent=1, default=str))
    if not args.keep_work:
        shutil.rmtree(work, ignore_errors=True)  # Vera file quota: keep only small files
    print(f"{args.level} {args.equation} {args.cell} n={args.n}: numerical {result.get('numerical_recovery')} "
          f"symbolic {result.get('symbolic_recovery')} l2 {result.get('fresh_sample_relative_l2')}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--make-tasks", action="store_true")
    p.add_argument("--tasks-file", type=Path, default=ROOT / "cluster/tasks_pysrdiff.txt")
    p.add_argument("--level", choices=LEVELS)
    p.add_argument("--equation")
    p.add_argument("--cell", choices=["S", "B"])
    p.add_argument("--n", help="int, or none for PySR on the raw inputs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=0, help="Smoke tests only.")
    p.add_argument("--pysr-hours", type=float, default=None, help="Smoke tests only.")
    p.add_argument("--keep-work", action="store_true")
    args = p.parse_args()
    if args.make_tasks:
        make_tasks(args.tasks_file)
    else:
        run(args)


if __name__ == "__main__":
    main()
