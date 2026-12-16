"""SNAP-ONLY (RESEARCH_LOG 132): what is lost if snap is the only Stage 2 method?

Snap here is the log-119 "unified" variant, now opt-in config instead of a
monkeypatch (the monkeypatch stored wrong exact rows: rescaled rows rounded
again, e.g. all zeros on vm25):
    method snap, rref basis, denominators 1 2 3 4 6, accepted if the frozen
    refit is within 2x of the unrounded rows' refit (floor 1e-3),
    snap_unit_spread, snap_drop_constant_inputs, refit 4000 epochs lr 3e-3
    cosine to 1e-5 (set a's own refit setting).

Two parts, one array task per line of cluster/tasks_snaponly.txt:
  hill CASE ARM   Hill ladder (vm25 vm100 hill rh2 rh3), from the saved
                  seed-42 Stage 1 checkpoint (n = 1). ARM gated = the saved
                  gated Stage 2 checkpoint, snap = Stage 2 snap now. Then
                  Stage 3 PySR (the ladder's PySR settings, time limit
                  --pysr-hours, numprocs 8), scored as run_yield_benchmark
                  (fresh surface points, recovered if relative L2 < 3.2e-4).
                  Both arms get the same PySR budget.
  sa EQ -         set a, n = VARCHECK's S-ours pick (the final network,
                  [64, 64] + equal start). Stage 1 retrained at n (as
                  PYSR-DIFF), then from the same checkpoint Stage 2 graded and
                  Stage 2 snap, each followed by Stage 3 PySR as PYSR-DIFF.

    uv run python experiments/probes/snap_only.py --make-tasks
    uv run python experiments/probes/snap_only.py hill rh3 snap
    uv run python experiments/probes/snap_only.py sa sa_d06_05 -
Outputs: results/snaponly/<part>/<case>/<arm>/result.json (small files only).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from fractions import Fraction
import glob
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "snaponly"
HILL_CASES = ["vm25", "vm100", "hill", "rh2", "rh3"]
SA_CONFIG = "configs/s1_bigdec/sa_small_equal.toml"
SA_DATA = "data/synthetic/sa"


def use_snap(config) -> None:
    sp = config.sparsification
    sp.method = "snap"
    sp.snap_basis = "rref"
    sp.snap_acceptance = "relative_to_dense"
    sp.snap_denominators = [1, 2, 3, 4, 6]
    sp.snap_unit_spread = True
    sp.snap_drop_constant_inputs = True
    sp.masked_refit_epochs = 4000
    sp.masked_refit_learning_rate = 3e-3
    sp.masked_refit_schedule = "cosine"
    sp.masked_refit_min_learning_rate = 1e-5
    config.adaptive.relative_factor = 2.0
    config.adaptive.relative_floor = 1e-3


def make_tasks(path: Path) -> None:
    lines = [f"hill {case} {arm}" for case in HILL_CASES for arm in ("gated", "snap")]
    skipped = 0
    for p in sorted(glob.glob(str(ROOT / "results/varcheck/S/sa/*/varcheck.json"))):
        n = json.loads(Path(p).read_text())["picks"].get("ours")
        if isinstance(n, int):
            lines.append(f"sa {Path(p).parent.name} -")
        else:
            skipped += 1  # no reduction: PySR alone, the same for both arms
    path.write_text("".join(line + "\n" for line in lines))
    print(f"{len(lines)} tasks ({len(HILL_CASES) * 2} hill, {len(lines) - 10} set a; "
          f"{skipped} set a without n skipped) -> {path}")


def stage2_summary(path: Path) -> dict:
    s = json.loads(Path(path).read_text())
    return {
        "method": s.get("method", "gated"),
        "snapped": s.get("snapped"),
        "denominator": s.get("selected_denominator"),
        "exact_rows": s.get("exact_raw_coefficients"),
        "rows": s["formulas"]["raw_coefficients"],
        "row_formulas": [f.get("raw_formula") for f in s["formulas"]["formulas"]],
        "stage2_test": s.get("test_metrics"),
        "dense_refit": s.get("dense_refit"),
        "candidates": [{k: c.get(k) for k in ("denominator", "passes", "rounding_residual", "test_metrics")}
                       for c in s.get("candidate_results", [])],
    }


def run_hill(case: str, arm: str, args: argparse.Namespace) -> dict:
    from invariant_generator.adaptive import adaptive_results_dir
    from invariant_generator.adaptive_symbolic import _symbolic_inputs, train_encoded_symbolic_from_config
    from invariant_generator.data import prepare_training_data
    from invariant_generator.input_features import input_feature_names
    from invariant_generator.pysr_watch import LossWatcher, recovery_loss_threshold
    from invariant_generator.sparsify import load_model_for_checkpoint, sparsify_encoder_from_checkpoint
    from invariant_generator.utils import resolve_device
    from invariant_generator.yield_benchmark import (
        RECOVERY_THRESHOLD, _evaluate_equation, _score, fresh_points, load_truth,
    )
    import stage2_snap_yield_probe as old
    import torch

    out = OUT / "hill" / case / arm
    config = old.load_case_config(case, "unified")  # saved Stage 2 config of the seed-42 ladder run
    config.train.results_dir = out / "work"
    config.symbolic.timeout_hours = args.pysr_hours
    config.symbolic.numprocs = 8
    config.symbolic.random_state = 42
    use_snap(config)
    if args.epochs:
        config.sparsification.masked_refit_epochs = args.epochs
    result: dict = {"part": "hill", "case": case, "arm": arm, "pysr_timeout_hours": args.pysr_hours}
    if arm == "snap":
        t = time.perf_counter()
        sparse = sparsify_encoder_from_checkpoint(config, checkpoint_path=ROOT / old.CASES[case][1],
                                                  run_id="stage2_snap")
        result["stage2_seconds"] = time.perf_counter() - t
        checkpoint_path, summary_path = sparse.checkpoint_path, sparse.summary_path
    else:
        checkpoint_path = ROOT / old.CASES[case][0] / "checkpoint_best.pt"
        summary_path = ROOT / old.CASES[case][0] / "adaptive_stage2_sparsify.json"
    result["stage2"] = stage2_summary(summary_path)
    if args.stage2_only:
        return result

    symbolic_config = deepcopy(config)
    out3 = adaptive_results_dir(symbolic_config) / symbolic_config.symbolic.output_subdir
    symbolic_config.symbolic.output_directory = str(out3)
    data = prepare_training_data(symbolic_config)
    watch = LossWatcher(out3, recovery_loss_threshold(symbolic_config.symbolic.weight_mode, data.y_train,
                                                      RECOVERY_THRESHOLD))
    symbolic_config.symbolic.early_stop_condition = watch.julia_stop_condition(
        symbolic_config.symbolic.early_stop_condition)
    t = time.perf_counter()
    with watch:
        stage3 = train_encoded_symbolic_from_config(symbolic_config, checkpoint_path=checkpoint_path)
    result["pysr_seconds"] = time.perf_counter() - t
    result.update(watch.report())
    result["best_equation_in_groups"] = stage3.best_equation

    device = resolve_device(config.train.device)
    model = load_model_for_checkpoint(config, checkpoint_path).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    def predict(X: np.ndarray) -> np.ndarray:
        J = _symbolic_inputs(model, X, input_feature_names(config), device=device,
                             exact_coefficients=checkpoint.get("exact_raw_coefficients"),
                             transform=config.symbolic.encoded_feature_transform.lower())
        return _evaluate_equation(stage3.best_equation, J)

    truth, plane = load_truth(config)
    X_fresh, y_fresh = fresh_points(config, truth, plane)
    result.update(_score(predict(X_fresh), y_fresh, predict(data.X_test), data.y_test))
    out.mkdir(parents=True, exist_ok=True)
    if (out3 / "equations.csv").exists():
        shutil.copy(out3 / "equations.csv", out / "equations.csv")
    return result


def run_sa(eq: str, args: argparse.Namespace) -> dict:
    from invariant_generator.adaptive import config_for_adaptive_n, run_adaptive_sweep
    from invariant_generator.adaptive_symbolic import train_encoded_symbolic_from_config
    from invariant_generator.config import load_config
    from invariant_generator.data import prepare_training_data
    from invariant_generator.feynman_benchmark import _with_stop_condition, problem_config
    from invariant_generator.input_features import input_feature_names
    from invariant_generator.sparsify import sparsify_encoder_from_checkpoint
    from invariant_generator.symbolic import transform_symbolic_target
    import varcheck_score as v

    data_dir = ROOT / SA_DATA
    entry = {e["equation_id"]: e for e in json.loads((data_dir / "manifest.json").read_text())}[eq]
    rec = json.loads((ROOT / f"results/varcheck/S/sa/{eq}/varcheck.json").read_text())
    n = int(rec["picks"]["ours"])
    out = OUT / "sa" / eq
    base = load_config(ROOT / SA_CONFIG)
    base.data.data_dir = data_dir
    base.train.seed = 42
    base.symbolic.random_state = 42
    base.symbolic.timeout_hours = args.pysr_hours if args.pysr_hours_set else base.symbolic.timeout_hours
    if args.epochs:
        base.train.epochs = args.epochs
    target = rec["target"]
    base.data.target_transform = target
    base.symbolic.target_transform = "exp" if target == "log" else "identity"
    config = problem_config(base, entry, results_dir=out / "work")
    config.adaptive.n_min = config.adaptive.n_max = n
    config.adaptive.stop_on_first_success = False
    config.adaptive.reference_fit_gate = None
    t = time.perf_counter()
    best = run_adaptive_sweep(config).runs[0]
    metric = config.adaptive.metric
    result: dict = {"part": "sa", "case": eq, "n": n, "formula": entry.get("formula"),
                    "outer_form": entry.get("outer_form"), "target": target,
                    "stage1_seconds": time.perf_counter() - t,
                    "stage1_val": best.test_metrics[metric],
                    "varcheck_stage1_val": rec["runs"][str(n)]["stage1_val"],
                    "pysr_timeout_hours": base.symbolic.timeout_hours, "arms": {}}
    rows_by_arm = {}
    for arm in ("graded", "snap"):
        stage_config = config_for_adaptive_n(config, n)
        if arm == "snap":
            use_snap(stage_config)
        if args.epochs:
            stage_config.sparsification.masked_refit_epochs = args.epochs
        t = time.perf_counter()
        sparse = sparsify_encoder_from_checkpoint(stage_config, checkpoint_path=best.checkpoint,
                                                  run_id=f"stage2_{arm}")
        r = {"stage2_seconds": time.perf_counter() - t, "stage2": stage2_summary(sparse.summary_path)}
        # exact rows are strings such as "-7/2"; float() cannot parse fractions (log 132 bug)
        rows = np.array([[float(Fraction(c)) for c in row] for row in r["stage2"]["exact_rows"]]
                        if r["stage2"]["exact_rows"] else r["stage2"]["rows"], dtype=float)
        rows_by_arm[arm] = rows
        T = v.truth("sa", eq, input_feature_names(stage_config))
        r["sin_vs_truth"] = v.sin_max(v.orth(rows), T) if T.shape[1] == n else None
        if not args.stage2_only:
            symbolic_config = deepcopy(stage_config)
            symbolic_config.symbolic.output_subdir = f"stage3_{arm}"
            data = prepare_training_data(symbolic_config)
            pysr_target = transform_symbolic_target(data.y_train,
                                                    target_transform=symbolic_config.symbolic.target_transform)
            symbolic_config = _with_stop_condition(symbolic_config, pysr_target)
            t = time.perf_counter()
            stage3 = train_encoded_symbolic_from_config(symbolic_config, checkpoint_path=sparse.checkpoint_path)
            r["pysr_seconds"] = time.perf_counter() - t
            r["best_equation_in_groups"] = stage3.best_equation
            r.update(json.loads((stage3.output_dir / "original_input_evaluation.json").read_text()))
            (out / arm).mkdir(parents=True, exist_ok=True)
            for name in ("equations.csv", "equation_in_original_inputs.txt"):
                if (stage3.output_dir / name).exists():
                    shutil.copy(stage3.output_dir / name, out / arm / name)
        result["arms"][arm] = r
    result["sin_graded_vs_snap"] = v.sin_max(v.orth(rows_by_arm["graded"]), v.orth(rows_by_arm["snap"]))
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("part", nargs="?", choices=["hill", "sa"])
    p.add_argument("case", nargs="?")
    p.add_argument("arm", nargs="?", help="hill: gated or snap; sa: - (both arms)")
    p.add_argument("--make-tasks", action="store_true")
    p.add_argument("--tasks-file", type=Path, default=ROOT / "cluster/tasks_snaponly.txt")
    p.add_argument("--pysr-hours", type=float, default=None,
                   help="Hill default 1.0; set a default = config (0.25).")
    p.add_argument("--epochs", type=int, default=0, help="Smoke tests only.")
    p.add_argument("--stage2-only", action="store_true")
    p.add_argument("--keep-work", action="store_true")
    args = p.parse_args()
    if args.make_tasks:
        make_tasks(args.tasks_file)
        return
    args.pysr_hours_set = args.pysr_hours is not None
    if args.part == "hill" and args.pysr_hours is None:
        args.pysr_hours = 1.0
    out = OUT / args.part / args.case / (args.arm if args.part == "hill" else "")
    shutil.rmtree(out / "work", ignore_errors=True)  # a rerun after a crash starts clean
    if args.part == "sa":
        for arm in ("graded", "snap"):
            shutil.rmtree(out / arm, ignore_errors=True)
    started = time.perf_counter()
    result = run_hill(args.case, args.arm, args) if args.part == "hill" else run_sa(args.case, args)
    result["seconds"] = time.perf_counter() - started
    if args.epochs or args.stage2_only:
        result["smoke"] = True
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=1, default=str))
    if not args.keep_work:
        shutil.rmtree(out / "work", ignore_errors=True)  # Vera file quota: keep only small files
    if args.part == "hill":
        print(f"hill {args.case} {args.arm}: rows {result['stage2']['row_formulas']} "
              f"fresh l2 {result.get('fresh_sample_relative_l2')} recovered {result.get('numerical_recovery')}")
    else:
        for arm, r in result["arms"].items():
            print(f"sa {args.case} {arm}: snapped {r['stage2']['snapped']} D {r['stage2']['denominator']} "
                  f"sin {r['sin_vs_truth']} fresh l2 {r.get('fresh_sample_relative_l2')}")


if __name__ == "__main__":
    main()
