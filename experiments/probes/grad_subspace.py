"""GRAD-SUB (RESEARCH_LOG 138): gradient-subspace front end, no trained encoder.

Baseline for "is the trained encoder needed?". Same as ours (frozen Feynman
config, seed 42) except Stage 1's bottleneck training: the encoder rows are
the top-n right singular vectors of the reference MLP's input gradients
(the directions ours already uses to start restart 0), with n = ours' n.
Then the same snap Stage 2 (frozen-row decoder refits, rounding) and the
same Stage 3 PySR (1 h, same stop condition) as the ladder.

One task = "LEVEL EQUATION N" from cluster/tasks_gradsub.txt
(experiments/probes/paper_runs_make.py). Writes
results/gradsub/<level>/<equation>/result.json and keeps only small files.

    uv run python experiments/probes/grad_subspace.py L1 feynman_I_12_1 2

GRAD-FINAL (RESEARCH_LOG 144): the same at the paper's final setting, 5 seeds, ours' n of
the same seed (cluster/tasks_grad_final.txt, cluster/grad_final.sh). With --final the config is
configs/paper/final/feynman.toml and each task leaves one file,
results/grad_final/seed<S>/<level>/<equation>.json (Vera file quota).

    uv run python experiments/probes/grad_subspace.py L1 feynman_I_12_1 2 --seed 42 --final
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "gradsub"
CONFIG = "configs/feynman_redundant_linear_knee_signed_gate.toml"
FINAL_CONFIG = "configs/paper/final/feynman.toml"
DATA = {"orig": "data/feynman_all", "L1": "data/feynman_redundant/L1",
        "L2": "data/feynman_redundant/L2", "L3": "data/feynman_redundant/L3"}


def out_dir(args: argparse.Namespace) -> Path:
    if args.final:
        return ROOT / "results" / "grad_final" / f"seed{args.seed}" / args.level / args.equation
    return OUT / args.level / args.equation


def run(level: str, eq: str, n: int, args: argparse.Namespace) -> dict:
    from invariant_generator.adaptive import (
        _train_reference, adaptive_metric_threshold, adaptive_sparsification_run_id, config_for_adaptive_n,
    )
    from invariant_generator.adaptive_symbolic import train_encoded_symbolic_from_config
    from invariant_generator.config import load_config
    from invariant_generator.data import prepare_training_data
    from invariant_generator.feynman_benchmark import (
        _with_stop_condition, choose_stage1_target, problem_config,
    )
    from invariant_generator.input_features import input_feature_names
    from invariant_generator.formulas import encoder_formula_report
    from invariant_generator.sparsify import load_model_for_checkpoint, sparsify_encoder_from_checkpoint
    from invariant_generator.symbolic import transform_symbolic_target
    from invariant_generator.train import train_from_config
    import varcheck_score as v

    data_dir = ROOT / DATA[level]
    entry = {e["equation_id"]: e for e in json.loads((data_dir / "manifest.json").read_text())}[eq]
    out = out_dir(args)
    work = out / "work"
    config_path = FINAL_CONFIG if args.final else CONFIG
    base = load_config(ROOT / config_path)
    base.data.data_dir = data_dir
    base.train.seed = args.seed
    base.symbolic.random_state = args.seed
    if args.pysr_hours is not None:
        base.symbolic.timeout_hours = args.pysr_hours
    if args.epochs:
        base.train.epochs = args.epochs
        base.sparsification.masked_refit_epochs = args.epochs
    result: dict = {"level": level, "equation_id": eq, "n": n, "formula": entry.get("formula"),
                    "config": config_path, "seed": args.seed, "pysr_timeout_hours": base.symbolic.timeout_hours}

    # Reference and Stage 1 target exactly as ours (choose_stage1_target, then the reference).
    config = problem_config(base, entry, results_dir=work)
    t = time.perf_counter()
    config, reference, target_record = choose_stage1_target(config)
    metric, _ = adaptive_metric_threshold(config)
    if reference is None:
        reference = _train_reference(config, metric)
    result["stage1_target"] = target_record.get("stage1_target", config.data.target_transform)
    result["reference_val"] = float(reference["test_metrics"][metric])
    result["gradient_spectrum"] = reference["gradient_spectrum"]
    rows = [list(r) for r in reference["right_singular_vectors"][:n]]

    # Bottleneck model whose encoder rows are the gradient directions. One epoch at
    # learning rate 0 only writes a checkpoint (normalizer and shapes as ours); the
    # encoder is not trained. Stage 2's frozen refits then fit the decoder.
    stage_config = config_for_adaptive_n(config, n)
    init_config = deepcopy(stage_config)
    init_config.encoder.init_weights = rows
    init_config.train.epochs = 1
    init_config.train.learning_rate = 0.0
    init_config.train.lr_plateau_enabled = False
    init_config.train.run_id = str(Path(stage_config.train.run_id).parent / "gradsub_init")
    init = train_from_config(init_config)
    model = load_model_for_checkpoint(init_config, init.best_checkpoint)
    S = model.raw_encoder_matrix().detach().double().cpu().numpy()
    result["init_rows_match"] = float(np.abs(S - np.array(rows)).max())
    result["stage1_seconds"] = time.perf_counter() - t
    names = input_feature_names(stage_config)
    init_rows = np.array(encoder_formula_report(model, names)["raw_coefficients"], dtype=float)
    T = v.truth(level, eq, names)
    result["init_sin_vs_truth"] = v.sin_max(v.orth(init_rows), T) if T.shape[1] == n else None

    t = time.perf_counter()
    sparse = sparsify_encoder_from_checkpoint(stage_config, checkpoint_path=init.best_checkpoint)
    result["stage2_seconds"] = time.perf_counter() - t
    s2 = json.loads(Path(sparse.summary_path).read_text())
    rows2 = np.array(s2["formulas"]["raw_coefficients"], dtype=float)
    result.update({
        "snapped": s2.get("snapped"), "denominator": s2.get("selected_denominator"),
        "exponents": s2.get("exact_raw_coefficients"), "stage2_rows": rows2.tolist(),
        "stage2_val": s2["test_metrics"].get(metric),
        "dense_refit_val": (s2.get("dense_refit") or {}).get("test_metrics", {}).get(metric),
        "sin_vs_truth": v.sin_max(v.orth(rows2), T) if T.shape[1] == n else None,
    })
    if args.stage2_only:
        return result

    # Stage 3 exactly as feynman_benchmark.run_pipeline.
    symbolic_config = config_for_adaptive_n(config, n)
    symbolic_config.train.run_id = adaptive_sparsification_run_id(symbolic_config)
    data = prepare_training_data(symbolic_config)
    pysr_target = transform_symbolic_target(data.y_train, target_transform=symbolic_config.symbolic.target_transform)
    symbolic_config = _with_stop_condition(symbolic_config, pysr_target)
    t = time.perf_counter()
    stage3 = train_encoded_symbolic_from_config(symbolic_config, checkpoint_path=sparse.checkpoint_path)
    result["pysr_seconds"] = time.perf_counter() - t
    result["best_equation_in_groups"] = stage3.best_equation
    result.update(json.loads((stage3.output_dir / "original_input_evaluation.json").read_text()))
    out.mkdir(parents=True, exist_ok=True)
    for name in ("equations.csv", "equation_in_original_inputs.txt"):
        if (stage3.output_dir / name).exists():
            shutil.copy(stage3.output_dir / name, out / name)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("level", choices=list(DATA))
    p.add_argument("equation")
    p.add_argument("n", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=0, help="Smoke tests only.")
    p.add_argument("--pysr-hours", type=float, default=None, help="Smoke tests only.")
    p.add_argument("--stage2-only", action="store_true")
    p.add_argument("--keep-work", action="store_true")
    p.add_argument("--final", action="store_true", help="GRAD-FINAL: the paper's final setting.")
    args = p.parse_args()
    out = out_dir(args)
    shutil.rmtree(out / "work", ignore_errors=True)  # a rerun after a crash starts clean
    started = time.perf_counter()
    result = run(args.level, args.equation, args.n, args)
    result["seconds"] = time.perf_counter() - started
    if args.epochs or args.stage2_only or args.pysr_hours is not None:
        result["smoke"] = True
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=1, default=str)
    if args.final:
        done = out.with_name(out.name + ".json")
        done.with_suffix(".tmp").write_text(text)
        done.with_suffix(".tmp").replace(done)  # never a half-written result
        if not args.keep_work:
            shutil.rmtree(out, ignore_errors=True)
    else:
        (out / "result.json").write_text(text)
    if not args.keep_work:
        shutil.rmtree(out / "work", ignore_errors=True)  # Vera file quota: keep only small files
    print(f"{args.level} {args.equation} n={args.n}: snapped {result.get('snapped')} "
          f"sin {result.get('sin_vs_truth')} numerical {result.get('numerical_recovery')} "
          f"l2 {result.get('fresh_sample_relative_l2')}", flush=True)


if __name__ == "__main__":
    main()
