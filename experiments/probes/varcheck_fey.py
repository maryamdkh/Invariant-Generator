"""VARCHECK, Feynman and set a (RESEARCH_LOG 130): which variables, not only how many.

For one equation and one DEC-CMP cell (config + saved Stage 1 sweep):
  1. Replays both n rules on the saved sweep (same code as dec_cmp_replay.py):
     ours (frozen rule) and Knut's utol (utol fixed per cell on the L1 dev set).
  2. For every distinct n they pick (no reduction needs nothing), retrains
     Stage 1 at that n only (same config, seed, target, reference and
     restarts as the sweep; the reference-fit gate is switched off so the n is
     always trained) and records its val, to compare with the sweep's.
  3. Runs Stage 2 (the config's own method: snap for Feynman, graded for set a)
     on the best restart, and saves the dense Stage 1 rows and the Stage 2 rows
     in raw input units. Models are deleted afterwards; only varcheck.json stays.
The variable check against the true variables is done on the Mac by
varcheck_score.py (no training).

    uv run python experiments/probes/varcheck_fey.py \
        --config configs/s1_bigdec/feynman_small_equal.toml \
        --sweep results/feynman_benchmark/fey_l2_s1_small_equal/seed42/feynman_I_12_1/stage1_sweep.json \
        --manifest data/feynman_redundant/L2/manifest.json --data-dir data/feynman_redundant/L2 \
        --results-dir results/varcheck/S/L2/feynman_I_12_1 --equation feynman_I_12_1 \
        --utol 0.031623 --gate 0.04
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stage1_rule_replay as r  # noqa: E402

FROZEN = dict(factor=2.0, floor=1e-3, knee=1.25, last_check=True)


def summary(t: dict) -> dict:
    m = t["metric"]
    return {"metric": m,
            "reference": {"train_metrics": {m: t["reference"]["train"]}, "test_metrics": {m: t["reference"]["val"]}},
            "runs": [{"n": x["n"], "train_metrics": {m: x["train"]}, "test_metrics": {m: x["val"]}} for x in t["runs"]]}


def utol_pick(s1: dict, n_max: int, utol: float):
    m = s1["metric"]
    ref = s1["reference"]
    if max(ref["train_metrics"][m], ref["test_metrics"][m]) > utol:
        return None
    runs = {x["n"]: x for x in s1["runs"]}
    for n in range(1, n_max + 1):
        if n not in runs:
            return "unknown"
        if runs[n]["train_metrics"][m] <= utol and runs[n]["test_metrics"][m] <= utol:
            return n
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sweep", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--equation", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--utol", type=float, required=True)
    p.add_argument("--gate", default="none", help="Our rule's reference-fit gate (0.04 Feynman, none set a).")
    p.add_argument("--epochs", type=int, default=0, help="Smoke tests only.")
    p.add_argument("--keep-models", action="store_true")
    args = p.parse_args()

    from invariant_generator.adaptive import config_for_adaptive_n, run_adaptive_sweep
    from invariant_generator.config import PROJECT_ROOT, load_config
    from invariant_generator.feynman_benchmark import problem_config
    from invariant_generator.input_features import input_feature_names
    from invariant_generator.sparsify import sparsify_encoder_from_checkpoint

    sweep = json.loads(args.sweep.read_text())
    entry = {e["equation_id"]: e for e in json.loads(args.manifest.read_text())}[args.equation]
    targets = {k: t for k, t in sweep["targets"].items() if "reference" in t and t["reference"]["val"] is not None}
    out = {"equation_id": args.equation, "config": str(args.config), "sweep": str(args.sweep),
           "inputs": sweep["inputs"], "utol": args.utol, "gate": args.gate, "picks": {}, "runs": {}}
    if not targets:
        out["note"] = "no usable Stage 1 target"
    else:
        target = min(targets, key=lambda k: targets[k]["reference"]["val"])
        t = targets[target]
        s1 = summary(t)
        n_max = t.get("n_max", sweep["inputs"] - 1)
        gate = None if args.gate == "none" else float(args.gate)

        def no_red(n):
            return None if isinstance(n, int) and n >= sweep["inputs"] else n

        out["target"] = target
        out["picks"] = {"ours": no_red(r.replay(s1, n_max, gate=gate, **FROZEN)),
                        "utol": no_red(utol_pick(s1, n_max, args.utol))}
        sweep_val = {x["n"]: x["val"] for x in t["runs"]}
        base = load_config(args.config)
        base.data.data_dir = args.data_dir if args.data_dir.is_absolute() else PROJECT_ROOT / args.data_dir
        base.train.seed = args.seed
        base.symbolic.random_state = args.seed
        base.data.target_transform = target
        base.symbolic.target_transform = "exp" if target == "log" else "identity"
        if args.epochs:
            base.train.epochs = args.epochs
            base.sparsification.masked_refit_epochs = args.epochs
        for n in sorted({v for v in out["picks"].values() if isinstance(v, int)}):
            config = problem_config(base, entry, results_dir=args.results_dir / f"n{n}" / target)
            assert config.data.target_transform == target, (config.data.target_transform, target)
            config.adaptive.n_min = n
            config.adaptive.n_max = n
            config.adaptive.stop_on_first_success = False
            config.adaptive.reference_fit_gate = None
            started = time.perf_counter()
            stage1 = run_adaptive_sweep(config)
            s1_seconds = time.perf_counter() - started
            best = stage1.runs[0]
            metric = s1["metric"]
            started = time.perf_counter()
            stage_config = config_for_adaptive_n(config, n)
            sparse = sparsify_encoder_from_checkpoint(stage_config, checkpoint_path=best.checkpoint)
            s2 = json.loads(Path(sparse.summary_path).read_text())
            out["runs"][str(n)] = {
                "stage1_val": best.test_metrics[metric], "stage1_train": best.train_metrics[metric],
                "sweep_val": sweep_val.get(n),
                "stage1_seconds": s1_seconds, "stage2_seconds": time.perf_counter() - started,
                "feature_names": input_feature_names(stage_config),
                "dense_rows": s2["source_raw_coefficients"],
                "stage2_rows": s2["formulas"]["raw_coefficients"],
                "snapped": s2.get("snapped"),
                "exponents": s2.get("exact_raw_coefficients"),
                "selected_denominator": s2.get("selected_denominator"),
                "stage2_val": s2["test_metrics"].get(metric),
                "stage2_train": s2["train_metrics"].get(metric),
                "method": s2.get("method"),
                "candidates": [{k: c.get(k) for k in ("denominator", "rows", "passes", "rounding_residual")}
                               for c in s2.get("candidate_results", [])],
            }
            print(f"{args.equation} n={n}: stage1 val {best.test_metrics[metric]:.4g} "
                  f"(sweep {sweep_val.get(n)}), snapped {s2.get('snapped')}", flush=True)
            if not args.keep_models:
                shutil.rmtree(args.results_dir / f"n{n}", ignore_errors=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "varcheck.json").write_text(json.dumps(out, indent=1))
    print(f"picks {out['picks']}", flush=True)


if __name__ == "__main__":
    main()
