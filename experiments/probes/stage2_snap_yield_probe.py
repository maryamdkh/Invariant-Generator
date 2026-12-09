"""Can one Stage 2 method (snap) replace gated (Hill ladder) and graded (CB2001)?

Replays snap on the saved Stage 1 checkpoints of the yield datasets, with the
saved Stage 2 configs, changing only the Stage 2 method:
    method = "snap", snap_basis = "rref", snap_acceptance = "relative_to_dense"
    (rows accepted if refit error <= max(2 x unrounded refit, 1e-3), as Feynman).

Variants
    raw         sparsify.py as it is (rounds in raw input units).
    drop_const  same, but inputs whose normalizer std < 1e-6 (constant on the
                data, e.g. Hill I8-I10) get coefficient 0 before rounding; a
                constant input only shifts J, which the decoder bias absorbs.
                Done by wrapping encoder_formula_report in this script only.

No shared code is changed. Outputs: results/stage2_snap_probe/<case>/<variant>/
and a table in experiments/outputs/stage2_snap_yield_probe.txt (via --report).

Usage:
    uv run python experiments/probes/stage2_snap_yield_probe.py CASE VARIANT
    uv run python experiments/probes/stage2_snap_yield_probe.py --report
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from invariant_generator import sparsify
from invariant_generator.config import PROJECT_ROOT, Config, _set_known_fields, coerce_config_dataclasses

CLUSTER_ROOT = "/nobackup/proj/disk/naiss2026-4-599/personal/maryam/projects/symbolic_regression/Invariant-Generator"
LADDER = "results/yield_benchmark/hill_ladder/seed42"
CASES = {
    # name: (saved Stage 2 dir, Stage 1 checkpoint)
    "vm25": (f"{LADDER}/vm25/vonMises25_full/stage2_sparse", f"{LADDER}/vm25/vonMises25_full/stage1/n01/checkpoint_best.pt"),
    "vm100": (f"{LADDER}/vm100/vonMises100_full/stage2_sparse", f"{LADDER}/vm100/vonMises100_full/stage1/n01/checkpoint_best.pt"),
    "hill": (f"{LADDER}/hill/hill_full/stage2_sparse", f"{LADDER}/hill/hill_full/stage1/n01/checkpoint_best.pt"),
    "rh2": (f"{LADDER}/rh2/rotatedhill2d_full/stage2_sparse", f"{LADDER}/rh2/rotatedhill2d_full/stage1/n01/checkpoint_best.pt"),
    "rh3": (f"{LADDER}/rh3/rotatedhill_full/stage2_sparse", f"{LADDER}/rh3/rotatedhill_full/stage1/n01/checkpoint_best.pt"),
    "cb2001": ("results/yield_benchmarks/stage1_unify/cb2001/stage2_graded",
               "results/yield_benchmarks/stage1_unify/cb2001/stage1/n02/seed042/checkpoint_best.pt"),
    "yld2004": ("results/yield_benchmarks/stage1_unify/yld2004/stage2_graded",
                "results/yield_benchmarks/stage1_unify/yld2004/stage1/n04/seed044/checkpoint_best.pt"),
}
OUT_ROOT = PROJECT_ROOT / "results" / "stage2_snap_probe"
REPORT = PROJECT_ROOT / "experiments" / "outputs" / "stage2_snap_yield_probe.txt"


def _localize(value):
    if isinstance(value, str):
        return value.replace(CLUSTER_ROOT, str(PROJECT_ROOT))
    if isinstance(value, dict):
        return {k: _localize(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_localize(v) for v in value]
    return value


def load_case_config(case: str, variant: str) -> Config:
    stage2_dir = PROJECT_ROOT / CASES[case][0]
    payload = _localize(json.loads((stage2_dir / "config.json").read_text()))
    config = Config()
    for section, values in payload.items():
        if section.startswith("_"):
            continue
        _set_known_fields(getattr(config, section), values, section=section)
    config = coerce_config_dataclasses(config)
    for key in ("data_dir",):
        setattr(config.data, key, Path(getattr(config.data, key)))
    config.train.results_dir = OUT_ROOT / case
    config.train.split_dir = Path(config.train.split_dir)
    sp = config.sparsification
    sp.method = "snap"
    sp.snap_basis = "rref"
    sp.snap_acceptance = "relative_to_dense"
    sp.snap_denominators = [1, 2, 3, 4, 6]
    config.adaptive.relative_factor = 2.0
    config.adaptive.relative_floor = 1e-3
    import os
    if os.environ.get("PROBE_EPOCHS"):  # smoke test only
        sp.masked_refit_epochs = int(os.environ["PROBE_EPOCHS"])
        config.train.results_dir = OUT_ROOT / "_smoke" / case
    return config


def install_drop_const() -> None:
    original = sparsify.encoder_formula_report

    def wrapped(model, feature_names):
        report = original(model, feature_names)
        std = (report.get("normalization") or {}).get("std")
        if std is not None:
            raw = np.asarray(report["raw_coefficients"], dtype=np.float64)
            raw[:, np.asarray(std, dtype=np.float64) < 1e-6] = 0.0
            report["raw_coefficients"] = raw.tolist()
        return report

    sparsify.encoder_formula_report = wrapped


def install_unit_spread(config: Config, checkpoint: Path) -> None:
    """Scale every candidate row (and the unrounded rows) so J has unit spread
    on the training data, as graded does. Rounding is unaffected: snap
    rescales each row by one of its entries before rounding."""
    import torch

    from invariant_generator.data import prepare_training_data

    model = sparsify.load_model_for_checkpoint(config, checkpoint)
    data = prepare_training_data(config)
    with torch.no_grad():
        features = model.raw_invariant_features(
            torch.as_tensor(data.X_train, dtype=torch.float32)
        ).numpy().astype(np.float64)

    def unit(rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.float64)
        return rows / (features @ rows.T).std(axis=0).clip(1e-300)[:, None]

    canonical, snap = sparsify.canonical_encoder_rows, sparsify.snap_encoder_rows
    sparsify.canonical_encoder_rows = lambda B: unit(canonical(B))

    def snap_unit(R, *, denominator):
        snapped, residual = snap(R, denominator=denominator)
        return unit(snapped), residual

    sparsify.snap_encoder_rows = snap_unit


def run(case: str, variant: str) -> None:
    import torch

    torch.set_num_threads(2)
    config = load_case_config(case, variant)
    if variant in ("drop_const", "unified"):
        install_drop_const()
    elif variant != "raw":
        raise ValueError(variant)
    if variant == "unified":
        # One refit setting for every dataset (CB2001's; Feynman uses the
        # same learning rate and schedule with 1500 epochs).
        sp = config.sparsification
        sp.masked_refit_epochs = 4000
        sp.masked_refit_learning_rate = 3e-3
        sp.masked_refit_schedule = "cosine"
        sp.masked_refit_min_learning_rate = 1e-5
        install_unit_spread(config, PROJECT_ROOT / CASES[case][1])
    result = sparsify.sparsify_encoder_from_checkpoint(
        config, checkpoint_path=PROJECT_ROOT / CASES[case][1], run_id=variant,
    )
    print("summary:", result.summary_path)


def _rmse(metrics: dict, key: str) -> str:
    value = metrics.get(key)
    return "-" if value is None else f"{value:.2e}"


def report() -> None:
    lines = ["Stage 2 snap replay on yield datasets (log 119)", ""]
    for case, (stage2_dir, _) in CASES.items():
        old = json.loads(next((PROJECT_ROOT / stage2_dir).glob("adaptive_stage2_sparsify.json")).read_text())
        metric = old.get("selection_metric", "rmse")
        lines.append(f"== {case}  (old method {old.get('method', 'gated')}, metric {metric})")
        lines.append(f"   old: test {_rmse(old['test_metrics'], metric)}  rows:")
        for f in old["formulas"]["formulas"]:
            lines.append(f"      {f['raw_formula'][:160]}")
        for variant in ("raw", "drop_const", "unified"):
            path = OUT_ROOT / case / variant / "adaptive_stage2_sparsify.json"
            if not path.exists():
                lines.append(f"   {variant}: not run")
                continue
            s = json.loads(path.read_text())
            dense = s.get("dense_refit") or {}
            lines.append(
                f"   {variant}: snapped={s['snapped']} D={s['selected_denominator']} "
                f"test {_rmse(s['test_metrics'], metric)} dense-refit test "
                f"{_rmse(dense.get('test_metrics', {}), metric)} threshold "
                f"{dense.get('acceptance_threshold', float('nan')):.2e}"
            )
            for c in s["candidate_results"]:
                lines.append(
                    f"      D={c['denominator']}: test {_rmse(c['test_metrics'], metric)} "
                    f"passes={c['passes']} residual {c['rounding_residual']:.3f}"
                )
            for f in s["formulas"]["formulas"]:
                lines.append(f"      {f['raw_formula'][:160]}")
            if variant == "unified" and s["snapped"]:
                names = old["formulas"]["invariant_names"] if "invariant_names" in old["formulas"] else None
                chosen = [c for c in s["candidate_results"] if c["passes"]][-1]
                for row in chosen["rows"]:
                    row = np.asarray(row)
                    row = row / row[np.argmax(np.abs(row))]
                    terms = [f"{v:+.3g}*{names[j] if names else j}" for j, v in enumerate(row) if abs(v) > 1e-9]
                    lines.append("      (rescaled) " + " ".join(terms)[:200])
        lines.append("")
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "--report":
        report()
    else:
        run(sys.argv[1], sys.argv[2])
