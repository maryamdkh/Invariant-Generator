"""S2: can one Stage 2 method replace gated, snap and graded? (RESEARCH_LOG 120)

Candidate method "gate_round", the same settings on every dataset:
  1. Gate: L1 + gate training of encoder and decoder from the Stage 1
     checkpoint, with the Hill ladder's numbers (lambda_l1 0.1, lambda_gate
     0.03, threshold 0.02, 10000 epochs at lr 5e-5).
  2. Fewest terms: keep the k largest entries per row, masked refit (10000
     epochs, lr 5e-5), for the smallest k that passes. No cap: k runs up to
     the number of entries above the threshold (the Hill configs stop at 4,
     which would cut CB2001's 9- and 20-term rows). Search: k = 1..4 in
     order (as Hill), then bisection, which assumes pass/fail is monotone in k.
  3. Round: each row divided by one of its entries and rounded to 1/D,
     D in [1, 2, 3, 4, 6] (snap_encoder_rows, no RREF: rows are already
     sparse); encoder frozen, decoder refit. Smallest passing D wins; if none
     passes, the gated rows are kept with real coefficients.
  Acceptance (steps 2 and 3): train and selection error
     <= max(2 x Stage 1 error, 1e-3), Stage 1 error = max(train, selection)
     of the Stage 1 checkpoint, in the case's own metric (Hill RMSE, else
     NRMSE). This replaces Hill's absolute 0.01 and snap's "2x the unrounded
     refit", which let rounding pass on CB2001 because that refit was poor.

Variant "old" reruns the case's current method (snap on Feynman, graded on
set a) for comparison; Hill and CB2001 use their saved Stage 2 results.

No shared code is changed (sparsify internals are called, and two of its
module functions are swapped only inside this process).

Usage:
    uv run python experiments/probes/stage2_gate_round_probe.py --list
    uv run python experiments/probes/stage2_gate_round_probe.py CASE VARIANT
    uv run python experiments/probes/stage2_gate_round_probe.py --report
CASE: vm25 vm100 hill rh2 rh3 cb2001 | fey:<equation_id> | sa:<equation_id>
VARIANT: gate_round | old
Smoke test: PROBE_EPOCHS=50 (writes under results/stage2_gate_round_probe/_smoke).
"""
from __future__ import annotations

import json
import os
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from invariant_generator import sparsify  # noqa: E402
from invariant_generator.config import PROJECT_ROOT, Config, _set_known_fields, coerce_config_dataclasses  # noqa: E402

CLUSTER_ROOT = "/nobackup/proj/disk/naiss2026-4-599/personal/maryam/projects/symbolic_regression/Invariant-Generator"
LADDER = "results/yield_benchmark/hill_ladder/seed42"
YIELD_CASES = {
    # name: (saved Stage 2 dir with config.json, Stage 1 checkpoint)
    "vm25": (f"{LADDER}/vm25/vonMises25_full/stage2_sparse", f"{LADDER}/vm25/vonMises25_full/stage1/n01/checkpoint_best.pt"),
    "vm100": (f"{LADDER}/vm100/vonMises100_full/stage2_sparse", f"{LADDER}/vm100/vonMises100_full/stage1/n01/checkpoint_best.pt"),
    "hill": (f"{LADDER}/hill/hill_full/stage2_sparse", f"{LADDER}/hill/hill_full/stage1/n01/checkpoint_best.pt"),
    "rh2": (f"{LADDER}/rh2/rotatedhill2d_full/stage2_sparse", f"{LADDER}/rh2/rotatedhill2d_full/stage1/n01/checkpoint_best.pt"),
    "rh3": (f"{LADDER}/rh3/rotatedhill_full/stage2_sparse", f"{LADDER}/rh3/rotatedhill_full/stage1/n01/checkpoint_best.pt"),
    "cb2001": ("results/yield_benchmarks/stage1_unify/cb2001/stage2_graded",
               "results/yield_benchmarks/stage1_unify/cb2001/stage1/n02/seed042/checkpoint_best.pt"),
}
FEY_ROOT = PROJECT_ROOT / "results/feynman_benchmark/fey_l1_s1/seed42"
SA_ROOTS = [PROJECT_ROOT / "results/feynman_benchmark/unify_sa_nogate/seed42",
            PROJECT_ROOT / "results/feynman_benchmark/unify_sa/seed42"]
OUT_ROOT = PROJECT_ROOT / "results" / "stage2_gate_round_probe"
REPORT = PROJECT_ROOT / "experiments" / "outputs" / "stage2_gate_round_probe.txt"

# The Hill ladder's Stage 2 numbers (configs/hill_ladder/*.toml), used everywhere.
GATE = dict(lambda_encoder_l1=1e-1, lambda_gate=3e-2, gate_init_probability=0.95,
            threshold=2e-2, epochs=10000, learning_rate=5e-5, batch_size=0,
            masked_refit_epochs=10000, masked_refit_learning_rate=5e-5,
            masked_refit_schedule="constant", masked_refit_min_learning_rate=0.0)
DENOMINATORS = [1, 2, 3, 4, 6]
FACTOR, FLOOR = 2.0, 1e-3
FROZEN_FEY = dict(factor=2.0, floor=1e-3, knee=1.25, last_check=True, gate=0.04)
FROZEN_SA = dict(FROZEN_FEY, gate=None)


# ---------------------------------------------------------------- cases
def _localize(value):
    if isinstance(value, str):
        return value.replace(CLUSTER_ROOT, str(PROJECT_ROOT))
    if isinstance(value, dict):
        return {k: _localize(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_localize(v) for v in value]
    return value


def _config_from_json(path: Path) -> Config:
    payload = _localize(json.loads(path.read_text()))
    config = Config()
    for section, values in payload.items():
        if not section.startswith("_") and hasattr(config, section):
            _set_known_fields(getattr(config, section), values, section=section)
    config = coerce_config_dataclasses(config)
    config.data.data_dir = Path(config.data.data_dir)
    config.train.split_dir = Path(config.train.split_dir)
    return config


def _replay():
    import stage1_rule_replay as r
    return r.replay


def feynman_cases() -> dict[str, tuple[Path, Path, int]]:
    """fey_l1_s1 equations the frozen rule reduces: (config, checkpoint, n)."""
    replay = _replay()
    out = {}
    for eq_dir in sorted(p for p in FEY_ROOT.iterdir() if p.is_dir()):
        eq = eq_dir.name
        best = None
        for target in ("log", "identity"):
            path = eq_dir / target / eq / "stage1" / "adaptive_stage1_summary.json"
            if not path.exists():
                continue
            s1 = json.loads(path.read_text())
            ref = float(s1["reference"]["test_metrics"][s1["metric"]])
            if best is None or ref < best[0]:
                best = (ref, s1)
        if best is None:
            continue
        s1 = best[1]
        d = int(json.loads((eq_dir / "stage1_sweep.json").read_text())["inputs"])
        n = replay(s1, d - 1, **FROZEN_FEY)
        if not isinstance(n, int):
            continue
        run = next(r for r in s1["runs"] if r["n"] == n)
        ckpt = PROJECT_ROOT / run["checkpoint"]
        out[f"fey:{eq}"] = (ckpt.parent / "config.json", ckpt, n)
    return out


def sa_cases() -> dict[str, tuple[Path, Path, int]]:
    replay = _replay()
    manifest = json.loads((PROJECT_ROOT / "data/synthetic/sa/manifest.json").read_text())
    out = {}
    for m in manifest:
        eq, d = m["equation_id"], len(m["variables"])
        for root in SA_ROOTS:
            path = root / eq / eq / "stage1" / "adaptive_stage1_summary.json"
            if path.exists():
                break
        else:
            continue
        s1 = json.loads(path.read_text())
        n = replay(s1, d - 1, **FROZEN_SA)
        if not isinstance(n, int):
            continue
        run = next(r for r in s1["runs"] if r["n"] == n)
        ckpt = PROJECT_ROOT / run["checkpoint"]
        out[f"sa:{eq}"] = (ckpt.parent / "config.json", ckpt, n)
    return out


def case_paths(case: str) -> tuple[Config, Path]:
    if case in YIELD_CASES:
        stage2_dir, ckpt = YIELD_CASES[case]
        return _config_from_json(PROJECT_ROOT / stage2_dir / "config.json"), PROJECT_ROOT / ckpt
    table = feynman_cases() if case.startswith("fey:") else sa_cases()
    cfg_path, ckpt, _ = table[case]
    return _config_from_json(cfg_path), ckpt


def out_dir(case: str) -> Path:
    root = OUT_ROOT / "_smoke" if os.environ.get("PROBE_EPOCHS") else OUT_ROOT
    return root / case.replace(":", "_")


# ---------------------------------------------------------------- method
def _apply_gate_settings(config: Config) -> None:
    sp = config.sparsification
    for key, value in GATE.items():
        setattr(sp, key, value)
    if os.environ.get("PROBE_EPOCHS"):
        sp.epochs = sp.masked_refit_epochs = int(os.environ["PROBE_EPOCHS"])


def run_gate_round(case: str) -> None:
    import torch

    from invariant_generator.adaptive import adaptive_metric_threshold, adaptive_run_passes, with_selection_metric
    from invariant_generator.data import prepare_training_data
    from invariant_generator.evaluation import evaluate_model
    from invariant_generator.input_features import input_feature_names
    from invariant_generator.utils import resolve_device, save_json, seed_everything, to_jsonable

    config, ckpt = case_paths(case)
    _apply_gate_settings(config)
    base = out_dir(case) / "gate_round"
    base.mkdir(parents=True, exist_ok=True)
    config.train.results_dir = base.parent
    config.train.run_id = "gate_round"
    seed_everything(config.train.seed)
    device = resolve_device(config.train.device)
    data = prepare_training_data(config)
    names = input_feature_names(config)
    metric, _ = adaptive_metric_threshold(config)
    gap = config.adaptive.max_generalization_gap
    model = sparsify.load_model_for_checkpoint(config, ckpt).to(device)

    def evaluate():
        tr = with_selection_metric(evaluate_model(model, data.X_train, data.y_train, device=device, batch_size=8192),
                                   data.y_train, metric=metric)
        te = with_selection_metric(evaluate_model(model, data.X_selection, data.y_selection, device=device,
                                                  batch_size=8192), data.y_selection, metric=metric)
        return tr, te

    s1_train, s1_test = evaluate()
    stage1_error = max(float(s1_train[metric]), float(s1_test[metric]))
    threshold = max(FACTOR * stage1_error, FLOOR)
    source_S = model.encoder_matrix().detach().cpu().numpy().copy()

    # 1. gate training
    model.encoder.enable_gates(init_probability=config.sparsification.gate_init_probability)
    sparsify._train_sparse_epochs(model, config, data=data, device=device, epochs=config.sparsification.epochs,
                                  learning_rate=config.sparsification.learning_rate,
                                  batch_size=config.sparsification.batch_size, method="gated",
                                  desc=f"{case} gate")
    model.encoder.collapse_gates()
    dense_S = model.encoder_matrix().detach().cpu().numpy().copy()
    dense_state = deepcopy(model.state_dict())
    max_k = int(max(1, (np.abs(dense_S) > config.sparsification.threshold).sum(axis=1).max()))

    # 2. fewest terms per row
    tried: dict[int, dict] = {}
    states: dict[int, dict] = {}

    def try_k(k: int) -> bool:
        if k in tried:
            return tried[k]["passes"]
        model.load_state_dict(dense_state)
        mask = sparsify.threshold_encoder_mask(dense_S, threshold=config.sparsification.threshold,
                                               max_active_terms_per_row=k)
        sparsify.apply_encoder_mask(model, mask)
        sp = config.sparsification
        sparsify._train_sparse_epochs(model, config, data=data, device=device, epochs=sp.masked_refit_epochs,
                                      learning_rate=sp.masked_refit_learning_rate, batch_size=sp.batch_size,
                                      method="masked_refit", mask=mask, desc=f"{case} k={k}",
                                      schedule=sp.masked_refit_schedule,
                                      min_learning_rate=sp.masked_refit_min_learning_rate)
        sparsify.apply_encoder_mask(model, mask)
        tr, te = evaluate()
        passes = adaptive_run_passes(tr, te, metric=metric, threshold=threshold, max_generalization_gap=gap)
        tried[k] = {"k": k, "passes": bool(passes), "train_metrics": tr, "test_metrics": te,
                    "active_counts": mask.sum(axis=1).astype(int).tolist(),
                    "S": model.encoder_matrix().detach().cpu().numpy().tolist()}
        states[k] = deepcopy(model.state_dict())
        print(f"[{case}] k={k} {metric} train {tr[metric]:.3e} test {te[metric]:.3e} thr {threshold:.3e} "
              f"passes={passes}", flush=True)
        return bool(passes)

    chosen = None
    for k in range(1, min(4, max_k) + 1):
        if try_k(k):
            chosen = k
            break
    if chosen is None and max_k > 4:
        lo, hi = 5, max_k
        if try_k(hi):
            while lo < hi:
                mid = (lo + hi) // 2
                if try_k(mid):
                    hi = mid
                else:
                    lo = mid + 1
            chosen = hi
    gated_passes = chosen is not None
    if chosen is None:
        chosen = min(tried, key=lambda k: float(tried[k]["test_metrics"][metric]))
    model.load_state_dict(states[chosen])
    gated_ckpt = base / "gated_checkpoint.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": to_jsonable(config),
                "invariant_normalization": model.invariant_normalization_state(),
                "source_checkpoint": str(ckpt)}, gated_ckpt)
    from invariant_generator.formulas import encoder_formula_report
    gated_formulas = encoder_formula_report(model, names)

    # 3. round, frozen encoder, decoder refit
    round_config = deepcopy(config)
    sp = round_config.sparsification
    sp.method = "snap"
    sp.snap_basis = "rref"
    sp.snap_acceptance = "absolute"
    sp.snap_denominators = DENOMINATORS
    round_config.train.results_dir = base
    round_config.train.run_id = "round"
    original_canonical, original_threshold = sparsify.canonical_encoder_rows, sparsify.adaptive_metric_threshold
    sparsify.canonical_encoder_rows = lambda B: np.asarray(B, dtype=np.float64).copy()
    sparsify.adaptive_metric_threshold = lambda _config: (metric, threshold)
    try:
        result = sparsify._snap_encoder_from_checkpoint(round_config, checkpoint_path=gated_ckpt)
    finally:
        sparsify.canonical_encoder_rows, sparsify.adaptive_metric_threshold = original_canonical, original_threshold
    rounded = json.loads(result.summary_path.read_text())

    save_json(base / "gate_round_summary.json", {
        "case": case, "metric": metric, "source_checkpoint": str(ckpt),
        "stage1_train": s1_train, "stage1_test": s1_test, "stage1_error": stage1_error,
        "acceptance_threshold": threshold, "feature_names": names,
        "source_S": source_S.tolist(), "gated_dense_S": dense_S.tolist(), "max_k": max_k,
        "k_tried": [tried[k] for k in sorted(tried)], "chosen_k": chosen, "gated_passes": gated_passes,
        "gated_formulas": gated_formulas,
        "rounded": rounded["snapped"], "denominator": rounded["selected_denominator"],
        "exact_raw_coefficients": rounded["exact_raw_coefficients"],
        "round_candidates": [{k: c[k] for k in ("denominator", "rows", "passes", "train_metrics", "test_metrics")}
                             for c in rounded["candidate_results"]],
        "final_train": rounded["train_metrics"], "final_test": rounded["test_metrics"],
        "final_formulas": rounded["formulas"],
        "final_passes": bool(adaptive_run_passes(rounded["train_metrics"], rounded["test_metrics"], metric=metric,
                                                 threshold=threshold, max_generalization_gap=gap)),
    })
    print("summary:", base / "gate_round_summary.json")


def run_old(case: str) -> None:
    if case in YIELD_CASES:
        raise SystemExit("Hill ladder and CB2001 use their saved Stage 2 results.")
    config, ckpt = case_paths(case)
    if os.environ.get("PROBE_EPOCHS"):
        config.sparsification.masked_refit_epochs = int(os.environ["PROBE_EPOCHS"])
    config.train.results_dir = out_dir(case)
    result = sparsify.sparsify_encoder_from_checkpoint(config, checkpoint_path=ckpt, run_id="old")
    print("summary:", result.summary_path)


# ---------------------------------------------------------------- report
def _rows(entry: list[list[float]], names: list[str], *, exact=None) -> list[str]:
    lines = []
    for i, row in enumerate(entry):
        if exact is not None:
            terms = [f"{exact[i][j]}*{names[j]}" for j in range(len(names)) if exact[i][j] not in ("0", "0.0")]
        else:
            row = np.asarray(row, dtype=float)
            scale = row[np.argmax(np.abs(row))] if np.any(row) else 1.0
            terms = [f"{v / scale:+.3g}*{names[j]}" for j, v in enumerate(row) if abs(v) > 1e-12]
        lines.append(f"{len(terms):3d} terms: " + " ".join(terms)[:170])
    return lines


def _same_space(a, b) -> bool | None:
    if a is None or b is None:
        return None
    A, B = np.asarray(a, float), np.asarray(b, float)
    if A.shape != B.shape:
        return False
    return bool(np.linalg.matrix_rank(np.vstack([A, B]), tol=1e-6) == A.shape[0])


def _frac(rows):
    from fractions import Fraction
    return None if rows is None else [[float(Fraction(v)) for v in row] for row in rows]


def report() -> None:
    lines = ["S2: one Stage 2 method (gate -> fewest terms -> round), RESEARCH_LOG 120", ""]
    tally = {}
    for case_dir in sorted(p for p in OUT_ROOT.iterdir() if p.is_dir() and not p.name.startswith("_")):
        path = case_dir / "gate_round" / "gate_round_summary.json"
        if not path.exists():
            continue
        s = json.loads(path.read_text())
        case, m, names = s["case"], s["metric"], s["feature_names"]
        group = case.split(":")[0] if ":" in case else ("hill" if case != "cb2001" else "cb2001")
        lines.append(f"== {case}  ({m}; Stage 1 {s['stage1_error']:.2e}; accept <= {s['acceptance_threshold']:.2e})")
        ks = ", ".join(f"k={t['k']}:{t['test_metrics'][m]:.1e}{'P' if t['passes'] else ''}" for t in s["k_tried"])
        lines.append(f"   fewest terms: chosen k={s['chosen_k']} passes={s['gated_passes']}  [{ks}]")
        lines.append(f"   round: D={s['denominator']} rounded={s['rounded']}  final test {s['final_test'][m]:.2e} "
                     f"passes={s['final_passes']}")
        exact = s.get("exact_raw_coefficients")
        if s["rounded"]:
            lines += ["      " + x for x in _rows(exact, names, exact=exact)]
        else:
            # normalized weights: raw coefficients of near-constant inputs (Hill I8-I10) are huge
            chosen = next(t for t in s["k_tried"] if t["k"] == s["chosen_k"])
            lines += ["      (normalized) " + x for x in _rows(chosen["S"], names)]
        verdict = None
        if case in YIELD_CASES:
            stage2_dir = PROJECT_ROOT / YIELD_CASES[case][0]
            old = json.loads((stage2_dir / "adaptive_stage2_sparsify.json").read_text())
            lines.append(f"   old ({old.get('method', 'gated')}): test {old['test_metrics'][m]:.2e}")
            lines += ["      " + f["raw_formula"][:170] for f in old["formulas"]["formulas"]]
        else:
            old_path = case_dir / "old" / "adaptive_stage2_sparsify.json"
            if old_path.exists():
                old = json.loads(old_path.read_text())
                lines.append(f"   old ({old['method']}): rounded={old['snapped']} D={old['selected_denominator']} "
                             f"test {old['test_metrics'][m]:.2e}")
                if old.get("exact_raw_coefficients"):
                    lines += ["      " + x for x in _rows(old["exact_raw_coefficients"], names, exact=old["exact_raw_coefficients"])]
                    verdict = _same_space(_frac(old["exact_raw_coefficients"]), _frac(exact)) if s["rounded"] else False
                else:
                    lines += ["      " + f["raw_formula"][:170] for f in old["formulas"]["formulas"]]
                if verdict is not None:
                    lines.append(f"   same exact rows as old: {verdict}")
        t = tally.setdefault(group, {"cases": 0, "final_passes": 0, "rounded": 0, "same_as_old": 0, "old_exact": 0})
        t["cases"] += 1
        t["final_passes"] += s["final_passes"]
        t["rounded"] += bool(s["rounded"])
        if verdict is not None:
            t["old_exact"] += 1
            t["same_as_old"] += bool(verdict)
        lines.append("")
    lines.insert(2, "Tally: " + json.dumps(tally))
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "--report":
        report()
    elif sys.argv[1] == "--list":
        for name, (_, ckpt, n) in {**feynman_cases(), **sa_cases()}.items():
            print(name, n)
        for name in YIELD_CASES:
            print(name)
    elif sys.argv[2] == "gate_round":
        import torch
        torch.set_num_threads(int(os.environ.get("PROBE_THREADS", "2")))
        run_gate_round(sys.argv[1])
    elif sys.argv[2] == "old":
        import torch
        torch.set_num_threads(int(os.environ.get("PROBE_THREADS", "2")))
        run_old(sys.argv[1])
    else:
        raise SystemExit(f"unknown variant {sys.argv[2]}")
