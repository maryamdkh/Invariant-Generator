"""Unified Stage 1 rule on the yield surfaces (RESEARCH_LOG 114).

Unified rule = the frozen Feynman rule with the error measure and checks that
need no fixed number: normalized RMSE, pass if within 2x the bottleneck-free
reference (floor 1e-3), 3 restarts, reference-initialized restart, knee 1.25,
last swept n compared with the reference. Fit gate OFF (on yield data std(y)
comes from our scaling k, RESEARCH_LOG 113). No generalization-gap test.
Stage 2, graded surfaces (CB2001, Yld2004): accept a snapped basis if within
2x the unsnapped refit (relative_to_dense) instead of the fixed NRMSE 0.01.
The Hill ladder's gated Stage 2 has no relative option and is not run here.
The yield runner fits y only (no log-y target choice).

Compares with the saved runs: selected n, and for graded surfaces the Stage 2
rows. Configs are changed in memory only; no shared code is changed.

    uv run python experiments/probes/unified_rule_yield.py [names...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from invariant_generator.adaptive import config_for_adaptive_n, run_adaptive_sweep
from invariant_generator.config import load_config
from invariant_generator.sparsify import sparsify_encoder_from_checkpoint

SURFACES = {
    "vm25": ("configs/hill_ladder/vm25.toml", "results/yield_benchmark/hill_ladder/seed42/vm25/vonMises25_full"),
    "vm100": ("configs/hill_ladder/vm100.toml", "results/yield_benchmark/hill_ladder/seed42/vm100/vonMises100_full"),
    "hill": ("configs/hill_ladder/hill.toml", "results/yield_benchmark/hill_ladder/seed42/hill/hill_full"),
    "rh2": ("configs/hill_ladder/rh2.toml", "results/yield_benchmark/hill_ladder/seed42/rh2/rotatedhill2d_full"),
    "rh3": ("configs/hill_ladder/rh3.toml", "results/yield_benchmark/hill_ladder/seed42/rh3/rotatedhill_full"),
    "cb2001": ("configs/cb/cb2001_2090T3.toml", "results/yield_benchmark/cb/seed42/cb2001_2090T3/cb2001_2090T3"),
    "yld2004": ("configs/yld/yld2004_2090T3.toml", "results/yield_benchmark/yld/seed42/yld2004_2090T3/yld2004_2090T3"),
}
OUT = Path("experiments/outputs/unified_rule_yield")


def unified(config, name: str):
    a = config.adaptive
    a.metric = "nrmse"
    a.acceptance = "relative_to_reference"
    a.relative_factor = 2.0
    a.relative_floor = 1e-3
    a.restarts = 3
    a.reference_init = True
    a.knee_ratio = 1.25
    a.knee_last_vs_reference = True
    a.reference_fit_gate = None
    a.patience = 0
    a.max_generalization_gap = None
    a.stop_on_first_success = True
    a.results_subdir = f"stage1_unify/{name}"
    config.train.device = "cpu"
    if config.sparsification.method == "graded":
        config.sparsification.snap_acceptance = "relative_to_dense"
    return config


def saved_stage2_rows(old_dir: Path):
    for p in sorted(old_dir.glob("stage2*/*.json")):
        s = json.loads(p.read_text())
        if "exact_raw_coefficients" in s or "formulas" in s:
            return s.get("exact_raw_coefficients") or s.get("formulas")
    return None


def main() -> None:
    names = sys.argv[1:] or list(SURFACES)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        cfg, old_dir = SURFACES[name]
        old = json.loads((Path(old_dir) / "stage1/adaptive_stage1_summary.json").read_text())
        config = unified(load_config(cfg), name)
        sweep = run_adaptive_sweep(config)
        summ = json.loads((Path(config.train.results_dir) / config.adaptive.results_subdir / "stage1"
                           / config.adaptive.summary_name).read_text())
        ref = summ.get("reference", {})
        rec = {
            "surface": name,
            "old_n": old["selected_n"],
            "new_n": sweep.selected_n,
            "same_n": old["selected_n"] == sweep.selected_n,
            "reference_nrmse": ref.get("test_metrics", {}).get("nrmse"),
            "threshold": summ.get("threshold"),
            "curve": [(r.n, r.test_metrics["nrmse"]) for r in sweep.runs],
        }
        if sweep.selected_n is not None and config.sparsification.method == "graded":
            stage = config_for_adaptive_n(config, sweep.selected_n)
            sparse = sparsify_encoder_from_checkpoint(stage, checkpoint_path=sweep.selected_checkpoint)
            s2 = json.loads(sparse.summary_path.read_text())
            rec["stage2_new"] = s2.get("formulas")
            rec["stage2_val_nrmse"] = s2.get("test_metrics", {}).get("nrmse")
            rec["stage2_old"] = saved_stage2_rows(Path(old_dir))
            # Rows match if each new row has cosine ~1 with the old row of the same index.
            import numpy as np

            new_c = np.array(rec["stage2_new"]["raw_coefficients"], dtype=float)
            old_c = np.array((rec["stage2_old"] or {}).get("raw_coefficients") or [], dtype=float)
            if old_c.shape == new_c.shape:
                rec["stage2_row_cosines"] = [
                    float(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))) for a, b in zip(new_c, old_c)
                ]
                rec["stage2_same_support"] = bool(np.array_equal(new_c != 0, old_c != 0))
        (OUT / f"{name}.json").write_text(json.dumps(rec, indent=1, default=str))
        print(f"{name}: old n {rec['old_n']} new n {rec['new_n']} same {rec['same_n']} "
              f"ref {rec['reference_nrmse']:.4f} curve {[(n, round(v, 4)) for n, v in rec['curve']]}", flush=True)


if __name__ == "__main__":
    main()
