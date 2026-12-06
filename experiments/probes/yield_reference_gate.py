"""Step 1 of unifying the Stage 1 rule (RESEARCH_LOG 113): how close is the
Feynman reference-fit gate (normalized RMSE <= 0.04) to firing on yield data?

On yield data y = 1 on the surface plus copies scaled by k in [0.5, 1.75], so
std(y) is set by that sampling choice. For each surface: the bottleneck-free
reference fit (normalized RMSE = RMSE / std(y)), std(y) of the train rows,
and the margin 0.04 / reference error = how many times smaller std(y) could
be (a narrower k range) before the gate fires.

CB2001 and Yld2004 already trained a reference (relative acceptance); it is
read from their saved Stage 1 summary. The Hill ladder used the absolute rule
and never trained one, so it is trained here (1 run, as in the frozen rule).
No shared code is changed.

    uv run python experiments/probes/yield_reference_gate.py \
        > experiments/outputs/yield_reference_gate.txt
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from invariant_generator.adaptive import _train_reference
from invariant_generator.config import load_config
from invariant_generator.data import prepare_training_data

GATE = 0.04
HILL = ["vm25", "vm100", "hill", "rh2", "rh3"]
SAVED = {
    "cb2001_2090T3": ("configs/cb/cb2001_2090T3.toml",
                      "results/yield_benchmark/cb/seed42/cb2001_2090T3/cb2001_2090T3/stage1/adaptive_stage1_summary.json"),
    "yld2004_2090T3": ("configs/yld/yld2004_2090T3.toml",
                       "results/yield_benchmark/yld/seed42/yld2004_2090T3/yld2004_2090T3/stage1/adaptive_stage1_summary.json"),
}


def row(name: str, config, ref: dict, note: str) -> None:
    y = prepare_training_data(config).y_train
    err = max(float(ref["train_metrics"]["nrmse"]), float(ref["test_metrics"]["nrmse"]))
    print(f"{name:16s} std(y) {np.std(y):.3f}  ref nrmse {err:.4f}  ref rmse "
          f"{max(ref['train_metrics']['rmse'], ref['test_metrics']['rmse']):.2e}  "
          f"gate fires: {str(err > GATE):5s}  margin 0.04/ref = {GATE / err:6.1f}x  ({note})", flush=True)


def main() -> None:
    for name, (cfg, summ) in SAVED.items():
        config = load_config(cfg)
        ref = json.loads(Path(summ).read_text())["reference"]
        row(name, config, ref, "saved reference")
    for name in HILL:
        config = load_config(f"configs/hill_ladder/{name}.toml")
        config.adaptive.metric = "nrmse"
        config.train.device = "cpu"  # MPS lacks eigh used by the Hill features
        config.adaptive.results_subdir = f"stage1_unify/{name}"
        ref = _train_reference(config, "nrmse")
        row(name, config, ref, "trained now, 1 run")


if __name__ == "__main__":
    main()
