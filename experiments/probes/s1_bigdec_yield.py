"""S1, yield part (RESEARCH_LOG 120): Stage 1 on the yield surfaces with a
bigger decoder ([256, 256, 256], L2 1e-6; configs/s1_bigdec/).

Same unified Stage 1 rule as experiments/probes/unified_rule_yield.py
(RESEARCH_LOG 114: NRMSE, 2x reference with floor 1e-3, knee 1.25 with the
last-n check, gate off), but the sweep does not stop at the chosen n: it
trains n = 1 .. old n + 1 (the knee needs n + 1) so the curve can also be replayed with a plain utol
rule. Stage 1 only (no Stage 2, no PySR). Compare with the [64, 64] curves in
experiments/outputs/unified_rule_yield/<name>.json.

Cluster (one surface per array task), see cluster/s1_bigdec_yield.sbatch:
    python experiments/probes/s1_bigdec_yield.py rh2
Output: experiments/outputs/s1_bigdec_yield/<name>.json

BIGDEC-EQ (RESEARCH_LOG 125): S1_ENC_INIT=equal sets encoder.init (opt-in
equal start) and writes to s1_bigdec_yield_equal/ and stage1_bigdec_equal/.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from invariant_generator.adaptive import run_adaptive_sweep  # noqa: E402
from invariant_generator.config import load_config  # noqa: E402

import unified_rule_yield as u  # noqa: E402

CONFIGS = {
    "vm25": "configs/s1_bigdec/vm25.toml",
    "vm100": "configs/s1_bigdec/vm100.toml",
    "hill": "configs/s1_bigdec/hill.toml",
    "rh2": "configs/s1_bigdec/rh2.toml",
    "rh3": "configs/s1_bigdec/rh3.toml",
    "cb2001": "configs/s1_bigdec/cb2001_2090T3.toml",
}
OLD_N = {"vm25": 1, "vm100": 1, "hill": 1, "rh2": 1, "rh3": 1, "cb2001": 2}
ENC_INIT = os.environ.get("S1_ENC_INIT", "")
SUFFIX = f"_{ENC_INIT}" if ENC_INIT else ""
OUT = Path(f"experiments/outputs/s1_bigdec_yield{SUFFIX}")


def main() -> None:
    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or list(CONFIGS):
        config = u.unified(load_config(CONFIGS[name]), name)
        config.adaptive.results_subdir = f"stage1_bigdec{SUFFIX}/{name}"
        if ENC_INIT:
            config.encoder.init = ENC_INIT
        config.adaptive.stop_on_first_success = False
        config.adaptive.n_max = OLD_N[name] + 1
        config.train.device = "cuda" if torch.cuda.is_available() else "cpu"
        if os.environ.get("S1_SMOKE"):  # local smoke test only
            config.train.epochs = 20
            config.adaptive.results_subdir = f"_smoke/stage1_bigdec{SUFFIX}/{name}"
        sweep = run_adaptive_sweep(config)
        summary = json.loads((Path(config.train.results_dir) / config.adaptive.results_subdir / "stage1"
                              / config.adaptive.summary_name).read_text())
        ref = summary.get("reference", {})
        record = {
            "surface": name,
            "config": CONFIGS[name],
            "hidden_dims": list(config.model.hidden_dims),
            "lambda_param": config.loss.lambda_param,
            "encoder_init": config.encoder.init,
            "device": config.train.device,
            "old_n_64x64": OLD_N[name],
            "selected_n": sweep.selected_n,
            "metric": summary["metric"],
            "reference": {"train": ref.get("train_metrics", {}).get("nrmse"),
                          "val": ref.get("test_metrics", {}).get("nrmse")},
            "runs": [{"n": r.n, "train": r.train_metrics["nrmse"], "val": r.test_metrics["nrmse"]}
                     for r in sweep.runs],
        }
        out = OUT / "_smoke" if os.environ.get("S1_SMOKE") else OUT
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}.json").write_text(json.dumps(record, indent=1))
        print(f"{name}: n {record['selected_n']} (64x64: {OLD_N[name]}), reference {record['reference']}, "
              f"curve {[(r['n'], round(r['val'], 5)) for r in record['runs']]}", flush=True)


if __name__ == "__main__":
    main()
