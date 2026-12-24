"""Does snap Stage 2 keep I11 when Stage 1 used the equal encoder start? (RESEARCH_LOG 140)

VARCHECK (entry 130) checked the equal-start Stage 1 checkpoints of the Hill
ladder (seed 42, [64, 64]) with the gated Stage 2 only. This runs the paper's
snap Stage 2 (configs/paper/yield) from the same checkpoints and compares the
learned A with the true tensor. Stage 1 is not rerun; no PySR.

    uv run python experiments/probes/equal_start_snap.py hill   # one surface
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from tensor_alignment_snap import TRUTH, compare, learned_mandel  # noqa: E402

from invariant_generator.adaptive import config_for_adaptive_n  # noqa: E402
from invariant_generator.config import PROJECT_ROOT, load_config  # noqa: E402
from invariant_generator.sparsify import sparsify_encoder_from_checkpoint  # noqa: E402

OUT = PROJECT_ROOT / "experiments/outputs/equal_start_snap"


def main(case: str) -> None:
    s1 = json.loads((PROJECT_ROOT / f"results/stage1_bigdec_small_equal/{case}/stage1/adaptive_stage1_summary.json").read_text())
    ckpt = PROJECT_ROOT / s1["selected_checkpoint"][s1["selected_checkpoint"].index("results/"):]
    config = load_config(f"configs/paper/yield/{case}.toml")
    config.encoder.init = "equal"
    share = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0  # snap_min_term_share (log 141)
    config.sparsification.snap_min_term_share = share
    OUT = PROJECT_ROOT / f"experiments/outputs/equal_start_snap{'_drop' if share else ''}"
    config.train.results_dir = OUT / "work" / case
    config = config_for_adaptive_n(config, s1["selected_n"])
    sparse = sparsify_encoder_from_checkpoint(config, checkpoint_path=ckpt)
    s2 = json.loads(Path(sparse.summary_path).read_text())
    M = np.asarray(json.loads((PROJECT_ROOT / f"data/hill_ladder_full/{TRUTH[case]}.json").read_text())["M_mandel"])
    rec = {"case": case, "n": s1["selected_n"], "stage1_checkpoint": str(ckpt.relative_to(PROJECT_ROOT)),
           "restart_val": [r["test_metrics"]["nrmse"] for r in s1["runs"][0]["restarts"]],
           "snapped": s2["snapped"], "exact_rows": s2["exact_raw_coefficients"],
           "stage2_val": s2["test_metrics"]["nrmse"],
           "one_minus_cosine": compare(learned_mandel(config, Path(sparse.checkpoint_path)), M)["one_minus_cosine"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{case}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
