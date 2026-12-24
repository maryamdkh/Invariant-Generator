"""Learned structure tensor A vs the true Hill tensor M, for the paper's snap runs.

Reruns snap Stage 2 (same settings as experiments/probes/snap_only.py) from the
seed-42 ladder Stage 1 checkpoints into a separate folder, so the SNAP-ONLY
result files are not touched. Then compares, in Mandel 6x6 form, the learned
A after Stage 1 and after snap Stage 2 with the true M of each surface:
Frobenius cosine, eigenvalues (scaled by the largest), and entries.

    uv run python experiments/probes/tensor_alignment_snap.py

Output: experiments/outputs/tensor_alignment_snap/<case>.json and summary.txt.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage2_snap_yield_probe as old  # noqa: E402
from snap_only import use_snap  # noqa: E402

from invariant_generator.constraints import fourth_order_to_mandel_matrix  # noqa: E402
from invariant_generator.sparsify import load_model_for_checkpoint, sparsify_encoder_from_checkpoint  # noqa: E402

OUT = ROOT / "experiments" / "outputs" / "tensor_alignment_snap"
TRUTH = {
    "vm25": "vonMises25_full", "vm100": "vonMises100_full",
    "hill": "hill_full", "rh3": "rotatedhill_full",
}


def learned_mandel(config, checkpoint: Path) -> np.ndarray:
    model = load_model_for_checkpoint(config, checkpoint)
    tensor = model.invariant_pool.effective_fourth_order_tensor().detach().double()
    return fourth_order_to_mandel_matrix(tensor).numpy()


def compare(learned: np.ndarray, truth: np.ndarray) -> dict:
    cosine = float(np.sum(learned * truth) / (np.linalg.norm(learned) * np.linalg.norm(truth)))
    el, et = np.linalg.eigvalsh(learned), np.linalg.eigvalsh(truth)
    return {
        "cosine": cosine,
        "one_minus_cosine": 1.0 - cosine,
        "eig_learned_over_max": (el / el.max()).tolist(),
        "eig_true_over_max": (et / et.max()).tolist(),
        "max_abs_entry_diff_unit_norm": float(np.max(np.abs(
            learned / np.linalg.norm(learned) - truth / np.linalg.norm(truth)))),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    for case, name in TRUTH.items():
        truth = np.asarray(json.loads((ROOT / "data/hill_ladder_full" / f"{name}.json").read_text())["M_mandel"])
        config = old.load_case_config(case, "unified")
        config.train.results_dir = OUT / "work" / case
        config.train.device = "cpu"
        use_snap(config)
        stage1_ckpt = ROOT / old.CASES[case][1]
        sparse = sparsify_encoder_from_checkpoint(config, checkpoint_path=stage1_ckpt, run_id="stage2_snap")
        summary = json.loads(Path(sparse.summary_path).read_text())
        a1 = learned_mandel(config, stage1_ckpt)
        a2 = learned_mandel(config, Path(sparse.checkpoint_path))
        result = {
            "case": case,
            "row_formulas": summary.get("row_formulas"),
            "exact_rows": summary.get("exact_rows"),
            "stage1": compare(a1, truth),
            "stage2_snap": compare(a2, truth),
            "truth_mandel": truth.tolist(),
            "learned_stage1_mandel": a1.tolist(),
            "learned_stage2_mandel": a2.tolist(),
        }
        (OUT / f"{case}.json").write_text(json.dumps(result, indent=1, default=str))
        line = (f"{case:6s} rows {result['row_formulas']}  1-cos Stage1 {result['stage1']['one_minus_cosine']:.2e}"
                f"  snap {result['stage2_snap']['one_minus_cosine']:.2e}"
                f"  max|dA| snap {result['stage2_snap']['max_abs_entry_diff_unit_norm']:.1e}")
        print(line, flush=True)
        lines.append(line)
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
