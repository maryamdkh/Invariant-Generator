"""What are the extra terms in the snapped yield rows? (RESEARCH_LOG 140)

For every Stage 2 checkpoint of PAPER-YIELD (random encoder start, 5 seeds) and
of the equal-start test (equal_start_snap.py, seed 42), on 20000 fresh stresses:
    1-cos    learned A vs the true Hill tensor (Mandel, Frobenius)
    e_z      n = 1 only: relative L2 of c * J1 vs sqrt(s:M:s), best c
             (what PySR gets from the one encoded variable; recovered < 3.2e-4)
    e_I11    the same for the raw invariant I11 alone
    share    size of each term of J1, |w_j| rms(I_j) / sum
    dup      relative L2 of the best c * I_j vs I11 (0 = same variable up to scale)

    uv run python experiments/probes/yield_row_diagnosis.py > experiments/outputs/yield_row_diagnosis.txt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import hill_structure_quality as hsq  # noqa: E402
from tensor_alignment_snap import TRUTH, compare  # noqa: E402

from invariant_generator.config import PROJECT_ROOT  # noqa: E402
from invariant_generator.constraints import fourth_order_to_mandel_matrix  # noqa: E402
from invariant_generator.sparsify import load_model_for_checkpoint  # noqa: E402


def best_scale_err(x: np.ndarray, y: np.ndarray) -> float:
    c = float(x @ y) / max(float(x @ x), 1e-300)
    return float(np.linalg.norm(c * x - y) / np.linalg.norm(y))


def diagnose(label: str, case: str, ckpt: Path) -> None:
    config = hsq._config_from_json(ckpt.parent / "config.json")
    config.train.device = "cpu"
    model = load_model_for_checkpoint(config, ckpt).eval()
    M = np.asarray(json.loads((PROJECT_ROOT / f"data/hill_ladder_full/{TRUTH[case]}.json").read_text())["M_mandel"])
    canon, mandel = hsq.random_stress(case)
    y = np.sqrt(np.einsum("ni,ij,nj->n", mandel, M, mandel))
    names = list(model.invariant_pool.selected)
    with torch.no_grad():
        x = torch.tensor(canon, dtype=torch.float32)
        raw = model.invariant_pool(x).double().numpy()
        z = model.invariant_features(x).double().numpy()
        A = fourth_order_to_mandel_matrix(model.invariant_pool.effective_fourth_order_tensor().detach().double()).numpy()
    s2 = json.loads((ckpt.parent / "adaptive_stage2_sparsify.json").read_text())
    rows = [[float(c) for c in r] for r in s2["exact_raw_coefficients"]]
    i11 = raw[:, names.index("I11")]
    out = f"{label:16s} n {len(rows)}  1-cos {compare(A, M)['one_minus_cosine']:.1e}  e_I11 {best_scale_err(i11, y):.1e}"
    if len(rows) == 1:
        out += f"  e_z {best_scale_err(z[:, 0], y):.1e}"
        w = np.abs(rows[0]) * np.sqrt((raw**2).mean(0))
        out += "  terms " + ", ".join(
            f"{rows[0][j]:g}*{names[j]} (share {w[j] / w.sum():.1%}, dup {best_scale_err(raw[:, j], i11):.0e})"
            for j in np.nonzero(rows[0])[0])
    print(out, flush=True)


def main() -> None:
    for case in TRUTH:
        for s in range(42, 47):
            ck = next((PROJECT_ROOT / f"results/yield_benchmark/paper_yield_a/seed{s}/{case}").glob("*/stage2_sparse/checkpoint_best.pt"))
            diagnose(f"{case} random {s}", case, ck)
        ck = next((PROJECT_ROOT / f"experiments/outputs/equal_start_snap/work/{case}").rglob("stage2*/checkpoint_best.pt"))
        diagnose(f"{case} EQUAL 42", case, ck)


if __name__ == "__main__":
    main()
