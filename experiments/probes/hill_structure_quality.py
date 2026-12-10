"""Did Stage 1 learn the true structure tensor A? (RESEARCH_LOG 121)

For each yield surface the true yield function is f = sqrt(v^T M v) (Mandel v,
M stored in data/hill_ladder_full/<name>_full.json). For every Stage 1
checkpoint (reference and n = 1, each restart) this measures, on 20000 random
stresses:

  e_A  how far I11 = sigma:A:sigma is from v^T M v (relative error after the
       best scale factor). 0 = A is the true Hill tensor up to scale.
  e_z  how far the n = 1 encoder output z is from f (best scale factor).
       0 = the single learned variable is exactly the yield function.

Read-only: loads checkpoints, trains nothing.

    uv run python experiments/probes/hill_structure_quality.py [ROOT ...]

ROOT defaults to results/stage1_unify (decoder [64, 64]) and
results/stage1_bigdec (decoder [256, 256, 256]) when present.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from stage2_gate_round_probe import _config_from_json  # noqa: E402

from invariant_generator.config import PROJECT_ROOT  # noqa: E402
from invariant_generator.sparsify import load_model_for_checkpoint  # noqa: E402

TRUTH = {"vm25": "vonMises25_full", "vm100": "vonMises100_full", "hill": "hill_full",
         "rh3": "rotatedhill_full", "rh2": "rotatedhill2d_full"}
PLANE = [0, 1, 5]  # canonical / Mandel indices of s11, s22, s12


def random_stress(name: str, count: int = 20000, seed: int = 0):
    """Canonical stresses [s11, s22, s33, s23, s13, s12] and their Mandel vectors."""
    rng = np.random.default_rng(seed)
    canon = np.zeros((count, 6))
    idx = PLANE if name == "rh2" else list(range(6))
    canon[:, idx] = rng.normal(size=(count, len(idx)))
    mandel = canon.copy()
    mandel[:, 3:] *= np.sqrt(2.0)
    return canon, mandel[:, idx]


def rel_err(x: np.ndarray, y: np.ndarray) -> float:
    c = float(x @ y / max(x @ x, 1e-300))
    return float(np.linalg.norm(c * x - y) / np.linalg.norm(y))


def measure(name: str, ckpt: Path) -> dict:
    config = _config_from_json(ckpt.parent / "config.json")
    config.train.device = "cpu"
    model = load_model_for_checkpoint(config, ckpt).eval()
    M = np.asarray(json.loads((PROJECT_ROOT / f"data/hill_ladder_full/{TRUTH[name]}.json").read_text())["M_mandel"])
    canon, mandel = random_stress(name)
    q = np.einsum("ni,ij,nj->n", mandel, M, mandel)
    pool = model.invariant_pool
    with torch.no_grad():
        stress = torch.tensor(canon, dtype=torch.float32)
        homog, pool.homogenize = pool.homogenize, False
        raw = pool(stress).numpy()          # I11 without the signed root
        pool.homogenize = homog
        z = model.invariant_features(stress).numpy()
    out = {"e_A": rel_err(raw[:, list(pool.selected).index("I11")].astype(float), q)}
    if z.shape[1] == 1:
        out["e_z"] = rel_err(z[:, 0].astype(float), np.sqrt(q))
    return out


def main() -> None:
    roots = [Path(p) for p in sys.argv[1:]] or [
        r for r in (PROJECT_ROOT / "results/stage1_unify", PROJECT_ROOT / "results/stage1_bigdec") if r.exists()]
    lines = ["Did Stage 1 learn the true A? e_A: I11 vs true quadratic form; e_z: n=1 output vs true f.",
             "Relative error after the best scale factor (0 = exact). val = Stage 1 validation nrmse.", ""]
    for root in roots:
        lines.append(f"== {root.relative_to(PROJECT_ROOT)}")
        for name in TRUTH:
            stage1 = root / name / "stage1"
            if not stage1.exists():
                continue
            summary = json.loads((stage1 / "adaptive_stage1_summary.json").read_text())
            metric = summary["metric"]
            ref = measure(name, stage1 / "reference" / "checkpoint_best.pt")
            lines.append(f"  {name:6s} reference: val {summary['reference']['test_metrics'][metric]:.4f}  e_A {ref['e_A']:.3f}")
            run = next((r for r in summary["runs"] if r["n"] == 1), None)
            if run is None:
                continue
            vals = [r["test_metrics"][metric] for r in run.get("restarts", [])] or [run["test_metrics"][metric]]
            for seed_dir, val in zip(sorted((stage1 / "n01").glob("seed*")), vals):
                m = measure(name, seed_dir / "checkpoint_best.pt")
                lines.append(f"  {name:6s} n=1 {seed_dir.name}: val {val:.4f}  e_A {m['e_A']:.3f}  e_z {m['e_z']:.3f}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    (PROJECT_ROOT / "experiments/outputs/hill_structure_quality.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
