"""BIGDEC-L2 (RESEARCH_LOG 123): does a stronger decoder L2 make the bigger
decoder find the structure tensor A reliably?

One task = one Stage 1 training at n = 1 with the bigger decoder
([256, 256, 256], configs/s1_bigdec/<surface>.toml), one decoder L2 value
(loss.lambda_param) and one random start (seed). Everything else as in the
S1 yield runs (unified Stage 1 settings, 50000 epochs, CPU). The start is
purely random (no reference initialization), so the fraction of starts that
find A is a clean number. No shared code changes; only config values are set.

    python experiments/probes/bigdec_l2_probe.py hill 1e-4 42      # one task
    python experiments/probes/bigdec_l2_probe.py --tasks            # list all 60
    python experiments/probes/bigdec_l2_probe.py --report           # table

Per task: experiments/outputs/bigdec_l2/<surface>_l2<value>_s<seed>.json
(val nrmse, e_A, e_z, eigenvalues of A, A in Mandel form for agreement).
Checkpoints: results/bigdec_l2/<surface>/l2_<value>/seed<seed>/.
Report: experiments/outputs/bigdec_l2_report.txt.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

SURFACES = {"hill": "configs/s1_bigdec/hill.toml", "rh3": "configs/s1_bigdec/rh3.toml",
            "vm25": "configs/s1_bigdec/vm25.toml"}
L2_VALUES = ["1e-6", "1e-5", "1e-4", "1e-3"]
SEEDS = [42, 43, 44, 45, 46]
FOUND = 0.02  # e_A below this = A found (best [64, 64] restarts: 0.005-0.011, wrong A: ~0.19)
OUT = Path("experiments/outputs/bigdec_l2")
REPORT = Path("experiments/outputs/bigdec_l2_report.txt")


def tasks() -> list[tuple[str, str, int]]:
    return list(itertools.product(SURFACES, L2_VALUES, SEEDS))


def run(surface: str, l2: str, seed: int) -> None:
    import torch

    import unified_rule_yield as u
    from hill_structure_quality import measure
    from invariant_generator.adaptive import config_for_adaptive_n, evaluate_checkpoint_on_train_and_test
    from invariant_generator.config import load_config
    from invariant_generator.constraints import fourth_order_to_mandel_matrix
    from invariant_generator.sparsify import load_model_for_checkpoint
    from invariant_generator.train import train_from_config

    smoke = bool(os.environ.get("PROBE_EPOCHS"))
    config = u.unified(load_config(SURFACES[surface]), surface)
    config.adaptive.results_subdir = f"{'_smoke/' if smoke else ''}bigdec_l2/{surface}/l2_{l2}"
    config = config_for_adaptive_n(config, 1)
    config.train.run_id = str(Path(config.adaptive.results_subdir) / f"seed{seed:03d}")
    config.train.seed = seed
    config.train.device = "cpu"
    config.loss.lambda_param = float(l2)
    if smoke:
        config.train.epochs = int(os.environ["PROBE_EPOCHS"])

    result = train_from_config(config)
    train_m, val_m = evaluate_checkpoint_on_train_and_test(config, result.best_checkpoint)
    ckpt = Path(result.best_checkpoint)
    quality = measure(surface, ckpt)
    model = load_model_for_checkpoint(config, ckpt)
    with torch.no_grad():
        pool = model.invariant_pool
        A = fourth_order_to_mandel_matrix(pool.effective_fourth_order_tensor()).double().numpy()
        a = pool.effective_second_order_tensor().double().numpy()
    eA = np.linalg.eigvalsh(0.5 * (A + A.T))
    history = json.loads((ckpt.parent / "history.json").read_text())
    record = {
        "surface": surface, "l2": l2, "seed": seed, "checkpoint": str(ckpt),
        "train_nrmse": train_m["nrmse"], "val_nrmse": val_m["nrmse"],
        "e_A": quality["e_A"], "e_z": quality.get("e_z"),
        "A_eig_min_over_max": float(eA.min() / eA.max()),
        "a_eig_min_over_max": float(np.linalg.eigvalsh(0.5 * (a + a.T)).min() / np.linalg.eigvalsh(0.5 * (a + a.T)).max()),
        "A_mandel": A.tolist(),
        "epochs": history["last_epoch"], "minutes": history["elapsed_seconds"] / 60,
    }
    out = OUT / "_smoke" if smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{surface}_l2{l2}_s{seed}.json").write_text(json.dumps(record, indent=1))
    print(f"{surface} L2 {l2} seed {seed}: val {record['val_nrmse']:.4f} e_A {record['e_A']:.3f} "
          f"{record['minutes']:.1f} min", flush=True)


def _agreement(mats: list[np.ndarray]) -> float | None:
    """Largest relative difference between two learned A (Frobenius, after scaling to unit norm)."""
    if len(mats) < 2:
        return None
    unit = [m / np.linalg.norm(m) for m in mats]
    return max(float(np.linalg.norm(x - y)) for x, y in itertools.combinations(unit, 2))


def report() -> None:
    recs = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    lines = ["BIGDEC-L2: bigger decoder, n = 1, 5 random starts per cell (RESEARCH_LOG 123)",
             f"found = e_A < {FOUND}; agreement = largest difference between two found A (unit norm)",
             "Reference ([64, 64], 3 starts, S1): found 2/3 on hill, rh3, vm25; bigger decoder L2 1e-6: hill 1/3, rh3 1/3, vm25 2/3.", ""]
    lines.append(f"{'surface':7s} {'L2':6s} {'found':6s} {'best val':9s} {'median val':11s} "
                 f"{'best e_A':9s} {'agreement':10s} {'lowest val is found':20s} {'minutes':8s}")
    for surface in SURFACES:
        for l2 in L2_VALUES:
            cell = [r for r in recs if r["surface"] == surface and r["l2"] == l2]
            if not cell:
                continue
            found = [r for r in cell if r["e_A"] < FOUND]
            best = min(cell, key=lambda r: r["val_nrmse"])
            agree = _agreement([np.asarray(r["A_mandel"]) for r in found])
            lines.append(
                f"{surface:7s} {l2:6s} {len(found)}/{len(cell):<4d} {best['val_nrmse']:<9.4f} "
                f"{float(np.median([r['val_nrmse'] for r in cell])):<11.4f} {min(r['e_A'] for r in cell):<9.3f} "
                f"{'-' if agree is None else f'{agree:.3f}':10s} {str(best['e_A'] < FOUND):20s} "
                f"{float(np.median([r['minutes'] for r in cell])):<8.1f}")
        lines.append("")
    lines.append("Per start (surface L2 seed: val, e_A, A min/max eigenvalue):")
    for r in sorted(recs, key=lambda r: (r["surface"], float(r["l2"]), r["seed"])):
        lines.append(f"  {r['surface']} {r['l2']} {r['seed']}: val {r['val_nrmse']:.4f} e_A {r['e_A']:.3f} "
                     f"eig {r['A_eig_min_over_max']:.1e}")
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "--tasks":
        for s, l2, seed in tasks():
            print(s, l2, seed)
    elif sys.argv[1] == "--report":
        report()
    else:
        run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
