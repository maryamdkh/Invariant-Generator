"""Are the PAPER-FINAL yield rows that are not I11 alone the same function? (RESEARCH_LOG 142)

For all 20 runs: the learned A against the true Hill tensor (1 - cosine), the
size of each term of the exact row on the data, the size of the SUM of all
terms other than I11, and the least-squares fit y = c * I11 with the learned
tensors (no refit), against y = c * J1 with the full row.

    uv run python experiments/probes/paper_final_yield_rows.py > experiments/outputs/paper_final_yield_rows.txt
"""
from __future__ import annotations
import json, sys
from fractions import Fraction
from pathlib import Path
import h5py, numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from tensor_alignment_snap import TRUTH, compare, learned_mandel  # noqa: E402
from invariant_generator.config import load_config  # noqa: E402
from invariant_generator.adaptive import config_for_adaptive_n  # noqa: E402
from invariant_generator.sparsify import load_model_for_checkpoint  # noqa: E402

R = Path("results/yield_benchmark/paper_final_a")
rng = np.random.default_rng(0)
for case, name in TRUTH.items():
    M = np.asarray(json.loads(Path(f"data/hill_ladder_full/{name}.json").read_text())["M_mandel"])
    for s in range(42, 47):
        d = next((R / f"seed{s}/{case}").glob("*/stage2_sparse")); J = json.loads((d / "adaptive_stage2_sparsify.json").read_text())
        row = np.array([float(Fraction(c)) for c in J["exact_raw_coefficients"][0]])
        cfg = config_for_adaptive_n(load_config(f"configs/paper/final/{case}.toml"), 1)
        model = load_model_for_checkpoint(cfg, d / "checkpoint_best.pt").double().eval()
        # directions uniform in Mandel space, scaled onto the true surface, then by 0.5-1.75 as in training
        v = rng.normal(size=(20000, 6)); v /= np.sqrt(np.einsum("ni,ij,nj->n", v, M, v))[:, None]; k = rng.uniform(.5, 1.75, 20000)
        v *= k[:, None]; w = v.copy(); w[:, 3:] /= np.sqrt(2)  # Mandel -> stress components
        with torch.no_grad(): F = model.raw_invariant_features(torch.tensor(w)).numpy()
        fit = lambda x: float(np.linalg.norm(x * (x @ k) / (x @ x) - k) / np.linalg.norm(k))
        T = F * row; rest = T.sum(1) - T[:, 10]
        corr = np.corrcoef(F[:, [i for i in range(13) if row[i] and i != 10]].T) if (row != 0).sum() > 2 else None
        nz = {f"I{i + 1}": f"{row[i]:g} (size {T[:, i].std() / T[:, 10].std():.3f})" for i in range(13) if row[i]}
        print(f"{case:5s} seed {s}: 1-cos {compare(learned_mandel(cfg, d / 'checkpoint_best.pt'), M)['one_minus_cosine']:.1e}  "
              f"y=c*J1 {fit(T.sum(1)):.1e}  y=c*I11 {fit(F[:, 10]):.1e}  sum of other terms / I11 term {rest.std() / T[:, 10].std():.1e}" + (f"  row {nz}" if len(nz) > 1 else ""), flush=True)
