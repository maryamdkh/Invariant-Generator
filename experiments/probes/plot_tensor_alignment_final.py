"""Paper Figure 2 from the PAPER-FINAL runs (RESEARCH_LOG 142): learned A vs the true Hill tensor.

(a) true, (b) learned (seed 42) for rotated Hill, Mandel form; (c) all entries, four surfaces, five seeds.
Unit Frobenius norm (the scale of A is not identifiable). Writes paper/ijcai27/figures/tensor_alignment_final.*

    uv run python experiments/probes/plot_tensor_alignment_final.py
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from tensor_alignment_snap import TRUTH, learned_mandel  # noqa: E402
from invariant_generator.adaptive import config_for_adaptive_n  # noqa: E402
from invariant_generator.config import load_config  # noqa: E402

R, OUT = Path("results/yield_benchmark/paper_final_a"), Path("paper/ijcai27/figures")
CASES = [("vm25", "von Mises 25", "o"), ("vm100", "von Mises 100", "s"), ("hill", "Hill", "^"), ("rh3", "rotated Hill", "D")]
LABELS = ["11", "22", "33", "23", "13", "12"]
unit = lambda m: np.asarray(m) / np.linalg.norm(m)
T, A = {}, {}
for c, _, _ in CASES:
    T[c] = unit(json.loads(Path(f"data/hill_ladder_full/{TRUTH[c]}.json").read_text())["M_mandel"])
    cfg = config_for_adaptive_n(load_config(f"configs/paper/final/{c}.toml"), 1)
    A[c] = [unit(learned_mandel(cfg, next((R / f"seed{s}/{c}").glob("*/stage2_sparse")) / "checkpoint_best.pt")) for s in range(42, 47)]
plt.rcParams.update({"font.size": 7, "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.5, "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 3, figsize=(3.35, 1.45), gridspec_kw={"wspace": 0.5})
v = abs(T["rh3"]).max()
for a, m, t in [(ax[0], T["rh3"], "(a) true"), (ax[1], A["rh3"][0], "(b) learned")]:
    a.imshow(m, cmap="RdBu_r", vmin=-v, vmax=v)
    a.set_xticks(range(6), LABELS, fontsize=4.5); a.set_yticks(range(6), LABELS, fontsize=4.5)
    a.tick_params(length=0, pad=1); a.set_title(t, fontsize=7, pad=3)
for i, (c, lab, mk) in enumerate(CASES):
    ax[2].scatter(np.tile(T[c].ravel(), 5), np.ravel(A[c]), s=7, marker=mk, facecolors="none", edgecolors=f"C{i}", linewidths=0.5, label=lab)
lo, hi = -0.35, 0.65
ax[2].plot([lo, hi], [lo, hi], color="0.5", linewidth=0.5, zorder=0)
ax[2].set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xticks=[0, 0.5], yticks=[0, 0.5])
ax[2].set_xlabel("true entry", fontsize=6, labelpad=1); ax[2].set_ylabel("learned entry", fontsize=6, labelpad=1)
ax[2].tick_params(labelsize=5, length=2, pad=1); ax[2].set_title("(c) all surfaces", fontsize=7, pad=3)
fig.legend(*ax[2].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=5.5, frameon=False, handletextpad=0.1, columnspacing=1.0, bbox_to_anchor=(0.5, -0.07))
for e in ("pdf", "png"):
    fig.savefig(OUT / f"tensor_alignment_final.{e}", bbox_inches="tight", pad_inches=0.01, dpi=300)
print("entries range", min(t.min() for t in T.values()), max(t.max() for t in T.values()),
      "eigenvalue spread hill vs rh3", abs(np.linalg.eigvalsh(A["hill"][0]) - np.linalg.eigvalsh(A["rh3"][0])).max())
