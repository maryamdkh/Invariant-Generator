# FEY-D: sparse linear regression (SINDy-style) on the Feynman ladder

- Run on the Mac, no PySR, about 5 min on 6 cores: `uv run python experiments/probes/fey_sparse_linear.py`
  (starting commit 039940f). Comparison with ours: `experiments/probes/fey_sparse_vs_ours.py`.
- Three versions: polynomial of degree 3 (as on the Hill ladder), degrees up to 6 (at most 1500 terms), and a
  power law (linear fit in log space). An equation counts if ANY version recovers it, which favours the baseline.

| Level | Sparse regression, any version | degree 3 only |
|---|---|---|
| Original | 44/119 (37.0%) | 15 |
| L1 | 18/119 (15.1%) | 15 |
| L2 | 16/119 (13.4%) | 15 |
| L3 | 16/119 (13.4%) | 15 |

One split of the data (the fit itself has no randomness beyond the hold-out rows).
