# PAPER-FINAL results (scored 2026-12-26; these replace "ours" in paper_runs_results.md)

One setting for all data (`configs/paper/final/`), 5 seeds (42-46), nothing missing, all runs on Vera.
Sources: `experiments/outputs/paper_final_score.txt`, `paper_final_yield_rows.txt`, `paper_final_losses.txt`.

## Yield

Recovered = relative L2 < 3.2e-4 on fresh samples. PySR alone: seeds 43-46 (PAPER-YIELD).

| Surface | Ours recovered | True Hill tensor learned (1 - cosine, worst seed) | Row is I11 alone | Ours, median error | PySR alone recovered | PySR alone, median error |
|---|---|---|---|---|---|---|
| vm25 | 5/5 | 5/5 (3.7e-7) | 4/5 | 2.5e-5 | 4/4 | 2.6e-9 |
| vm100 | 5/5 | 5/5 (1.3e-9) | 4/5 | 3.7e-6 | 4/4 | 3.5e-8 |
| hill | 5/5 | 5/5 (7.8e-9) | 4/5 | 2.2e-5 | 0/4 | 8.8e-3 |
| rh3 | 5/5 | 5/5 (1.4e-8) | 4/5 | 1.5e-5 | 0/4 | 4.5e-2 |

In the 4 runs whose row is not I11 alone, the other terms cancel: together they are 0.004-0.35% of the I11 term.

## Feynman ladder, 119 equations

Recovered = relative L2 < 1e-6 on fresh samples. Mean +- standard deviation over seeds; 95% interval over equations.

| Level | PySR alone | Ours | Gain over PySR alone | Gap to PySR on the original inputs (74.3%) | Share of the loss restored |
|---|---|---|---|---|---|
| Original | 74.3 +- 2.7% | 73.9 +- 1.8% | -0.3 (-2.5 to +1.2) | -0.3 | - |
| L1 | 42.7 +- 5.5% | 70.6 +- 2.7% | +27.9 (+22.0 to +33.9) | -3.7 (-7.6 to -0.2) | 88% |
| L2 | 23.2 +- 1.9% | 68.7 +- 2.7% | +45.5 (+38.3 to +52.8) | -5.5 (-9.6 to -1.8) | 89% |
| L3 | 43.2 +- 1.1% | 71.6 +- 1.4% | +28.4 (+22.4 to +34.8) | -2.7 (-6.9 to +1.2) | 91% |

When Stages 1-2 give exactly the original variables (1474 of 1785 runs on L1-L3), ours recovers 1132 and PySR on
the original inputs 1144 of the same equation-seeds.

Old setting vs new, same seeds 43-46: L1 336 -> 341 of 475, L2 308 -> 328 of 476, L3 326 -> 340 of 476
(PySR on the original inputs 353 / 354 / 354).

## Ablation: ours without encoder training (GRAD-FINAL, scored 2026-12-28)

Encoder rows read off the slopes of a normal network (active subspaces) instead of trained; same n, snap and PySR as ours.
Sources: `experiments/outputs/grad_final_score.txt`, `grad_final_checks_feynman.txt`, `grad_final_checks_yield.txt`.

| Level | PySR alone | Without encoder training | Ours | Ours minus ablation (95% interval) |
|---|---|---|---|---|
| Original | 74.3% | 74.3 +- 2.4% | 73.9 +- 1.8% | -0.3 (-1.0 to +0.3) |
| L1 | 42.7% | 72.9 +- 1.4% | 70.6 +- 2.7% | -2.4 (-5.0 to +0.3) |
| L2 | 23.2% | 69.2 +- 2.4% | 68.7 +- 2.7% | -0.5 (-3.4 to +2.5) |
| L3 | 43.2% | 71.1 +- 1.4% | 71.6 +- 1.4% | +0.5 (-2.4 to +3.2) |

Right n on L1-L3 (1760 runs ours reduces): our sweep 92%, largest gap in the slopes 85%.
Yield: linear combinations of the 6 stresses need at least 5 variables on all four surfaces; ours uses 1.
