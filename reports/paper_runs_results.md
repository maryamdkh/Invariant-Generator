# PAPER-RUNS results (scored 2026-12-24)

Source: `experiments/outputs/paper_runs_score.txt`. One Feynman result is still
missing (L1, seed 43, I_44_4, ours); that equation is left out of both arms for
that seed.

## Feynman ladder, 5 seeds (42-46), 119 equations

Recovered = relative L2 < 1e-6 on fresh samples. Mean +- standard deviation over seeds.

| Level | PySR alone | Ours | Difference (95% interval over equations) | Equations better / worse |
|---|---|---|---|---|
| Original | 75.1 +- 3.2% | 75.5 +- 2.5% | +0.3 points (-1.0 to +1.5) | 4 / 1 |
| L1 | 42.3 +- 5.1% | 71.9 +- 5.0% | +29.6 points (+23.7 to +35.9) | 68 / 2 |
| L2 | 24.0 +- 3.6% | 65.2 +- 3.3% | +41.2 points (+34.1 to +48.4) | 74 / 0 |
| L3 | 43.2 +- 1.1% | 68.7 +- 2.3% | +25.5 points (+19.8 to +31.6) | 61 / 2 |

Seed 42 of original, L1 and L2 ran on Arrhenius (faster per task), all else on
Vera; both arms of a seed always ran on the same machine for those levels.

## Gradient-subspace baseline (GRAD-SUB), equations ours compresses

Encoder rows read off the reference network's gradients (no encoder training),
given ours' n, then the same snap and PySR.

| Level | Equations | PySR alone, seed 42 | GRAD-SUB, seed 42 | Ours, seed 42 | Ours, seeds 43-46 (mean) |
|---|---|---|---|---|---|
| Original | 6 | 4 | 3 | 3 | 3.5 |
| L1 | 108 | 50 | 77 | 87 | 80.3 |
| L2 | 103 | 33 | 79 | 77 | 74.8 |
| L3 | 105 | 48 | 77 | 79 | 77.5 |
| Total | 322 | 135 | 236 | 246 | 236.0 |

## Yield, final setting, random encoder start, 5 seeds (42-46)

Recovered = relative L2 < 3.2e-4. PySR alone: seeds 43-46.

| Surface | Ours recovered | Ours finds I11 as the only variable | Ours, median error | PySR alone recovered | PySR alone, median error |
|---|---|---|---|---|---|
| vm25 | 3/5 | 2/5 | 1.1e-4 | 4/4 | 2.6e-9 |
| vm100 | 4/5 | 2/5 | 2.9e-5 | 4/4 | 3.5e-8 |
| hill | 5/5 | 4/5 | 3.3e-5 | 0/4 | 8.8e-3 |
| rh3 | 2/5 | 2/5 | 3.3e-4 | 0/4 | 4.5e-2 |
