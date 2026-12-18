# Stage 2: snap vs graded vs gated, all datasets (seed 42)

Each cell: **Stage 2 output → Stage 3 (PySR) result**. ✓ = recovered, ✗ = not.
Recovered: Hill, CB2001, set a = fresh relative L2 < 3.2e-4; Feynman = < 1e-6.
"(default)" = the method the pipeline uses today for that dataset.

| Dataset | Case | PySR alone | Snap (round to simple fractions) | Graded (split by degree) | Gated (drop small weights) |
|---|---|---|---|---|---|
| Hill ladder | vm25 | ✓ 7e-8 | I11 exact (weight 1) → ✓ 4.2e-5 | not run | (default) I11 → ✓ 1.3e-5 |
| Hill ladder | vm100 | ✓ 2.3e-6 | I11 exact → ✓ 4.3e-5 | not run | (default) I11 → ✓ 1.4e-5 |
| Hill ladder | hill | ✗ 7.4e-3 | I11 exact → ✓ 4.3e-5 | not run | (default) I11 → ✓ 1.1e-5 |
| Hill ladder | rh2 | ✓ 1.5e-4 | dense 10-term row → ✗ 1.2e-3 | not run | (default) I11 → ✓ 1.2e-6 |
| Hill ladder | rh3 | ✗ 5.8e-2 | I11 exact → ✓ 3.9e-5 | not run | (default) I11 → ✓ 1.0e-5 |
| CB2001 | 1 surface | ✗ 2.4e-2 | rows rounded to quarters, fit 7x worse (3.3e-2) → PySR not run | (default) pure degree-2 + degree-3 rows (J2⁰, J3⁰), fit 4.5e-3 → ✓ exact form, 2.9e-4 | finds the same degree split (9 + 17 terms), not rounded, fit 3x worse (1.4e-2) → PySR not run |
| Feynman | original (119) | 93 | (default) exact rows, right n = right variables 114/114 → 92 | not run | not run |
| Feynman | L1 split in 2 (119) | 54 | (default) exact rows, 98/98 → 91 | not run | dev subset 22: 21 pass, same variables as snap, more terms (198 vs 142) → PySR not run |
| Feynman | L2 split in 3 (119) | 36 | (default) exact rows, 91/91 → 80 | not run | not run |
| Feynman | L3 split + distractors (119) | 52 | (default) exact rows, 98/98 → 83 | not run | not run |
| Set a | all (59 with an n) | not run on these 59 | rounds on 23 (10 exactly the true row) → 33 ✓, 10 exact at 1e-6 | (default) real-valued rows, degree-1 leakage removed → 45 ✓, 0 exact | subset 14: only 3 pass (true rows are dense, the gate removes needed terms) → PySR not run |
| Set a | q1/(1+q2) (21) | | → 6 | → 16 | |
| Set a | sqrt(q1) (19) | | → 16, 10 exact | → 19, 0 exact | |
| Set a | sqrt(q1)+q2 (19) | | → 11 | → 10 | |
| Yld2004 (excluded for now) | 1 surface | | fit 7.1e-2 | (default) fit 1.3e-2 | not run |
| **Overall** | | | **Hill 4/5, Feynman exact everywhere, set a weak on q1/(1+q2), CB2001 7x worse** | **CB2001 + set a best; never run on Hill or Feynman** | **Hill 5/5; works on Feynman (more terms); fails on set a; CB2001 3x worse** |

Notes
- Graded was never run on Hill or Feynman, so "not run" means untested, not failed.
- Gated on CB2001, Feynman and set a comes from S2-GR (log 120): Hill's gate settings
  plus a rounding step, Stage 2 only (no PySR).
- Snap on CB2001 and Yld2004 comes from log 119 (Stage 2 only). Snap on Hill and set a
  is SNAP-ONLY (log 132, through PySR). Feynman results come from the ladder
  (reports/feynman_ladder_table.md) and VARCHECK (log 130).
- Set a "exact" = fresh L2 < 1e-6. Set a PySR runs 0.25 h, Hill 1 h (ladder PySR-alone 24 h).
- One seed everywhere: differences of about ±2 equations are PySR noise.
