# Research log

Chronological record of experiments, decisions and results, kept for writing
the paper. Each entry: goal, what was done, evidence (numbers), decision, and
where the code and outputs are. Probe scripts are in `experiments/probes/`,
their saved outputs in `experiments/outputs/`, and pipeline results under
`results/` (git-ignored, regenerable).

Conventions: `n*` is the true number of groups computed from the known
formula (analysis only). `nrmse` = rmse / std(y). "Recovered" (from entry 9 on)
= relative L2 error < 1e-6 on 10,000 fresh samples over the input domain.

---

## 1. Starting point (2026-10-15)

- Adaptive encoder pipeline for rotated Hill: Stage 1 smallest encoder width
  `n`, Stage 2 sparse encoder `S`, Stage 3 PySR on `J = S z`.
- First Feynman pilot (I.6.20a, `theta = a + b`, pairwise features
  `a, b, a^2, ab, b^2, a/b, b/a`, 2,000 rows): Stage 1 `n = 1`, Stage 2
  `J1 = 2.45a + 2.52b + 2.90ab`, i.e. not `a + b`. 300-row PySR smoke run gave
  `0.085/b` (test relative L2 0.32). Docs: `FEYNMAN_PILOT.md` (v1 section).

## 2. Diagnosis of the v1 miss (2026-10-15)

- Test: best smooth 1-D fit `g(J)` (degree-12 Chebyshev) for candidate `J`s.

  | J | RMSE of best g(J) |
  |---|---|
  | a + b | 7.6e-11 |
  | a^2 + 2ab + b^2 | 2.3e-13 |
  | 0.97a + 1.03b | 2.3e-3 |
  | learned v1 J | 5.5e-3 |
  | ab | 1.3e-2 |

- Conclusion: hypothesis and architecture fine; `a+b` is exactly reachable.
  Causes: (i) Stage 1/2 thresholds (rmse 0.006/0.015) cannot separate a
  3%-wrong `J` from the right one; (ii) Stage 2 kept largest coefficients and
  never tried `{a, b}`; (iii) L1 on `S` is cancelled by MLP rescaling.
- Probe `experiments/probes/support_probe.py`: refit every 1-3 term support
  from the v1 Stage 1 checkpoint (63 refits). `{a, b}` best at val RMSE 7.5e-4,
  next pair 8.6e-3 (11x); learned weights give J = 2.58(a + b).
  Output: `experiments/outputs/support_probe_rows.json`.

## 3. Stage 1 optimization probes (2026-10-15)

- `experiments/probes/stage1_probe.py`: dense `n = 1` fit depends on the
  random start, not on normalization. Seeds 42-49 (standard and scale_only)
  reach val nrmse 0.015-0.035 (`ab`-dominated valley); seed 7 reaches 0.0023.
  8000 epochs slowly drift toward the right family (0.0093). Output:
  `experiments/outputs/stage1_normalization_seed_probe.txt`.
- `experiments/probes/stage1_lr_probe.py`: encoder learning rate scaled
  relative to the MLP.

  | encoder LR scale | val nrmse, seeds 42-46 | g(J) floor |
  |---|---|---|
  | 1 | 0.015-0.035 | ~1e-3 |
  | 10 | 0.002-0.008 | 1e-4-6e-4 |
  | 30 | 0.0008-0.0014 | 7e-6-1e-4 |

- Decision: two-timescale training (`train.encoder_learning_rate_scale`).

## 4. v2 changes and rerun of the a+b pilot (2026-10-15)

- Added (all opt-in): `adaptive.metric = "nrmse"`, `adaptive.restarts`,
  `train.encoder_learning_rate_scale`, `sparsification.support_search =
  "exhaustive"`, `masked_refit_schedule = "cosine"`; config
  `configs/adaptive_encoder_feynman_gaussian_sum_v2.toml`.
- Results (`results/feynman_i_6_20a_sum_v2/`): Stage 1 `n = 1` (restarts
  val nrmse 0.0014/0.0011/0.0017); Stage 2 `J1 = 1.86884a + 1.86906b`
  (`{a,b}` 0.0054 vs next 0.110); Stage 3 `0.39893*exp(-0.14314*J1^2)`,
  fresh-sample relative L2 3.1e-5 (right structure; float encoder
  coefficients differ by 1e-4, so not "recovered" under the 1e-6 criterion of
  entry 9). Stage 3 log: `experiments/outputs/feynman_sum_v2_stage3.log`.
- Product substitution (`theta = a*b`), same config: `J1 = 3.459ab`
  (val nrmse 0.0013, next support 0.714). Stage 3 not run.

## 5. Yield-surface safety check (repeated after every core change)

- `experiments/probes/hill_regression.py`: tiny rotated-Hill run (40 epochs)
  with original vs new code. Stage 1 checkpoint keys, weights and metrics
  identical; Stage 2 `final_sparse_S`, mask, dense S and metrics identical;
  only extra summary key `support_search`. Last verified after the log-feature
  and target-scaler changes (entry 7). Full test suite passes (78 tests at
  the time of entry 12).

## 6. Feynman data and a priori structure (2026-10-15)

- Source: PMLB metadata (SRBench copy of the AI Feynman database), 119
  problems (100 main + 19 bonus): `data/feynman_tables/pmlb_metadata/`.
  Parser `src/invariant_generator/feynman.py`; generator
  `scripts/prepare_feynman_benchmark.py` (3,000 noiseless uniform samples).
- Verification: parsed formulas reproduce PMLB's official data tables to max
  relative error <= 7e-13 on the 21 pilot problems.
- Log reducibility (rank of row-normalized gradients w.r.t. log x from the
  formula; `log_reducibility`): 9 problems have non-positive inputs; of the
  other 110, 98 have `n* < d` and 64 drop >= 2 inputs.
  Saved: `data/feynman_tables/log_reducibility.json`.

## 7. Log-feature pipeline (2026-10-15)

- Added (opt-in): `input_transform.kind = "log"` (`LogFeaturePool`),
  `model.standardize_target`, `sparsification.method = "snap"` (RREF of
  encoder rows, per-row rescale, snap to 1/D for D in [1,2,3,4,6], freeze S,
  refit MLP, smallest passing D), `symbolic.encoded_feature_transform =
  "exp"` (PySR gets monomials with exact exponents), Stage 3 expansion with
  positive symbols.
- Probe `experiments/probes/log_stage1_probe.py` (Stage 1 only): correct
  `n` on test_6 (n*=1), test_5 (2), I.40.1 (2); largest subspace angle
  3.3e-4, 4.1e-3, 9.0e-4 rad.
- Probe `experiments/probes/snap_probe.py`: all three snapped at D = 1 to the
  physical groups: `eps^2 L^2 E_n/(m Z1^2 Z2^2 q^4)`; `G m2/d^3`, `m1/m2`;
  `n_0`, `m g x/(kb T)`.

## 8. Benchmark runner and smoke test (2026-10-15)

- `src/invariant_generator/feynman_benchmark.py`,
  `scripts/run_feynman_benchmark.py`, config `configs/feynman_benchmark.toml`
  (frozen settings; PySR: + - * /, square sqrt exp log sin cos, maxsize 35,
  30 populations x 50, 10 threads, early stop at MSE < 1e-12 var(y)).
- Smoke (2 equations, 2 min PySR): I.40.1 pipeline recovered
  `n_0 exp(-g m x/(T kb))` in 26 s of PySR; PySR alone recovered it in 40 s.
  test_5: PySR alone recovered in 77 s; pipeline only approximated in 2 min
  (groups `G m2/d^3`, `m1/m2` make `m1 + m2` awkward: basis choice matters).
  Found a recovery-check false negative (`kb + 3.7e-8`), fixed. Log:
  `experiments/outputs/feynman_benchmark_smoke.log`.

## 9. 21-equation pilot (2026-10-15/16)

- Selection rule (code: `select_pilot_problems`): main-set problems with
  >= 6 inputs and bonus problems with >= 4 inputs, positive ranges -> 21.
- Run: one seed, 15 min PySR per arm, ~5 h total.
  `results/feynman_benchmark/pilot/benchmark_summary.json`.
- Recovery-check fixes after the run (no rerun needed; re-scored with
  `scripts/rescore_feynman_benchmark.py`): (a) a dataset variable `theta` was
  shadowed by the substitution placeholder; (b) fraction snapping misread
  8.37758 (= 8 pi/3) as 67/8; (c) adopted numerical recovery (rel. L2 < 1e-6
  on fresh points) as the headline; every candidate passing it was read by
  hand and is structurally correct (nearest wrong-form candidate: 6e-6). The
  rounding-based symbolic check is advisory (0 false positives, 3 false
  negatives). Prototypes: `experiments/probes/check_proto*.py`.
- Result: pipeline 12/21, PySR alone 9/21 (3 of the 12 are fallbacks to PySR
  alone where Stage 1 found no reduction). Where Stage 1 reduced (13): 9 vs 6.
  With snapped groups and n >= n*, PySR recovered 9 of 10. PySR search time
  where both recovered: 1, 2, 15, 18, 35 s (groups) vs 17, 4, 49, 189, 261 s
  (raw). Pipeline-only: II.6.15a, I.40.1, test_5, test_6 (I.40.1 and test_5
  were solved by PySR alone in the smoke run: seed variance). PySR-only:
  test_17 (Stage 1 accepted n = 2 < n* = 3). Full table and analysis:
  `FEYNMAN_BENCHMARK.md`.
- Failure modes: fixed 1% Stage 1 threshold missed 6 real reductions
  (III.9.52, I.32.17, test_1, test_9, test_18, test_19; three at
  0.0101-0.0111) and accepted 2 approximate ones (test_12, test_17); dense
  rows when snapping fails (I.9.18); single seed.

## 10. Literature positioning (2026-10-16)

- Closest work: AI Feynman (dimensional analysis); dimensionless learning
  (Bakarji 2022, Xie 2022, IT-pi 2025, Hi-pi 2025, arXiv:2411.15919) mostly
  uses units; FePySR (arXiv:2605.12704, 2026) neural features before PySR
  (must be a baseline); mechanics discovery (EUCLID 2022, neural-polynomial
  CMAME 2024, ICNN yield functions). PySR reported ~65.8% exact recovery on
  noiseless AI Feynman (arXiv:2503.19043 table). Plan and protocol:
  `PAPER_PLAN.md`.

## 11. Week-1 method revisions (2026-10-16, in progress)

- `sparsification.snap_basis = "sparsest"`: sparsest integer basis of the
  snapped row space (enumerate integer combinations, primitive vectors, greedy
  matroid selection). I.11.19 rows `(x1^1/3 y2, ...)` -> `x1 y1, x2 y2, x3 y3`.
  For test_5 it keeps `m1/m2` (sparsity alone does not prefer `G m1/d^3`).
- `adaptive.acceptance = "relative_to_reference"`: train a full-width model
  without the bottleneck; accept n when its metric is within
  `relative_factor` (default 2) of the reference (floor `relative_floor`).
  `adaptive.reference_init` seeds restart 0 from the top gradient directions
  (`encoder.init_weights`).
- Portfolio arm (`run_portfolio`): split the PySR budget between groups and
  raw inputs; choose by validation RMSE only.

## 12. Gradient-spectrum n estimate (2026-10-16, in progress)

- Probe `experiments/probes/gradient_rank_probe.py`: one full-width MLP per
  equation on log features; SVD of row-normalized d f / d log x.
- Raw-y targets (`experiments/outputs/gradient_spectrum_raw_y.txt`): largest
  gap gives n* on 9/21; count of singular values > 1e-2 gives n* on 11/21.
  The noise floor of the gradient spectrum tracks the MLP's fit (val nrmse
  2e-3 to 3e-2).
- log-y targets (`experiments/outputs/gradient_spectrum_log_y.txt`; 3
  equations skipped because y <= 0 occurs: test_3, test_9, test_19): fits
  improve (val nrmse mostly 1e-3 to 5e-3) and spectra show clean gaps; both
  the largest-gap rule and the 1e-2 cutoff give n* on 14/18. Misses: I.32.17
  and test_17 (gap rule), III.9.52 (poor fit), I.40.1, test_6 (cutoff), test_11
  and test_12 (weak directions: test_12 has singular values 1, 0.0075, 0.0016,
  i.e. nearly a one-group function on the sampled domain).
- Decision: do not tune a spectral cutoff on 18 development equations. Use
  log y in Stage 1-2 when y > 0, accept n relative to the full-width
  reference fit, initialize one restart from the top gradient directions, and
  report the spectrum as a diagnostic. Stage 3 and the PySR-alone arm keep
  fitting the original y.

## 13. Checkpoint commit (2026-10-16)

- Branch `feynman-generalization`, commit `8b9955c` (all work up to entry 12).

## 14. Stage 1-2 revisions implemented (2026-10-16)

- `data.target_transform = "log"` (supervised): Stages 1-2 train on log y
  after the split (split unchanged); `symbolic.target_transform = "exp"` maps
  back so PySR fits y; Stage 3 test errors and the PySR early-stop threshold
  use the y scale. The runner falls back to identity when some y <= 0.
  The PySR-alone arm always fits y.
- Runner: `--seed` (training seed and PySR random_state; data split fixed),
  `--portfolio-raw-share`.
- Config `configs/feynman_benchmark_v2.toml` = pilot config + log target,
  relative acceptance (factor 2, floor 1e-3), reference-initialized restart,
  sparsest basis. PySR settings identical to the pilot, so pilot PySR-alone
  results (seed 42) are reused as the baseline arm of the seed-42 dev run.
- Checks: 79 tests pass; rotated-Hill Stage 1 weights/keys and Stage 2
  outputs identical to the original code.

## 15. v2 smoke test and seed-42 development run (2026-10-16)

- Smoke (`results/feynman_benchmark/v2_smoke/`, 2 min PySR, pipeline and
  portfolio arms): I.32.17, missed by the pilot's fixed threshold, now gets
  n = 2 = n* (reference val nrmse 0.0016, gradient spectrum 1, 0.037, 0.0015;
  n = 1: 0.033 rejected, n = 2: 0.0010 accepted). test_5 groups in the
  sparsest basis: `m1/m2`, `d^3/(G m1)`. At 2 min neither reached the 1e-6
  criterion (4.7e-5, 1.1e-5). Portfolio reused Stages 1-2 as intended.
- Launched seed-42 development run (`results/feynman_benchmark/v2_dev_seed42/`,
  config `configs/feynman_benchmark_v2.toml`, 15 min PySR per arm; portfolio
  splits 7.5/7.5 min). Baseline arm seeded from the pilot (identical PySR
  settings and seed), marked `reused_from` in the summary.

## 16. Cluster tooling (2026-10-16)

- Clusters available: Vera and Arrhenius (SLURM). Added `cluster/`:
  `setup_env.sh` (uv env, Julia/PySR precompile in `.julia_depot/`, data for
  all 119 equations), `make_tasks.py` (one task per equation x seed;
  `--positive-only` gives 110 equations), `feynman_array.sbatch` (all arms per
  task, own results folder, `--numprocs` = SLURM cores), and
  `scripts/merge_feynman_benchmark.py` (merges per-task summaries; recovery per
  arm across seeds and per equation). Dry run: 119 datasets generated, 550
  tasks for 5 seeds, merge reproduces the pilot's 12 vs 9.

## 17. Venue, references and yield benchmarks (2026-10-16)

- Author's decisions: target a CS/ML venue (method-first framing; yield
  surfaces become an application section); prefer recent literature for
  positioning; cluster jobs are submitted by the author (two-factor login),
  using `cluster/`.
- References in `references/`: Cazacu & Barlat (2001) CB2001
  (`generalized_drucker.pdf`): J2^0 (Eq. 5, a1-a6), J3^0 (Eq. 4, b1-b11),
  criterion (J2^0)^3 - c (J3^0)^2 = k^2 (Eq. 8); coefficients for 6016-T4
  (c = 1.4) and 2090-T3 (a1 = 0.586, a2 = 1.05, a3 = 0.823, a4 = 0.96,
  b1 = 1.44, b2 = 0.061, b3 = -1.302, b4 = -0.281, b5 = -0.375, b10 = 0.445,
  c = 1.285; plane stress); linear-transformation variant (Eqs. 12-13).
  Barlat et al. (2005) Yld2004-18p (`...S0749641904001160...`). Cazacu,
  Plunkett & Barlat (2006) CPB06 (`...S0749641905001257...`).
- Literature check for the CS framing: LLM-SRBench (ICML 2025 Oral, 239
  problems, anti-memorization) is now a standard SR benchmark; LLM-SR and
  LaSR are current LLM-guided SR systems. Recent ML yield work: convex neural
  yield discovery (arXiv:2606.19375), "AI Meets Plasticity" survey
  (arXiv:2602.01215). Plan rewritten: `PAPER_PLAN.md`.
- Yield benchmark decision: Hill48 (exact), CB2001 2090-T3 (two encoder rows
  over an orthotropic polynomial integrity basis: a quadratic and a cubic
  invariant), Yld2004-18p (non-polynomial stress test).

## 18. Yield-surface benchmarks: criteria, data, feature map (2026-10-16)

- `src/invariant_generator/yield_criteria.py`: CB2001 (Eqs. 4, 5, 8) and
  Yld2004-18p (Eqs. 5, 14, 15; Table 2, a = 8) as equivalent stresses
  (degree-1 homogeneous, = 1 for uniaxial x tension). Presets:
  `cb2001_2090T3`, `cb2001_6016T4` (plane-stress fits; unidentified a5, a6,
  b6-b9, b11 set to 1), `yld2004_2090T3`, `yld2004_6111T4`.
- Validation (`tests/test_yield_criteria.py`): isotropic limits equal
  classical J2/J3 and Hershey to ~1e-15; all presets positive, homogeneous and
  pressure-insensitive on random 3D stresses; directional yield stresses match
  the papers' figures (2090-T3, Barlat 2005 Fig. 7: CB2001 within 0.05,
  Yld2004 within 0.02; 6016-T4, CB2001 Fig. 4: within 0.01). A transcription
  error in the 6016-T4 coefficients (a3, a4) was caught by these checks and
  fixed.
- Data: `scripts/prepare_yield_benchmark.py` -> `data/yield_benchmarks/`
  (2,000 surface points per criterion, Mandel format like rotatedhill.hdf).
- Feature map `input_transform.kind = "orthotropic_polynomial"`: 29 degree-2/3
  monomials of the orthotropic integrity basis (CB2001 Eqs. 2-3). J2^0 and
  J3^0 of CB2001 are exact linear combinations (residual ~1e-14; 9 and 20
  terms), so the exact answer is n = 2. Config `configs/yield_cb2001_2090T3.toml`;
  probe `experiments/probes/yield_stage1_probe.py` (running).
- LLM-SRBench: gated on Hugging Face (401 without accepted terms); the author
  needs to accept the terms and download it to `data/llm_srbench/`.
- Incident: the seed-42 dev run (detached process) stopped during III.9.52's
  portfolio arm, coinciding with a working-directory change of the agent's
  shell; relaunched as a tracked task, resuming from its summary.

## 19. CB2001 (2090-T3) Stage 1 result (2026-10-16)

- `experiments/probes/yield_stage1_probe.py configs/yield_cb2001_2090T3.toml`
  (output `experiments/outputs/yield_cb2001_2090T3_stage1.txt`, 694 s):
  full-width reference nrmse 0.023 (gradient spectrum 1, 0.12, 0.068, ...);
  n = 1: 0.069 (rejected), n = 2: 0.008 (accepted; threshold 0.047).
- The two learned encoder rows span the generating invariants: principal-angle
  cosines with span{J2^0, J3^0} = 0.999999 and 0.999993. The pipeline
  recovered both CB2001 generalized invariants (9 and 20 monomial terms) from
  yield-surface points alone.
- Note: the reference model fit worse than the n = 2 bottleneck, so the
  relative rule's threshold (2x reference) was loose here; the decision was
  still correct (n = 1 is 8.7x worse than n = 2).
- Next for this benchmark: Stage 2 with a degree-graded basis (one purely
  quadratic and one purely cubic row) and Stage 3 PySR for
  f = ((J2)^3 - c (J3)^2)^(1/6).

## 20. Degree-graded Stage 2 for polynomial feature maps (2026-10-16)

- `sparsification.method = "graded"` (`graded_encoder_rows`): for features
  graded by polynomial degree, find combinations of the learned rows supported
  on a single degree (left singular vectors of the off-degree block), freeze
  them, refit the MLP. Test: recovers J2^0 and J3^0 exactly from an arbitrary
  mix of the two (`tests/test_yield_criteria.py`).
- First CB2001 run: graded split residual 0.0013 (row space splits cleanly
  into one quadratic and one cubic row), but the frozen refit reached val
  nrmse 0.052 > 0.01 and Stage 2 fell back to the dense rows; PySR (15 min)
  then returned a long expression in the mixed rows that is NaN on some fresh
  directions. Cause: graded rows normalized by their largest coefficient give
  J on very different scales. Fix: rescale each graded row to unit spread of
  J on training data (row scale is free); refit epochs 2000 -> 4000. Rerun
  in progress (`results/yield_benchmarks/cb2001_pipeline_probe2.log`).
- Open consistency issue: Stage 2 acceptance uses the absolute metric
  threshold, while v2 Stage 1 uses the reference-relative rule. Left
  unchanged during the running seed-42 dev run; to align before the
  cluster run.

## 21. LLM-SRBench (LSR-Transform) integration (2026-10-16)

- Data: author obtained access (gated, manual approval) and downloaded
  nnheui/llm-srbench to `data/llm_srbench/` (228 MB). Layout: parquet tables
  (name, symbols, symbol_descs, symbol_properties, expression) and
  `lsr_bench_data.hdf5` with `lsr_transform/<name>/{train, test}` (~50k/12.5k
  rows) and `lsr_synth/<domain>/<name>/{train, test, ood_test}`; float32;
  columns [output, inputs...] in `symbols` order (verified: formula vs data
  median relative error 2e-8 to 2e-7, i.e. float32 precision; a few
  near-singular problems reach relative L2 up to 0.6 from float32 inputs).
- LSR-Synth (129 problems) not converted: ground truths contain named
  constants without values (e.g. F0, beta, omega0) and one malformed constant
  (CRK0 `..._z`), so only numeric test/OOD error can be scored there.
- `scripts/prepare_llm_srbench.py` -> `data/llm_srbench_converted/`: per
  problem 3,000 seeded rows of the official train split (X, y) and 10,000
  rows of the official test split (X_eval). 111 problems; 91 with positive
  inputs (log features apply); 67 with positive targets.
- Evaluation: candidates are scored against the ground-truth formula in
  float64 on X_eval (`eval_key` in the problem JSON), not against float32
  outputs. Problems with non-positive inputs skip the log pipeline
  (`skipped`) and count as PySR alone. Runner: `--data-dir`.
- Smoke run (2 problems, 2 min PySR) in progress: `results/llm_srbench/smoke/`.

## 22. CB2001 (2090-T3) end to end (2026-10-16)

- Rerun with unit-spread graded rows (`experiments/outputs/yield_cb2001_2090T3_stages23.txt`):
  Stage 2 graded basis accepted (off-degree residual 0.0013; val nrmse
  0.0047): J1 = quadratic invariant with 9 terms, J2 = cubic invariant with 20
  terms, i.e. the support of CB2001's J2^0 and J3^0.
- Stage 3 (PySR, 15 min, 4 threads): sqrt(J1 (cbrt(0.647 - 0.817 J2^2/J1^3)
  - 0.068)); true form sqrt(J1 cbrt(1 - c' J2^2/J1^3)) x const. Right nested
  structure (J3^2/J2^3 inside a cube root inside a square root) with one
  spurious -0.068 term. Relative L2 vs the true criterion on 5,000 fresh
  stress directions: 2.0e-4.
- Remaining error has two sources: approximate encoder coefficients (learned,
  ~1e-3) and one structural slip in PySR. Planned method step: a final joint
  refit of all constants (encoder rows and formula constants) on the training
  data once a structure is found ("constant polishing").
- Smoke result after fixing a path bug (problem names with dots, e.g.
  `II.36.38_1_0`, broke `Path.with_suffix` when locating the problem JSON, so
  scoring was skipped; regression test added): II.36.38_1_0 recovered exactly
  by both arms, PySR 1.2 s on the groups (`T f kb/mom`, `M alpha/(eps c^2)`)
  vs 33 s on raw inputs; II.6.15a_1_0 not recovered at 2 min by either
  (pipeline 6.4e-4, PySR alone 1.2e-2). `scripts/rescore_feynman_benchmark.py`
  gained `--data-dir`.

## 23. Interim: seed-42 dev run, 5 of 21 equations (2026-10-16 13:05)

- Recovered by every arm: II.36.38, I.11.19 (PySR on groups 2 s each).
  Not recovered by any arm: III.9.52 (Stage 1 n = 2 < n* = 3), II.6.15a,
  I.32.17 (Stage 1 now finds n = n* = 2, unlike the pilot, but PySR misses).
- II.6.15a: pilot pipeline recovered it; v2 finds equally valid groups in a
  different basis (`x/y`, `eps r^5/(p_d x z)`; the sparsest-basis score ties
  with the pilot's y-based group) and PySR reaches only 1.3e-5 in 15 min.
  With one seed this is not separable from PySR run-to-run variance, which
  is why the protocol needs several seeds.

## 24. Move to the cluster (2026-10-16)

- Commit `6ac3eae` on branch `feynman-generalization`, pushed to GitHub
  (origin maryamdkh/Invariant-Generator). Publisher PDFs in `references/` are
  git-ignored (kept local for copyright reasons).
- Plan: the author pulls the branch on Arrhenius, runs `cluster/setup_env.sh`
  and submits the 21-equation seed-42 dev run as a SLURM array (CPU only; no
  GPU needed: small MLPs, PySR is CPU-bound). The local dev run keeps going
  until the cluster jobs are confirmed running.
- Cluster bring-up issues and fixes: (1) an old `.venv` copied between
  machines failed with "Exec format error"; (2) PySR/Julia failed with
  `GLIBCXX_3.4.30 not found` (old /lib64/libstdc++): fixed by putting Julia's
  bundled lib directory first on LD_LIBRARY_PATH (`450dd52`); (3) first array
  (job 3921807) failed in 4 s on node n48: Arrhenius GPU nodes are aarch64
  while the login node is x86_64; scripts now keep per-architecture uv, venv
  and Julia depot (`4ef3288`) and the GPU-node environment is built inside an
  interactive GPU job.
- (4) With Julia's lib directory on LD_LIBRARY_PATH, Julia's loader failed
  with `libLLVM.so.20.1jl: cannot open` on both architectures (the file
  exists; the folder rename away from a space in the path did not help).
  Replaced by LD_PRELOAD of Julia's bundled libstdc++.so.6 only.
- Cluster dev run (job array 3927133, 21 tasks, Arrhenius GPU partition,
  account naiss2026-4-599-gpu) started successfully: tasks running Stage 1 at
  ~85 epochs/s on CPU. Local seed-42 dev run stopped (its partial results for
  6 equations remain in `results/feynman_benchmark/v2_dev_seed42/`).
- Job array 3927133 finished: 20/21 tasks COMPLETED (5-57 min each); task 10
  (feynman_test_12) OUT_OF_MEMORY after 41 min under the default memory
  limit. Rerun with --mem=64G; `#SBATCH --mem=64G` added to the array script.

## 25. Cluster dev run (v2, seed 42) results and diagnosis (2026-10-17)

- Recovered (relative L2 < 1e-6 on fresh points): pipeline 9/21, portfolio
  13/21, PySR alone 11/21 (`experiments/outputs/v2_dev_seed42_cluster_summary.json`).
  Portfolio >= PySR alone on every equation; adds I.32.17 and test_17.
- Stage 1 picks n = n* on 16/19 reducible equations (pilot: 10/19) and
  correctly finds no reduction on test_3, test_11. Misses: III.9.52, test_12,
  test_19 (n = 2 < n* = 3).
- Regressions vs the pilot where both chose the same, correct n:
  II.6.15a, test_4, test_5 (sparsest basis gave equivalent but less natural,
  sometimes inverted groups: test_5 `d^3/(G m1)`, `m1/m2` instead of
  `G m2/d^3`, `m1/m2`; test_4 `m/E_n` instead of `m/U`; II.6.15a x-based
  inverted group) and test_8 (snapping found the exact groups theta, E_n,
  m c^2, but the frozen refit reached val nrmse 0.0144 > the fixed 0.01, so
  Stage 2 fell back to dense float rows; Stage 1 fit was 0.0019).
- Decision (v3, `configs/feynman_benchmark_v3.toml`): `snap_basis = "rref"`
  (sparsest-basis hypothesis rejected: 3 regressions, no gains) and
  `snap_acceptance = "relative_to_dense"` (accept a snapped basis when its
  frozen refit is within 2x of the unsnapped rows' frozen refit, which
  isolates snapping from refit convergence). Check running locally on test_8
  and test_5 from the cluster's Stage 1 checkpoints
  (`experiments/probes/stage23_from_checkpoint.py`).
- v3 local check from the cluster Stage 1 checkpoints
  (`experiments/outputs/v3_check_test8_test5.log`): test_5 snapped to the
  natural rref groups `G m2/d^3`, `m1/m2` and was recovered in 18 s of PySR
  (rel. L2 1.8e-11; v2 failed). test_8: the relative rule accepted the exact
  groups (snapped refit 0.0196 vs unsnapped 0.0180, threshold 0.036; v2's
  fixed 0.01 rejected them); PySR reached 2.8e-5 in 15 min, not recovered
  (the pilot recovered it from the same groups in 35 s: PySR variance).

## 26. Cluster dev run v3 (seed 42) and decision to freeze (2026-10-17)

- Job array 3963382, `configs/feynman_benchmark_v3.toml`. Recovered: pipeline
  12/21, portfolio 11/21, PySR alone 13/21.
- The pipeline regained exactly the three equations targeted by the v3
  fixes (II.6.15a, test_4, test_5); test_8 still missed (PySR variance, see
  entry 25).
- PySR alone, with identical settings and seed in all three runs, recovered
  9 (pilot), 11 (v2) and 13 (v3) of the 21: multithreaded PySR is not
  reproducible run to run, so single-seed differences of +-2 equations are
  noise (e.g. test_9, test_12, test_19 flip between runs). Arms cannot be
  ranked from one seed; the protocol's 5 seeds are required.
- Decision: freeze v3 for the full runs (Feynman: 110 positive-input
  equations x 5 seeds; LLM-SRBench LSR-Transform: 111 x 5), pending a check of
  the remaining GPU-hour allocation (~0.5 GPU-h per task observed).

## 27. Full Feynman run, v3, seed 42 (2026-10-17)

- 110 positive-input AI Feynman equations, 110/110 tasks completed, ~30.5
  GPU-hours (0.28 GPU-h/task). `experiments/outputs/v3_full_seed42_summary.json`.
- Recovered: pipeline 85, portfolio 88, PySR alone 86 (dev 21: 10/14/11;
  held-out 89: 75/74/75). Pairwise vs PySR alone: pipeline +6/-7,
  portfolio +8/-6. No recovery difference beyond run-to-run noise.
- Stage 1 structure discovery: n = n* on 93 of 102 reducible equations,
  n < n* on 7, missed reduction on 2; correctly no reduction on all 8 with
  n* = d.
- Speed (73 equations recovered by both, pipeline reduced): PySR median 11 s
  on groups vs 3 s on raw inputs (mean 44 s vs 75 s; groups faster on 18/73).
  Stage 1+2 overhead median 192 s, so wall-clock favours PySR alone on these.
- Interpretation: at a 15-minute budget, PySR alone already solves ~78% of
  the AI Feynman set, mostly in seconds, so this benchmark leaves little room
  for a front end; it does not support a claim of higher recovery. The
  clearly positive result is unit-free structure discovery (n* found on 91%
  of reducible equations, exact groups). Where the method should matter:
  harder benchmarks (LLM-SRBench), noise, small budgets, and many-variable
  problems where SR's search space explodes.

## 28. Target noise for supervised benchmarks (2026-10-17)

- New opt-in `data.target_noise` (+ `target_noise_seed`, default 42): y +
  N(0, (s std(y))^2) on the train and validation rows; test rows and fresh
  recovery points stay noiseless; the draw is independent of the training
  seed. Default 0 adds an exact zero, so v3 runs are unchanged; the surface
  (Hill) path is not touched. CLI `--target-noise`, sbatch `TARGET_NOISE`.
  Test: `test_target_noise_touches_train_and_validation_only`; full suite
  passes.
- Smoke run, I.40.1 `n_0 exp(-g m x/(T kb))`, s = 0.01, v3, 2-min PySR
  budget, seed 42: Stage 1 n = 2, snapped exact groups (n_0, g m x/(T kb)),
  Stage 2 val nrmse 0.00999 (at the noise floor); PySR on the groups
  returned the exact formula (rel. L2 0). PySR alone returned
  `n_0 exp(-1.000382 g m x/(T kb))` (rel. L2 3.5e-4), not recovered under
  the 1e-6 criterion. One equation only, but this is the mechanism to test:
  exact snapped exponents absorb the noise that otherwise lands in fitted
  constants.
- Scoring note: with noise the 1e-6 criterion mostly measures whether the
  constants are exact; also report fresh-point R^2 and a symbolic check with
  constants rounded to ~3 digits (post hoc from `expanded_equation`).

## 29. Submitted: LLM-SRBench and noisy Feynman, v3, seed 42 (2026-10-17)

- LLM-SRBench LSR-Transform, 111 problems (91 positive-input), job array
  3983674, `RUN=llmsr_v3`. Conversion on the cluster matched the Mac (worst
  median formula-vs-data error 2.0e-7). Needed pandas/pyarrow, now declared
  as the `benchmarks` extra (`4b5e97d`).
- AI Feynman with 1% target noise, 110 positive-input equations, job array
  3983693, `RUN=v3_noise1pct`, `TARGET_NOISE=0.01`.
- Both at commit `4b5e97d` (code identical to `e98e031` apart from the
  dependency declaration).

## 30. Project rules file and reusable Hill check (2026-10-17)

- `CLAUDE.md` at the repo root: project goal, the rule that rotated Hill
  must stay unchanged, workflow (research log, cluster steps, seeds).
  Loaded automatically by every Claude Code session on this folder.
- `experiments/probes/hill_old_vs_new.py [OLD_REF]`: runs a tiny rotated
  Hill Stage 1 + Stage 2 on OLD_REF (git worktree) and on the working tree,
  compares data hash, Stage 1 weights/metrics and Stage 2 S/mask/metrics.
  Against `afbee09` (before target noise): IDENTICAL on all keys.
- `reports/claude_project_brief.md`: one-page summary for the author's
  claude.ai project instructions.
- Cluster status shortly after submission: both arrays running
  (LLM-SRBench throttled by the 40-task cap, noise array by the account's
  GPU run-minutes limit `AssocGrpGRESRunMinutes`).

## 31. Results: LLM-SRBench and noisy Feynman, v3, seed 42 (2026-10-17)

LLM-SRBench LSR-Transform (`results/feynman_benchmark/llmsr_v3/`):
- 91 positive-input problems (the comparison set): recovered (rel. L2 <
  1e-6) pipeline 63, portfolio 63, PySR alone 57. Pairwise vs PySR alone:
  pipeline +7/-1. Stage 1 reduced 83/91 (n = 1: 30, 2: 46, 3: 7), all 83
  snapped. On the 52 recovered by both, PySR median 11 s on groups vs 8 s
  raw (mean 33 vs 58 s); Stage 1+2 median 191 s.
- Pipeline-only: I.32.17_2_0, II.11.27_3_0, II.11.3_4_1, II.13.23_1_0,
  II.24.17_1_1, II.6.15a_1_0, III.4.33_3_0 (PySR alone near misses, rel. L2
  2e-6 to 2e-2). PySR-only: II.36.38_7_0 (d = 8, Stage 1 chose n = 1).
- First benchmark beyond Hill where the pipeline is ahead (+6 net), but one
  seed; Feynman showed +-2 run-to-run variance. Needs seeds 43-46.
- Bug: PySR alone crashed on the 20 non-positive-input problems (the run
  applied the log feature map's positivity check to the raw-input arm).
  Fixed in `run_pysr_baseline` (raw-input arm uses a neutral feature map;
  data identical on positive problems, checked). The pipeline arm is skipped
  on those 20, so the comparison set is unaffected. III.15.12_0_0: Stage 3
  overflow (inf encoded feature); PySR alone also missed it.

Noisy Feynman, 1% target noise (`results/feynman_benchmark/v3_noise1pct/`,
scored by `scripts/score_noisy_benchmark.py`, `noisy_scores.json`):

| arm | exact 1e-6 | R2 > 0.999 | symbolic (3 digits) |
|---|---|---|---|
| pipeline | 7 | 102 | 55 |
| portfolio | 17 | 108 | 72 |
| PySR alone | 26 | 106 | 70 |

- Under noise both arms mostly find the same structure with the same noisy
  constants (e.g. 0.159139 h n for h n/(2 pi)); exact 1e-6 is not meaningful.
- Stage 1 chose the same n as the noiseless run on 94/110; same snapped
  exponents on 57/102.
- Of the 21 symbolic losses vs PySR alone, 13 had the correct groups
  (same exponents as the clean run): PySR returned the group plus a tiny
  wiggle, e.g. `J1 - 0.11 sin(19.6 J1)`. Cause: PySR's model_selection
  "best" picks max score -dlog(loss)/dcomplexity among loss <= 1.5 min, and
  the first hall-of-fame entry (`J1`, complexity 1, here the truth) has
  score 0 by definition, so it can never be picked; noise gives wiggles a
  small positive score. Hits the pipeline only (raw inputs never have a
  one-term answer). Other losses: 5 different n, 3 different exponents.
- Offline re-pick (`experiments/probes/reselect_simplest.py`, same rule
  for both arms, first entry scored against the constant model var(y)):
  symbolic pipeline 55 -> 67, PySR alone 70 -> 70; R2 > 0.999 unchanged
  (102 vs 106). With the fix the arms are level within single-seed noise:
  no advantage from the pipeline under 1% noise on Feynman.
- Decision: the selection fix is a real Stage 3 improvement (to add as an
  opt-in `symbolic.model_selection` option, Hill default unchanged). Noise
  alone is not where the pipeline wins on Feynman; next evidence comes from
  LLM-SRBench seeds and the scaling experiment.
- `cluster/make_tasks.py --positive-only` now also reads `inputs_positive`
  (LLM-SRBench manifests have no input ranges).

## 32. LLM-SRBench, 5 seeds (2026-10-18)

- Seeds 43-46: job array 4018521 (364 tasks = 91 positive-input problems x
  4 seeds, arms pipeline + PySR alone, v3 config, commit `37b71cb`). All
  tasks returned results; merged with seed 42 in
  `results/feynman_benchmark/llmsr_v3/merged_summary.json`.
- Recovered (rel. L2 < 1e-6), 91 problems:

  | seed | 42 | 43 | 44 | 45 | 46 | mean +- sd |
  |---|---|---|---|---|---|---|
  | pipeline | 63 | 66 | 59 | 58 | 60 | 61.2 +- 2.9 |
  | PySR alone | 57 | 59 | 57 | 55 | 58 | 57.2 +- 1.3 |
  | difference | +6 | +7 | +2 | +3 | +2 | +4.0 |

- Pipeline ahead on all 5 seeds. Paired over the 455 problem x seed pairs:
  pipeline-only 34, PySR-only 14 (exact binomial p = 0.0055; treats pairs
  as independent, so optimistic). Per-problem recovery rate (problem as
  unit): 13 problems better, 5 worse, 73 tied; Wilcoxon p = 0.058. Mean
  recovery rate 0.673 vs 0.629. Solved on all 5 seeds: 54 vs 50; on at
  least one: 69 vs 67.
- Consistent pipeline gains: II.11.3_4_1 (5/5 vs 0/5), III.4.33_3_0 (5/5 vs
  0/5), I.24.6_0_0 (5/5 vs 2/5), I.32.17_2_0 (5/5 vs 2/5), II.24.17_1_1 (4/5
  vs 1/5), II.11.27_3_0, I.34.14_2_0 (4/5 vs 2/5).
- Consistent loss: II.36.38_7_0 (0/5 vs 5/5): y = c^2 eps (H mom - T f kb)
  /(alpha mom) has two groups, but Stage 1 accepted n = 1 at val nrmse 0.048
  on every seed (same snapped row each time): the acceptance threshold was
  too loose here; a systematic Stage 1 failure. I.32.17_4_3 (0/5 vs 2/5):
  n = 2 groups plausible, PySR cannot assemble the nested square roots from
  them.
- Stability: Stage 1 chose the same n on all 5 seeds for 81/91 problems.
- Speed (259 problem x seed pairs recovered by both, reduced): PySR median
  11 s on groups vs 7 s raw (mean 29 vs 45 s); Stage 1+2 median 194 s.
- Interpretation: on the harder LLM-SRBench problems the pipeline gives a
  consistent gain of ~4 problems (~4.4 points, 61.2 vs 57.2 of 91) over PySR
  alone at the same PySR budget, on every seed; the gain comes from a set of
  problems where PySR alone gets close but not exact. Borderline under the
  conservative per-problem test (p = 0.058), clear under the paired-trials
  test. Contrast with AI Feynman (no difference: PySR alone already solves
  ~78% in seconds).

## 33. Positioning and comparison methods for the paper (2026-10-25)

- Goal: fix the core contribution and the baselines before writing.
- Read Cranmer et al. 2020 (arXiv:2006.11287, symbolic distillation) and the
  PySR v2.7.2 docs/README. Finding: "NN with a compact latent, then SR on the
  latent" is already published (Cranmer 2020; its raw-Eureqa experiment shows
  raw SR failing on high-D), and the PySR README recommends it for high-D
  data. PySR's own tools (`select_k_features`, units, templates) select or
  constrain inputs but never combine them.
- Core contribution, as agreed with the author: (1) a latent space that is
  closed form by construction (sparse combination of a feature library), so
  only one SR step z -> y is needed; (2) learnable physical structure
  (PSD structural tensors a, A) inside the library, which makes 6D rotated
  Hill solvable for PySR; (3) automatic choice of n (weakest; Cranmer's L1
  model also finds the latent size). Differs from SINDy: the library is a
  bottleneck in front of a nonlinear regressor, not the final model.
- Reviewer risk noted: Hill is sigma:A:sigma, which is in the library, so
  CB2001/Yld2004 (answer not a single library term) must sit next to Hill.
- Comparison methods decided: A ours, B PySR alone, C distillation, D SINDy
  on the same library, E PySR on the full library, F' learned vs true A,
  I Operon +- encoder (run last) required; G `select_k_features` and H AI
  Feynman optional. Fixed A = I ablation dropped (predictable failure).
  Table in `PAPER_PLAN.md`.
- Missing and critical: B on rotated Hill (multi-seed), C everywhere,
  synthetic scaling experiment.

## 34. Experiment matrix for the paper (2026-10-25)

- Goal: one table of datasets x methods to run and analyse; in
  `PAPER_PLAN.md` ("Experiment matrix").
- Datasets agreed with the author: Hill ladder (von Mises, aligned Hill,
  rotated Hill 2D with 3 inputs, rotated Hill 3D with 6 inputs; author
  reports PySR alone recovers all but rotated 3D, results not yet in the
  repo/report), CB2001, Yld2004-18p, synthetic (a) rotated quadratic forms
  and (b) power-law groups, Feynman, LLM-SRBench, a small noise section.
- Noise kept as a short robustness section: it tests our Stage 1 threshold
  and Stage 2 snapping, and SR benchmarks report it; not a headline.
- Risk noted: rotated Hill (y = sqrt(sigma:A:sigma)) is solvable by linear
  regression of y^2 on the 21 quadratic stress monomials, so baseline D
  (SINDy) may solve it. CB2001 and synthetic (a) with nonlinear outer
  functions must carry the "needs a nonlinear step" argument.
- Run order: B on Hill ladder; A + structure recovery on Hill ladder;
  synthetic generators; distillation baseline C; D, E; Feynman 5 seeds;
  noise; Operon.

## 35. Yield datasets inventory and quadratic-fit check (2026-10-25)

- `data/vonMises25.hdf`, `data/vonMises100.hdf`: same von Mises surface at
  yield stress 25 and 100 (Mandel; sigma_eq exactly 25.000 / 100.000). Use
  one in the Hill ladder and the other as a scale check.
- `data/hill.hdf`, `data/rotatedhill.hdf`: 1000 Mandel points each; rotated
  Hill has the same tensor eigenvalues as aligned Hill (a pure rotation).
  All four files contain only points with every component >= 0 (positive
  orthant); consider regenerating on the full sphere for the final runs.
- `data/dx56d_miller.hdf` (402 pts, DX56D steel, CPFEM, Fraunhofer Fordatis
  DOI 10.24406/fordatis/225.2) and `data/single_crystal_gold_ep002.hdf`
  (294 pts, single-crystal gold CPFEM, Zenodo DOI 10.5281/zenodo.21981226,
  yield at 0.2% plastic strain): added 2026-09-19/20, see
  `EXTERNAL_DATASETS.md`. No known closed form; candidates for a realistic
  data row. DOIs not yet verified.
- Rotated Hill 2D (3 inputs) dataset no longer exists; regenerate from the
  recovered tensor (plane-stress block s11, s22, s12).
- Probe `experiments/probes/hill_quadratic_fit.py` (output
  `experiments/outputs/hill_quadratic_fit.json`): linear least squares on the
  21 quadratic stress monomials fits every file exactly (max residual
  <= 2e-13); rotated Hill uses all 21 terms, aligned Hill and von Mises 9.
- Consequence: a SINDy-style linear baseline solves rotated Hill exactly.
  Rotated Hill alone cannot show that a nonlinear step is needed; it shows
  PySR-on-raw-inputs failing and the learned tensor collapsing 21 terms into
  one invariant. The "needs more than a linear library" argument must come
  from CB2001, Yld2004 and the CPFEM data. The fitted M is the ground truth
  for structure recovery (F').

## 36. Experiment tracker (2026-10-26)

- Added `EXPERIMENTS.md`: one row per (dataset, method), IDs
  `<dataset>-<method>` (e.g. `RH3-B`), status, seeds, commit, result, log
  entry. Hill ladder split into VM25, VM100 (scale check), HILL, RH2, RH3.
  CPFEM rows (DX, AU) listed as proposed. Prerequisites P1-P8 (data
  regeneration, baselines C/D/E, synthetic generators, Operon, quota-safe job
  script, common `summary.csv` and table builder).
- Each run will live in `experiments/runs/<ID>/` (README with command and
  commit, frozen config, `summary.csv` with fixed columns).

## 37. P1: Hill ladder on the full sphere (2026-10-26)

- The original Hill-family files contain only points with every component
  >= 0 (entry 35). The author is checking with the supervisor why; until
  then they stay untouched, and all paper experiments use new files with
  points in all directions.
- `scripts/prepare_hill_ladder.py`: recovers M (sigma^T M sigma = 1, Mandel)
  from each original file by least squares on the 21 quadratic monomials
  (residual <= 2e-13), samples 1000 directions uniform on the unit sphere
  (seed 2026, as `prepare_yield_benchmark.py`) and scales them onto the
  surface. Output `data/hill_ladder_full/<name>_full.hdf` + JSON with M:
  vonMises25, vonMises100, hill, rotatedhill (mandel_3d) and rotatedhill2d
  (plane_stress_2d, [s11, s22, s12]: plane-stress section of the rotated-Hill
  tensor; the old 2D file is lost, so this is the same material, not
  necessarily the old 2D data). Max |f - 1| <= 2e-15; 98% of 6D rows and 88%
  of 2D rows have a negative entry. Same directions for all 6D files, so
  vonMises100 = 4 x vonMises25 exactly (scale check).
- Configs `configs/hill_ladder/{vm25,vm100,hill,rh2,rh3}.toml`: copies of
  `configs/adaptive_encoder_rotated_hill.toml` with only data and output
  paths changed. Smoke test (Stage 1, 300 epochs, CPU) runs on rh3 and rh2.
  On this Mac `device = "auto"` picks MPS, which lacks eigh; use CPU locally.
- No shared code changed (new script, data, configs).

## 38. P7: job script within the file quota (2026-10-26)

- Arrhenius project quota: 250,000 files (the old results directory held
  ~51,000; one LLM-SRBench task left ~100 files).
- `cluster/feynman_array.sbatch`: new `KEEP_ARTIFACTS` (default `pack`).
  After a task, its folder keeps `benchmark_summary.json` and one
  `artifacts.tar.gz` without `*.pt`, `*.pkl`, `*.bak`; `summary` keeps the
  summary only, `full` keeps everything. Tested on a copy of a real task
  folder: 2 files remain, archive has 51 entries, none of the excluded types.
  The merge script reads only `benchmark_summary.json`, so it is unaffected.
- `cluster/README.md`: quota note; only the aarch64 venv/depot are needed;
  `make_tasks.py` runs with the system `python3` on the login node.

## 39. P8: common summary format and table builder (2026-10-26)

- `src/invariant_generator/experiment_summary.py` (new module, no existing
  code changed): fixed `summary.csv` columns (as in `EXPERIMENTS.md`), a
  writer that rejects unknown columns, a reader, and a converter from
  `run_feynman_benchmark.py` output (one arm). Pipeline rows without a
  reduction report the PySR-alone result, as the merge script does; with
  target noise `recovered` is the symbolic match.
- `scripts/export_run_summary.py <run_dir> --arm ... --experiment-id ...
  --dataset ... --method ... --commit ...` writes
  `experiments/runs/<ID>/summary.csv`.
- `scripts/build_tables.py`: per-experiment recovered count per seed
  (mean +- sd) and a dataset x method table from all `summary.csv` files.
- Check on the old runs (scratch, not committed): LLM-SRBench pipeline
  [63, 66, 59, 58, 60] = 61.2 +- 2.9, PySR alone 57.2 +- 1.3, Feynman v3
  pipeline 85: identical to entries 27 and 32.
- Yield experiments (adaptive_encoder_pipeline.py) need their own converter;
  added with the yield runner.

## 40. Comparison arms C, D, E; yield runner; synthetic data (P2-P5) (2026-10-26)

- Yield runner (new): `src/invariant_generator/yield_benchmark.py`,
  `scripts/run_yield_benchmark.py`, `cluster/yield_array.sbatch` (task
  lines `<config> <seed>`, same KEEP_ARTIFACTS cleanup). One
  `benchmark_summary.json` per task in the Feynman layout, so export and
  merge scripts apply. Every arm is scored on 5000 fresh surface points
  (new directions on the true surface, scaled by k in the augmentation range)
  against the generating criterion: Hill ladder from the JSON tensor M,
  CB2001/Yld2004 from `yield_criteria.CRITERIA`; recovered = relative L2 <
  1e-6. Datasets without ground truth (DX, AU) are rejected for now.
  Truth functions reproduce every data file (max |f - 1| ~1e-15).
- Arms (opt-in, defaults unchanged): pipeline (A), baseline (B; zero
  columns dropped, so RH2 PySR sees s11, s22, s12), distillation (C),
  sparse_linear (D), library_pysr (E). The same arms exist for supervised
  benchmarks via `run_feynman_benchmark.py --arms ...`
  (`src/invariant_generator/supervised_baselines.py`; hook in
  `feynman_benchmark.run_benchmark`).
  - C (`src/invariant_generator/distillation.py`): MLP (2 x 128 ReLU) -> 8
    latent -> MLP, L1 1e-2 on latent activations, keep up to 4 components
    with std > 1% of the largest, PySR for each z_j = h_j(x) and for
    y = g(z); PySR time split over the k + 1 searches; no constant refit.
  - D: STLSQ on a degree-3 polynomial library of the raw inputs, target y^m
    (m = 1, 2, 3), (m, threshold) chosen on a 10% holdout. Stronger than
    "SINDy on our invariant library" (which, with fixed tensors, is
    isotropic); chosen because it is the honest worst case for Hill.
  - E: PySR on the pipeline's feature library without the encoder; for
    stress invariants the structural tensors are fixed to identity and
    vanishing/duplicate columns dropped, leaving I1, I2, I3, I13.
- Smoke results (1-minute PySR budgets, not results):
  - D recovers VM25, HILL, RH2, RH3 exactly (9, 9, 6, 21 active terms,
    m = 2, fresh rel. L2 ~3e-11) and fails on CB2001 (2.1e-2); on SA it
    recovers sqrt(q1) (d = 4) and fails on q1/(1 + q2) (7.6e-2).
  - B on RH2 in ~4.5 min: 4.5e-2 (not recovered). E on RH3: 8.4e-2.
  - C on RH3: all latent components shrank to std ~1e-3 (L1 scale
    collapse); composed formula 0.30. C needs a dev run (e.g. normalise the
    latent or L1 relative to decoder weight norms) before the experiment.
  - A (pipeline) on RH2 with 500/300 epochs runs end to end (path check).
  - Supervised on SB d = 4 (x1^2/x4 + x2^2 x3): E recovered; C 0.15; D 1.3e-2.
- Synthetic data (P5): `scripts/prepare_synthetic_benchmark.py` ->
  `data/synthetic/{sa,sb,sbd}` (gitignored, 37 MB; regenerate on the
  cluster). SA: 70 problems, d = 2-12, sqrt(q1) (n* = 1, SINDy control),
  q1/(1 + q2), sqrt(q1) + q2 (n* = 2). SB: 50 problems, d = 4-12, k = 1-3
  power-law groups. SBD: SB + 3 distractors. `log_reducibility` = n*.
  `configs/synthetic_sa.toml`: v3 with identity targets, product features
  (x_i, x_i x_j) and gated Stage 2 with caps up to 90 (dense rows); first
  version, needs a dev run. SB uses `configs/feynman_benchmark_v3.toml`.
- Not done: P6 (Operon). Yld2004 has no config yet (data from
  `prepare_yield_benchmark.py`). The PySR time limit overshoots (2 min
  limit took ~4.5 min), so budgets are approximate.
- Existing tests pass. No Hill-critical file changed (new modules; one new
  opt-in branch in `feynman_benchmark.py`), so the Hill old-vs-new check was
  not required.

## 41. Operon postponed; yield runs keep the author's PySR settings (2026-10-26)

- pyoperon (0.6.0-0.6.2) has wheels for x86_64 Linux, macOS arm64 and
  Windows only; none for Linux aarch64 (Arrhenius GPU nodes), not on
  conda-forge either. The macOS wheels fail to import (they link to
  libz/libxxhash in the maintainers' CI environment). Added an `operon`
  extra (`pyoperon==0.6.1`, x86_64 Linux only) so the dependency is
  recorded; the Operon arms are not written until there is an x86_64 Linux
  machine to test on. P6 and all method-I rows postponed by the author.
- `uv sync` with explicit extras removed two undeclared packages from the
  local env (huggingface-hub, truststore); no project code imports them.
- Author's workflow: PySR runs use the tuned yield configs and are stopped by
  hand (q + Enter) when the loss has converged. The yield runner no longer
  overrides the config's PySR stop condition (it used var(y) * 1e-12).
  `cluster/interactive_env.sh` sets up the environment inside an interactive
  job. For the comparison, stopping times go in each run README.

## 42. VM25-A: first paper run, von Mises 25 with our pipeline (2026-10-26)

- Run folder `experiments/runs/VM25-A/` (README, config, summary.csv).
  Arrhenius interactive node, seed 42; PySR stopped by hand after ~1 min.
- Stage 1 n = 1; Stage 2 one active term J1 = -0.1626 * I11; Stage 3
  y = -0.4256 * J1 (complexity 4, loss 2.1e-10). Learned A vs the true von
  Mises tensor: cosine 0.9999999995; eigenvalues 5e-5 (true 0) and
  0.99994-1.0 (true 1). Fresh relative L2 1.31e-5 (test 1.34e-5).
- Not "recovered" under the 1e-6 threshold, although every structural
  element is right. The error is the learned tensor's: the best constant times
  sqrt(sigma:A_learned:sigma) is off by exactly 1.30e-5, so PySR stopping
  time is irrelevant. PySR alone fits the 9 (or 21) quadratic coefficients
  directly in float64, so the strict threshold favours it on the Hill ladder.
- Decision needed (author): how to score yield recovery before more runs:
  keep 1e-6 and add a structure criterion, or add an opt-in float64 refit of
  the learned tensor at the end of Stage 2/3.
- Code: `expanded_equation` now set for the yield pipeline arm; seed found
  from the full path in `experiment_summary.benchmark_rows`.

## 43. VM25-B and VM25-D (2026-10-26)

- VM25-B (PySR alone, Arrhenius, stopped by hand after 136 s, loss 5.1e-15):
  exact von Mises form found at complexity 32-36, fresh relative L2 7.4e-8,
  recovered. Expected (ladder rung 1).
- VM25-D (sparse linear, run locally, 0.03 s): y^2 = 9 quadratic terms,
  fresh relative L2 2.9e-11, recovered.
- Von Mises so far: B and D recovered; A has the right structure but 1.3e-5
  (entry 42). Next on the cluster: VM25-E; VM25-C waits for the distillation
  dev fix.

## 44. Time to recovery for hand-stopped PySR runs (2026-10-26)

- Author's request: log when a run recovered, not only when it was stopped.
- PySR 1.5.10 writes hall_of_fame.csv only at the end of the search (checked:
  no file during a 3-min run), so polling it cannot time recovery. It does
  evaluate the early-stop condition throughout the search, so
  `invariant_generator.pysr_watch.LossWatcher` extends the config's rule: the
  first time loss < threshold, Julia touches a marker file; the stop rule
  itself (e.g. loss < 1e-17) is unchanged. Time to recovery = marker mtime -
  start of fit (includes Julia start-up, as pysr_seconds does).
- Threshold = PySR training loss equivalent to relative L2 1e-6: 1e-12 for
  relative-squared weights (yield configs), 1e-12 * mean(y^2) for MSE.
  It is the training loss, so it approximates the fresh-point criterion.
- Wired into the yield arms baseline, pipeline (time to recovery includes
  Stages 1-2) and library_pysr; new `summary.csv` column
  `time_to_recovery_s`. Test: y = 2 x0 x1 with stop rule loss < 1e-30 and a
  40 s limit: marker at 3.6 s, run returned at 43.6 s.
- Not recorded for VM25-A/B (run before this change).

## 45. VM25-E and VM25-F (2026-10-26)

- VM25-E (PySR on the fixed isotropic library I1, I2, I3, I13; stopped by
  hand after 62 s): exact von Mises form sqrt(0.0024 F2^2 - 0.0008 F1^2) at
  complexity 12 (loss 1.3e-13); selected equation fresh relative L2 1.7e-8,
  recovered. Raw components (VM25-B) needed complexity 32-36.
- VM25-F recorded from VM25-A (tensor cosine 0.9999999995).
- Timing: the author will rerun these with the time-to-recovery logging;
  until then no time comparisons.
- Von Mises row: A structure right (1.3e-5), B, D, E recovered; C waits for
  the distillation fix; I postponed.

## 46. Hill ladder: early-stopping patience 100 -> 50 (2026-10-26)

- Author's request: Stage 1/2 training waited too long before stopping.
  Patience counts evaluations, one every log_every = 50 epochs, so 100 meant
  5000 epochs without improvement; now 50 (2500 epochs; the LR plateau
  patience of 20 evaluations still halves the LR first).
- Changed only `configs/hill_ladder/*.toml`; `configs/adaptive_encoder_rotated_hill.toml`
  (the Hill reference) is unchanged. VM25-A ran with 100; the author will
  rerun it later.

## 47. VM100-A (scale check) and a fix to the time-to-recovery marker (2026-10-26)

- VM100-A (patience 50, PySR stopped by hand after 85 s): n = 1, J1 =
  -0.0400 * I11, y = J1 / -2.2928; tensor cosine 0.9999999995 (as VM25-A);
  fresh relative L2 1.35e-5 (VM25-A 1.31e-5). Scale check passed.
- Bug found: the marker fired at 19 s although the final best loss was
  2.2e-10. The Hill configs use batching = true, so the stop condition sees
  minibatch losses. Fix in `pysr_watch.LossWatcher`: a marker counts only if
  the final hall of fame (full-data losses) is below the threshold; otherwise
  `time_to_recovery` is empty and `marker_ignored_minibatch` is true. With
  batching the recorded time is the first minibatch hit, so approximate.

## 48. VM100-B (2026-10-26)

- PySR alone on von Mises 100, stopped by hand after 222 s (loss 3.9e-12):
  exact von Mises form with constants 1.7320542 (sqrt 3), 0.3333320 (1/3),
  3333.37 (10000/3); fresh relative L2 2.2e-6, so not recovered under 1e-6.
  At scale 25 (VM25-B) it reached 7e-8 in 136 s.
- Observation: three of five yield runs so far have the exact structure with
  errors between 2e-6 and 1.4e-5 (VM25-A, VM100-A, VM100-B). The 1e-6
  threshold alone hides that; a "structure recovered" column (exact form up
  to constants) would separate right-but-imprecise from wrong formulas. Kept
  as is for now (author); revisit before the tables go into the paper.

## 49. HILL-A, HILL-F; yield recovery threshold 1e-6 -> 1e-4 (2026-10-27)

- HILL-A (rerun after a lost connection; run folder
  `experiments/runs/HILL-A/`): Stage 1 n = 1 (964 s), Stage 2 one active term
  J1 = -1.58264 * I11 (694 s), Stage 3 y = -0.43579 * J1 (complexity 4,
  loss 1.6e-10, stopped by hand after 243 s). Fresh relative L2 1.14e-5
  (test 1.30e-5).
- HILL-F with the new `experiments/probes/structure_recovery.py` (output
  `experiments/outputs/structure_recovery_hill.json`): learned A vs the true
  Hill tensor cosine 0.9999999996; eigenvalues / max 2.6e-5 (true 0) and
  0.53790, 0.59765, 0.65742, 0.79295, 1 (true 0.53789, 0.59766, 0.65742,
  0.79297, 1). Error floor of c * sqrt(sigma:A_learned:sigma) on random
  directions 9.5e-6, so the 1.1e-5 is the learned tensor's float32
  precision. Same script on VM25-A reproduces cosine 0.9999999995.
- Decision (author): a PySR loss of ~1e-10 already means the equation was
  found; the PySR community usually treats loss < 1e-7 as found. With
  `inverse_target_squared` weights the loss is ~ (relative error)^2, so
  1e-7 is a relative error of ~3e-4. Yield recovery threshold set to
  relative L2 < 1e-4 (loss ~1e-8, a margin below 1e-7), applied the same to
  every method: `RECOVERY_THRESHOLD` in `yield_benchmark.py`, the
  time-to-recovery marker now fires at loss 1e-8. Equation datasets keep
  1e-6 (exponents snapped to exact rationals there). Caveat for the paper:
  loss thresholds in the PySR docs are for the plain MSE in the target's
  units, so the paper must state the criterion as a relative error.
- Re-marked: VM25-A (1.3e-5), VM100-A (1.35e-5), VM100-B (2.2e-6) now
  recovered; VM25-B/D/E unchanged (recovered). The structure-score column
  (F') stays as the second, structural criterion.

## 50. HILL-B and HILL-D (2026-10-27)

- HILL-B (PySR alone, 6 raw components; `experiments/runs/HILL-B/`):
  stopped by hand after 1116 s at loss 4.7e-5, complexity 38; the author had
  seen this plateau in earlier runs. Fresh relative L2 8.8e-3 (test 7.4e-3):
  not recovered. The equation has the Hill shape (squared stress differences
  plus squared shears); its quadratic form matches the true M within 0.1% in
  the normal block and 0.3% for s23, but s12 and s13 share one coefficient
  (truth 0.22 and 0.20 in Mandel), which is the whole error. Our pipeline
  (HILL-A) gets the exact form at complexity 4.
- First difference between A and B on the Hill ladder: on von Mises (VM25-B)
  PySR alone recovered. One seed only; more seeds needed before a claim.
- HILL-D (sparse linear, run locally, 0.03 s): exact 9-term quadratic,
  4.7e-11. As for VM25-D, expected: Hill surfaces are quadratic forms.

## 51. HILL-E (2026-10-27)

- PySR on the fixed library (identity tensors: I1, I2, I3, I13), no
  encoder; `experiments/runs/HILL-E/`. Stopped by hand after 1330 s, loss
  plateau 3.1e-3; selected y = -0.0939 F1^2/F4 + F2/2.032, fresh relative L2
  6.1e-2. Not recovered.
- Expected by construction: identity-tensor invariants are isotropic and
  cannot represent an anisotropic surface. Hill ladder so far (seed 42):
  A recovered (structure exact), B one constant short (7.4e-3), D exact
  (linear fit of a quadratic form), E impossible (6%). E vs A isolates the
  learned structural tensor (contribution 2); on isotropic VM25 E recovered.

## 52. RH2-A and RH2-F (2026-10-27)

- Rotated Hill, plane stress (s11, s22, s12), our pipeline;
  `experiments/runs/RH2-A/`. Stage 1 n = 1 (591 s), Stage 2 J1 = -1.19932 *
  I11 (694 s), Stage 3 y = J1 / -1.7472 (complexity 4, loss 1.2e-12, PySR
  reached 1e-8 after 20 s, stopped by hand at 54 s). Fresh relative L2
  1.18e-6: recovered. Time to recovery 1306 s, almost all encoder.
- RH2-F: `structure_recovery.py` now compares only the s11, s22, s12 block
  when the truth is plane stress (3x3). Cosine 0.99999999999, eigenvalues
  within 4e-6. Ten times more precise than the 6D runs (3x3 block vs 6x6).
- RH2-D (sparse linear, run locally, 0.01 s): exact 6-term quadratic,
  4.5e-11.

## 53. RH2-B (2026-10-27)

- PySR alone on rotated Hill 2D (s11, s22, s12); `experiments/runs/RH2-B/`.
  Stopped by hand after 468 s at loss 2.1e-8, complexity 32. Fresh relative
  L2 1.39e-4 (test 1.52e-4): just above the 1e-4 threshold, not recovered.
- Same failure pattern as HILL-B: right quadratic shape, but s11^2 and s22^2
  share one coefficient (truth differs by 0.12%). Borderline: under a loss
  < 1e-7 rule it would count as found; under the relative-error criterion
  fixed in entry 49 it does not. Kept as is (criterion not changed per run);
  more seeds will decide. RH2-A: 1.1e-6 at complexity 4.

## 54. RH2-E (2026-10-27)

- Fixed isotropic library, no encoder, rotated Hill 2D;
  `experiments/runs/RH2-E/`. Stopped by hand after 506 s (no improvement),
  loss plateau 2.5e-3; selected y = F4 / (F1/F3 + 1.414), fresh relative L2
  6.8e-2. Not recovered; same reason as HILL-E (isotropic features,
  anisotropic surface).
- RH2 so far (seed 42): A 1.1e-6 (complexity 4), B 1.5e-4 (borderline, one
  constant short), D exact, E 7%. Next: RH3, the core case.

## 55. RH3-A, RH3-D, RH3-F (2026-10-27)

- RH3-A (core case, rotated Hill 3D, 6 inputs; `experiments/runs/RH3-A/`):
  Stage 1 n = 1 (975 s), Stage 2 J1 = -1.57933 * I11 (694 s), Stage 3
  y = -0.43385 * J1 (complexity 4, loss 1.4e-10; PySR reached loss 1e-8
  after 20 s, stopped by hand at 68 s). Fresh relative L2 1.05e-5:
  recovered. Time to recovery 1689 s, almost all encoder.
- RH3-F: learned A vs true rotated Hill tensor cosine 0.9999999997; the
  eigenvalues equal HILL-A's (same tensor, rotated), within 2e-5 of the truth.
- RH3-D (sparse linear, local, 0.03 s): exact 21-term quadratic, 4.1e-11.
  Rotated Hill is still a quadratic form, so linear regression on the 21
  quadratic monomials solves it; the encoder's advantage over D must be shown
  on non-polynomial surfaces (CB2001, Yld2004, CPFEM) and in interpretability
  (one tensor, one invariant vs 21 coefficients).

## 56. RH3-B: PySR alone fails on rotated Hill 3D (2026-10-27)

- PySR on the 6 raw components; `experiments/runs/RH3-B/`. Stopped by hand
  after 1056 s, loss plateau 2.2e-3 (complexity 39). Selected equation
  (complexity 34): a von Mises-like form (equal-weight squared stress
  differences + squared shears / 0.182, s12 rescaled), fourth root, minus
  0.868. Fresh relative L2 6.0e-2: not recovered. No rotation cross terms.
- Confirms the author's earlier observation for this seed. Our pipeline
  (RH3-A): 1.1e-5, complexity 4, PySR at loss 1e-8 after 20 s.
- PySR alone across the ladder (seed 42): VM25 recovered; HILL 7e-3 and
  RH2 1.5e-4 (one constant short); RH3 6e-2 (wrong form). More seeds needed
  for all B runs; RH3-B seeds are the priority.

## 57. RH3-E; Hill ladder seed 42 complete (2026-10-27)

- Fixed isotropic library, no encoder, rotated Hill 3D;
  `experiments/runs/RH3-E/`. Stopped by hand after 1086 s, loss plateau
  2.8e-3. Selected y = sqrt(-0.0785 F1^2 + F2^2/4.251), a von Mises form
  (best isotropic fit); fresh relative L2 6.2e-2. Not recovered.
- Hill ladder, seed 42, all arms except C (distillation, needs a fix) and
  I (Operon, P6):

  | | VM25 | VM100 | HILL | RH2 | RH3 |
  |---|---|---|---|---|---|
  | A ours | 1.3e-5 | 1.4e-5 | 1.3e-5 | 1.1e-6 | 1.1e-5 |
  | B PySR alone | 7e-8 | 2.3e-6 | 7.4e-3 x | 1.5e-4 x | 5.8e-2 x |
  | D sparse linear | 4e-11 | - | 5e-11 | 4e-11 | 4e-11 |
  | E fixed library | 2e-8 | - | 5.8e-2 x | 6.6e-2 x | 5.7e-2 x |
  | F' tensor cosine | 0.9999999995 | 0.9999999995 | 0.9999999996 | 0.99999999999 | 0.9999999997 |

  (test relative L2; x = not recovered at 1e-4.)
- Next: more seeds (RH3-B first, then all B and A), the distillation fix
  (C), then CB2001 / Yld2004 where D is not expected to be exact.

## 58. Distillation (C) fixed: scale-invariant latent L1 (2026-10-27)

- Problem (entry 40): with L1 on z alone, the network shrank every latent
  component together and grew the decoder weights (L1 dodged), so nothing
  became sparse and PySR fitted targets of std ~1e-3.
- Fix (`src/invariant_generator/distillation.py`): penalty
  mean |z_j| * ||W_j|| (W_j = decoder first-layer weights reading z_j),
  unchanged by that rescaling (`tests/test_distillation.py`); components
  ranked by std(z_j) * ||W_j||; kept components standardised before PySR.
  Defaults l1_weight 1e-2 -> 5e-2, keep_fraction 0.01 -> 0.2.
- Probe `experiments/probes/distillation_latent_probe.py` (network only,
  ~20 s): VM25 and RH3 now have one dominant component (next 4-12% of it);
  y from the top component alone (degree-6 polynomial) ~1% off at L1 1e-2,
  5e-2 and 2e-1, i.e. the latent is a smooth warp of the yield function,
  limited by the MLP's own precision (train nrmse 2e-3).
- Local VM25 check (PySR 6 min split over 2 searches, scratch, not a
  result): one component kept; inner fit z = 0.98 - 0.0061 (s12^2 + s13^2 +
  s23^2) (loss 0.41 on the standardised latent), composed formula 0.18
  relative L2. Working as intended: the latent is not closed form, which is
  the weakness our contribution 1 addresses. On the cluster each of the two
  searches gets the author's hand-stopped budget.

## 59. VM25-C (2026-10-27)

- Distillation on von Mises 25; `experiments/runs/VM25-C/`. One latent kept.
  Inner PySR: z7 = 1.709 - 0.002056 [(1/2) sum of squared stress
  differences] - 0.006208 shear^2 (ratio 3.02 vs 3: the von Mises invariant).
  Outer: a cubic in z7. Composed fresh relative L2 3.9e-2: not recovered.
- The error is the chain: latent only approximately affine in sigma_eq^2
  (inner loss 0.024), outer approximates the inverse. Supports
  contribution 1 (closed-form latent, one SR step). A final refit of the
  composed constants would likely help C; not added (not in Cranmer et al.).

## 60. Analysis log for the paper (2026-10-27)

- Author's request: keep the interpretation given for every experiment, not
  only the numbers, for writing the paper. New `experiments/ANALYSIS.md`,
  backfilled for VM25-A..RH3-E and VM25-C, plus cross-cutting notes
  (recovery criterion, error floor of A, why D solves the Hill ladder).
  Rule added to `CLAUDE.md` and `EXPERIMENTS.md`: update it after every run.

## 61. HILL-C (2026-10-27)

- Distillation on aligned Hill; `experiments/runs/HILL-C/`. One latent kept.
  Inner: z7 = 3.311 - sqrt(Hill quadratic) with s13/s23 sharing a constant
  and other coefficients 5-20% off (complexity at the maxsize 40 cap); outer
  linear y = 1.102 - 0.338 z7. Composed fresh relative L2 1.38e-2: not
  recovered. Error is the inner 6-input search, as for PySR alone (HILL-B).
  Interpretation in `experiments/ANALYSIS.md`.

## 62. RH2-C (2026-10-27)

- Distillation on rotated Hill 2D; `experiments/runs/RH2-C/`. One latent.
  Inner: the rotated Hill quadratic, coefficients 0.6-2.7% off; outer
  sqrt(z0 + 2.123) - 0.315. Composed fresh relative L2 1.15e-2: not
  recovered, worse than PySR alone (RH2-B, 1.5e-4). Analysis in
  `experiments/ANALYSIS.md`.

## 63. RH3-C; distillation on the Hill ladder done (2026-10-27)

- Distillation on rotated Hill 3D; `experiments/runs/RH3-C/`. One latent
  (network nrmse 2.2e-3). Inner PySR on 6 inputs, at the maxsize 40 cap:
  near-isotropic Hill-like form, no rotation cross terms. Composed fresh
  relative L2 5.7e-2 (test 5.4e-2): not recovered, same level as B and E.
- C across the ladder (seed 42): VM25 3.9e-2, HILL 1.4e-2, RH2 1.1e-2,
  RH3 5.4e-2; never recovered. Hill ladder seed 42 now complete for A-F
  (I postponed). Analysis in `experiments/ANALYSIS.md`.

## 64. RH3-B-max first attempt died; opt-in PySR heap limit (2026-10-27)

- RH3-B-max (maxsize 150) stopped without saving (no hall_of_fame.csv; a
  Julia "Allocations ... GC" report at the end): most likely out of memory.
  PySR's automatic heap hint was 48 GB per process (from the node's total
  memory, not the SLURM job's), with 16 processes and maxsize 150.
- New opt-in `[symbolic].heap_size_hint_gb` (default None = PySR's own
  hint, so all existing configs unchanged): passed as
  heap_size_hint_in_bytes. `configs/hill_ladder/rh3_maxsize150.toml` sets
  6 GB; rerun with --numprocs 8 and srun --mem=128G. Benchmark TOML writer
  skips the key when None. hill_old_vs_new vs ad2c574: IDENTICAL; tests pass.

## 65. RH3-B-max: a larger maxsize does not rescue PySR alone (2026-10-28)

- PySR alone on rotated Hill 3D with maxsize 150 (heap 6 GB/process, 8
  processes, srun --mem=128G); `experiments/runs/RH3-B-max/`. Stopped by
  hand after 5502 s. Hall of fame never beyond complexity 80 (exact form
  ~143); best loss 7.8e-4 (complexity 80); selected complexity 42 (loss
  9.3e-4), fresh relative L2 3.3e-2, test 3.4e-2. Not recovered.
- vs RH3-B (maxsize 40, 1056 s): loss 2.2e-3 -> 7.8e-4, error 5.8e-2 ->
  3.4e-2. The cap is not what blocks PySR; the claim "PySR alone fails on
  rotated Hill 3D" survives the obvious reviewer objection. Analysis in
  `experiments/ANALYSIS.md`.

## 66. CB2001 paper config; sparse linear exact on CB2001; inverse-power bug (2026-10-28)

- `configs/cb/cb2001_2090T3.toml`: encoder/training from
  configs/yield_cb2001_2090T3.toml (entry 22: n = 2, rows span J2^0, J3^0),
  [symbolic] = the author's Hill-ladder PySR settings + cube/cbrt (needed
  by the CB2001 form; constraints and nesting limits as for square/sqrt).
  Same config for all CB arms. E on CB = PySR on the 29 orthotropic
  invariant monomials, no encoder.
- D gained `--sparse-max-power` (default 3: Hill-ladder results unchanged,
  RH3-D rechecked: identical 4.07e-11); library degree max(3, m).
- Bug: `_inverse_power` used sqrt for every even m (m = 4, 6 inverted
  wrongly); fixed. m <= 3 unaffected (all earlier D runs, Feynman D arm).
- CB-D (local): m = 6, 138 terms, test 1.6e-9: recovered. CB2001 is a
  degree-6 polynomial. Entry 40's "D fails on CB2001" is withdrawn; the
  accuracy argument against D moves to Yld2004 and CPFEM (ANALYSIS.md).

## 67. CB-A and CB-F (2026-10-28)

- CB-A (`experiments/runs/CB-A/`): Stage 1 n = 2 (n = 1 rejected, 7.0e-2);
  Stage 2 graded rows: 9 quadratic and 20 cubic terms. PySR stopped by hand
  after 434 s (loss ~4e-8). Exact CB2001 form at complexity 13 (loss
  8.3e-8, fresh 3.3e-4); selected complexity 22 (fresh 2.9e-4, test
  1.8e-4). Not recovered at 1e-4.
- `experiments/probes/score_hall_of_fame.py`: every hall-of-fame equation
  scored on fresh points (`experiments/outputs/cb2001_hall_of_fame_scores.json`);
  none below 2.9e-4.
- CB-F with `experiments/probes/cb_structure_recovery.py`
  (`experiments/outputs/structure_recovery_cb2001.json`): J1 = J2^0 (cosine
  0.99999993, coefficient error 3.7e-4), J2 = J3^0 (0.999994, 3.4e-3). The
  learned J3^0 coefficients set the 3e-4 floor.
- Data note: the CB2001 file is labelled mandel_3d but y = criterion(stored
  columns) to 6e-16 (no sqrt 2 on shears); the probe uses the columns as
  stored. Scoring in yield_benchmark is consistent (load_truth applies the
  criterion to the same columns).
- benchmark_summary.json restored with CB-D after the rsync overwrote it.

## 68. Yield recovery threshold 1e-4 -> 10^-3.5 (~3.2e-4, loss ~1e-7) (2026-10-28)

- Author's decision after CB-A: main threshold = relative L2 < 10^-3.5
  (~3.2e-4) on fresh points, i.e. PySR loss ~1e-7 under
  inverse_target_squared weights, the loss usually taken to mean "found".
  Same for every method; equation datasets keep 1e-6.
  `RECOVERY_THRESHOLD = 10**-3.5` in `yield_benchmark.py` (the
  time-to-recovery marker now fires at loss 1e-7).
- Checked before switching: of 21 seed-42 yield results only CB-A (2.9e-4)
  and RH2-B (1.4e-4) change (both become recovered). All RH3 results are
  >= 100x above either threshold; the core claim is unaffected.
- Re-marked CB-A and RH2-B (summary.csv, README notes), EXPERIMENTS.md,
  PAPER_PLAN, HANDOFF, results tables; ANALYSIS.md has the criterion
  history and a sensitivity table (1e-6, 1e-5, 1e-4, 3.2e-4) for the
  paper's appendix.
- Local benchmark_summary.json for vm25, hill, rh2, rh3 regained their
  sparse_linear entries (overwritten by later rsyncs; identical values).

## 69. CB-B (2026-10-28)

- PySR alone on CB2001 (6 raw components); `experiments/runs/CB-B/`.
  Stopped by hand after 697 s, loss plateau 3.6e-4 (complexity 39).
  Selected (complexity 27): sqrt((s11 - (s22+s33)/2)^2 + 4.675 shear^2 +
  (s22 - s33)^2), a quadratic surface without the cubic J3^0. Fresh
  relative L2 2.4e-2: not recovered. CB-A found the exact form at
  complexity 13. CB-D entry restored in benchmark_summary.json after rsync.

## 70. CB-C (2026-10-28)

- Distillation on CB2001; `experiments/runs/CB-C/`. One latent kept (next
  2%); network nrmse 2.8e-3. Inner PySR (at the maxsize cap): quadratic
  Hill-like form divided by (shear^2)^(1/9), no cubic term; outer
  cbrt((0.127 z - 1.089)^6 - 0.325). Composed fresh 4.1e-2, test 3.9e-2: not
  recovered, worse than PySR alone (CB-B 2.4e-2). Distillation kept one
  latent where CB2001 needs two; Stage 1 of our pipeline chooses n = 2.
  CB-D entry restored after rsync.

## 71. CB-E; CB2001 seed 42 complete (2026-10-28)

- PySR on the 29 orthotropic monomials, no encoder; `experiments/runs/CB-E/`.
  Stopped by hand after 1962 s, plateau 3.9e-4. Selected (complexity 24): sqrt
  of a quadratic in F1-F9; cubic monomials never used. Fresh 2.4e-2, test
  2.6e-2: not recovered.
- CB2001, seed 42: A recovered (exact form, 2.9e-4), B 2.4e-2, C 3.9e-2,
  D exact (1.6e-9), E 2.6e-2; F' cosines 0.99999993 / 0.999994. The library
  contains everything CB2001 needs, so E vs A isolates the compression to
  n = 2. CB-I (Operon) postponed with P6. CB-D entry restored after rsync.

## 72. Yld2004 prepared; sparse linear exact because a = 8 is an integer (2026-10-28)

- `configs/yld/yld2004_2090T3.toml`: same as the CB2001 paper config
  except data/output paths (orthotropic degree-2/3 features, graded Stage 2,
  author's PySR settings + cube/cbrt). Local smoke run (300 epochs, PySR
  2 min, scratch): runs end to end (n = 1, 2.9e-2; too short to judge).
- YLD-D (local, `--sparse-max-power 8`): m = 8, degree-8 library (3003
  terms), 363 active terms, fresh 9.0e-7, test 2.6e-7: recovered.
  With a = 8, sum_ij (S'_i - S''_j)^8 = sum_k C(8,k)(-1)^k tr(X'^(8-k))
  tr(X''^k), a polynomial in sigma of degree 8.
- Consequence: all analytic surfaces in the paper are polynomials; D is
  exact on all of them (9, 21, 138, 363 terms). The accuracy argument
  against D needs non-polynomial data (non-integer exponent or CPFEM).
  Decision pending (author): how to run YLD-A and whether to add a
  non-polynomial surface. Analysis in `experiments/ANALYSIS.md`.

## 73. YLD-A: stress test, best quadratic approximation (2026-10-28)

- `experiments/runs/YLD-A/`: Stage 1 reference (29 features, no bottleneck)
  test nrmse 5.8e-2; n = 1 accepted (9.7e-2 < 2 x reference); Stage 2 kept
  all 29 terms; Stage 3 sqrt(J1)/1.643 (PySR stopped at loss 6.4e-4, 317 s).
  Fresh 2.94e-2, test 2.88e-2: not recovered.
- `experiments/probes/yld_polynomial_floor.py`
  (`experiments/outputs/yld_polynomial_floor.json`): best y^m on all
  degree-m monomials: 2 -> 2.91e-2, 3 -> 1.56e-1, 4 -> 1.58e-2,
  6 -> 8.3e-3, 8 -> 4.1e-11. YLD-A = the best quadratic approximation; the
  answer (degree 8) lies outside the degree-2/3 library.
- Paper: Yld2004 is a limitation/stress test; a library of invariants of
  learned linear transforms of the deviator would be the extension.
  YLD-D entry restored after rsync.

## 74. YLD-B: PySR alone stops at the best quadratic (2026-10-29)

- Arrhenius GPU queue did not start jobs for hours (project FairShare 0.34
  after ~300 GPU h in 30 days; maintenance reservation 2026-11-03 08:00 to
  11-06 12:00). YLD-B needs no GPU, so it ran on the Mac (8 processes,
  same search settings) in a detached `screen` session. A first attempt was
  killed after 7 min when its terminal closed; deleted and rerun.
- `experiments/runs/YLD-B/`: stopped by hand after 1450 s at loss 8.3e-4
  (complexity 38). Selected complexity 27:
  sqrt((s11 - 0.505(s22+s33))^2 + (s22-s33)^2 + 4.153(s12^2+s23^2+s13^2)).
  Fresh 3.4e-2, test 3.4e-2: not recovered.
- Best loss 8.3e-4 ~ 2.9e-2 relative = the best quadratic approximation
  (2.91e-2), the same plateau as YLD-A (2.94e-2). Yld2004 a = 8 is out of
  reach for both PySR alone and our degree-2/3 library; only D (degree 8,
  363 terms) is exact.

## 75. YLD-C: distillation loses the accurate network in the symbolic step (2026-10-29)

- Run on the Mac (8 processes, `screen` session `yldc`), both PySR searches
  stopped by hand; `experiments/runs/YLD-C/`.
- Network train nrmse 2.5e-3 (44 s); one latent kept (z7). Latent equation:
  (1.406 - (s11-s22)^2 - (s33-0.592(s11+s22))^2 - 4.662(s12^2+s13^2+s23^2))
  / (s11^2+s13^2+s23^2)^(1/9); outer y = 1.104 - 0.3325 z7 - 0.0032 z7^2.
  Fresh 4.8e-2, test 4.4e-2: not recovered, worse than YLD-B (3.4e-2) and
  YLD-A (2.9e-2).
- Yld2004 seed 42 so far: A 2.9e-2, B 3.4e-2, C 4.8e-2 (all x), D exact
  (363 terms). E optional.

## 76. YLD-E: fixed library without encoder, same quadratic plateau; Yld2004 seed 42 done (2026-10-29)

- Run on the Mac (8 processes, `screen` session `ylde`), stopped by hand
  after 1305 s at loss 8.1e-4; `experiments/runs/YLD-E/`.
- Selected (complexity 24): sqrt((F1+F4+F6-F3-F5)/0.874 - F2 + (F7+F8+F9)/0.244),
  quadratic monomials only. Fresh 3.4e-2, test 3.2e-2: not recovered.
- Yld2004 seed 42 complete: A 2.9e-2, B 3.4e-2, C 4.8e-2, E 3.4e-2 (all x,
  all at the best quadratic approximation 2.91e-2 except C), D exact
  (degree 8, 363 terms).

## 77. SA dev runs: graded Stage 2, absolute n acceptance; rows span the true forms but mix (2026-10-30)

- Goal: `configs/synthetic_sa.toml` had never been run. Author decided SA comes
  before Feynman and LLM-SRBench. Dev runs on the Mac (seed 42, 8 processes,
  10-min PySR limit, overshoots to ~14 min), `results/synthetic/sa_dev*`.
  These are config tests, not results.
- Dev 1 (gated Stage 2), d = 6: Stage 1 good, Stage 2 removes true terms
  (val nrmse 3e-3 -> 0.16, 0.29). A 4.2e-2, 1.0e-1, 6.3e-3.
- Dev 2: graded Stage 2 (as CB2001), operators square, cube, sqrt, cbrt, silu.
  Needed `PairwiseFeaturePool.terms` (`input_features.py`, read only by graded;
  `hill_old_vs_new.py HEAD` IDENTICAL). A 2.4e-5, 1.9e-3, 4.8e-3 (n = 1 on
  sqrt(q1) + q2: "2 x reference" too loose, reference 7.5e-3 is weaker than the
  true bottleneck 3e-3).
- Dev 3: absolute acceptance, nrmse < 5e-3. Tuned on sa_d06_{00,05,09}: these
  three are not independent evidence. Correct n on all problems run.
- Fresh relative L2:

  | problem | A | B | D |
  |---|---|---|---|
  | d6 sqrt(q1) | 2.4e-5 | - | 1.7e-11 |
  | d6 q1/(1+q2) | 1.9e-3 | 1.2e-1 | 7.5e-2 |
  | d6 sqrt(q1)+q2 | 5.9e-4 | 7.2e-2 | 9.9e-3 |
  | d12 sqrt(q1) | 3.1e-5 | - | - |
  | d12 q1/(1+q2) | 5.3e-3 | 1.4e-1 | 4.2e-2 (test; fresh NaN) |
  | d12 sqrt(q1)+q2 | 1.2e-4 | - | - |

- `experiments/probes/sa_row_mixing.py` (`experiments/outputs/sa_row_mixing*.json`):
  on every n = 2 problem the row space equals span{q1, q2} (smallest principal
  cosine >= 0.99993), but the individual rows are mixtures (row-form cosines
  e.g. 0.96/0.68 and 0.46/0.07). Any basis of the span fits y equally, so PySR
  gets mixed J and returns long outer formulas. This, not the encoder accuracy,
  is what blocks recovery of q1/(1 + q2).
- To fix before the full run: D's fresh NaN on d12 q1/(1+q2) (root of a
  negative value in the scoring); recovery threshold of the equation runner is
  1e-6, yield uses 3.2e-4 (author to decide; stored errors can be rescored).

## 78. SA-A: ours on the 70 Synthetic SA problems, seed 42

- Goal: first full-benchmark arm for SA. Job `4669470`, commit `44f44db`, 15-minute
  PySR limit, `KEEP_ARTIFACTS=full`. Details: `experiments/runs/SA-A/`.
- Scoring: `experiments/probes/sa_a_score.py`, `experiments/outputs/sa_a_score.csv`.
  Threshold 3.2e-4 (yield) is provisional for SA; the runner's own 1e-6 flag is false
  on every problem.
- n chosen on 52/70, correct on all 52. Under 3.2e-4: 36/70 (sqrt(q1) 14/21,
  q1/(1+q2) 13/28, sqrt(q1)+q2 9/21). Symbolic check passes on none.
- By d, under 3.2e-4: d2 0, d3 2, d4 6, d6 5, d8 8, d10 7, d12 8 (of 10 each).
- 18 without n: 7 correct (d = 2, true n = 2), 11 false rejections just above 5e-3.
  The threshold was tuned on 3 d = 6 problems; it is not changed after seeing this run.
- 4 tasks lost their summary (sa_d06_04, sa_d06_05, sa_d10_06, sa_d12_04), killed by
  OUT_OF_MEMORY at 20-22 min (`sacct`, 64 GB limit) after PySR finished, so during
  scoring; which SymPy step is not identified. Rescored offline; the rescoring
  reproduces a stored value (sa_d12_03).
- Stage 3 took 18.5 min median with a 15-minute PySR limit (max 19.2), scoring included.
- Decision: keep the run as is; next SA-B. Problems without n report PySR alone from SA-B.

## 79. SA-B: PySR alone on the 70 Synthetic SA problems, seed 42

- Goal: first comparison on SA. Commit `a930e16`, same PySR config and limit as SA-A, no
  failed tasks. `experiments/runs/SA-B/`, `experiments/probes/sa_b_compare.py`.
- Under 3.2e-4: PySR alone 7/70, ours 36/70. Ours better on 52/52 paired problems, median
  605x (sqrt(q1) 2103x, q1/(1+q2) 564x, sqrt(q1)+q2 223x).
- PySR alone median by d: 1.7e-3, 1.7e-2, 2.6e-2, 5.9e-2, 8.1e-2, 1.1e-1, 1.1e-1.
- All 7 PySR-alone successes are among the 18 where ours chose no n; with PySR alone as
  fallback ours reaches 43/70.
- Correction to entry 78: the symbolic check fails even on PySR-alone formulas with error
  2e-8 (floats do not cancel), so it says little on SA.
- Caveat: maxsize 35 cannot hold the expanded form from d = 4. Larger-maxsize check needed.
- Decision: next SA-D (sparse linear), the strongest competitor; fix its fresh-NaN first.

## 80. SA-D: sparse linear on the 70 Synthetic SA problems, seed 42

- Goal: test the strongest competitor. Mac, commit `478d0f3`, `experiments/runs/SA-D/`,
  `experiments/probes/sa_d_compare.py`. Fit median 0.02 s; total about 10 min, mostly SymPy scoring.
- Under 3.2e-4: sparse linear 21/70 (all 21 sqrt(q1), exact, symbolic true), ours 36/70,
  PySR alone 7/70. Non-polynomial forms: sparse linear 0/49, ours 22/49, ours better on
  38/38 paired (q1/(1+q2) 235x, sqrt(q1)+q2 38x). sqrt(q1): sparse linear better on 14/14.
- NaN: the sqrt argument goes negative at some fresh points. 6 problems rescored in the
  probe with the clipping of the test score; no shared code changed, so no Hill check needed.
- Where ours has no n (18): sparse linear under on 7, sparse linear or PySR alone on 8.
- Caveat: forms chosen partly outside the library; SINDy-PI not tested.
- Decision: next SA-E (PySR on the fixed library), then SA-C, then the maxsize check.

## 81. SA-E: PySR on the fixed term list on the 70 Synthetic SA problems, seed 42

- Goal: separate the encoder from the terms. Same PySR config and limit as SA-A, no failed
  tasks. Branch head `9030a1b` at submission (commit not recorded on the cluster).
  `experiments/runs/SA-E/`, `experiments/probes/sa_e_compare.py`.
- Under 3.2e-4: fixed terms 8/70, ours 36/70, sparse linear 21/70, PySR alone 7/70. Ours better
  on 52/52 paired, median 453x (sqrt(q1) 1493x, q1/(1+q2) 454x, sqrt(q1)+q2 154x).
- Fixed-terms median by d: 2.9e-4, 1.2e-2, 2.2e-2, 3.8e-2, 6.7e-2, 8.5e-2, 1.1e-1. Under by d:
  5, 3, 0, 0, 0, 0, 0. All 8 are among the 18 where ours chose no n.
- Against PySR alone: better on 55/70, a small gain. With fixed terms as fallback ours
  reaches 44/70; 10 of the 18 no-n problems are under with at least one other method.
- The rsync first landed in `~/results` (run from the home folder); copied to the repo. The
  home copy was left in place.
- Caveat: maxsize 35 cannot hold a weighted sum of all terms from about d = 4.
- Decision: next SA-C (distillation), then the maxsize check.

## 82. SA-C: distillation on the 70 Synthetic SA problems, seed 42

- Goal: compare with the closest prior method. Same PySR config, 15-minute limit split over the
  searches, no failed tasks. Branch head `1e8ef7c` at submission (commit not recorded on the
  cluster). `experiments/runs/SA-C/`, `experiments/probes/sa_c_compare.py`.
- Under 3.2e-4: distillation 0/70 (best 1.5e-3), ours 36/70, sparse linear 21/70, fixed terms
  8/70, PySR alone 7/70. Ours better on 49/49 paired, median 603x.
- Median by d: 6.9e-3, 2.9e-2, 4.3e-2, 6.3e-2, 8.2e-2, 1.1e-1, 1.1e-1. Network NRMSE stays at
  1e-3 to 5e-3 and is lowest at d = 12, so the loss is in the symbolic step.
- Against PySR alone: better on 21/66, mostly q1/(1+q2) (16/26).
- Kept hidden variables equal the true n on 30/70; the count depends on our keep rule.
- 4 NaN fresh scores (negative sqrt argument) not rescored: test errors 9.1e-3 to 1.5e-1.
- Caveat: maxsize 35 and a split time limit bind the hidden-variable searches; network
  settings were not tuned on SA.
- Decision: next the larger-maxsize check, then the structure check (SA-F).

## 83. New story; FEY-B prepared with the PySR-paper budget (2026-11-17)

- Story (author): PySR on a redundant input space. The encoder picks the few
  useful linear combinations of the input features and hands them to PySR.
  Feynman test: (1) PySR alone on the original inputs = baseline; (2) expand
  the inputs with redundancy (e.g. x = w + z, plus distractors) and show PySR
  alone fails; (3) ours on the expanded inputs recovers the baseline. The old
  log-feature Feynman pipeline is not used for this.
- The 2026-11-16 rotated-CB2001 / `relative_to_best` work is set aside in
  `archive/2026-11-16_rotated_cb2001/` (untracked, not part of the paper).
- Checked the PySR paper (Cranmer 2023, arXiv 2305.01582): no Feynman results;
  Feynman is only criticized (constants given). Its EmpiricalBench (9 laws,
  5 trials) gives each method 8 cores and up to 1 h, scores the Pareto front
  by eye; Algorithm 1 defaults 40 populations x 1000. No operator or maxsize
  values are given.
- New config `configs/feynman_pysr_paper.toml` = v3 with numprocs 8,
  populations 40, population_size 1000, timeout 1 h; everything else as v3.
  Config only, no shared code changed.
- FEY-B: PySR alone, all 119 equations (no positive-only filter, since the
  new pipeline does not use log features), seed 42, this config. Reference:
  v3 budget (15 min, 30 x 50) solved 86/110 on seed 42 (entry 27).

## 84. FEY-B: PySR alone on original Feynman, PySR-paper budget, 93/119 (2026-11-17)

- Job `5395431`, commit `bf38ba6`, `configs/feynman_pysr_paper.toml` (8 cores,
  1 h, 40 x 1000), seed 42, all 119 equations. 118 done; `feynman_test_9`
  (task 119) was held by the array throttle and is still to come.
  Results: `results/feynman_benchmark/feyb_paper/seed42/`.
- Recovered (relative L2 < 1e-6 on fresh points): **92/118 (78.0%)**.
  Symbolic check passes on 70 (exact on 30); no equation is symbolic-only.
- Time: median 86 s overall, 48.7 s among recovered; 54 recovered in < 60 s;
  26 searches ran the full hour (all 26 failures).
- Against the 15-min v3 budget on seed 42 (entry 27), same 109 positive-input
  equations: 87 now vs 86 then. Gained 7, lost 6 (I_15_3x, I_16_6, I_34_14,
  I_37_4, I_6_2, test_18): single-seed PySR noise; 4x the time and 27x the
  population do not move the baseline. The 9 non-positive-input equations
  (new here): 5 recovered.
- Failed (26): III_10_19, III_4_32, III_4_33, III_9_52, II_35_21, II_6_15a,
  I_15_3t, I_15_3x, I_16_6, I_26_2, I_30_5, I_32_17, I_34_14, I_37_4,
  I_41_16, I_6_2, I_9_18, test_10, 11, 13, 14, 16, 18, 2, 3, 8.
- test_9: stuck in the cluster queue (Priority); cancelled there and run on
  the Mac (same config, seed 42, 8 threads): recovered (fresh 1.0e-10,
  symbolic true), 1648 s.
- Decision: baseline for the redundancy experiment = **93/119 (78.2%)**.

## 85. Redundant Feynman datasets L1, L2, L3 (2026-11-17)

- Goal: input spaces where only linear combinations of the inputs matter,
  for the new story (entry 83). `scripts/prepare_redundant_feynman.py`
  -> `data/feynman_redundant/{L1,L2,L3}/` (gitignored; regenerate in
  seconds from `data/feynman`; on the Mac from `data/feynman_all`, which
  matches `data/feynman` on all 21 shared files).
- Construction: the 3000 original rows (X, y) of each equation are reused
  unchanged, so y and the split equal FEY-B's. Each x in [lo, hi]:
  L1 x = w + z (z ~ U[lo, hi], w = x - z), 2d inputs (2-18);
  L2 x = u1 + u2 + u3 (two parts U[lo, hi]), 3d inputs (3-27);
  L3 = L1 plus d distractors (copies of the w or z distribution of each
  input, not in y), 3d inputs (3-27). Columns shuffled, named u1..uD;
  true sums in JSON `mapping`, distractors in `distractors`. Seed 2026 + index.
- Scoring unchanged: JSON formula = original with x replaced by its sum;
  10,000 fresh rows `X_eval` (x uniform on its original range, then split)
  via the existing `eval_key`. `inputs_positive = false`, so the symbolic
  check uses no positivity assumptions; the headline is numerical.
- Checks: y reproduced from the expanded formula on every equation and
  level (worst 2.3e-15); truth finite on all fresh rows. Smoke test PySR
  alone on L1 feynman_I_29_4 (omega/c), 1-min limit: runs and scores
  (not recovered, 0.40; a 1-min smoke, not a result).
- No shared code changed (new script only).
- Next: FEY-L1-B (PySR alone on L1, FEY-B settings).

## 86. FEY-L1-B: PySR alone on Feynman L1 (x = w + z), 54/119 (2026-11-18)

- Job `5420110`, commit `ef54f8b`, same settings as FEY-B
  (`configs/feynman_pysr_paper.toml`, 8 cores, 1 h, 40 x 1000), seed 42,
  119/119 done. Results `results/feynman_benchmark/fey_l1_b/seed42/`.
- Recovered (relative L2 < 1e-6 on fresh points): **54/119 (45%)** vs
  FEY-B 93/119 (78%). All 54 were also recovered in FEY-B; none gained,
  39 lost. Symbolic check passes on 41.
- Drop grows with the number of original inputs d (FEY-B -> L1):
  d=2 13->12, d=3 32->21, d=4 24->15, d=5 15->5, d>=6 8->0.
- Time: 65 of 119 searches run the full hour (FEY-B: 26). On the 54 kept,
  median time 38 s -> 484 s (~13x).
- Lost 39: median fresh error 5.6e-2; 9 are near misses (< 1e-3).
- Single seed, but 39 lost vs 0 gained is far beyond the +-2 noise.
- Decision: the redundancy hurts PySR as the story needs. Next: ours on L1
  (FEY-L1-A), which needs a pipeline config with a linear encoder on raw
  inputs (no log features).

## 87. FEY-L1-A dev: linear encoder on raw inputs, 3 L1 equations (2026-11-18)

- Config `configs/feynman_redundant_linear.toml` = `feynman_pysr_paper.toml`
  with only the feature map changed: `input_transform` pairwise without
  products or ratios (= raw inputs, J = sum a_i u_i) and
  `encoded_feature_transform = "identity"`. Stages 1-2 still on log y. No
  code change: the pipeline already supported it.
- Dev on the Mac, seed 42, arm pipeline, 10-min PySR limit (dev only), three
  equations PySR alone lost on L1 (FEY-L1-B). Console
  `experiments/outputs/fey_l1_a_dev_console.txt`, results
  `results/feynman_benchmark/fey_l1_a_dev/`.

  | equation | d | n chosen | rows | recovered (fresh rel. L2) | PySR s |
  |---|---|---|---|---|---|
  | II_11_20 Ef n p^2/(3 kb T) | 5 | 5 | all 5 exact sums w + z | yes (2.1e-8, symbolic) | 176 |
  | I_11_19 x1 y1 + x2 y2 + x3 y3 | 6 | 6 | all 6 exact sums | yes (8.0e-10, symbolic) | 276 |
  | I_40_1 n0 exp(-m g x/(kb T)) | 6 | 7 | 5 exact sums; x split into u8 and u12 | no (0.12), hit the 10-min limit | 608 |

- I_40_1: n = 6 not accepted (val nrmse 0.086, reference x 2 not met), n = 7
  at 0.042. PySR did use J1 + J6 = x, but returned kb T/(m g x) inside a
  wrong outer function within 10 min. One extra row is harmless for the span
  but lengthens the search.
- Stage 1 + 2 took 4-6 min per equation.
- Decision: run FEY-L1-A on all 119 with the full FEY-L1-B budget (1 h).

## 88. FEY-L1-A: ours on Feynman L1 (x = w + z), 75/119 (2026-11-20)

- Job `5431719`, commit `3c00369`, `configs/feynman_redundant_linear.toml`
  (linear encoder on raw inputs; PySR budget = FEY-B / FEY-L1-B: 8 cores,
  1 h, 40 x 1000), seed 42, 119/119 done (one stuck throttle, reset with
  `scontrol update ... ArrayTaskThrottle=40`). Results
  `results/feynman_benchmark/fey_l1_a/seed42/`.
- Scoring probe `experiments/probes/fey_redundant_score.py`; console
  `experiments/outputs/fey_l1_a_score_console.txt`, per-equation table
  `experiments/outputs/fey_l1_a_scores.json`, Stage 1 reference fits
  `experiments/outputs/fey_l1_a_stage1_reference.json`.
- Recovered (fresh relative L2 < 1e-6): **75/119 (63%)** vs PySR alone on
  the same inputs (FEY-L1-B) 54/119 and on the original inputs (FEY-B)
  93/119. Vs FEY-L1-B: 26 gained, 5 lost. Vs FEY-B: 5 recovered only by
  ours, 23 only by FEY-B.
- By d (FEY-B / FEY-L1-B / ours): d=1 1/1/1, d=2 13/12/12, d=3 32/21/30,
  d=4 24/15/22, d=5 15/5/8, d>=6 8/0/2.
- Encoder rows vs the true sums: 88 equations have every row exactly one
  true sum (`pure`), 26 have rows in the span of the sums but mixing
  variables (`span`), 5 other. n = d on 85, n < d on 33, n > d on 1.
- **When n = d (85 eqs): 69 recovered** (all pure rows). The 16 failures
  with correct rows are PySR budget: 15 of 16 hit the 1 h cap and 11 are near
  misses < 1e-3 (II_11_28 1.5e-6, II_24_17 1.6e-6, I_40_1 2e-5).
- **When n < d (33 eqs): 5 recovered.** Stage 1 accepted a too-small n:
  the accepted val nrmse is within relative_factor 2 of the dense
  reference. In 9 of them the reference itself fits poorly (threshold
  0.25-1.8, e.g. III_15_12 ref test nrmse 0.78, so n = 1 passes); in the
  rest n = d - 1 is within 2x of a good reference (e.g. II_11_3 n=4
  0.0148). All 5 lost vs FEY-L1-B are in this group.
- Time: median Stage 1+2 284 s, median PySR 253 s; 45 searches hit the cap.
- Decision: the encoder closes most of the gap (54 -> 75 of 93). The main
  remaining loss is Stage 1 under-selecting n, not row quality. A stricter
  acceptance (opt-in; Hill defaults unchanged) is the candidate fix, to be
  decided by the author before L2/L3.

## 89. FEY-L1-S1: Stage 1 sweep to fix n selection, plan and pre-registration (2026-11-20)

- Problem (entry 88): Stage 1 picks n < d on 33/119 L1 equations (5
  recovered). Two causes: (A) the factor-2 margin of `relative_to_reference`
  is too loose, so n = d - 1 passes when the reference fits well (24 eqs,
  e.g. II_11_3 n=4 at 1.9x the reference); (B) the reference itself fits
  poorly on log y (9 eqs, e.g. III_15_12, y = 2U(1 - cos kd) -> 0), so 2x a
  bad fit accepts almost any n.
- History: the factor 2 was an untuned default chosen when the fixed 1%
  threshold failed on the 21-equation pilot (entries 9, 11, 14).
- Experiment FEY-L1-S1 (no PySR, no shared-code change): for every L1
  equation and both Stage 1 targets (log y and y), train the reference and
  every n = 1 .. inputs-1 (3 restarts each) without stopping at the first
  accepted n; keep per-n train/val nrmse and every restart.
  Probe `experiments/probes/stage1_sweep.py`; cluster
  `cluster/stage1_sweep_array.sbatch`; Mac `experiments/probes/run_stage1_sweep_local.sh`.
  Output `results/feynman_benchmark/fey_l1_s1/seed42/<eq>/stage1_sweep.json`.
  Smoke on the Mac (III_12_43, d=2): 215 s per target; old rule n=2 under
  both targets; the y target's reference fits better than log y's
  (val nrmse 0.0029 vs 0.0047).
- Pre-registered rules, to be chosen offline from the sweep:
  - (B) target: use the target (log y or y) whose reference has the lower
    val nrmse. No tuned number.
  - (A) knee: accept the smallest n that passes the old threshold and whose
    val nrmse is <= r x that of n + 1 (adding a row no longer helps).
    r chosen on the dev set only, the 21 pilot equations (III_9_52,
    II_36_38, II_6_15a, I_11_19, I_32_17, I_40_1, I_9_18, test_1, test_11,
    test_12, test_16, test_17, test_18, test_19, test_3, test_4, test_5,
    test_6, test_7, test_8, test_9), from candidates {1.1, 1.25, 1.5, 2} and
    the restart-to-restart spread at the selected n; then frozen.
  - Score: share of equations with n = d (old rule vs A, B, A+B) on the 98
    held-out L1 equations. Then implement the frozen rule as opt-in config
    (Hill defaults unchanged, `hill_old_vs_new.py` must print IDENTICAL),
    rerun FEY-L1-A, and run L2/L3 with the rule untouched (held out).
- Update: sweep capped at n <= min(inputs - 1, d + 2) (diagnostic only; no
  candidate rule needs more, and the rules never see d): 683 instead of 805
  n values per target over the 119 equations, largest n 11. True n* for
  scoring will be computed from each formula (rank of its input gradients),
  since n* < d for some equations (e.g. I_8_14, distance: d = 4, n* = 2).
  Run on Arrhenius (array of 119, `-c 2`).
- Run moved to the Mac (Arrhenius queue too slow; no PySR, so no
  hardware-fairness issue): `caffeinate -i bash experiments/probes/run_stage1_sweep_local.sh`,
  8 equations at a time, CPU, started 2026-11-21 09:39; expected 4-6 h
  (~4,300 trainings, ~21 s each on one core). Logs
  `experiments/outputs/fey_l1_s1_logs/`, runner output
  `experiments/outputs/fey_l1_s1_runner.txt`. Runner fixed first (BSD xargs
  -I command-length limit; equation id now passed as an argument).
- Correction: the Arrhenius login node uses `.venv-aarch64`, not
  `.venv-x86_64`; `cluster/make_tasks.py` needs only `python3`.

## 90. FEY-L1-S1 results: knee rule r = 1.25 plus target choice, held-out n = n* 82 -> 88 of 98 (2026-11-21)

- Run (entry 89): finished on the Mac 2026-11-21 13:55, 119/119 equations,
  no failures (~4 h 15 min, 8 at a time, CPU). Log y impossible on 20
  equations (y <= 0), so those have only the y target.
- Analysis: `experiments/probes/fey_l1_s1_analysis.py`; console
  `experiments/outputs/fey_l1_s1_analysis_console.txt`; per-equation
  `experiments/outputs/fey_l1_s1_analysis.json`. Old rule recomputed from
  the sweep matches the pipeline's recorded choice on 119/119.
- True n* (rank of the formula's input gradients at 400 rows): n* < d on
  10 equations (III_9_52 6->5, II_2_42 5->4, I_29_16 4->3, I_6_2b 3->2,
  I_8_14 4->2, I_9_18 9->6, test_2 6->5, test_3 4->3, test_4 5->4,
  test_5 4->3). These are scored against n*, not d.
- Dev (21 pilot equations), n = n*: old rule 8/21 (12 under, 1 over).
  Knee A(r), default target: r = 1.1: 13, 1.25: 15, 1.5: 14, 2: 12.
  With target choice B: 12, 16, 15, 13. Chosen r = 1.25 (best on dev for
  both). Step ratios val(n)/val(n+1) on dev: steps below n* median 1.54
  (5% 0.94); steps at or above n* median 0.96 (95% 1.27). Restart spread at
  n* (second-best / best val) median 1.09, 90% 1.18. So r = 1.25 sits just
  above the noise of an unneeded row. The two distributions overlap, so no
  r separates them perfectly.
- Held out (98 equations, rule frozen), n = n*:
  old 82 (15 under, 1 over); A(1.25) 86 (7 under, 5 over);
  A(1.25)+B 88 (5 under, 5 over). n = d: old 78, A+B 85.
  B alone does not change the old rule (82): the target choice only
  matters together with the knee.
  A+B vs old: 10 fixed (III_15_12 1->3, I_30_3 1->3, test_2 3->5,
  II_11_27 2->4, II_11_3, II_21_32, I_41_16, I_50_26, test_13, test_15
  each +1); 4 newly one too many (II_34_29a, I_16_6, I_48_2 3->4,
  I_6_2b 2->3).
  Other r on held out (for the record, not used to choose): A+B r = 1.5 gives
  90, r = 1.1 gives 85, r = 2 gives 88.
- Remaining held-out misses: 4 with a bad reference that no threshold can
  fix (III_19_51 ref val 0.16, III_8_54 0.56, test_14 0.28, test_20 0.13),
  1 still one short (I_15_3t), 1 old-rule overshoot kept (I_25_13), 4 new
  overshoots.
- Decision: freeze A(1.25) + B as the Stage 1 rule for Feynman
  (opt-in). One seed: the +6 is above the +-2 PySR noise only in Stage 1
  terms. The recovery effect needs the FEY-L1-A rerun. Overshoot (n = n* + 1) is expected
  to cost less than undershoot: an extra row can be snapped or ignored by
  PySR, a missing one makes recovery impossible. The rerun checks this.
- Next: implement as opt-in config (new acceptance option and a
  target-choice switch; Hill defaults unchanged, `hill_old_vs_new.py`
  IDENTICAL), then rerun FEY-L1-A with it. The knee needs n + 1 trained,
  so it costs one extra n per equation.

## 91. Stage 1 rule implemented (opt-in) and FEY-L1-A2 prepared (2026-11-21)

- Code (shared, opt-in, defaults reproduce the old behaviour):
  - `adaptive.knee_ratio` (default 0 = off), in `adaptive.run_adaptive_sweep`:
    a passing n is accepted only when its val metric is <= knee_ratio x
    val(n + 1); the last swept n needs no n + 1; requires patience = 0.
    With stop_on_first_success the sweep stops right after n + 1.
  - `adaptive.target_choice` (default "fixed"), in
    `feynman_benchmark.choose_stage1_target`, called from `run_pipeline`:
    "reference" trains the reference on log y and on y and keeps the lower
    val metric; the y candidate lives under `<eq>_y`; the choice is saved to
    `stage1_target_choice.json` and reported as `stage1_target_choice` in
    the benchmark row. `run_adaptive_sweep` takes an optional precomputed
    `reference`, so the chosen reference is not retrained.
- Checks: `hill_old_vs_new.py 142549f` prints IDENTICAL; full pytest passes
  (3 new knee tests in `tests/test_adaptive.py`).
- Config `configs/feynman_redundant_linear_knee.toml` = 
  `feynman_redundant_linear.toml` + `knee_ratio = 1.25`,
  `target_choice = "reference"`.
- Real-pipeline check of Stage 1 with that config
  (`experiments/probes/stage1_rule_check.py`, outputs
  `experiments/outputs/stage1_rule_check_<eq>.txt`): target and n match
  the offline FEY-L1-S1 prediction on all 4 tested equations: I_8_14
  (y, n = 2), III_15_12 (y, n = 3, old rule 1), II_11_3 (log, n = 5, old
  4), I_48_2 (y, n = 4, a predicted overshoot; n* = 3). Stage 1 took
  155-273 s on one core.
- Next: FEY-L1-A2 on Arrhenius, same command as FEY-L1-A with
  `CONFIG=configs/feynman_redundant_linear_knee.toml RUN=fey_l1_a2`
  (same PySR budget, 8 cores, 1 h, 2 h wall).

## 92. FEY-L1-A2: ours with the S1 Stage 1 rule, 91/118 (A 75, FEY-B 92 on the same 118) (2026-11-24)

- Job `5603017` (Arrhenius), commit `8439328`,
  `configs/feynman_redundant_linear_knee.toml` (knee 1.25 + target choice),
  same PySR budget as FEY-L1-A / FEY-B (8 cores, 1 h, 40 x 1000), seed 42.
  118/119 done, no errors; task 119 (test_9) still pending in the queue
  (Priority). The FEY-L1-A run missed test_9 too. Results rsynced to
  `results/feynman_benchmark/fey_l1_a2/seed42/`. (The first rsync was run
  from the home folder and landed in `~/results/...`; moved into the repo.)
- Scoring: `fey_redundant_score.py --run fey_l1_a2` ->
  `experiments/outputs/fey_l1_a2_score_console.txt`, `fey_l1_a2_scores.json`;
  comparison with FEY-L1-A on the same 118 ->
  `experiments/outputs/fey_l1_a2_vs_a_console.txt`.
- Recovered on the same 118 equations: **A2 91**, A 75, PySR alone on the
  redundant inputs (FEY-L1-B) 54, PySR alone on the original inputs (FEY-B)
  92. Held out (98, not used to choose r): A2 81, A 71, FEY-B 81. Dev (20):
  A2 10, A 4, FEY-B 11. Vs FEY-L1-B: 38 gained, 1 lost (test_7).
  By d (FEY-B / L1-B / A2): 2: 13/12/12, 3: 32/21/33, 4: 24/15/26,
  5: 15/5/12, >=6: 8/0/7.
- A2 vs A: 17 gained, 1 lost (I_29_16). Where n changed (23 equations):
  recovered 1 -> 11. n unchanged, target switched to y (35): 24 -> 27.
  n and target unchanged (60): 50 -> 53. That +3 (III_10_19, I_40_1, I_9_18)
  is run-to-run noise (PySR multithreading, Stage 1 retrained on other
  hardware); read the +16 net as about +10 from n, a few from the target,
  a few noise.
- n vs n*: A 92 n = n*, 25 under, 1 over; A2 110 n = n*, 6 under, 2 over.
  Under-selected n is never recovered (A 0/25, A2 0/6); n = n* recovers
  89/110. A2's n equals the offline S1 prediction on 109/118 (Mac vs
  cluster retraining; differences are +-1 near the r boundary).
- 27 failures: 4 bad reference (III_19_51, III_8_54, test_20, test_7 n
  far below n*), 2 other under-selections (test_12, test_19), 21 with
  n = n* where PySR hit the 1 h cap (13 near misses < 1e-3). Rows: 101
  pure, 14 span, 3 other.
- Decision: the S1 rule is the Feynman Stage 1 setting from now on (L2/L3
  held out with it unchanged). Pending: test_9; more seeds before claiming
  the exact margin.

## 93. Two FEY-L1-A2 failures checked; recovery-report bug fixed; A2 = 92/118 (2026-11-24)

- II_11_28 (A2 not recovered, FEY-B recovered) was a bug: SymPy raised
  RecursionError inside `recovery_report` (simplify of a deep exp nest), and
  `original_input_evaluation` then dropped the whole report, including the
  numerical score. Rescored offline with the fix: fresh relative L2
  2.7e-7 < 1e-6, so **numerically recovered** (symbolic None, same as FEY-B
  on this equation: L2 8.2e-7, symbolic None). A2 = **92/118** (FEY-B 92 on
  the same 118). PySR found an exp-series approximation of
  n a / (1 - n a / 3) + 1, not the closed form; both arms pass only the
  numerical criterion here.
- Fix (`adaptive_symbolic.recovery_report`): the symbolic checks are in a
  try/except; on failure symbolic fields are None and `symbolic_error` is
  recorded, the numerical result is kept. Evaluation only; pytest passes,
  `hill_old_vs_new.py 81824dd` IDENTICAL.
- Same bug in older runs (`recovery_error` in the row): llmsr_v3 seed44
  lsrt_I.48.2_1_0, llmsr_v3 seed46 lsrt_II.13.23_1_0, sa_C seed42
  sa_d03_02. Not rescored yet.
- I_29_16 (fresh L2 NaN) is not a bug: rows are exactly x1, x2 and
  theta1 - theta2 (n = n* = 3), PySR's best formula is wrong (test L2 4.6e-3)
  and takes sqrt of a negative number on some fresh points.

## 94. Poor-reference equations: diagnosis and fix options (2026-11-24)

- Question: III_19_51, III_8_54, test_20 and test_7 are recovered by FEY-B but
  not by A2, with Stage 1 n far below n*. Can Stage 1 be fixed without
  using the original variables?
- Probe `experiments/probes/reference_fix_probe.py` (reference only, no
  sweep, no PySR); output `experiments/outputs/reference_fix_probe.txt`.
  Reference val nrmse:
  - log(-y) for y < 0 everywhere (4 L1 equations: III_19_51, III_21_20,
    test_3, test_9). III_19_51: y 0.162 -> log(-y) 0.013 (0.004 with a
    bigger MLP). test_9: y 0.078 -> 0.009. III_21_20 0.008 -> 0.012 and
    test_3 0.006 -> 0.007 (both already fit well).
  - Bigger reference ([128,128,128], 20000 epochs, early-stopping patience
    200): test_20 log 0.125 -> 0.127 (no help; train 0.093, so not
    overfitting); III_8_54 y 0.56 -> 0.28 (still poor; sin^2 over ~4
    periods); test_7 0.006 -> 0.002.
- Diagnosis per equation:
  - III_19_51 (and test_9): y negative everywhere, so log y was impossible and y
    spans 3 decades. Fix: fit log|y| when y has one sign.
  - III_8_54: highly oscillatory target; the MLP surrogate cannot fit it.
    Limit of an MLP-based Stage 1.
  - test_7: not a reference problem (reference 0.006). The alpha c^2/d^2
    term is small next to 8 pi G rho / 3, so n = 3 already fits to 0.005;
    gradient spectrum 1, 0.20, 0.08, then 0.006. Weak variables below the
    surrogate's precision. PySR alone on the raw inputs (L1-B) recovers it.
  - test_20: log y underfit (train 0.09) by both MLP sizes; cause unknown.
    The reference gradient spectrum still shows ~6-7 directions (n* = 7)
    while Stage 1 picks 2.
- Rejected: a floor n >= rank of the reference gradient spectrum when the
  reference is poor (val > 0.05). On 12 such equations the spectrum is
  flat when the fit is poor (rank = all inputs for III_15_12, I_30_3, which
  A2 already gets right at n = n* = 3), so the floor would break them.
- Proposal: opt-in sign-aware log target as a third candidate of
  target_choice ("log|y|" when y < 0 everywhere; PySR in Stage 3 still
  fits y). It only changes equations with y < 0 everywhere (for y > 0,
  log|y| = log y), so rerunning those 4 equations is equivalent to rerunning
  all 119. Expected to fix III_19_51 and maybe test_9.

## 95. log(-y) Stage 1 target implemented (opt-in); FEY-L1-A3 prepared (2026-11-24)

- Code (opt-in; existing values unchanged):
  - `data.target_transform = "neglog"`: log(-y), needs y < 0 everywhere.
  - `symbolic.target_transform = "negexp"`: -exp(t), its inverse, so Stage 3
    PySR still fits y.
  - `adaptive.target_choice = "reference_signed"`: as "reference"; in
    addition, when y < 0 everywhere (problem_config fell back to y), the
    candidates are log(-y) (under `<eq>_neglog`) and y.
  - Test `test_neglog_target_round_trips_through_stage3`. Full pytest passes;
    `hill_old_vs_new.py ba5c3cf` IDENTICAL.
- Config `configs/feynman_redundant_linear_knee_signed.toml` =
  `feynman_redundant_linear_knee.toml` with `target_choice =
  "reference_signed"`. It only differs from A2 on equations with y < 0
  everywhere: 4 in L1.
- Stage 1 check with that config (`stage1_rule_check.py`, outputs
  `experiments/outputs/stage1_rule_check_signed_<eq>.txt`):
  - III_19_51: log(-y) chosen (ref val 0.013 vs y 0.162), **n = 5 = n***
    (A2: 2).
  - test_9: log(-y) chosen (0.009 vs 0.078), **n = 5 = n*** (S1 rule on y: 3).
  - III_21_20 (0.012 vs 0.008) and test_3 (0.007 vs 0.006): y kept, n
    unchanged (4, 3).
- Next: FEY-L1-A3 = the 4 equations with y < 0 everywhere on Arrhenius
  (`cluster/tasks_l1_neg.txt`), same PySR budget. Scoring: A3 for these 4,
  A2 for the other 115 (identical config there).

## 96. FEY-L1-A3: log(-y) fixes Stage 1 on III_19_51 and test_9; L1 total 92/119 (2026-11-25)

- Job on Arrhenius (4 tasks, `cluster/tasks_l1_neg.txt`), commit `567b458`,
  `configs/feynman_redundant_linear_knee_signed.toml`, same PySR budget.
  A2's pending test_9 task (5603017_119) was cancelled; A3 replaces it.
  Results `results/feynman_benchmark/fey_l1_a3/seed42/`; scores
  `experiments/outputs/fey_l1_a3_scores.json`; combined A2 + A3 table
  `experiments/outputs/fey_l1_a23_scores.json`, console
  `experiments/outputs/fey_l1_a23_console.txt` (II_11_28 counted as
  recovered, entry 93).
- The 4 equations:
  - III_19_51: log(-y), n = 5 = n*, pure rows (A2: n = 2). PySR found
    the right structure, but with a spurious constant inside one variable
    (J5 + 7.1e-6) and a fitted 1/8; fresh L2 1.06e-6, just above the
    1e-6 criterion: **not recovered**, near miss. PySR stopped after 67 s on
    the stop condition (train nrmse < 1e-6), which is looser than the
    fresh-sample criterion.
  - test_9: log(-y), n = 5 = n*, pure rows; PySR hit the 1 h cap, L2 3.5e-3.
    Not recovered.
  - III_21_20 (y kept, recovered) and test_3 (y kept, near miss 1.9e-5):
    as in A2.
- L1, all 119: **ours (A2/A3) 92**, FEY-B 93, FEY-L1-A 75, FEY-L1-B 54.
  Held out (98): ours 82, FEY-B 81, A 71, L1-B 52. n = n* on 112/119
  (5 under, 2 over).
- Vs FEY-B: both 83; only FEY-B 10; only ours 9. Of the 10 only-FEY-B:
  5 Stage 1 under-selections (III_8_54 oscillatory target the MLP cannot fit,
  test_20 log y underfit, test_7 weak variables, test_12 and test_19 one
  short) and 5 with n = n* where PySR missed (III_19_51 1.06e-6 near
  miss, test_9, II_24_17 and I_44_4 at the 1 h cap, I_29_16 wrong formula).
- Decision: the log(-y) candidate stays (it fixes Stage 1 where it applies
  and changes nothing else); no recovery gain on this seed. The Stage 1
  rule for L2/L3 is `feynman_redundant_linear_knee_signed.toml`, frozen.

## 97. FEY-L2/L3 held out: plan (2026-11-25)

- Levels (data/feynman_redundant, gitignored, 119 equations each, up to 27
  inputs): L2 splits each variable in three (x = u1 + u2 + u3); L3 is L1
  plus d distractor inputs that do not enter y.
- Pipeline frozen: `configs/feynman_redundant_linear_knee_signed.toml`
  (knee 1.25, target choice with log(-y)); nothing tuned on L2/L3.
  Baselines: PySR alone on the same inputs, `configs/feynman_pysr_paper.toml`
  (same budget as FEY-B / FEY-L1-B).
- Order (one at a time): FEY-L2-B, FEY-L2-A, FEY-L3-B, FEY-L3-A. Task lists
  `cluster/tasks_l2.txt`, `cluster/tasks_l3.txt` (119 each, seed 42).
  Data reach Arrhenius by rsync from the Mac (gitignored).

## 98. IJCAI-27 paper skeleton (2026-11-30)

- Goal: start writing the paper for IJCAI-27 (main track, anonymous; 7
  content pages + 2 for references/ethics; line numbers on; abstract <= 200
  words; named.bst citations, no natbib; captions below figures and tables).
- Done: `paper/ijcai27/` with `main.tex` (sections, page budget, writing
  notes and `\todo{}` placeholders; `\finalfalse`/`\finaltrue` switch for
  submission vs camera-ready), `references.bib` (13 starter entries, to be
  verified), unmodified copies of the official `ijcai27.sty` and `named.bst`
  (official kit in `paper/FormattingGuidelines-IJCAI-27/`).
- Not compiled yet: no LaTeX on the Mac (compile on Overleaf or install
  a TeX distribution). Static checks passed (braces, environments,
  citation keys, labels).

## 99. Vera (C3SE) as a second cluster: container setup for the file quota (2026-12-02)

- Goal: run experiments on Vera too. Access: departmental project
  `C3SE2026-1-12` (CSE, Centre Local, ends 2027-01-01; 911,895 h used of
  430,000, so jobs run at low priority). Home quota 30 GiB / 60,000 files,
  28,859 already used.
- Problem: a normal setup does not fit. Mac counts: venv 38,682 files,
  Julia depot 24,944 (~63,600 together, above the whole quota).
- Done: `cluster/vera/invariant-generator.def` (Apptainer image: Python
  3.12 venv with the uv.lock versions of the symbolic + benchmarks extras,
  CPU build of the same torch 2.12.0, Julia + SymbolicRegression.jl
  precompiled for generic/skylake-avx512/icelake/znver3) = 1 file.
  `cluster/vera/python` runs it with the checkout's `src/` on PYTHONPATH and
  Julia's writable depot in node-local `$TMPDIR`. The three array scripts
  take `PYTHON=cluster/vera/python`; their default (Arrhenius venv) is
  unchanged. Steps in `cluster/vera/README.md`. No shared Python code changed,
  so the Hill check does not apply.
- Not yet tested on Vera (image not built). Caveat: CPU torch instead of
  CUDA torch; Vera results are not bit-identical to Arrhenius (different
  CPUs anyway).
- Next: build the image, smoke test, then run the next queued experiment
  (FEY-L2-B) there if the queue is fast.
- Arrhenius status (2026-12-02): FEY-L2-B = job 5734158 (tasks 1-105 done,
  106-119 pending with JobArrayTaskLimit and nothing running: stuck throttle
  as in entry 88, reset with `scontrol update JobId=5734158
  ArrayTaskThrottle=40`); FEY-L2-A = job 5734166 (1-98 done, 99-119 pending,
  Priority). Results `results/feynman_benchmark/fey_l2_{a,b}/seed42/`.
- Vera plan: FEY-L3-B next (independent of the L2 jobs), then FEY-L3-A.
- Vera setup working (2026-12-02): image built on vera1 (870 MB, 1 file;
  fixes on the way: build scratch out of the shared /tmp, Julia pinned to
  1.11.9 as on the Mac (unpinned juliapkg took 1.13.4 and the install
  failed), `--writable-tmpfs` for juliapkg's lock file). Smoke test on a
  compute node: imports 13 s, PySR found x0/x1 in 20 s with no recompiling.
- FEY-L3-B submitted on Vera: job 10854486, commit 1b2f270, same settings as
  FEY-B / L1-B / L2-B (`configs/feynman_pysr_paper.toml`, 8 cores, 1 h PySR,
  2 h wall, seed 42, 119 tasks, %40). First 40 tasks started at once.
  Results `results/feynman_benchmark/fey_l3_b/seed42/` on Vera. Caveat:
  different cluster from the other B runs (x86_64, CPU torch).

## 100. FEY-L3-B: PySR alone on Feynman L3 (L1 + d distractors), 51/115 (2026-12-03)

- Job 10854486 on Vera (C3SE2026-1-12), commit `1b2f270`, same settings as
  FEY-B / L1-B (`configs/feynman_pysr_paper.toml`, 8 cores, 1 h PySR, seed
  42). 115/119 completed. Results rsynced to
  `results/feynman_benchmark/fey_l3_b/seed42/`.
- 4 tasks FAILED with exit 134 after 22-38 min: II_11_27 (task 18), I_30_5
  (74), I_32_17 (75), test_16 (107). Log: `GC error (probable corruption)`,
  then `!!! ERROR in jl_ -- ABORTING !!!`, inside SymbolicRegression's
  threaded constant optimization. Not memory (MaxRSS ~2.2 GB of 94.8 GB),
  not one bad node (3 different nodes), not the equations (all 4 ran fine in
  L1-B on Arrhenius): a random Julia GC crash. Rerun of these 4 with the
  same settings (`--array=18,74,75,107`); if they crash again, count as not
  recovered and consider multiprocessing for Vera (opt-in).
- Scoring probe `experiments/probes/fey_baseline_score.py` (new, read-only);
  output `experiments/outputs/fey_l3_b_score.txt`.
- Recovered: **51/115** (51/119 with the 4 missing as not recovered). On the
  same 115: L1-B 53, FEY-B 92. Vs L1-B: 9 gained, 11 lost. Vs FEY-B: 1 gained
  (I_37_4), 42 lost. The 4 missing: L1-B recovered 1 of them, FEY-B 1.
- By d (L3-B / L1-B / FEY-B): d=1 1/1/1, d=2 12/12/13, d=3 20/21/32,
  d=4 14/14/23, d=5 4/5/15, d>=6 0/0/8.
- Time: 64/115 full hour (L1-B 62, FEY-B 23 on the same); median 494 s on
  the 51 recovered. Not recovered: median fresh error 5.1e-2, 8 near misses
  (< 1e-3). Symbolic check passes on 38.
- Reading: adding d distractors on top of the split costs PySR almost
  nothing more (51 vs 53, inside the noise; the 9/11 churn shows how much a
  single seed moves individual equations). The drop is from the split.
  Caveat: different cluster (Vera x86_64, CPU torch) from L1-B.
- Next: the 4 reruns; FEY-L2-A/B on Arrhenius; then FEY-L3-A.
- Rerun of the 4 crashed L3-B tasks on Vera: job 10856906
  (`--array=18,74,75,107`, same settings).
- L2 moved off Arrhenius (2026-12-03): the remaining tasks had been pending
  on Priority for over a day. sacct showed no failures: FEY-L2-B 105/105
  COMPLETED with results, FEY-L2-A 98/98. Pending tasks cancelled
  (`scancel 5734158 5734166`) and submitted on Vera with the same settings
  and task numbers: FEY-L2-B 106-119 = job 10856960 (started at once),
  FEY-L2-A 99-119 = job 10856975 (`configs/feynman_redundant_linear_knee_signed.toml`,
  ARMS=pipeline, 8 cores, 1 h PySR, 2 h wall). Each equation runs once, so
  the runs merge without overlap. Caveat: L2-A and L2-B are each split
  across Arrhenius (aarch64, CUDA torch) and Vera (x86_64, CPU torch).

## 101. FEY-A added: ours on the original Feynman inputs (2026-12-03)

- Author's request: run ours on the original Feynman inputs as a further
  baseline, so the ladder has both methods at every level
  (original / L1 / L2 / L3 x PySR alone / ours).
- Same frozen config as L1-L3 (`configs/feynman_redundant_linear_knee_signed.toml`),
  data `data/feynman_all` (119 equations, same rows as FEY-B), task list
  `cluster/tasks_fey.txt` (119 x seed 42, same order as the L lists),
  same budget (8 cores, 1 h PySR). Replaces the old FEY-A plan (log-feature
  pipeline, 85/110). Expected: close to FEY-B 93, since there is no
  redundancy to remove; a drop would show what the encoder costs on clean
  inputs.
- Order on Vera: FEY-A and FEY-L3-A after the running L2 / L3-B jobs.

## 102. FEY-L2-B 36/119, FEY-L2-A 79/119, FEY-L3-B final 52/119 (2026-12-03)

- All tasks done. L2 runs are split across clusters (see entry 100):
  L2-B 1-105 Arrhenius + 106-119 Vera (job 10856960); L2-A 1-98 Arrhenius +
  99-119 Vera (job 10856975). L3-B reruns (job 10856906) all completed, no
  crash: II_11_27 recovered (1.8e-7), I_30_5 (1.8e-3), I_32_17, test_16 not.
  Same settings everywhere (seed 42, 8 cores, 1 h PySR).
- Scores: `experiments/outputs/fey_l2_b_score.txt`, `fey_l2_a_score.txt`,
  `fey_l3_b_score.txt` (probes `fey_baseline_score.py`,
  `fey_redundant_score.py`).
- **FEY-L2-B (PySR alone, x = u1 + u2 + u3): 36/119** (L1-B 54, FEY-B 93).
  Vs L1-B 2 gained, 20 lost; vs FEY-B 0 gained, 57 lost. By d (L2-B / L1-B /
  FEY-B): d=2 12/12/13, d=3 17/21/32, d=4 6/15/24, d=5 1/5/15, d>=6 0/0/8.
  83/119 searches at the 1 h cap (L1-B 65, FEY-B 26); median 847 s on the
  36 kept.
- **FEY-L2-A (ours, rule frozen, all held out): 79/119.** Vs L2-B 45 gained,
  2 lost (III_15_12, I_15_10); vs FEY-B: 4 only ours, 18 only FEY-B.
  n = d on 92, n < d on 22, n > d on 5. The n < d group is the main gap:
  ours 5/22 vs FEY-B 17/22, and 12 of the 18 FEY-B-only are n < d. Rows:
  pure 93 (ours 71 / FEY-B 74), span 20 (5 / 15), other 6 (3 / 4).
  14 near misses (< 1e-3). Median Stage 1+2 355 s, PySR 183 s, 40 at the cap.
- **FEY-L3-B final: 52/119** (L1-B 54, FEY-B 93): the 4 reruns added 1.
- Ladder so far (seed 42, of 119): PySR alone original 93 / L1 54 / L2 36 /
  L3 52; ours L1 92 / L2 79. FEY-A (ours on original inputs) done on Vera,
  to rsync; FEY-L3-A to run.
- Reading: L2 hurts PySR far more than L1 (three-way sums cost more nodes);
  ours recovers 43 of the 57 lost, but less than on L1 because Stage 1
  picks n < d more often on L2 (22 vs ~8 on L1). The next lever is Stage 1
  on finer splits, not PySR. Caveat: one seed, two clusters per L2 run.

## 103. FEY-A: ours on the original Feynman inputs, 89/119 (FEY-B 93) (2026-12-03)

- Vera, commit `9d97a50`, `configs/feynman_redundant_linear_knee_signed.toml`
  (frozen L-ladder config), `data/feynman_all`, seed 42, 8 cores, 1 h PySR.
  119/119 done. Results `results/feynman_benchmark/fey_a/seed42/`.
- Scoring probe `experiments/probes/fey_a_score.py` (new, read-only), output
  `experiments/outputs/fey_a_score.txt`. Stage 1 searches n = 1..d-1; with
  no reduction the pipeline hands the problem to PySR unchanged, so those
  rows report FEY-B (same split, budget, seed), as in
  `experiment_summary.py` / `merge_feynman_benchmark.py`.
- Stage 1 found no reduction on 104/119 (= PySR alone), reduced on 15.
  **Total 89/119 vs FEY-B 93.** On the 15 reduced: ours 4, FEY-B 8;
  gained I_9_18 (as on L1: rows = the three coordinate differences),
  lost 5.
- Correct reductions (rows = true differences): I_6_2b, I_8_14, I_9_18,
  III_9_52, I_29_16, test_2, test_3. Of these, I_29_16 lost (rows exact,
  theta1 - theta2, but PySR hit the 1 h cap; FEY-B 455 s); the rest match
  FEY-B or gain.
- Wrong reductions (Stage 1 merges variables that act separately):
  III_8_54 ([1,1,0]), test_5, test_7, test_19, test_13, test_14. Four of
  the 5 losses are here; III_8_54, test_7, test_19 are the same Stage 1
  failures as on L1 (entry 96).
- Stage 1 costs a median 171 s per equation even when it finds nothing.
- Reading: on clean inputs the encoder mostly steps aside (104/119) and
  costs 4 equations net, from known Stage 1 n-too-small cases. Single seed;
  4 is just beyond the +-2 noise, so state it as a small cost, not a
  significant one, until more seeds.
- Ladder complete except L3-A (seed 42, of 119): PySR alone original 93 /
  L1 54 / L2 36 / L3 52; ours original 89 / L1 92 / L2 79.

## 104. Why ours < PySR alone on the original inputs (FEY-A 89 vs 93): diagnosis (2026-12-03)

- Author: not acceptable; a front end must not lose to PySR alone on
  clean inputs, otherwise no claim holds. FEY-L3-A on hold (keep L3 as the
  untouched held-out level until the method is fixed).
- Probe `experiments/probes/stage1_last_n_check.py` (reads Stage 1 summaries
  from the artifacts), outputs `experiments/outputs/stage1_last_n_check_fey_a.txt`,
  `stage1_last_n_check_l1_l2.txt`.
- Cause 1, a rule inconsistency: the knee accepts n only if n + 1 improves
  the fit by > 1.25x, but for the last swept n (= inputs - 1) the code
  accepts without comparing, although the full-input reference is the
  n + 1 point. 14 of the 15 FEY-A reductions are such last-n picks. With
  the comparison, test_7 (1.30), test_2, test_3, test_13, test_16 would be
  rejected: +1 (test_7), so 90/119. On L1/L2 only 2 selections are last-n,
  so this barely matters there.
- Cause 2, MLP precision: Stage 1 decides at the MLP's fit level (NRMSE
  ~1e-3 to 5e-2) while recovery needs 1e-6. Merging a weak variable costs
  less than the MLP's own error (test_5: 2.0e-3 vs reference 2.3e-3;
  test_19: 4.8e-2 vs 4.8e-2), and when the MLP cannot fit at all (III_8_54,
  reference 0.38) every n passes. No threshold on Stage 1 fixes this
  without tuning; it is also what drives the n < d misses on L2 (entry 102).
- Cause 3: I_29_16 has exact rows (theta1 - theta2) but PySR on the encoded
  inputs hit the 1 h cap (alone: 455 s). Single seed.
- Safeguard that needs no Stage 1 change: the existing portfolio arm
  (entry 11, `run_portfolio`): PySR on the groups and on the raw inputs
  with a split budget, keep the lower validation RMSE (no use of the true
  formula). Estimate from the existing 1 h runs
  (`experiments/probes/portfolio_estimate.py`, `experiments/outputs/portfolio_estimate.txt`;
  an arm counts at a budget share if its 1 h run recovered within that
  time; approximate):
  raw share 0.5 (default, set in entry 11): original 93, L1 86, L2 77;
  raw share 1/3 or 1/4: original 93, L1 89, L2 79;
  raw share 0.1: original 89, L1 90, L2 79.
  Pipeline as run: original 89, L1 91 (92 with the II_11_28 scoring fix),
  L2 79; PySR alone 93 / 54 / 36.
- Reading: with a portfolio, ours = PySR alone on clean inputs (by
  construction, up to the budget split) and keeps nearly all of the
  redundancy gains. The raw share must be fixed before rerunning; 1/3 was
  seen on these results, 0.5 was fixed in advance. Decision pending
  (author).

## 105. Stage 1 thresholds instead of a portfolio: offline replay (2026-12-03)

- Goal: the author rejected the portfolio (entry 104); can Stage 1
  thresholds alone stop the harmful reductions on the original inputs
  without losing the L1/L2 gains?
- Method: `experiments/probes/stage1_rule_replay.py` re-runs the selection
  logic of `run_adaptive_sweep` on the saved Stage 1 curves (val/train NRMSE
  per n + full-input reference, from each task's artifacts.tar.gz). Same n
  as the run -> the actual result; no reduction -> PySR alone on the same
  inputs (feyb_paper / fey_l1_b / fey_l2_b); another n -> unknown. Check:
  replaying the current rule reproduces every selected n (one
  harmless mismatch, I_6_2a has 1 input). Output
  `experiments/outputs/stage1_rule_replay.txt`.
- Knobs: relative factor (2), floor (1e-3), knee ratio (1.25), last-n check
  (compare the last swept n with the reference, i.e. the missing knee test),
  reference-fit gate (reduce only if reference NRMSE <= gate).
- Results (original / L1 / L2; PySR alone 93 / 54 / 36; current 89 / 91 / 79):
  - factor 1.5 or 1.25, floor 1e-4: no gain on original (89-90).
  - knee 1.10: hurts L1/L2 (needs larger n, not swept -> unknown; >= 77/66).
  - last-n check only: 90 / 91 / 79 (fixes test_7; costs nothing).
  - last-n check + gate 0.04: 92 / 91 / 80; gate 0.03: 92 / 90 / 77;
    gate 0.02: 93 / 89 / 70; gate 0.01: 93 / 76 / 49.
  All with 0 unknowns, so these numbers are exact for seed 42 (no rerun
  needed on original/L1/L2).
- Why no threshold gives 93 for free: on test_5 and I_29_16 the reduced fit
  is as good as the full-input fit (val/ref 0.90 and 0.73), so no rule on
  these numbers can see the error; only the gate removes them, and the gate
  also removes L2 equations whose reference is weak because of the
  redundant inputs (exactly where the encoder helps).
- Caveat: gate value chosen after seeing original/L1/L2. L3 (FEY-L3-A not
  run) stays the held-out test for whatever rule is frozen now. 92 vs 93 is
  within single-seed noise (+-2).
- Decision pending (author): which rule to freeze. Implementing needs
  opt-in keys in `adaptive.py`/`config.py` (default = current behaviour)
  and the Hill old-vs-new check.

## 106. Stage 1 rule frozen: last-n check + reference-fit gate 0.04 (2026-12-03)

- Decision (author): freeze the rule from entry 105 instead of a portfolio.
- Code (opt-in, defaults = old behaviour): `[adaptive]`
  `knee_last_vs_reference` (bool, default false): with the knee rule and a
  reference, the last swept n must satisfy val(n) <= knee_ratio x reference
  val, else no reduction. `reference_fit_gate` (float, default unset): if
  max(train, val) reference metric > gate, no n is trained and Stage 1
  reports no reduction (summary records `gated_out`). Files:
  `src/invariant_generator/adaptive.py`, `config.py`, `benchmark.py` (config
  writer skips an unset gate), tests in `tests/test_adaptive.py` (3 new).
  Full test suite passes; `hill_old_vs_new.py f575c4a` prints IDENTICAL.
- Frozen config: `configs/feynman_redundant_linear_knee_signed_gate.toml`
  = `feynman_redundant_linear_knee_signed.toml` + `knee_last_vs_reference =
  true`, `reference_fit_gate = 0.04`.
- Same rule replayed on the saved seed-42 runs (exact, 0 unknowns): original
  92 (PySR alone 93), L1 91 (54), L2 80 (36). Gate chosen on these levels;
  FEY-L3-A (L3, never run with ours) is the held-out test.
- Vera command (author runs):
  PYTHON=cluster/vera/python CONFIG=configs/feynman_redundant_linear_knee_signed_gate.toml
  RUN=fey_l3_a ARMS=pipeline TIMEOUT_MINUTES=60
  MANIFEST=data/feynman_redundant/L3/manifest.json DATA_DIR=data/feynman_redundant/L3
  TASKS=cluster/tasks_l3.txt sbatch -A C3SE2026-1-12 -p vera -c 8 -t 02:00:00
  --array=1-119%40 cluster/feynman_array.sbatch

## 107. FEY-L3-A (held out for the frozen rule): 83/119 vs PySR alone 52 (2026-12-04)

- Run: Vera, config `configs/feynman_redundant_linear_knee_signed_gate.toml`
  (commit `d96fafb`), 119/119 tasks finished, results rsynced.
- Score: `experiments/outputs/fey_l3_a_score.txt`
  (`fey_redundant_score.py --run fey_l3_a --baseline fey_l3_b --level L3`;
  that script counts reduction=False rows as not recovered, so a corrected
  section is appended: no-reduction rows = FEY-L3-B result, the convention
  used for FEY-A).
- Ours 83/119 vs PySR alone on L3 52, PySR alone on the original inputs 93.
  Gained 32, lost 1 (II_13_23, near miss). n=d on 89, n<d 11, n>d 5.
- Gate fired on 14 (L3-B recovered 4 of them, counted for ours); the last-n
  check decided none. Median PySR 83 s; 27 at the 1 h cap; 16 near misses.
- Ladder with the frozen rule (seed 42; original/L1/L2 by exact replay,
  L3 run): ours 92 / 91 / 80 / 83 vs PySR alone 93 / 54 / 36 / 52.
- Reading: on the level not used to choose the rule, the encoder still
  restores most of what redundancy takes from PySR (52 -> 83) and loses
  only one equation to PySR alone on the same inputs.
- Next: more seeds for the whole ladder (single seed: +-2 is noise).

## 108. FEY-G (PySR select_k_features) dropped (2026-12-04)

- PySR's `select_k_features` keeps the k columns a random forest ranks
  highest and drops the rest; it cannot combine columns. On L1/L2 every
  column is needed (x = w + z, x = u1 + u2 + u3), and on L3 removing the
  distractors at best returns PySR to the L1 setting (PySR alone 54, ours
  on L3 83).
- Decision (author): do not run FEY-G. A distractor-only level (original
  inputs + d distractors) where it would be fairly tested was proposed and
  not taken up.
- Paper note: if a reviewer asks, the argument above is the answer.

## 109. Yld2004: can the six invariants of X', X'' make it compact? No (2026-12-04)

- Question (author): how to extend the library so ours covers Yld2004
  (a = 8)? Offline check before any code change:
  `experiments/probes/yld_invariant_check.py`,
  `experiments/outputs/yld_invariant_check.txt`.
- phi = sum_ij (S'_i - S''_j)^8 is a polynomial in the six invariants
  P1, P2, P3 of X' = C' s and X'' = C'' s (weights 1, 2, 3).
  1. Exact form (sympy, Newton's identities): 110 terms, i.e. EVERY one of
     the 110 possible weighted-degree-8 monomials; largest coefficients
     +-1120, +-840.
  2. Least squares on the six true invariants: exact (fresh 3.6e-16) with
     110 terms; thresholding cannot remove any (0.01 -> 109 terms, 4e-10).
  3. Library: P2, P3 of both transforms are exact linear combinations of the
     current orthotropic library (residual ~1e-15); P1 is not (0.40) and
     becomes exact once s11, s22, s33 (degree 1) are added.
- Reading: adding degree-1 terms is necessary and cheap, but not sufficient.
  The outer function in the six invariants has 110 terms (vs 363 raw
  monomials): not a readable formula and far beyond PySR. Yld2004's compact
  form lives in eigenvalues of two transformed stresses (9 terms in power
  traces tr X'^k tr X''^(8-k), or the original sum over 9 eigenvalue
  pairs), a Barlat-specific model class, not more invariants.
- Decision: no library change; Yld2004 stays a stated limitation / stress
  test (paper: eigenvalue-based criteria are outside an invariant-polynomial
  encoder; sparse linear "recovers" it only as 363 monomials).

## 110. Where the ladder still loses to FEY-B, by cause (2026-12-04)

- `experiments/probes/fey_ladder_gap.py` -> `experiments/outputs/fey_ladder_gap.txt`:
  every equation FEY-B (PySR alone, original inputs, the ceiling) recovers
  and ours (frozen rule; original/L1/L2 replayed, L3 run) misses:
  original 2 (n<d: I_29_16, test_5); L1 11 (gated 4, PySR cap 4, n<d 2,
  near miss 1); L2 17 (gated 8, PySR cap 6, n<d 3); L3 17 (PySR cap 6,
  gated 6, n<d 3, n>d 2). No miss has n = d with wrong rows: Stage 2 is
  never the problem.
- PySR-side misses are noise: with an exact encoding (n = d, rows = true
  sums) ours-only vs FEY-B-only recoveries are L1 8 vs 5, L2 4 vs 6, L3
  6 vs 6 (same PySR settings and inputs up to column order; e.g. II_24_17
  FEY-B 85 s, ours 1 h cap on all three levels). Only seeds/budget help.
- Gated misses are a Stage 1 training problem: the bottleneck-free
  reference is often far worse than the bottleneck runs it is meant to
  bound, e.g. L1 I_50_26 ref 0.10 vs n=4 0.031; L2 I_12_11 ref 0.043 vs
  n=5 0.010; L1 I_30_3 ref 0.27 vs n=3 0.083; L2 I_29_16 ref 0.058 vs
  n=3 0.017. Cause: the reference is trained once (no restarts, no
  reference_init) while each n gets 3 restarts. Some references are
  genuinely poor (III_8_54, III_15_12, I_50_26 L2: NRMSE 0.8-0.96).
- n<d misses (test_7, test_12, II_36_38) and n>d (L3 II_11_28, test_15):
  fit differences between n and d below MLP precision (test_7 L1: n=3
  0.0052, n=4 0.0044, ref 0.0064).
- Candidate improvement (not implemented): opt-in reference restarts.
  Caveat: a better reference also changes the gate on the original inputs
  (III_8_54, I_29_16, test_19 are blocked there because the reference is
  poor), and L3 has now been seen, so a changed rule needs a new held-out
  check.

## 111. Reference restarts (opt-in) and a Stage-1-only arm; FEY-S2 prepared (2026-12-04)

- Decision (author, after entry 110): give the bottleneck-free reference
  the same restarts as every n.
- Code (opt-in, defaults = old behaviour):
  - `[adaptive] reference_restarts` (int, default 1): the reference is
    trained with seeds seed + r, best validation metric kept; restart 0 is
    the old run (same run_id and seed), so with 1 nothing changes. Restart
    metrics saved under `reference.restarts`. Also used by the Stage 1
    target choice (it trains the references).
  - Arm `stage1` (`run_pipeline(..., stage1_only=True)`): target choice,
    reference and sweep, stop before Stage 2/PySR.
  - Tests: 2 new in `tests/test_adaptive.py`; full suite passes;
    `hill_old_vs_new.py 96bbff5` prints IDENTICAL.
- Configs: `configs/feynman_redundant_gate_ref3.toml` (frozen L3-A config +
  reference_restarts = 3; pipeline candidate, not frozen) and
  `configs/feynman_redundant_gate_ref3_sweep.toml` (same, but
  stop_on_first_success = false, so every n is trained and any rule can be
  replayed offline; the selected n is unchanged by this).
- FEY-S2 plan: Stage 1 only on original, L1, L2, L3 (4 x 119, Vera). Then
  compare each equation's decision (gated / n) with the current runs; rerun
  the full pipeline only where it changed; the rest keep their results.
  A changed rule is judged on all four levels (the gate currently blocks
  III_8_54, I_29_16, test_19 on the original inputs partly because the
  reference is poor) and confirmed on a fresh data seed of the ladder,
  since L3 has been seen.

## 112. Reference restarts do not lift the gate: FEY-S2 not run (2026-12-04)

- Local Stage-1-only check (no PySR) on the 14 equations the gate blocks or
  that lose on the original inputs: `experiments/probes/run_ref3_gate_check.sh`,
  reader `experiments/probes/ref3_gate_check_read.py`,
  `experiments/outputs/ref3_gate_check.txt`
  (results in `results/feynman_benchmark/fey_s2_check/`), config
  `configs/feynman_redundant_gate_ref3.toml`. Smoke L1 I_50_26: best of 3
  references 0.083 (old 0.10), still gated (compressed n=4 reached 0.031).
- Best of 3 references vs old single run: small changes (e.g. L1 I_30_3
  0.27 -> 0.17, L2 II_6_15b 0.10 -> 0.075, L2 test_6 0.050 -> 0.044); the
  gate lifts on only 2 of 10 redundant cases: L1 I_29_16 -> n=3 (< d=4,
  wrong) and L2 I_12_11 -> n=5 = d (likely +1). Original inputs unchanged
  (III_8_54, test_19 stay gated; I_29_16, test_5 stay n=3 < d=4).
- Second idea, replayed offline: gate on the best fit seen in the sweep
  (min of reference and every n) instead of the reference: original 92,
  L1 91, L2 80 at gate 0.04 (0.03: same; 0.02: 92/90/80) = no change. The
  blocked equations fail when compressed too.
- Reading: the gated bucket is not a reference-training artefact; on these
  equations the MLP (full or compressed) does not fit well enough to pick
  the right n. No cheap Stage 1 fix remains; PySR-side misses are noise
  (entry 110). Expected gain of FEY-S2 <= 1 equation: not run.
- Code kept (opt-in, defaults unchanged, Hill IDENTICAL): reference_restarts
  and the `stage1` arm (useful for future Stage-1-only studies).
- Next: more seeds of the ladder with the frozen config, which also
  measures how much of the remaining gap is PySR noise.

## 113. Unifying the Stage 1 rule, step 1: the 0.04 gate on yield data (2026-12-06)

- Question (author): one Stage 1 rule for all data? Four rules exist: Hill
  ladder absolute RMSE < 0.01; CB2001/Yld2004 relative (2x reference);
  synthetic set a absolute NRMSE < 0.005 (tuned on 3 dev problems); Feynman
  relative + knee 1.25 (chosen on 21 dev eqs, entry 90) + target choice +
  last-n check + gate 0.04 (chosen after seeing original/L1/L2, entry 105).
- The gate compares NRMSE = RMSE / std(y) with a fixed 0.04. On yield data
  std(y) (0.33) comes from our scaling k in [0.5, 1.75], not the material,
  so the gate's decision depends on a sampling choice. The other checks
  compare errors on the same data, so the scale cancels. The metric is used
  in Stage 1 and Stage 2 (snap acceptance); not in PySR or scoring.
- Measured (`experiments/probes/yield_reference_gate.py`,
  `experiments/outputs/yield_reference_gate.txt`; Hill references trained
  now, 1 run, CPU; CB/Yld from their saved Stage 1 summaries):
  reference NRMSE / margin 0.04/ref / relative error RMSE/rms(y):
  vm25 0.0028 / 14x / 0.0008; vm100 0.0030 / 13x / 0.0009;
  hill 0.0036 / 11x / 0.0010; rh2 0.0047 / 8.6x / 0.0013;
  rh3 0.0040 / 10x / 0.0011; CB2001 0.022 / 1.8x / 0.0065;
  Yld2004 0.058 / 0.7x (gate fires) / 0.017.
- Reading: Hill ladder far from the gate (std(y) would have to shrink ~10x).
  CB2001 is fragile: a k range ~1.8x narrower fires the gate, and CB-A (a
  core result) would become "no reduction" -> PySR alone -> not recovered.
  Yld2004: gate fires now (outcome unchanged: no method recovers it, but
  Stage 1 would report no compression instead of n = 1). CB's reference
  fits worse than its n = 2 bottleneck (0.022 vs 0.0068), as in entry 112.
- Decision pending (author): how to define the gate for surface data.

## 114. Unifying the Stage 1 rule, step 2: one rule run on yield and synthetic data (2026-12-06)

- Goal (author): one Stage 1 rule and error measure for all data. The
  unified rule = the frozen Feynman rule (entry 105): NRMSE, pass if
  <= 2x the bottleneck-free reference (floor 1e-3), knee 1.25 including
  the last-n check, reference_init; gate 0.04 run both on and off. The
  author decides where the gate is on once all results are in.
- Yield surfaces: `experiments/probes/unified_rule_yield.py` (overrides in
  memory, reference_restarts 3, CPU, results `results/stage1_unify/<name>`;
  CB/Yld also Stage 2 graded with snap_acceptance relative_to_dense),
  outputs `experiments/outputs/unified_rule_yield.txt` and
  `experiments/outputs/unified_rule_yield/<name>.json`. Gate off in this
  run; gate on read from the reference NRMSE (gate fires if > 0.04).
  Surface: reference NRMSE, old n -> unified n:
  vm25 0.0025, 1 -> 1; vm100 0.0028, 1 -> 1; hill 0.0036, 1 -> 1;
  rh2 0.0047, 1 -> 1; rh3 0.0040, 1 -> 1; CB2001 0.023, 2 -> 2 (Stage 2
  rows same support, coefficients agree to ~3 digits); Yld2004 0.058,
  1 -> 4 (curve 0.097, 0.046, 0.019, 0.013). The gate (0.04) fires only
  on Yld2004 (-> no compression). Hill Stage 2 (gated method, absolute
  threshold) not rerun: n unchanged, so its input is unchanged.
- Synthetic set a (70 problems, Stage-1-only arm, `configs/unified_rule_sa.toml`,
  `experiments/probes/run_unified_sa.sh`, reader
  `experiments/probes/unified_rule_sa_read.py`, output
  `experiments/outputs/unified_rule_sa.txt`; gate-off reruns of the 4
  gated problems in `results/feynman_benchmark/unify_sa_nogate/`).
  Correct n (true groups, or no reduction when true = d): old (SA-A,
  absolute 0.005) 55 (4 old runs missing, so 55-59); unified gate on 63;
  unified gate off 67. The gate blocks sa_d03_02, sa_d12_04/05/06
  (references 0.042-0.051), all correct with the gate off. Remaining
  misses: sa_d02_01 (no reduction, true 1), sa_d02_08 (1, true 2),
  sa_d04_04 (3, true 2).
- Feynman (entry 105 replay, L3 run): gate on 92 / 91 / 80 / 83, gate off
  (last-n only) 90 / 91 / 79 / L3 unknown (gated equations never ran
  Stage 1). PySR alone 93 / 54 / 36 / 52.
- Reading: one rule (same metric, same factor, same knee) reproduces the
  old n on every Hill-ladder surface and CB2001, and beats the tuned
  absolute rule on set a. The gate is the only data-dependent part: it
  helps Feynman original (+2) and L2 (+1), costs set a 4, and on yield
  data fires only on Yld2004 (whose n changes 1 -> 4 without it).
- Why both rules are needed (author question; probe
  `experiments/probes/knee_only_replay.py` ->
  `experiments/outputs/knee_only_replay.txt`): the knee alone (start at
  n = 1, stop at the first step that improves < 1.25x) picks a smaller n
  than the frozen rule on 17 / 20 / 19 equations (original / L1 / L2),
  never a larger one, at 1.9-86x the reference error. Error curves have
  plateaus (I_11_19: 0.224, 0.198, 0.149, 0.106, 0.080, then 0.0037), so a
  small step does not mean the fit is done; the 2x-reference test keeps
  the sweep going. The knee in turn catches wrong compressions within 2x
  (test_7: n = 4 is 1.3x the reference, rejected by the last-n check).
- Correction to entries 103, 104 and 110: test_5 is not a wrong reduction.
  Its snapped rows are G, d, m1 + m2 (exact; the target depends on the
  masses only through m1 + m2), like I_29_16 (x1, x2, theta1 - theta2).
  Both are PySR-side losses (1 h cap; FEY-B 783 s and 455 s), i.e. single-
  seed search variance, not Stage 1. The "n<d" label in
  `fey_ladder_gap.txt` compares n with the number of inputs, so it counts
  these two as Stage 1 misses; on the original level both are correct.
- Decision pending (author): where the gate is on.

## 115. Gate decision: fit gate 0.04 on Feynman only; Stage 1 write-up for the paper (2026-12-07)

- Decision (author): the unified Stage 1 rule (entry 114) is used for all
  data; the reference-fit gate 0.04 is on for the Feynman ladder only and
  off for the yield surfaces and synthetic set a.
- Author's reason: Feynman contains equations the MLP cannot fit, mainly
  oscillatory ones; when the reference cannot fit y, the error curve
  carries no information about n, so those equations go to PySR
  unchanged. Supporting count: 11 of the 14 gated L3 equations contain
  sin/cos; 4 of 5 on original. On yield and set a the MLP fits well, the
  gate's effect depends on sampling (entry 113), and on set a it only
  blocks correct reductions (67 off vs 63 on).
- Final per-dataset outcome: Hill ladder and CB2001 n unchanged; Yld2004
  n = 4; set a 67/70 correct n; Feynman 92 / 91 / 80 / 83.
- Write-up for the paper session: `experiments/STAGE1_RULE.md` (rule,
  reasons, how each number was chosen, results, caveats, file pointers).
- Open (not run): Stage 3 on set a with the unified rule (gate off) and
  on Yld2004 at n = 4; yield/set a configs in `configs/` still carry
  their old Stage 1 settings (the unified rule is applied by the probes).

## 116. Supervisor's absolute-tolerance rule (utol), replayed on saved curves (2026-12-07)

- Goal: the supervisor proposed replacing the 2x-reference test with a
  user tolerance utol on NRMSE: no compression if the full-input reference
  cannot reach utol; otherwise n* = smallest n with NRMSE <= utol (no
  ratio, no knee). Check what this would have chosen, without retraining.
- Done: `experiments/probes/utol_rule_replay.py` ->
  `experiments/outputs/utol_rule_replay.txt`. Two readings: A (reference
  must reach utol, as written) and B (only "smallest n below utol").
  utol 0.001, 0.003, 0.005, 0.01, 0.02, 0.04. Feynman scored as in
  `stage1_rule_replay.py` (same n -> run result; no compression -> PySR
  alone; other n -> unknown). New: the gradient rank of each formula (the
  number of linear input combinations y really depends on; rank of the
  gradient matrix over the samples). A choice below it cannot give an
  exact formula with a linear encoder, so it counts as not recovered.
  Sanity: no recovered run used an n below the rank.
- Feynman, recovered (original / L1 / L2 / L3), lower-upper bound over
  unknowns. Frozen rule 92 / 91 / 80 / 83. PySR alone 93 / 54 / 36 / 52.
  - A, utol 0.001: 93 / 54 / 36 / 52 (never compresses, = PySR alone).
  - A, utol 0.005: 92 / 60-62 / 38 / 51-55.
  - A, utol 0.01: 87-88 / 71-73 / 45-47 / 62-66.
  - A, utol 0.02: 82-84 / 79-81 / 64-66 / 73-76.
  - A, utol 0.04: 74-76 / 74-76 / 67-70 / 73-76.
  - B, utol 0.01: 86-88 / 74-97 / 69-94 / 69-98 (most unknowns lie
    beyond the saved sweeps: the n at the gradient rank has NRMSE
    0.01-0.02, so B keeps going; unresolved without reruns).
  - Choices below the gradient rank (certain failures) per level: frozen
    0 / 2 / 3 / 4; A or B at utol 0.01: 5-6 per level; at 0.02: 13-16; at
    0.04: 24-25. Frozen-rule cases: test_7, test_12 (L1-L3), II_36_38
    (L2, L3), I_41_16 (L3).
- Set a (70, correct n = true groups): frozen 67. A best 45 (utol 0.02;
  7 at 0.001-0.003). B 13 / 32 / 57 / 64 / 57 / 48 at the six utol values.
  Reason A fails: the reference is often worse than the compressed
  network, e.g. d = 10-12: reference 0.016-0.05, n = 2 0.0004-0.006. The
  assumption "all inputs give the lowest loss" does not hold for a fixed
  finite MLP; the bottleneck makes training easier.
- Yield: Hill family n = 1 for utol >= 0.005 (A) (vm at 0.003); CB2001
  (reference 0.023) n = 2 only for utol 0.04 under A, >= 0.01 under B;
  Yld2004 never compressed under A, n = 3 under B at 0.02-0.04.
- Reading: no single utol works across datasets. Small utol (<= 0.005)
  stops compression on the redundant Feynman levels and set a, because
  those references (and often the right n) sit at 0.003-0.03; large utol
  (>= 0.02) accepts approximate compressions below the gradient rank.
  The best utol differs per dataset (Feynman original <= 0.005, set a
  0.01, CB2001 >= 0.01-0.04). The frozen rule scales the threshold with
  what the network reaches on each dataset, which is why one setting
  works everywhere. The supervisor's valid points: the factor 2 and the
  reference depend on the network (hence one fixed MLP), and his "cannot
  reach utol -> pass all to PySR" is our fit gate.
- Caveats: one seed; Feynman curves are on log y for equations where the
  reference chose log y (NRMSE scale differs from y); yield JSONs hold
  validation NRMSE only; reading B on Feynman is unresolved for many
  equations; utol values were not tuned beyond this grid.
- Decision: none yet (author to discuss with supervisor).

## 117. Candidate simplifications of the Stage 1 rule, replayed (2026-12-07)

- Goal: after the author's answer to the supervisor (utol is the target of
  the whole pipeline, Stage 1 + PySR, not of the Stage 1 network), test
  the changes under discussion on the saved curves, no retraining.
- Done: `experiments/probes/stage1_variants_replay.py` ->
  `experiments/outputs/stage1_variants_replay.txt`. Scoring as entry 116
  (below the gradient rank = not recovered).
- Results (Feynman original / L1 / L2 / L3, low-high over unknowns; set a
  correct of 70; yield n):
  - Frozen today: 92 / 91 / 80 / 83; set a 67; yield unchanged.
  - Floor 1e-3 -> utol (0.005, 0.01, 0.02), rest frozen: 92 / 90-91 / 80
    / 83; set a 67; yield same n. Only change: L1 I_25_13 n 3 -> 2 (rank
    2, untested n). The knee keeps it safe even at utol 0.02.
  - One ratio for both tests (factor = knee): 1.25 -> 92 / 87-92 / 78-80
    / 82-83, set a 66; 1.5 -> 90-91 / 88-91 / 76-80 / 81-86, set a 66,
    Yld2004 n 3; 2 -> 90-91 / 87-88 / 74-77 / 79-84, set a 68. Choices
    below the gradient rank rise from 0/2/3/4 to 1/3/6/4 (1.5) and
    3/8/10/8 (2). The two ratios do different jobs; merging them costs.
  - Gate on the best fit anywhere in the sweep (reference or any n)
    <= 0.04, on for ALL data: Feynman 92 / 91 / 80 / 83, set a 67, yield
    same n. Same as the current per-dataset choice (on Feynman only), so
    the Feynman-only exception is not needed in this form. L3 gated
    equations have no saved sweep, so L3 assumes they stay gated (true on
    original / L1 / L2, entry 112).
  - Gate on the chosen n (the network handed to PySR must fit <= 0.04),
    all data: 92 / 91 / 80 / 79-93 (L3 unresolved, as above); set a 67;
    yield same. On L1 / L2 it compresses 4-5 oscillatory equations the
    reference gate blocked, with the same recovery count.
- Reading: replacing the floor with utol and moving the gate from the
  reference to the chosen (or best) network change nothing measurable and
  remove one arbitrary constant (1e-3) and the Feynman-only exception.
  The reference is not a ceiling in practice (set a d = 10-12: reference
  0.016-0.05, n = 2 0.0004-0.006), which is why a reference-based gate
  could not be on everywhere. NRMSE 0.04 = R^2 0.998.
- Caveat: L3 for the moved gate needs the 14 gated equations rerun
  (Stage 1 + PySR); one seed; replay only.
- Decision: pending (author).
- Follow-up (2026-12-08), is the reference a ceiling? In capacity yes (a
  linear bottleneck is the reference with its first layer limited to rank
  n), but not in measured error. Best swept n beats the reference on
  original 7/119, L1 107/119, L2 114/119, L3 102/105, set a 59/70; median
  reference/best 0.08 / 1.68 / 2.51 / 2.17 / 3.56. With redundant or
  irrelevant inputs the bottleneck fits 2-3.5x better; without them (original,
  usually nothing to compress) the reference is better. Probe
  `experiments/probes/reference_vs_bottleneck.py` ->
  `experiments/outputs/reference_vs_bottleneck.txt`.

## 118. Why r = 2 in test 1 (2026-12-08)

- Goal: justify the factor r in test 1 (e_n <= max(r e_ref, floor)).
- Done: `experiments/probes/r_justification.py` ->
  `experiments/outputs/r_justification.txt`. For every swept size n,
  ratio e_n / e_ref (e = max(train, val) NRMSE; references <= 0.04 only),
  split into sizes with enough variables (Feynman: n >= gradient rank of
  the formula; set a: n >= true groups) and sizes missing one or more.
  Then replay of the frozen rule with r = 1.25 ... 10.
- Ratios, all data: enough (753 sizes) median 0.51, 95th percentile 1.28;
  missing (1208 sizes) median 11.9, 5th percentile 1.58. Per level the
  same picture (enough medians 0.34-0.94, missing medians 8-22).
  r = 2 passes 99.2% of enough sizes and 6.6% of missing ones (1.5: 97.3 /
  4.6; 3: 99.9 / 12.0; 5: 99.9 / 23.5; 10: 99.9 / 43.9).
- Replay (Feynman orig / L1 / L2 / L3; below-rank choices; set a):
  r 1.25: 92 / 87-92 / 78-80 / 82-83, 0/2/3/4, 66; r 1.5: 92 / 89-91 /
  79-80 / 83, 0/2/3/4, 67; r 2: 92 / 91 / 80 / 83, 0/2/3/4, 67; r 3: 92 /
  89-90 / 79 / 82, 0/3/5/5, 67; r 5: 91 / 85-86 / 76 / 80, 1/8/11/9, 67;
  r 10: 88 / 81-82 / 73 / 76, 4/13/14/13, 67. Yield n unchanged for all r.
- Reading: r only has to separate sizes with enough variables (error at
  or below the reference) from sizes missing a variable (error ~12x the
  reference). The gap is wide, so results are flat for r in 1.5-3; r = 2
  sits in the middle. Smaller r rejects correct sizes (training noise);
  larger r accepts missing-variable sizes. The knee catches most of the
  6.6% that pass at r = 2.
- Caveat: one seed; "enough" by gradient rank does not mean the network
  found the right combinations.

## 119. One Stage 2 method? Snap replayed on the yield datasets (2026-12-09)

- Goal: the author wants one Stage 2 method for all data (supervisor: too
  many rules). Today: gated (Hill ladder: vm25, vm100, hill, rh2, rh3),
  graded (CB2001, Yld2004, set a), snap (Feynman). Test whether snap can
  replace gated and graded.
- Done: `experiments/probes/stage2_snap_yield_probe.py` reruns Stage 2 from
  the saved Stage 1 checkpoints with the saved Stage 2 configs, changing
  only method = snap, rref basis, acceptance relative_to_dense (2x the
  frozen refit of the unrounded rows, floor 1e-3). Variant `drop_const`
  zeros inputs with normalizer std < 1e-6 before rounding (Hill I8-I10 are
  constant on the data; in raw units they swamp the row). No shared code
  changed. Outputs `results/stage2_snap_probe/`, table
  `experiments/outputs/stage2_snap_yield_probe.txt`, logs
  `experiments/outputs/stage2_snap_logs/` (files with a space in the name
  are from a failed first launch, empty).
- Hill ladder (old gated row J1 = c*I11 on all five; test RMSE):
  hill: snap D=1 -> J1 = I11, 2.0e-4 (gated 5.5e-4). rh3: D=1 -> I11,
  6.0e-4 (gated 1.7e-4). vm25: D=1 gives I11 at 4.7e-3 but fails the 2x
  test (threshold 3.6e-3); accepted D=6 row I11 + (I4 - I5 - I6 + I7)/6,
  4.2e-4. vm100: D=1 gives I11 at 2.5e-2, fails (dense frozen refit itself
  8.8e-3 vs 1.1e-3 for Stage 1: the frozen refit does not converge in
  10k epochs at lr 5e-5); accepted dense D=6 row. rh2: no denominator
  passes; RREF pivots on I5 (largest raw entry), not I11, so rounding
  makes long rows (D=1 divides by a 1e-5 entry). Raw variant on hill:
  constants dominate, J1 = I8 + I9 - I10, test 0.33 (useless).
- CB2001: snap D=4 passes but test NRMSE 3.3e-2 vs graded 4.5e-3 (7x
  worse); dense frozen refit 2.9e-2: without graded's unit-spread row
  scaling the refit MLP does badly. Yld2004: snap 7.1e-2 vs graded 1.3e-2;
  irrelevant for the paper (gate -> no compression).
- Reading: snap as implemented does not replace gated or graded. It
  reproduces Hill's I11 on 2 of 5 ladder datasets (4 of 5 give I11 at D=1,
  but two fail acceptance). Failure causes are fixable details, not the
  idea: (1) pivot on raw magnitude (rh2), (2) constant inputs (needs
  drop_const), (3) no row scaling before refit (CB2001), (4) refit too
  short / acceptance relative to a poorly converged dense refit (vm25,
  vm100). One seed; not a result.
- Follow-up, variant `unified` (one rule: round to the simplest values whose
  frozen refit stays within 2x of the unrounded rows, else keep the
  unrounded rows; plus drop constant inputs, unit-spread rows before the
  refit, one refit setting for all data: 4000 epochs, lr 3e-3 cosine):
  vm25, vm100, hill, rh3 -> J1 = I11 at D=1, test RMSE 4.7e-4, 4.8e-4,
  4.1e-4, 3.2e-4 (gated 1.5e-4, 2.2e-4, 5.5e-4, 1.7e-4). rh2 -> passes at
  "D=1" but the row is the dense Stage 1 row (I5 - 0.64 I11 - 0.37 I7 ...;
  1.7e-3): rounding in raw units cannot remove the I2, I4-I7 terms, whose
  raw coefficients are large because their spread is small on rh2. CB2001
  -> D=4 rows (one cubic, one quadratic) at NRMSE 3.3e-2; graded 4.5e-3,
  Stage 1 8.0e-3, dense frozen refit 2.4e-2. Its true coefficients are
  material parameters, not simple fractions, so rounding costs accuracy;
  the 2x test passes because the dense frozen refit is itself 3x worse
  than Stage 1.
- Reading: one rule covers 4 of 5 Hill-ladder datasets with the same row
  as gated. rh2 and CB2001 are where it is weaker. Decision: pending (author).

## 120. Answering the supervisor: S1 (is Stage 1 tied to the [64, 64] decoder?) and S2 (one Stage 2 method?) (2026-12-09)

- Context: supervisor's comments on the method email (2026-12-09): (1) the
  rule numbers (2x, 1.25) were set with one network size, [64, 64], so the
  method may not be general; (2) use a more capable decoder with L2 so it
  can reach a user tolerance (utol), and make utol the main rule, the
  relative rule an optional "auto-tolerance"; (3) contrast with the
  GNN of Cranmer et al. 2020. Author's own concern: Stage 1 has a
  Feynman-only gate (0.04) and Stage 2 has three methods (gated, snap,
  graded), each weak on another family. Two experiments, decided with the
  author; nothing in shared code changes, defaults untouched.
- Found while preparing: the Hill ladder already uses decoder L2
  (`lambda_param = 1e-6`); Feynman, set a and CB2001 use 0. All use
  [64, 64].
- S1 (cluster, author submits; ID FEY-S1-DEC): Stage 1 sweeps with only the
  decoder changed to [256, 256, 256] + L2 1e-6 (`configs/s1_bigdec/`,
  copies of the original configs, diff = those two lines):
  Feynman L1 119 eqs (`fey_l1_s1_bigdec`, compare with `fey_l1_s1`), set a
  70 problems with both decoders (`sa_s1`, `sa_s1_bigdec`; the old set a
  runs stopped at the chosen n, so no full curves), yield 6 surfaces
  Stage 1 only (`experiments/probes/s1_bigdec_yield.py`, compare with
  `experiments/outputs/unified_rule_yield/`). Analysis
  `experiments/probes/s1_bigdec_replay.py`: frozen rule correct n (also
  factor 1.5 / 3 and knee 1.1 / 1.5), plain utol correct n, reference
  error, ratio gap. Sanity run with the 64x64 curves in both columns:
  Feynman L1 frozen rule (gate 0.04, target = lower reference) 98/119
  correct n (dev 15/21); factor 1.5 / 3: 95 / 98; knee 1.1 / 1.5: 91 / 99;
  utol 0.01 / 0.02: 63 / 84; ratio val(n)/reference median 0.63 with
  enough variables vs 10.1 when one is missing.
  Decision rule: same n with the bigger decoder -> the rule does not
  depend on the network (answer to the supervisor with data); utol works
  with the bigger decoder -> utol becomes the main rule (it also replaces
  the Feynman-only gate); neither -> the supervisor is right and Stage 1
  needs a new idea.
- S2 (Mac, ID S2-GR, `experiments/probes/stage2_gate_round_probe.py`,
  runner `stage2_gate_round_run.sh`): one Stage 2 method for all data,
  Hill's gate settings everywhere: gate training (L1 0.1, gate 0.03,
  10000 epochs, lr 5e-5) -> fewest terms per row (smallest k passing; no
  cap at 4, search 1..4 then bisection) -> round each row to 1/D
  (D in 1, 2, 3, 4, 6; no RREF) with the encoder frozen and the decoder
  refit; keep real coefficients if no D passes. Acceptance everywhere:
  <= max(2 x Stage 1 error, 1e-3) (Stage 1 error = max(train, val) of the
  Stage 1 checkpoint; replaces Hill's absolute 0.01 and snap's "2x the
  unrounded refit", which let rounding pass on CB2001). Why it could
  work: Stage 1 fixes only the row space; sparsest rows in it are
  RREF-like on Feynman, and on CB2001 the pure-degree rows (9 and 20
  terms) are sparser than any mix (29), so graded's answer is the
  sparsest one. Cases: Hill ladder 5, CB2001, 22 Feynman L1 equations
  (every 5th of the 106 that the frozen rule reduces in `fey_l1_s1`),
  14 set a problems (2 per size); current method rerun on the Feynman and
  set a cases for comparison ("old": snap / graded). Outputs
  `results/stage2_gate_round_probe/`, logs
  `experiments/outputs/stage2_gate_round_logs/`, table
  `experiments/outputs/stage2_gate_round_probe.txt`. Smoke test (50
  epochs) ran end to end on hill, CB2001, one Feynman, one set a case.
  Risks: L1 is only an approximation of "fewest nonzeros"; set a rows are
  truly dense (all products), which the gate may break. Status: running.
- S1 moved to Vera (CPU only, author's choice 2026-12-09): sweep sbatch
  takes THREADS (default 1, unchanged); yield sweep trains n up to old n + 1
  (enough for the knee; Hill Stage 1 is 50000 epochs, slow on CPU). Steps
  in `cluster/README.md` ("S1 on Vera").
- Correction (author, 2026-12-09): Vera has GPU nodes (A40, A100, T4, H100);
  our notes said CPU only. The Vera image has CPU torch, so GPU use needs a
  second image: `cluster/vera/invariant-generator-gpu.def` (CUDA torch as in
  uv.lock); `cluster/vera/python` adds `--nv` only when the job has a GPU
  (CPU jobs unchanged). Only the S1 yield part benefits: the Feynman and
  set a configs set device = "cpu", as in the [64, 64] runs they are
  compared with.
- S1 yield on Vera A40 GPUs (job 10927581): GPU utilization ~5%, memory
  ~1%; Vera's monitor warned of termination. Cause: small full-batch MLP
  (5400 rows), Python overhead dominates. Cancelled; rerun on CPU
  (-c 8, 2 days). Docs now say not to use GPUs for these runs. Feynman and
  set a sweeps were on CPU and unaffected.
- S2 result (2026-12-09, all 78 jobs ok; report fixed for exact rows given
  as strings): Hill ladder 5/5 pass, I11 alone (same as gated); CB2001
  passes with pure-degree rows found by the gate (9 degree-2, 17 degree-3
  terms), not rounded, test 1.4e-2 vs graded 4.5e-3; Feynman 21/22 pass,
  19 rounded, all 19 span the same space as snap, but 9/19 use more terms
  (198 vs 142; no RREF after rounding); I_29_4 and I_9_18 miss narrowly
  after the refit with snap's rows, I_15_10 not sparse (k=6); set a 3/14
  (dense true rows, L1 removes needed terms; graded 14/14). Interpretation
  in `experiments/ANALYSIS.md`. Open: exact change of basis after rounding
  (fewest total terms, no refit needed) and a fallback for dense rows (keep
  Stage 1 rows when no k passes). Author decides.
- S1 result (2026-12-10; all Vera jobs COMPLETED: 10927418 Feynman 119,
  10927419 sa_s1 70, 10927420 sa_s1_bigdec 70, 10927581 yield 6 on A40,
  not cancelled, 0.6-4.5 h each). sa_s1 tasks d12_04..06 (and some log
  targets) have no n curve: [64, 64] reference above the 0.04 gate, so the
  sweep stopped by design. Replay (`experiments/outputs/s1_bigdec_replay.txt`):
  frozen rule correct n Feynman 98 -> 105/119 (dev 15 -> 17/21), set a
  63 -> 68/70; same n with both decoders 108/119 and 61/70; factor 1.5/3
  with the bigger decoder 105/104 and 68/68. Best utol (0.02) 84 -> 88 and
  45 -> 48. Yield: same n on vm25, vm100, rh2, cb2001; hill (no n) and rh3
  (n = 2) differ because the bigger decoder trains worse at n = 1 (val
  0.011 vs 0.003). Conclusion: the rule is not tied to [64, 64]; utol as
  the main rule is worse on both families; the bigger decoder needs its own
  training settings on Hill. Interpretation in `experiments/ANALYSIS.md`.

## 121. Did the bigger decoder fail on hill and rh3 because A was learned badly? (2026-12-10)

- Goal: author's question: is the bigger decoder's worse n = 1 error on hill and
  rh3 (S1, entry 120) caused by poor training of the structure tensors?
- Done: `experiments/probes/hill_structure_quality.py` (read-only). For every
  Stage 1 checkpoint (reference and n = 1 restarts) it compares
  I11 = sigma:A:sigma with the true sigma^T M sigma (M from
  data/hill_ladder_full/*.json) on 20000 random stresses (relative error after
  the best scale, e_A), and the n = 1 output with sqrt of that (e_z). Bigger
  decoder checkpoints copied from Vera (results/stage1_bigdec).
- Numbers (n = 1, restarts 42/43/44, val / e_A):
  hill [64, 64] 0.0030/0.005, 0.0083/0.011, 0.0707/0.184;
  bigger 0.0676/0.188, 0.0108/0.015, 0.0680/0.187.
  rh3 [64, 64] 0.0032/0.007, 0.0075/0.011, 0.0663/0.221;
  bigger 0.0636/0.222, 0.0115/0.018, 0.0649/0.228.
  vm25 / vm100 bigger best restart e_A 0.008 / 0.004 (found).
  Reference e_A: hill 0.084 -> 0.368, rh3 0.123 -> 0.438.
- Decision / meaning: yes, the error follows A. With the bigger decoder 2/3
  restarts reach the same wrong A as the worst [64, 64] restart, and the best
  is 3x less accurate. Not a rule problem. Keep [64, 64] for yield; bigger
  decoder only as a robustness check. Output
  `experiments/outputs/hill_structure_quality.txt`.
- Positivity check (author's request): all Hill-ladder configs, including
  `configs/s1_bigdec/`, use `[constraints.A_psd] mode = "hard"` and the same for
  a (A = L L^T in Mandel form, a likewise), so both are positive semidefinite by
  construction. Checked on all 70 Stage 1 checkpoints (both decoders): smallest
  eigenvalue >= 0 in every one. The true M of hill and rh3 (and von Mises) has
  exactly one zero eigenvalue (the hydrostatic direction: pressure does not
  matter), so the right constraint is PSD (>= 0), not strictly positive.
  Signature: restarts that found A have min/max eigenvalue ~1e-7 (the zero
  direction is found); the wrong-A restarts (e_A ~0.19) have ~0.7-0.8, i.e.
  an A that still responds to pressure.

## 122. Can Stage 1 training be made cheaper without hurting it? Replay on saved loss curves (2026-12-10)

- Goal: author asked how to make Stage 1 faster without losing accuracy
  (reviewers will see training time). No new runs: replayed the saved
  per-50-epoch test MSE of the yield Stage 1 runs (`results/stage1_unify`,
  [64, 64], Mac CPU; `results/stage1_bigdec`, A40).
- Time: [64, 64] 14 ms per epoch on the Mac CPU (4-11 min per training,
  ~45 min per surface sequential); bigger decoder 51 ms per epoch on the A40
  (overhead-bound) and more epochs (35-50k vs 15-40k).
- Correction to an earlier claim: good starts are not "done by 5000 epochs".
  hill n=1 seed042 test MSE 2.0e-5 at 5k, 8.7e-7 at 20k (23x lower); the
  4-decimal display hid this.
- Looser early stopping (stop when no 1% / 5% relative improvement in 2500
  epochs): steps 0.69 / 0.31 of now, nrmse ratio median 1.05 / 1.74, worst
  1.64 / 17.0. Hurts accuracy; rejected.
- Screening restarts at 5k epochs (finish only the best): steps 0.33 of now
  ([64, 64]); best at 5k = best at end 9/10 ([64, 64]), 4/10 (bigger). The
  [64, 64] miss is rh2 n=1: it would keep a start with val 0.0103 instead of
  0.0047, above 2 x reference (0.0094), so the chosen n could change. Risky;
  not adopted.
- Safe options (no change to results): run the restarts in parallel (wall
  time ~1/3), keep CPU. Per-step overhead (many tiny ops) is untested;
  would need profiling.

## 123. BIGDEC-L2: can a stronger decoder L2 make the bigger decoder find A? (2026-12-10)

- Goal (author): make the bigger decoder ([256, 256, 256], Knut's suggestion)
  find the structure tensor A reliably, without a new stage or new loss
  term. Entry 121: with L2 1e-6 it finds A in 1/3 starts on hill and rh3
  (wrong A has e_A ~0.19 and no zero pressure eigenvalue).
- Idea: decoder L2 (`loss.lambda_param`, already in the loss; 1e-6 was copied
  from the [64, 64] Hill setup) limits how much the decoder can cover for a
  wrong A. Config value only, no code change.
- Design: n = 1, Stage 1 settings as S1 (unified, 50000 epochs), CPU;
  hill, rh3 (failed) and vm25 (control); L2 1e-6 / 1e-5 / 1e-4 / 1e-3;
  5 purely random starts (seeds 42-46, no reference initialization, so
  the found fraction is clean). 60 trainings on Vera
  (`cluster/bigdec_l2.sbatch`, tasks `cluster/tasks_bigdec_l2.txt`).
  Per start: val nrmse, e_A, e_z, eigenvalues of A and a, A (Mandel) for
  agreement. Report `experiments/outputs/bigdec_l2_report.txt`.
- Timing (Mac CPU, 500 epochs): [64, 64] 14-15 ms/step, bigger decoder
  21-26 ms/step (1-4 threads); the A40 run was 51 ms/step.
- Success: some L2 with >= 4/5 found on hill and rh3 and val not worse. If
  found, that L2 must be one value for all data: rerun the S1 check
  (Feynman, set a) with it.
- Smoke test (30 epochs, hill 1e-4, vm25 1e-3): runs end to end, config
  values confirmed (L2, [256, 256, 256], seed, n = 1). Status: ready.

- Result (2026-12-10, 60/60 done on Vera CPU, 40-55 min per training;
  `experiments/outputs/bigdec_l2_report.txt`): found A (e_A < 0.02)
  hill 2/5, 2/5, 2/5, 3/5 for L2 1e-6, 1e-5, 1e-4, 1e-3; rh3 2, 3, 3, 3;
  vm25 2, 2, 2, 2. Success criterion (>= 4/5) not met. The outcome is set by
  the start, not by L2: seed 44 always wrong A (e_A ~0.19, eig ratio ~0.7);
  seed 45 never learns (val ~0.6); 42 and 43 always found (e_A ~0.008 and
  ~0.017); 46 wrong on hill/vm25 except hill 1e-3, exact on rh3 (e_A 0.000,
  zero eigenvalue found). Lowest val is always a found start (12/12 cells),
  so selection by val works. Agreement among found A 0.02-0.04 (not 1%):
  e_A ~0.008-0.017 starts keep a small pressure eigenvalue (ratio 0.02-0.09);
  only the e_A 0.000 starts reach the exact zero.
- Why L2 does nothing: in the hill timing run (L2 1e-6) the L2 term was
  0.00036 against a data loss of ~300 at epoch 500, i.e. ||theta||^2 ~ 360;
  even 1e-3 gives ~0.4, ~1000x smaller than the data loss in the early
  phase when the start decides which A is reached. L2 large enough to act
  early would stop the decoder from fitting at all.
- Decision: decoder L2 is not the lever. Open: which part of the start
  decides (A's random start or the decoder's).

## 124. BIGDEC-START: what in the start decides whether the bigger decoder finds A? (2026-12-10)

- Goal (author): make the bigger decoder ([256, 256, 256]) find the Hill
  structure tensor A reliably, without a new stage, phase or loss term.
- Probe: `experiments/probes/bigdec_start_probe.py` (Mac CPU, n = 1, L2 1e-6,
  Stage 1 settings, no reference initialization). It can swap one part of the
  start (A, decoder, encoder) between seeds, or set the encoder start.
  Outputs `experiments/outputs/bigdec_start/*.json` (initial states in
  `init/*.pt`, not committed, regenerated by 2-epoch runs).
- Swap test (hill, 5000 epochs, final e_A; found < 0.02 at 50k, ~< 0.1 at 5k):
  s44 with A of s42 0.584 (fail), s44 with decoder of s42 0.653 (fail),
  s44 with encoder of s42 0.060 (ok); s42 with encoder of s44 0.640 (fail),
  with A or decoder of s44 0.070 / 0.048 (ok); s45 with encoder of s42 0.058
  (ok), with A or decoder 0.380 / 0.364 (fail). The encoder's starting
  weights decide, not A or the decoder.
- Mechanism: the gradient reaching A is multiplied by the encoder's weight on
  I11. Initial weight on I11: s42 -0.35, s43 +0.60 (found), s46 +0.14
  (mixed), s44 -0.07, s45 +0.07 (fail). With a near-zero weight the bigger
  decoder first fits the data through the other invariants and A settles in
  the wrong (pressure-sensitive) solution. The same seeds fail with [64, 64]
  (same encoder start per seed), the smaller decoder just recovers more often.
- Encoder start with equal-size weights, 5000 epochs, hill: `ones`
  (all weights 1/sqrt(13)) e_A 0.077, 0.028, 0.027, 0.039, 0.058 (5/5 in the
  right basin); `signs` (random signs, size 1/sqrt(13)) 3/5. Same sign on all
  invariants matters, not only the size.
- Full length (50000 epochs, `ones`, 5 seeds 42-46), final e_A / val:
  hill bigger 0.000-0.003 / 0.0008-0.0012 (5/5);
  rh3 bigger 0.000-0.002 / 0.0008-0.0012 (5/5);
  vm25 bigger 0.000-0.002 / 0.0007-0.0010 (5/5);
  hill [64, 64] 0.000-0.002 / 0.0010-0.0017 (5/5).
  All 20 reach the zero pressure eigenvalue (|min/max| <= 2e-6).
  Before (BIGDEC-L2, random encoder start, same seeds): 2-3/5, best val hill
  0.0063, wrong A e_A ~0.19.
- Decision proposed: opt-in encoder start `init = "equal"` (shared code,
  model.py), Hill default unchanged + IDENTICAL check. Open before adopting:
  (1) n > 1: equal rows start identical (decoder breaks the symmetry, but
  untested); (2) Feynman / set a effect; (3) interplay with restart 0's
  reference initialization. Author decides.

## 125. BIGDEC-EQ: opt-in equal encoder start, Stage 1 rerun with the bigger decoder (2026-12-10)

- Goal: check the fix of entry 124 inside the real Stage 1 (all n, 3
  restarts, restart 0 from the reference network) on every data set.
- Code (opt-in, shared): `model.py` `SparseInvariantEncoder.reset_parameters`
  accepts `init = "equal"` (all weights 1/sqrt(d)) and `"equal_first"` (row 0
  only, other rows Xavier). Xavier is drawn first in both, so later
  parameters get the same random numbers as with `"random"` (same as the
  probe of entry 124). Defaults unchanged; `hill_old_vs_new.py HEAD` prints
  IDENTICAL.
- Restart 0 keeps the reference initialization (it overrides the start);
  restarts 1-2 use the equal start (checked in the smoke run configs).
- Configs: `configs/s1_bigdec/feynman_l1_bigdec_equal.toml`,
  `configs/s1_bigdec/sa_bigdec_equal.toml` (only init changed);
  yield via `S1_ENC_INIT=equal experiments/probes/s1_bigdec_yield.py`
  (outputs `experiments/outputs/s1_bigdec_yield_equal/`). Steps in
  `cluster/README.md` (BIGDEC-EQ).
- Open risk: with `"equal"` all rows start identical for n > 1 (decoder
  weights differ per input, so gradients differ, but untested). cb2001
  (needs n = 2) and Feynman n >= 2 test it; fallback `"equal_first"`.
- Success: hill and rh3 pick n = 1 with the bigger decoder and A found in
  the selected restart; other yield surfaces keep n; Feynman correct n
  not below the bigger-decoder random-start result (105/119, set a 68/70).
- Early local check (Mac, cb2001, `S1_ENC_INIT=equal`): val per restart
  (seed 42 = reference init, 43-44 = equal start): n = 1 0.068 / 0.069 /
  0.068; n = 2 0.046 / 0.0040 / 0.0048; n = 3 0.0028 / 0.0056 / 0.0068.
  Reference 0.028. The two n = 2 rows do not stay identical (cosine between
  rows after training 0.06 and 0.22), so the n > 1 risk did not happen.
  Selected n = 3 (random-start bigger decoder: n = 2, curve 0.0032 /
  0.0044): the knee 0.0040 <= 1.25 x 0.0028 fails narrowly, and the n = 3
  best is the reference-init restart, not an equal-start one. One run; the
  n = 2 vs 3 call on cb2001 sits on the knee margin. Wait for Vera.

## 126. BIGDEC-EQ result: bigger decoder + equal encoder start, full Stage 1 (2026-12-11)

- Ran on Vera CPU at a163dc5 (a first submission ran on old code fdb0a48:
  sweeps failed on missing configs, yield reran the random start; that
  rerun was moved to ~/vera_backup on Vera, not used). Replay:
  `experiments/probes/s1_bigdec_replay.py` (now with a "bigeq" column),
  output `experiments/outputs/s1_bigdec_equal_replay.txt`.
- Yield (frozen rule, gate off), selected n and val at that n:
  vm25 1 (0.0007; random start 0.0026), vm100 1 (0.0011; 0.0015),
  hill 1 (0.0010; random start picked no n, n = 1 val 0.0108),
  rh2 1 (0.0073; 0.0055), rh3 1 (0.0005; random start picked n = 2,
  n = 1 val 0.0115), cb2001 2 (0.0021; 0.0032). All six now match the
  [64, 64] choice, with lower n = 1 error than [64, 64] on vm25, vm100,
  hill, rh3 (0.0020, 0.0020, 0.0030, 0.0032). (The local cb2001 run of
  entry 125 picked n = 3 on the knee margin; Vera picks n = 2.)
- Feynman L1 frozen rule correct n: [64, 64] 98, bigger 105, bigger+equal
  102/119 (dev 15, 17, 16/21). Set a: 63, 68, 66/70. bigger vs bigger+equal
  same n in 112/119 and 68/70. The changes are on the knee margin: e.g.
  I_16_6 val(3)/val(4) = 0.0028/0.0022 = 1.27 > 1.25 -> n = 4 (want 3);
  I_12_2 0.0041/0.0032; sa_d08_03 0.0032/0.0020. One clear training miss:
  III_4_33 n = 4 best of 3 restarts 0.0103 vs 0.0012. Newly correct 2,
  newly wrong 5 (Feynman), 0 / 2 (set a). Curves at small n are nearly the
  same because restart 0 (reference initialization) is often the best.
  utol 0.02: 89/119 and 48/70 (same as random start).
- Meaning: the equal start fixes the yield problem completely and is
  neutral-to-slightly-worse on Feynman / set a (-3 and -2, single seed,
  knee-margin flips; project rule: +-2 is noise). Still above [64, 64].
- Missing: A quality of the selected hill / rh3 restarts (checkpoints in
  `results/stage1_bigdec_equal/` on Vera were not in the rsync list; fixed
  in `cluster/README.md`). val 0.0010 / 0.0005 matches the found-A runs of
  entry 124.
- A check (2026-12-11, `hill_structure_quality.py` on stage1_unify,
  stage1_bigdec, stage1_bigdec_equal; `experiments/outputs/hill_structure_quality.txt`),
  e_A at n = 1 per restart (42 = reference init, 43-44 = equal start):
  vm25 0.003 / 0.000 / 0.000; vm100 0.003 / 0.000 / 0.001;
  hill 0.190 / 0.000 / 0.000; rh3 0.221 / 0.000 / 0.000;
  rh2 0.340 / 0.049 / 0.051. Selected restarts: hill 43, rh3 43 (exact A).
  Every equal-start restart finds A; the only misses are restart 0 from the
  reference network (wrong-A basin on hill and rh3), which selection by val
  drops. rh2 (plane stress) never gets below e_A ~0.045 with any decoder or
  start (best [64, 64] 0.045), so that floor is the data, not the start.

## 127. Decision: bigger decoder + equal encoder start is the single network setting (2026-12-11)

- Author decision after entry 126: adopt [256, 256, 256], decoder L2 1e-6,
  `encoder.init = "equal"` for all data (yield, Feynman, set a), without
  more seeds first. Stage 1 rule numbers unchanged.
- No shared-code default changed: old configs (incl. the Hill ladder and
  `configs/adaptive_encoder_rotated_hill.toml`) are untouched, so earlier
  results stay reproducible. New configs:
  `configs/final/feynman.toml` (= feynman_redundant_linear_knee_signed_gate
  + network), `configs/final/sa.toml` (= unified_rule_sa + network),
  `configs/final/yield/{vm25,vm100,hill,rh2,rh3,cb2001,yld2004}.toml`
  (= hill_ladder / cb / yld configs + network + the unified Stage 1 rule
  written into [adaptive]; checked equal to `unified_rule_yield.unified()`
  field by field; device cpu; outputs under results_subdir `final/`).
- `experiments/STAGE1_RULE.md` section 4 updated.
- Consequence: every "ours" paper row must be rerun with the final configs
  (HILL ladder A rows, CB/YLD-A, SA-A, FEY-A and FEY-L1/L2/L3-A); baselines
  (PySR alone, distillation, sparse linear, library) are unaffected.
  Untested so far with the new network: Feynman original, L2, L3, Yld2004.

## 128. DEC-CMP: does the bigger decoder help? And our n rule vs Knut's single utol (2026-12-11)

- Author: answer honestly, without favouring either decoder, whether the
  bigger decoder does any good; and compare our n rule with Knut's single
  utol rule on the new results. Single seed (seeds are a separate question).
  Entry 127's "adopt" is withdrawn as a decision: decoder size is open until
  this is done (configs/final/ stays as files only).
- Confound found: bigger + equal start was compared with [64, 64] + random
  start, so decoder and start changed together. The missing cell is
  [64, 64] + equal start.
- Design (Stage 1 sweeps, every n, both targets for Feynman; Vera CPU;
  steps in `cluster/README.md` DEC-CMP):
  | data | [64,64] random | [64,64] equal | bigger random | bigger equal |
  |---|---|---|---|---|
  | Feynman original | pipeline only | NEW | - | NEW |
  | Feynman L1 | done (fey_l1_s1) | NEW | done | done |
  | Feynman L2, L3 | pipeline only | NEW | - | NEW |
  | set a | done (sa_s1) | NEW | done | done |
  | yield 6 + Yld2004 | done (unified_rule_yield) | NEW | 6 done | 6 done, Yld2004 NEW |
  New configs: `configs/s1_bigdec/feynman_small_equal.toml`,
  `sa_small_equal.toml` (only init changed from the [64, 64] configs, so
  [64, 64] keeps its L2 = 0 on Feynman / set a / CB / Yld, 1e-6 on the Hill
  ladder), `configs/s1_bigdec/yld2004_2090T3.toml` (bigger decoder).
  `s1_bigdec_yield.py`: `S1_DECODER=small` (original configs), yld2004,
  wall time per surface. Feynman sweeps record seconds per target.
- Correct n (fixed before the runs): Feynman L1, L2, L3: n* of
  `fey_l1_s1_analysis.json` (same groups at every level); original inputs:
  n* if n* < d else no reduction; set a: true groups (no reduction if = d);
  yield: the [64, 64] n (vm, hill, rh: 1; cb2001: 2; yld2004: 4) plus A
  found (e_A < 0.02) in the selected restart.
- Question 1, decoder (fixed before the runs): compare [64, 64] + equal with
  bigger + equal. Stage 1 score = correct n per dataset; then Stage 2 only
  (no PySR) on both, and PySR only on equations whose PySR input (snapped
  rows) differs between the two. The bigger decoder "does good" only if it
  recovers more equations, weighed against its training time (seconds
  recorded).
- Question 2, rule (fixed before the runs): on the same saved curves, per
  decoder / start cell, replay (a) our frozen rule (2x reference, floor
  1e-3, knee 1.25 with last-n check, gate 0.04 on Feynman only) and (b)
  Knut's rule: smallest n with train and val NRMSE <= utol, no reduction if
  none (as in `s1_bigdec_replay.py` utol_rule). utol value: one number for
  all data, chosen on the 21 L1 dev equations (the set that fixed 1.25),
  then frozen; also report each dataset's best utol in hindsight (upper
  bound for utol) and how much the best value differs between datasets.
  Then PySR on equations where the two rules give different PySR inputs.
- Status: ready for Vera.

## 129. DEC-CMP result: decoder and rule (2026-12-12)

- Done: all DEC-CMP Stage 1 sweeps on Vera (jobs 10942318, 10942366-10942382, all COMPLETED),
  copied to the Mac. New probe `experiments/probes/dec_cmp_replay.py` replays both rules on the
  saved curves (uses each target's n_max; n >= inputs counts as no reduction, only I_6_2a);
  output `experiments/outputs/dec_cmp_replay.txt`. A check rerun with
  `results/stage1_bigdec_small_equal` (`experiments/outputs/hill_structure_quality.txt`).
  Check: L1 frozen-rule numbers reproduce entry 126 (98 / 105 / 102).
- Q1 (equal start both): correct n [64, 64] vs bigger: original 114/118, L1 98/102, L2 91/92,
  L3 98/99 (of 119), set a 62/66 (of 70), yield 7/6 of 7 (yld2004: bigger picks 3, "correct" 4 is
  the [64, 64] answer). Total 470 vs 483 of 553; picks differ on 61 (bigger-only correct 37,
  [64, 64]-only 24). Stage 1 CPU hours Feynman + set a: 146 vs 291 (2.0x).
  A: [64, 64] + equal finds the exact tensor on all restarts of vm25/vm100/hill/rh3 (e_A <= 0.006);
  rh2 0.04 (as before).
- Q2: utol chosen on 21 L1 dev: 0.032 ([64, 64]), 0.020 (bigger); dev 10/21 vs ours 16/21.
  ours vs utol@dev: 470 vs 374 ([64, 64]), 483 vs 391 (bigger). Best utol in hindsight per dataset:
  399 / 412, still below ours on every dataset. Best utol range per dataset 0.0025 (orig) to 0.063
  (yield); no common value.
- Decision (by entry 128 criteria): Q2 answered at Stage 1: our rule, by 15-25 correct n per dataset.
  Q1 not decided: +13 / 553 at 2x time, flips both ways, Stage 1 only. Next (planned in 128):
  Stage 2 on both decoders for the 61 differing cases + yld2004, PySR where the snapped rows differ.
  The method claim does not need the bigger decoder ([64, 64] + equal start gives the same yield
  result).
- Paths: `experiments/outputs/dec_cmp_replay.txt`, `experiments/ANALYSIS.md` (DEC-CMP section).

## 130. VARCHECK: right variables, not only right n (2026-12-15)

- Author: "correct n" only counts variables; before any claim we must know
  WHICH variables Stages 1-2 found. Do it for every DEC-CMP experiment except
  Yld2004: both decoders ([64, 64] and bigger, equal start), Hill ladder, set a,
  Feynman original / L1 / L2 / L3; for both n rules (ours, utol).
- Why new runs: the Feynman / set a sweeps kept only the curves (models
  deleted), so Stage 2 needs the Stage 1 model at the picked n.
  `experiments/probes/varcheck_fey.py` retrains Stage 1 at each picked n only
  (same config, seed, target, reference, restarts; gate off so the n is always
  trained), runs Stage 2 (snap / graded, config unchanged) and saves dense and
  Stage 2 rows. Local check (feynman_I_12_1, L2, [64, 64]): rerun val 0.0008445
  vs sweep 0.0008445; Stage 2 rows = exactly u1+u2+u5 and u3+u4+u6 (mu, Nn).
  Vera: `cluster/varcheck_array.sbatch`, `cluster/varcheck_submit.sh`
  (10 arrays, 1092 tasks), steps in `cluster/README.md` VARCHECK.
- True variables (fixed before the runs), scored by
  `experiments/probes/varcheck_score.py` on the Mac:
  Feynman (rows linear in the inputs): true space T = span of the formula's
  input gradients on 400 rows (dim = n*); right variables = right n and Stage 2
  row space equal to T (sin of largest principal angle < 1e-3; < 0.05 =
  approximate). set a: T = span of the true quadratic forms over the features
  [x_i, x_i x_j]. No reduction wanted and none made = right. Hill ladder
  (`experiments/probes/varcheck_yield.py`, Stage 2 from the saved Stage 1
  checkpoints, on the Mac): Stage 2 keeps I11 only and e_A < 0.02.
  CB2001 not included (author's list: Hill ladder); Yld2004 excluded.
- Status: Feynman / set a ready for Vera.
- Hill ladder result (Mac, `experiments/outputs/varcheck_yield.txt`): 10/10 right
  variables. Both decoders, all of vm25, vm100, hill, rh2, rh3: Stage 2 keeps
  I11 only and e_A = 0.000. rh2: e_A after Stage 1 0.041 ([64, 64]) / 0.051
  (bigger), after Stage 2 0.000; the earlier "rh2 stays ~0.05" was a Stage 1
  measurement, Stage 2 fixes it. Stage 2 val 0.0012-0.0035, 8-12 min each.

- Feynman / set a result (Vera jobs, 1092/1092 files; scored on the Mac,
  `experiments/outputs/varcheck_score.txt`). Right variables (exact or
  no reduction) / right n, per cell and rule:

  | dataset | [64,64] ours | [64,64] utol | bigger ours | bigger utol |
  |---|---|---|---|---|
  | Feynman orig (119) | 114 / 114 | 95 / 95 | 118 / 118 | 103 / 103 |
  | Feynman L1 (119) | 98 / 98 | 83 / 83 | 102 / 102 | 89 / 89 |
  | Feynman L2 (119) | 91 / 91 | 73 / 73 | 92 / 92 | 70 / 70 |
  | Feynman L3 (119) | 98 / 98 | 74 / 74 | 99 / 99 | 76 / 76 |
  | set a (70) | 29 / 62 | 27 / 43 | 37 / 66 | 35 / 48 |
  | total (546) | 430 / 463 | 352 / 368 | 448 / 477 | 373 / 386 |

  - Feynman: every right-n case has exactly the right variables (sin < 1e-3),
    all levels, both decoders, both rules. Stage 2 repairs Stage 1 in 9
    cases (Stage 1 rows not exact, Stage 2 exact: [64,64] L1 2, L2 2, L3 4;
    bigger L3 1).
  - set a: no wrong variables either. Every right-n case is the true form
    space up to sin 0.001-0.018 ("approximate"); about half are exact. The
    true forms have coefficients in hundredths (e.g. 111/100), which graded
    snapping does not reach; worst on sqrt(q1) + q2 (_07-_09). The 6
    no-reduction cases are d = 2 with 2 groups.
  - Reproducibility: Stage 1 rerun val vs saved sweep val differs > 1% in
    0 / 959 runs.
- Decision: "correct n" equals "correct variables" on Feynman; on set a it
  means right forms with ~1% coefficient error. The DEC-CMP ranking stands
  unchanged: ours > utol in every cell (+78 [64,64], +75 bigger, of 546);
  bigger vs [64,64] +18 at 2x time. Decoder choice still waits for
  PySR on the differing cases (entry 128 plan); Yld2004 later.

## 131. PYSR-DIFF: PySR where decoders or n rules give different inputs (2026-12-15)

- Author: give the Vera code for the next step planned in entry 128: PySR
  only on equations whose PySR input differs, for Q1 (decoder: [64, 64] vs
  bigger, both equal start, our rule) and Q2 (rule: ours vs utol, per decoder).
- Same input = both "no reduction", or same n and same Stage 2 row space
  (sin < 1e-3, VARCHECK rows). Differing equations: Q1 orig 6, L1 14, L2 22,
  L3 10, set a 43 (graded rows differ slightly between decoders); Q2 per
  decoder ([64,64] / bigger) orig 26 / 15, L1 26 / 22, L2 26 / 30,
  L3 27 / 28, set a 27 / 24.
- `experiments/probes/pysr_diff.py --make-tasks` -> `cluster/tasks_pysrdiff.txt`,
  566 distinct PySR inputs (86 PySR alone, the same for both decoders, run
  once). Per task: Stage 1 retrained at n (as VARCHECK), Stage 2, Stage 3
  exactly as `run_pipeline` (config budget: Feynman 1 h, 8 threads; set a
  15 min, 10 threads; same stop condition); n = none -> `run_pysr_baseline`.
  Seed 42. Result: `results/pysrdiff/<level>/<eq>/<cell>_n<n>/result.json`
  (recovery, equation, Stage 2 rows, sin vs VARCHECK rows).
- Mac check (L1 feynman_III_4_33, [64, 64], n 2, PySR cut to 1.2 min):
  Stage 1 val 0.02160 vs 0.02165 on Vera (hardware), rows sin 8e-4; pipeline
  runs end to end. Smoke outputs moved to `results/_smoke/pysrdiff`.
- Vera: `cluster/pysrdiff_array.sbatch`, steps in `cluster/README.md` PYSR-DIFF.
- Scoring (next): per question and dataset, recovered equations on each side,
  counted only over the differing equations; one seed, so differences of
  +-2 are noise.
- Vera run (array 10976621): 21 of the first ~355 tasks FAILED with a Julia
  segfault in the parallel garbage collector (`gc_mark_loop_parallel`,
  signal 11) after PySR had run 3-65 min; random, both arms. Fix:
  `cluster/vera/python` sets JULIA_NUM_GC_THREADS=1 (GC only, results
  unchanged; tasks not yet started pick it up via git pull); `pysr_diff.py`
  clears a stale work folder before a rerun. Failed tasks resubmitted by id.
- Scoring script: `experiments/probes/pysr_diff_score.py` (recovery = numerical, symbolic next to it; only differing equations; counts comparisons with a missing result). Tested on the partial copy (294 / 566 results); numbers wait for the full run.
- With one GC thread, 1 of the 21 reruns (task 240) crashed again, now in jl_gc_alloc (allocation, not parallel marking): a rarer random Julia crash under multithreading. First array: 542 completed, 24 failed (21 + 3 tasks started before the fix). Rerun 240, 380, 419, 422.
- Result (566 / 566, `experiments/outputs/pysr_diff_score.txt`; recovered =
  numerical, fresh relative L2 < 1e-6; only equations whose PySR input differs):

  | question | differ | A recovered | B recovered | A only | B only |
  |---|---|---|---|---|---|
  | Q1 decoder: [64,64] (A) vs bigger (B), our rule | 95 | 28 | 25 | 12 | 9 |
  | Q2 rule, [64,64]: ours (A) vs utol (B) | 132 | 63 | 11 | 53 | 1 |
  | Q2 rule, bigger: ours (A) vs utol (B) | 119 | 59 | 15 | 46 | 2 |

  Per dataset Q1 (A / B): orig 3 / 3, L1 7 / 7, L2 12 / 9, L3 4 / 6, set a 2 / 0.
  Q2 [64,64]: orig 18 / 2, L1 14 / 3, L2 13 / 1, L3 16 / 5, set a 2 / 0.
  Q2 bigger: orig 10 / 0, L1 12 / 2, L2 20 / 7, L3 17 / 6, set a 0 / 0.
- Where only one side recovers, that side had the correct n in 115 / 123
  (Q1 17 / 21, Q2 98 / 102). Typical utol loss: n one too small (e.g. 3 vs 2
  for I_10_7) or a reduction on original inputs where none is wanted.
- set a: almost nothing reaches 1e-6 on either side; pipeline errors median
  4e-4 (76 / 121 below 1e-3), because the forms are ~1% off (VARCHECK), so the
  1e-6 criterion cannot be met. Recovery is the wrong yardstick for set a.
- Stage 1 reproduced VARCHECK in all 480 retrained runs (0 off by > 1%).
  Run time median 64 min Feynman, 23 min set a.
- Decision (entry 128 criteria): Q2 answered again after PySR: our rule,
  by a wide margin on both decoders (+52 and +44 recovered). Q1: the bigger
  decoder does not recover more (25 vs 28 of 95; +-3 is single-seed noise) and
  costs 2x Stage 1 time, so by the pre-registered criterion it does no good;
  [64, 64] + equal start suffices. Author to confirm; Yld2004 still open.

## 132. SNAP-ONLY: what is lost if snap is the only Stage 2 method? (2026-12-16)

- Goal (author): the paper should describe one Stage 2 method, not three
  (gated Hill, graded set a / CB2001, snap Feynman). Snap is the candidate.
  Entry 119 replayed snap on the yield data but stopped at Stage 2; set a
  was never tried with snap. Two runs, both through PySR:
  (1) Hill ladder: gated vs snap Stage 2 from the same seed-42 Stage 1
  checkpoint, each + Stage 3 PySR with the same budget (1 h, numprocs 8,
  the ladder's PySR settings), scored as run_yield_benchmark (fresh surface
  points, recovered if relative L2 < 3.2e-4);
  (2) set a: Stage 1 retrained at VARCHECK's S-ours n (final network,
  [64, 64] + equal start, as PYSR-DIFF), then graded and snap Stage 2 from
  the same checkpoint, each + PySR (0.25 h, as PYSR-DIFF). 59 equations
  (11 without n skipped: PySR alone, the same for both arms).
- Snap = entry 119's "unified" variant: rref, denominators 1 2 3 4 6,
  accepted within 2x of the unrounded rows' frozen refit (floor 1e-3),
  rows at unit spread for the refit, constant inputs dropped, refit 4000
  epochs lr 3e-3 cosine to 1e-5 (set a's own setting).
- Bug found in entry 119's unified variant: the monkeypatch rescaled the
  rows before the exact fractions were taken, so the stored exact rows were
  wrong (vm25, vm100 all zeros; hill, rh3 "2" on I11). Stage 2 metrics were
  right; Stage 3 would have used the wrong J. Fixed by making the two fixes
  opt-in config: `sparsification.snap_unit_spread` (refit at unit spread,
  exact rows stay the rounded ones) and
  `sparsification.snap_drop_constant_inputs`, both default false
  (`config.py`, `sparsify.py`). `hill_old_vs_new.py 26400df`: IDENTICAL.
  Rerun of snap Stage 2 on hill and vm25 reproduces entry 119 (test RMSE
  4.1e-4, 4.70e-4; D = 1, I11) and now stores the exact row I11 (weight 1).
- Code: `experiments/probes/snap_only.py` (task list
  `cluster/tasks_snaponly.txt`, 69 tasks), `cluster/snaponly_array.sbatch`,
  scoring `experiments/probes/snap_only_score.py` ->
  `experiments/outputs/snap_only_score.txt`. Set a smoke test (50 epochs,
  36 s PySR) ran end to end; smoke outputs in `results/_smoke/snaponly/`.
- Status: ready for Vera (steps in `cluster/README.md`, "SNAP-ONLY").
- Vera run 1 (2026-12-16): 49 of 69 tasks finished (all 10 Hill, 39 of 59
  set a). The 20 set a tasks that stopped are exactly those where snap
  rounded to fractions (D = 2: 10, 3: 4, 4: 4, 6: 2); the 3 with D = 1
  finished. Cause: a bug in the probe, not in the pipeline:
  `np.array(exact_rows, dtype=float)` cannot parse "-7/2", so the task
  crashed after snap Stage 2, before snap PySR. Fixed with `Fraction`;
  sa_d02_00 now runs end to end (snap row -7/2 x1^2 + x1 x2 - 5/2 x2^2,
  sin to truth 0.004; smoke in `results/_smoke/snaponly_fix/`). Rerun list
  `cluster/tasks_snaponly_rerun.txt` (20 lines).
- Interim (not final: the 20 missing are the equations where snap
  rounded, so the 39 are biased toward snap falling back to Stage 1 rows):
  Hill: gated 5/5, snap 4/5 (rh2 fails: snap keeps a dense row, fresh L2
  1.2e-3; the other four give the exact row I11, fresh L2 ~4e-5). Set a
  (39): graded 29/39, snap 18/39 recovered at 3.2e-4; 0/39 both at 1e-6.
  Snap rounded in only 3 of these 39 (all D = 1).
- Vera run 2 (2026-12-17): the 20 rerun tasks finished; 69/69 in.
  Scoring `experiments/outputs/snap_only_score.txt`.
- Result, Hill (PySR 1 h, recovered = fresh L2 < 3.2e-4): gated 5/5,
  snap 4/5. Snap gives the exact row I11 (weight 1) on vm25, vm100, hill,
  rh3; on rh2 it keeps a dense 10-term row and PySR misses (fresh L2
  1.2e-3).
- Result, set a (59, PySR 0.25 h): recovered < 3.2e-4: graded 45, snap
  33 (q1/(1+q2) 16 vs 6, sqrt(q1) 19 vs 16, sqrt(q1)+q2 10 vs 11).
  Recovered < 1e-6: graded 0, snap 10 (all sqrt(q1), n = 1: snap rounded
  to the true row, sin 0, fresh L2 1e-8 .. 3e-12). Snap rounded on 23/59
  (D 1: 3, 2: 10, 3: 4, 4: 4, 6: 2); one rounded row is far from the true
  forms (sa_d03_08, sin 0.059). On n = 2 snap almost never rounds and
  falls back to the Stage 1 rows, which carry degree-1 leakage that graded
  removes; that is where snap loses (q1/(1+q2)). sa_d04_05 snap: PySR
  equation is nan on fresh points (sqrt of a negative), counted as a miss.
  Stage 1 reproduces VARCHECK on 59/59.
- Decision: snap alone keeps the Hill core result (hill and rh3, where
  PySR alone fails) and gives exact set a recovery that graded never
  gives, but loses rh2 (which PySR alone solves) and 12 approximate set a
  recoveries. Which Stage 2 the paper uses is the author's call (one seed).

## 133. Decision: [64, 64] decoder for the paper; ablations to the appendix (2026-12-18)

- Goal: fix the Stage 1 network before writing the paper's Stage 1 section.
- Decision (author): the paper uses the smaller decoder, [64, 64] with the
  equal encoder start (entry 131: bigger decoder 25 vs 28 recovered of 95
  differing equations, 2x Stage 1 time). The bigger decoder
  ([256, 256, 256]) goes to the appendix as a decoder-size ablation
  (entries 129, 131). The single-utol rule (entries 116, 129, 131) goes to
  the appendix as a second ablation.
- Writing constraint (author): Stage 1 must read as simple and clear, to
  pre-empt reviewer criticism that it is complex (supervisor raised this
  several times).

## 134. Decision: snap is the only Stage 2 method in the paper (2026-12-18)

- Decision (author): Stage 2 in the paper is snap only. Only experiments
  that work with snap are reported (entry 132, reports/stage2_methods_table.md):
  Feynman ladder; Hill ladder vm25, vm100, hill, rh3. rh2 (dense row) and
  CB2001 (fit 7x worse) are left out for now; more may be added if they
  are made to work with snap. Graded and gated are not described.

## 135. Note: PySR alone on aligned Hill with the full 1 h budget (2026-12-18)

- The author reports that PySR alone on aligned Hill (HILL-B settings) was
  also run for the full 1 h and gave the same result: not recovered, loss
  plateau as in the 1116 s run. With RH3-B-max (92 min, maxsize 150) on
  rotated Hill, both failing PySR-alone cases have at least the 1 h budget
  that ours gets, so the yield comparison is budget-fair.
- Paper: state that PySR alone was given at least the same 1 h budget.

## 136. TENSOR-SNAP: learned A vs true Hill tensor for the paper's snap runs (2026-12-18)

- Goal (author): show in Results how closely the learned structure tensor
  matches the true one on the yield surfaces. The F' cosines (log 61-65)
  were measured on the gated Stage 2 runs; the paper reports snap, whose
  Stage 2 checkpoints stayed on Vera.
- Done: `experiments/probes/tensor_alignment_snap.py` reruns snap Stage 2
  (settings of snap_only.py) from the seed-42 ladder Stage 1 checkpoints
  into `experiments/outputs/tensor_alignment_snap/work/` (SNAP-ONLY result
  files untouched) and compares learned A (Mandel 6x6) with the true M.
  The rerun reproduces the Vera snap rows exactly (I11, raw coefficients
  0.207999 / 0.0524457 / 2.06967 / 2.05537).
- Result (vm25 / vm100 / hill / rh3), 1 - Frobenius cosine:
  after Stage 1 7.7e-5 / 5.7e-5 / 3.6e-5 / 3.6e-5; after snap Stage 2
  6.2e-9 / 6.5e-9 / 3.8e-9 / 2.4e-9. Max entry difference (unit norm)
  5.3e-5 / 5.4e-5 / 3.7e-5 / 3.3e-5. Eigenvalues (scaled by the largest)
  match to 4 digits (hill: 0.53791 0.59763 0.65741 0.79303 1 vs 0.53789
  0.59766 0.65742 0.79297 1); the hydrostatic eigenvalue is 5e-5 (Hill) and
  1.3e-4 (von Mises) instead of 0. rh3 has the same eigenvalues as hill:
  the rotation is carried by the eigenvectors of A.
- Figure: `experiments/probes/plot_tensor_alignment.py` ->
  `paper/ijcai27/figures/tensor_alignment.pdf` (true M, learned A for rh3;
  all entries learned vs true for the four surfaces).
- The second-order tensor a enters only I4-I10, which Stage 2 removes on
  all four surfaces, and none of the true surfaces depends on it: a has
  no ground truth here and is not reported.
- No shared code changed.

- Error floor of c*sqrt(s:A:s) vs truth from the learned tensor alone (5000 random directions): vm25 3.6e-5, vm100 3.8e-5, hill 2.6e-5, rh3 2.3e-5; the pipeline fresh error is 3.9-4.3e-5, so most of it is tensor precision.

## 137. Pre-submission review of the paper draft for IJCAI-27 AI4Science (2026-12-19)

- Goal (author): reviewer-style assessment of the draft PDF
  (`~/Downloads/invariant_generator_paper_draft.pdf`) for the IJCAI-27
  AI4Science track, with the track's rules checked on the official pages.
- Output: `paper/ijcai27/REVIEW_2026-12-19.md` (track rules, desk-reject
  risks, three mock reviews, draft-vs-record mismatches, prioritised plan).
- Key facts: full paper 11 Jan 2027 (abstract 4 Jan on the main track;
  confirm for AI4Science); no rebuttal in AI4Science; track-fit desk reject
  and no transfer to the main track; IJCAI generative-AI policy forbids AI
  writing the text (polishing only) and requires a Use of AI statement for
  AI-assisted code / experiments / analysis.
- Main findings: PDF not anonymous and unfinished (desk reject as is);
  single seed (McNemar exact on the existing seed: p = 1.5e-10 / 1.3e-12 /
  7.9e-9 for L1 / L2 / L3); missing baselines that already exist (yield
  C / D / E); uncited close prior work (Kahlmeyer et al. AAAI 2025, SRSD
  dummy, ST-GPSR CMAME 2026); Hill solvable by linear least squares on y^2
  (ANALYSIS.md) must be addressed in the paper; network setting / Stage 1
  rule of the reported runs differ from the method text (ladder random
  start, yield one start and old rule, ablations equal start).
- No code or experiment changed. Decisions are the author's.

## 138. PAPER-RUNS: seeds, yield with the final setting, gradient-subspace baseline (2026-12-20)

- Decision (author, 2026-12-20): the paper describes the network that
  produced the ladder: [64, 64], random encoder start, 3 restarts per n
  (restart 0 from the reference gradients). This replaces the equal start
  of entry 133 for the paper text; the equal start stays as what the bigger
  decoder needs (appendix ablations ran with it, say so).
- Three runs prepared for Vera (allocation ends 1 Jan):
  1. PAPER-SEEDS: Feynman ladder original / L1 / L2 / L3, both arms, seeds
     43-46 (5 seeds with 42). Ours = `configs/feynman_redundant_linear_knee_signed_gate.toml`
     (frozen rule; the seed-42 ladder numbers are this rule), PySR alone =
     `configs/feynman_pysr_paper.toml`; 8 cores, PySR 1 h, as seed 42. Only
     training init and the PySR seed change (data split fixed). Task lists
     `cluster/tasks_seeds_<level>.txt`, 476 each, seed-major.
     Why 5 seeds: SRBench uses 10 runs per problem, most ML papers 3-5;
     our LLM-SRBench run used 5. Cost per extra seed (from the seed-42
     timings): ours 184 + PySR alone 285 task-hours = ~3,750 core-hours;
     10 seeds would need ~34,000 core-hours, not possible before 1 Jan.
     Submitted in two halves (seeds 43-44, then 45-46) so 3 seeds land
     first if the allocation runs short.
  2. PAPER-YIELD: vm25, vm100, hill, rh3 with the paper's final setting
     (unified Stage 1 rule of entry 114: NRMSE, 2x reference, knee 1.25 with
     last-n check, no gate, 3 restarts with reference start; snap Stage 2
     with the SNAP-ONLY settings; PySR 1 h). Configs `configs/paper/yield/`,
     generated from `configs/hill_ladder/` (diff = only those keys). Ours
     seeds 42-46 (20 tasks), PySR alone seeds 43-46 (16 tasks; seed 42
     exists). Fixes the mismatch that the yield Stage 1 used one start and
     the old RMSE rule.
  3. GRAD-SUB: "is the trained encoder needed?" Encoder rows = top-n right
     singular vectors of the reference MLP's input gradients (the start of
     ours' restart 0), n = ours' n, same target choice, same snap Stage 2
     (frozen-row refits) and Stage 3 (PySR 1 h). 322 tasks = every equation
     ours reduces at seed 42 (orig 6, L1 108, L2 103, L3 105; n from the
     exact replay of the frozen rule). Probe `experiments/probes/grad_subspace.py`,
     `cluster/gradsub_array.sbatch`.
- Code: `experiments/probes/paper_runs_make.py` (task lists, configs, config
  checks), `cluster/paper_runs_submit.sh` (yield | gradsub | seeds1 |
  seeds2). No shared code changed (new probe, configs, task lists only).
- Smoke tests (Mac, outputs in `results/_smoke/`): GRAD-SUB on L1 I_12_1
  (n = 2): encoder = gradient rows (max diff 1.7e-8), same target as ours,
  snap D = 1 rows u1+u4, u2+u3 (as ours), PySR J2*J1, recovered.
  PAPER-YIELD hill with Stage 1 cut to 1000 epochs: ran end to end, ours
  and PySR alone with fresh scores; 1000 epochs took 281 s, so full Stage 1
  can take up to ~4 h (wall time 12 h). Submit script dry-run with a fake
  sbatch: all 11 arrays get the intended settings.
- Estimated total: ~15,000 core-hours (Feynman, 4 seeds) + up to ~2,000
  (yield) + ~1,300 (GRAD-SUB).
- Status: ready for Vera (`cluster/README.md`, "PAPER-RUNS").

## 139. PAPER-RUNS hit the Vera home file quota; rerun of failed tasks only (2026-12-20)

- What happened: all PAPER-RUNS arrays were submitted together (~360 tasks
  running at once, ~100 temporary files each). The Vera home quota (60,000
  files; space was fine, 22 of 30 GiB) filled and every running task failed
  with `OSError: [Errno 122] Disk quota exceeded` (author's sacct and log
  greps). `C3SE_quota`: 60,018 / 60,000 files.
- sacct (from 2026-12-18): finished vs failed per array: gradsub 117 / 205;
  paper-yield-a 0 / 20 (the run itself finished; writing
  benchmark_summary.json at the end failed); paper-yield-b 16 / 0;
  seeds-orig-a 249 / 227, orig-b 116 / 360, L1-a 101 / 375, L1-b 42 / 434,
  L2-a 81 / 395, L2-b 8 / 468, L3-a 40 / 436, L3-b 14 / 462. Finished
  summary counts on disk match the COMPLETED counts.
- File use (du --inodes): results/feynman_benchmark 16,037 (finished
  tasks plus the folders failed tasks left), cluster/logs 4,848,
  results/pysrdiff 2,382, varcheck 2,197, snaponly 510 (all three already
  on the Mac), .julia 5,427, editor caches ~7,000.
- Fix: `cluster/paper_runs_rerun.sh` (check | clean | pack | submit).
  check counts failed tasks and the files they left; clean deletes only
  failed tasks' output folders; pack turns cluster/logs and the three
  Mac-copied result folders into .tar.gz files in archive_vera/ (removed
  only after the archive reads back); submit resubmits only failed tasks
  (missing summary, or a summary mentioning the quota error) with
  MAXRUN=8 running per array (~80 at once, ~8,000 temporary files at peak).
  Tested on the Mac with fake results and a fake sbatch: finished tasks
  kept, partial and quota-error tasks removed and resubmitted, the complete
  paper-yield-b array not resubmitted.
- Lesson: on Vera, keep the total number of running tasks below ~100.
- Rerun status (2026-12-22): paper-yield-a 20 / 20, seeds-orig-a and L3-a
  complete; PySR-alone L1-L3 still running (233 not done). No quota errors
  seen in the rerun logs read so far (53,837 / 60,000 files). The failures
  shown are Julia crashes inside SymbolicRegression (segmentation fault or
  abort after 8-32 min; L3-b tasks 392, 393, 395 and orig-b 122 visible in
  the author's screenshot), consistent with the rare random crash of entry
  131 that remains with one GC thread. The arrays ours had finished with 2
  (L1) and 1 (L2) failures, GRAD-SUB 1, cause not yet read from their logs.
  Plan: when the queue is empty, check, clean, submit again with the same
  seeds, until check reports 0. A crashed task is missing data, never a
  "not recovered".

## 140. PAPER-RUNS results: Feynman seeds hold, GRAD-SUB ties with ours, yield is not seed-robust with the random start (2026-12-24)

- Data: rerun complete except one Feynman task (L1, seed 43, I_44_4, ours;
  Julia segfault twice at least, resubmitted). Missing, not "not recovered";
  left out of both arms for that seed.
- Scoring: `experiments/probes/paper_runs_score.py` ->
  `experiments/outputs/paper_runs_score.txt`; tables in
  `reports/paper_runs_results.md`. Reproduces the seed-42 ladder (92/91/80/83
  vs 93/54/36/52).
- PAPER-SEEDS (5 seeds, mean +- sd, PySR alone -> ours): original 75.1 +- 3.2
  -> 75.5 +- 2.5%; L1 42.3 +- 5.1 -> 71.9 +- 5.0; L2 24.0 +- 3.6 -> 65.2 +-
  3.3; L3 43.2 +- 1.1 -> 68.7 +- 2.3. Difference with 95% bootstrap over
  equations: +0.3 [-1.0, +1.5], +29.6 [+23.7, +35.9], +41.2 [+34.1, +48.4],
  +25.5 [+19.8, +31.6]. Per-seed McNemar p <= 1.1e-5 on L1-L3 in all seeds.
- Machine: seed 42 of original / L1 / L2 ran on Arrhenius, the rest on Vera
  (entry 99); PySR alone needs a median 1.05-1.6x longer on Vera on L1 / L2 /
  original and scores lower there under the 1 h cap (L2 25-28 vs 36). Both
  arms of a seed ran on the same machine, so the comparison is paired; the
  seed-42 absolute numbers are the high end.
- GRAD-SUB (322 equations, seed 42): 236 recovered, ours 246 (seed 42,
  Arrhenius) and 236.0 on average for seeds 43-46 (Vera, as GRAD-SUB), PySR
  alone 135. Same Stage 2 row space as ours on 305 / 322; every one of the 38
  equations where the two outcomes differ has the same rows, so the
  differences are PySR noise, including L1 (12 vs 2, p 0.013). Where n is
  right (275 on L1-L3) both have the exact true rows on 275 / 275.
  => On Feynman, training the encoder adds nothing over reading the rows off
  the reference gradients, once n is known. n came from ours' sweep. Reading
  n off the spectrum (largest gap) is right on 259 / 316, ours 275 / 316 (on
  the equations ours compresses, which favours ours).
- PAPER-YIELD, ours recovered (L2 < 3.2e-4) / I11 is the only variable:
  vm25 3 / 2, vm100 4 / 2, hill 5 / 4, rh3 2 / 2 of 5. PySR alone (seeds
  43-46): vm 8 / 8, hill 0 / 4, rh3 0 / 4. rh3 misses: seeds 44, 45 at
  3.4e-4 and 3.3e-4 (just above the threshold), seed 43 at 3.9e-3 (n = 2).
  PySR alone on rh3: 4.3e-2 to 6.5e-2. Median error ours vs PySR alone: hill
  3.3e-5 vs 8.8e-3, rh3 3.3e-4 vs 4.5e-2.
- Cause 1, the encoder start. At n = 1 a run either finds A (val ~0.001-0.01)
  or stalls at val ~0.06-0.07. Stalled: 11 of 24 random starts (6 distinct
  seeds x 4 surfaces) and 9 of 20 reference starts. Seed 43 stalls in all
  three restarts on all four surfaces, so n = 2-3 is chosen. This is the
  mechanism of entry 124 (weight on I11 near zero at the start); entries 124
  and 126-129 already had the equal start fixing it. Entry 138 chose the
  random start from the Feynman evidence (equal and random tie there) and
  overlooked the yield evidence. That choice was wrong for yield.
- Cause 2, snap keeps negligible terms. Check on the Mac
  (`experiments/probes/equal_start_snap.py`, equal-start Stage 1 checkpoints
  of DEC-CMP, seed 42, paper snap settings, no PySR): A exact on 4 / 4
  surfaces (1 - cos 4e-9 to 1.3e-8) and the encoded variable has error
  2.1e-5 to 2.7e-5 (threshold 3.2e-4), but the row is I11 alone only on hill;
  vm25, vm100, rh3 keep 2-4 extra terms (e.g. 36 I11 + 12 I7 + 7 I6 + 3 I5 +
  I4) whose share of J1 is 0.0%. snap rounds coefficients without looking at
  the size of the term. With the random start the extra terms are real
  (31-38% of J1, `experiments/probes/yield_row_diagnosis.py`), and A is ~1000x
  less exact.
- Decision needed (author): rerun ours on yield with the equal start (20
  tasks), with an opt-in snap step that drops terms of negligible size before
  rounding. PySR alone does not need a rerun. Nothing in shared code changed.

## 141. Why ours is below 75% on L1-L3, and one final setting that fixes it and yield (2026-12-24)

- Author: yield must be 5/5 on every surface; L1-L3 should reach the original
  75%, because the right variables make the problem the original one.
- Where L1-L3 lose (`experiments/probes/ladder_loss_buckets.py` ->
  `experiments/outputs/ladder_loss_buckets.txt`, seeds 43-46, ceiling = PySR
  alone on the ORIGINAL inputs, same seed, 74.4%): with the right n and rows
  ours equals the ceiling (L1 295 vs 297, L2 279 vs 284, L3 285 vs 289). The
  avoidable loss is Stage 1: no reduction (45 / 64 / 59 of ~476 runs per
  level; ours 13 / 6 / 15 recovered, ceiling 25 / 38 / 36), then n too small
  (lost 7 / 9 / 7, mostly test_7, test_12). The PySR 1 h cap loses 22 / 22 /
  23 but the same noise gains 21 / 18 / 19 back.
- Why no reduction: the fit gate (0.04) looks at the full-input reference, and
  that network is the weak one. The encoder at the true n fits well where the
  reference does not (big decoder, L2: I_50_26 0.34 vs 0.008, I_30_3 0.54 vs
  0.014, III_15_12 0.84 vs 0.013). Entry 112 missed this: its replay used
  sweeps that had stopped early because of the poor reference.
- Fix, Stage 1 (opt-in `adaptive.reference_threshold_cap`, 0 = off): no gate;
  pass n if e_n <= max(min(2 e_ref, 0.04), 1e-3); knee and last-n check as
  before. Replay on the full DEC-CMP sweeps (`capped_rule_replay.py`, seed 42),
  right n orig / L1 / L2 / L3 of 119, set a of 70:
  [64,64] gate 114 / 98 / 91 / 98, 62 -> cap 114 / 102 / 100 / 105, 62;
  [256]*3 gate 118 / 102 / 92 / 99, 66 -> cap 117 / 108 / 103 / 109, 66.
  Flat for caps 0.02-0.07. The gate needed a Feynman-only exception; the cap
  leaves set a unchanged, so one rule can serve all data.
- With the cap the bigger decoder now helps Feynman (+6 / +3 / +4 right n; it
  fits the oscillating formulas). Decision 133 (tie) was made with the gate,
  which hid this. Entry 137's mismatch (different networks) also goes away.
- Forecast (`capped_rule_forecast.py`, not a result): cap + [256]*3 L1 70.6, L2
  71.4, L3 71.4%, counting every too-small n as lost and without the log(-y)
  target the real config has (III_19_51, test_9: up to +1.3). The same recipe
  gives 69.3-69.7 / 64.5-65.5 / 68.7-68.9 for the frozen rule, real 70.7 / 64.7
  / 68.5. So expect ~71-73%, ceiling 74.4. What stays: test_7 (one term
  below network precision), test_19, III_8_54 (sin^2 over ~4 periods), test_12.
- Tried, not adopted: the reference with a full-width encoder
  (`fullwidth_reference_probe.py`, L2, one seed): does not fix [64,64], mostly
  fixes [256]*3 (I_50_26 0.34 -> 0.011). The cap covers the same equations and
  is checked on every saved sweep.
- Fix, yield: equal encoder start (entries 124-126: A found 5/5 seeds on hill,
  rh3, vm25 with [256]*3 and on hill with [64,64]). vm100 has one seed only.
- Fix, Stage 2 (opt-in `sparsification.snap_min_term_share`, 0 = off): before
  RREF drop inputs whose term varies less than 1% of the row's largest term.
  Size must be measured on the data: the extra I4-I7 terms have normalized
  weights 0.06-0.43, but their learned tensor shrank and the terms are <= 5e-4
  of I11. On Feynman (saved VARCHECK rows, `term_share_feynman.py`) the
  smallest true share is 0.095 on orig / L1 / L2, so 1% is safe there.
- PAPER-FINAL = one setting for all data: [256, 256, 256], L2 1e-6, equal
  start, cap 0.04, snap + 1% drop. Configs `configs/paper/final/`
  (`experiments/probes/paper_final_make.py` writes them and checks that only
  these keys changed). `cluster/paper_final.sh`: ours yield 20 tasks, ours
  ladder 4 x 119 x 5 seeds, PySR alone seed 42 on orig / L1 / L2 again so the
  whole ladder is on one machine. Submit script dry-run with fake sbatch.
- Shared code changed (config.py, adaptive.py, sparsify.py): all test files
  pass, `hill_old_vs_new.py 9bd3561` prints IDENTICAL. A first version with
  default None broke four test_benchmark tests (TOML writer); default is 0.
- Honest: this rule was chosen after seeing the ladder, L3 included, so L3 is
  no longer held out. In its favour: flat in the cap, set a unchanged, a rule is
  removed rather than added. A clean check would be a fresh data seed.
- Checks on the Mac (2026-12-24): snap + 1% drop from the equal-start [64,64]
  Stage 1 checkpoints (seed 42, `equal_start_snap.py <case> 0.01` ->
  `experiments/outputs/equal_start_snap_drop/`): row = I11 alone on 4 / 4
  surfaces (without the drop 1 / 4), 1 - cos 3.5e-9 to 3.8e-9, val 0.0013.
  Final hill config end to end through `run_yield_benchmark.py` with 150
  epochs and 1 min PySR (seed 43): runs, settings reach the checkpoints
  (smoke test only, no accuracy meaning). Yield step cleared for Vera.
- Feynman check on the Mac (`paper_final_check.py`, Stages 1-2 of the final
  config, seed 43, 7 equations the gate blocked in the seed-43 run or nearly
  always blocks -> `experiments/outputs/paper_final_check/`): 7 / 7 right
  variables with exact rows: L2 III_15_12, I_30_3, II_6_15b, I_40_1; L3
  I_13_12, I_50_26; L2 I_29_16 with n = 3 (x1, x2, theta1 - theta2, its true
  number of variables). References there up to 0.84, chosen n 0.007-0.014.
  Stage 1 took 30-38 min per equation on the busy Mac. Feynman step cleared.
- File quota estimate for Vera (measured on the test task: ~5 files per
  training, 77 for a 12-training task; mean 17 trainings per L2 task): running
  ~6,000 (56 at once), finished ~8,200, logs ~2,800, yield ~1,800 = ~19,000
  files. Start the Feynman arrays only when `C3SE_quota` shows at most ~38,000;
  `paper_final.sh packold` zips the older Feynman run folders if needed.
- Submitted on Vera 2026-12-24 (author): final-yield 11096729 (20 tasks, all
  running), ours L1 / L2 / L3 / orig 11096749-11096752 (595 each, 14 at once),
  PySR alone seed 42 orig / L1 / L2 11096753-11096755 (119 each, 6 at once).
  Files after packing: 33,026 / 60,000, expected peak ~52,000.

## 142. PAPER-FINAL scored: yield 5/5 everywhere, L1-L3 at 70.6 / 68.7 / 71.6% (2026-12-26)

- All 2,757 tasks finished; 5 Feynman tasks (jobs 11096749_444, _513,
  11096750_331, _468, 11096751_567) had state FAILED and passed on a rerun with
  the same command and seeds. Cause not looked up in the logs.
- Table `reports/paper_final_results.md`; probes `paper_final_score.py`,
  `paper_final_yield_rows.py`, `paper_final_losses.py`, outputs of the same
  names in `experiments/outputs/`.
- Yield: recovered 5 / 5 on vm25, vm100, hill, rh3 (random start: 3, 4, 5, 2).
  True Hill tensor in 20 / 20 runs (1 - cos <= 3.7e-7). Row = I11 alone in 16 /
  20. The other 4 (vm25, vm100, rh3 seed 46; hill seed 43) also carry I2, I6, I7
  (vm25 also I1, I4, I5) terms that are each large (up to 90% of the I11 term)
  but cancel: their sum is 0.35 / 0.004 / 0.06 / 0.04% of the I11 term. Reason: a
  second-order tensor a near the identity makes I6 and I7 copies of I2 (I4, I5
  of I1). The 1% drop looks at one term at a time, so it cannot see this.
- Feynman (PySR alone -> ours, original inputs 74.3): orig 74.3 -> 73.9, L1 42.7
  -> 70.6, L2 23.2 -> 68.7, L3 43.2 -> 71.6. Ours restores 88 / 89 / 91% of what
  the redundant inputs cost. Gap to the original inputs -3.7 / -5.5 / -2.7
  points (interval includes 0 only on L3). Forecast was ~71-73: L2 is below it.
- Same seeds 43-46, old -> new setting: L1 336 -> 341, L2 308 -> 328, L3 326 ->
  340 (ceiling 353 / 354 / 354); right variables 381 -> 391, 363 -> 388, 372 ->
  399. L1's +5 is within noise.
- With the right variables ours = the original inputs: 1132 vs 1144 of 1474.
- What stays lost: n one too small on test_7 and test_19 (nearly every seed),
  II_36_38, test_12; III_8_54 (no network fits it); on L2 also n one too large
  on scattered equations (12 lost runs), where the network at the true n
  trained worse than at n + 1.
- Not tuned further: every remaining change would be fitted to these results.
- Open: GRAD-SUB (entry 140) used the old n and the old reference network, so it
  no longer matches ours. A rerun with the new n and network is needed before it
  goes next to these numbers.

## 143. FEY-D: sparse linear regression on the Feynman ladder (2026-12-27)

- Goal: the author asked how we differ from sparse regression, which solves every yield surface tested. It had
  never been run on Feynman.
- `experiments/probes/fey_sparse_linear.py` (Mac, no PySR, no shared code changed): same library, thresholds and
  hold-out rule as `run_sparse_linear`; matches it on 3 equations (I_12_1 orig / L1, I_9_18 L2). Two stronger
  versions added: degree up to 6 (<= 1500 terms) and a power law in log space. Recovered if any version is
  < 1e-6 on the same fresh samples.
- Recovered: original 44, L1 18, L2 16, L3 16 of 119 (37.0 / 15.1 / 13.4 / 13.4%); ours 73.9 / 70.6 / 68.7 /
  71.6%. Degree 3 alone: 15 at every level.
- Splitting does not hurt the polynomial part (a split polynomial is still a polynomial, with more terms: I_8_14
  has 6 terms on the original inputs and 42 on L2) but removes the power law: some split parts are negative, so
  the log cannot be taken, and a product of sums is not a power law.
- Per equation (`fey_sparse_vs_ours.py`): on L1-L3 ours (>= 3 of 5 seeds) recovers 70 / 68 / 68 equations that
  sparse regression does not; the reverse is 1 / 1 / 0 (III_10_19, I_13_4).
- Not tested: libraries with ratios, sines or exponentials (SINDy-PI and similar).
- Decision: include as a baseline on Feynman and yield. `experiments/runs/FEY-D/`.

## 144. PCA cannot find the right variables; GRAD-FINAL prepared (2026-12-27)

- Author's questions: is ours just sparse regression + PySR, and why not PCA + PySR.
- PCA-SUB (`experiments/probes/pca_subspace.py`, Mac, no network, no PySR): PCA of the inputs is given the true
  n. Its top n components contain the needed variables on 0 / 10 original, 0 / 119 L1, 0 / 119 L2, 0 / 119 L3
  problems (n < inputs), plain or standardized; the bottom n: also 0. The top n explain a median 25 / 18 / 24% of
  the worst needed variable on L1 / L2 / L3. Holding all of them exactly needs all components, i.e. no
  reduction. Stresses (vm25, vm100, hill, rh3): every component has 13-24% of the variance, nothing to drop.
- Reason: PCA never sees y. On L1 (w = x - z) the largest spread is along w - z, which y does not depend on.
- No PCA + PySR run: without the right variables an exact formula (1e-6) is not available to PySR.
- The text of Cranmer 2020 (ar5iv 2006.11287, searched) does not mention PCA; it uses a bottleneck, L1 or KL.
- GRAD-FINAL (replaces GRAD-SUB): `grad_subspace.py --final` = final config, one result file per task;
  `experiments/probes/grad_final_make.py` -> `cluster/tasks_grad_final.txt`, 1824 tasks (every run ours reduces,
  its n, seeds 42-46; L1 589, L2 584, L3 587, orig 64); `cluster/grad_final.sh` pack | run | check. The script
  was dry-run with fake SLURM commands. No shared code changed.

## 145. GRAD-FINAL scored: the gradient baseline ties with ours on Feynman (2026-12-28)

- 1824 / 1824 results from Vera (1 task crashed in Julia and was rerun). `grad_final_score.py`; independent recount and
  two extra checks in `experiments/probes/grad_final_checks.py`; outputs of the same names in
  `experiments/outputs/`. No shared code changed.
- What it is: ours with the encoder training removed. Encoder rows = top directions of a normal network's slopes
  (known as active subspaces); OUR n, OUR snap and the same PySR step.
- Recovered, PySR alone / gradient / ours: orig 74.3 / 74.3 / 73.9, L1 42.7 / 72.9 / 70.6, L2 23.2 / 69.2 / 68.7,
  L3 43.2 / 71.1 / 71.6%. Ours - gradient: -0.3 [-1.0, +0.3], -2.4 [-5.0, +0.3], -0.5 [-3.4, +2.5], +0.5 [-2.4, +3.2].
  A tie at every level.
- Exact rows when reduced (L1 / L2 / L3): ours 538 / 531 / 543, gradient 538 / 528 / 541, of 589 / 584 / 587 runs.
  Where PySR gets the same inputs (1557 runs on L1-L3) ours recovers 1165, gradient 1180: search noise.
- n from the slopes alone, right on L1-L3 (1760 runs ours reduces, which favours ours): our sweep 1614 (92%),
  largest gap 1490 (85%), best single cutoff chosen with the answers known 1480 (84%).
- Yield, exact algebra on the data (y^2 = s'Ms fits to 1e-14): M has rank 5 on vm25, vm100, hill, rh3. So linear
  combinations of the 6 stresses cannot go below 5 variables; ours gives PySR 1 (I11 with a learned tensor).
  Not tested: PySR on those 5 directions. In them y^2 is close to a weighted sum of 5 squares (off-diagonal
  share 0 on vm, 3.6-3.7% on hill and rh3), so a failure of PySR there must not be assumed.
- Decision: report it as an ablation ("ours without encoder training"). Do not claim that encoder training is
  needed on Feynman.

## 146. Hill in the 5 gradient directions: the short formula is not enough (2026-12-28)

- Follow-up to the open point of entry 145. `experiments/probes/grad_yield_five.py`, exact slopes from the data's
  quadratic form, no network, no PySR.
- Best "square root of 5 weighted squares" in those directions: error 9.5e-3 on hill, 1.0e-2 on rh3 (vm25: exact).
  Recovery needs 3.2e-4, so the 10 small cross terms are needed too: 15 terms (raw stresses: hill 9, rh3 21).
- Expectation: PySR (maxsize 40) gets to about 1% but does not recover hill or rh3 from the 5 variables. Not run.

## 147. Paper section 5.2: sparse regression on all four surfaces, Figure 2 redrawn (2026-12-30)

- Sparse regression (`scripts/run_yield_benchmark.py --arms sparse_linear`, final configs, seed 42,
  `results/yield_benchmark/paper_final_d/`), relative L2 on fresh states: vm25 2.9e-11 (9 terms), vm100 2.9e-11 (9),
  hill 3.8e-11 (9), rh3 3.4e-11 (21); 0.08 s each. vm100 was the missing case.
- Final runs, unit-norm A vs true tensor, 5 seeds: hill and rh3 1 - cos <= 1.4e-8, entries within 8e-5, eigenvalues
  within about 1e-4; vm25 and vm100 1 - cos <= 3.7e-7, entries within 3e-4.
- Corrections to the draft: PySR alone on rh3 does find some cross terms (seeds 43-46); yield data are 6,000 samples
  (5,400 training, 600 held out), not 5,000. The supplement still has the old settings.
- Figure 2 from the final runs: `experiments/probes/plot_tensor_alignment_final.py` ->
  `paper/ijcai27/figures/tensor_alignment_final.pdf`.

## 148. One ablation table for section 5.3 (2026-12-30)

- `experiments/probes/paper_ablation_table.py` -> `experiments/outputs/paper_ablation_table.txt`: Stage 1 variants at
  the final setting, replayed on the saved full sweeps (seed 42, no training). Right n of 119, orig / L1 / L2 / L3:
  ours 117 / 108 / 103 / 109 (437 of 476); without test 4 (one more variable) 116 / 101 / 91 / 94 (402); without
  test 3 (reference) 99 / 91 / 88 / 89 (367); without the 0.04 cap 117 / 106 / 99 / 106 (428); one fixed tolerance
  (0.02, chosen on L1 dev) 103 / 89 / 70 / 76 (338), best per level in hindsight 358; [64, 64] 421.
- Dropping a test makes n too small: 58 and 101 of 476, against 12 for ours.
- Plan for the paper: main text = encoder training (GRAD-FINAL) + the Stage 1 tests in one table; decoder size, r,
  kappa and the cap go to the supplement.
- Caveats: one seed; the constants of our rule were chosen on this ladder. No ablation of Stage 2 exists.
