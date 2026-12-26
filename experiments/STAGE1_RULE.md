# Stage 1: choosing the bottleneck size n (reference for the paper)

> **FINAL since 2026-12-26 (RESEARCH_LOG 141-142, PAPER-FINAL). This box overrides everything below.**
> One setting for all data: MLP [256, 256, 256], decoder L2 1e-6, encoder started with equal weights, 3
> restarts per n (restart 0 from the reference gradients).
> Rule: take the smallest n with e_n <= max(min(2 e_ref, 0.04), 1e-3) and e_n <= 1.25 e_(n+1) (for n = d - 1
> the next size is the reference). There is **no fit gate** and no Feynman-only exception: a badly fitting
> reference no longer stops Stage 1, each n must fit well by itself.
> Config: `reference_threshold_cap = 0.04`, `reference_fit_gate` unset, `encoder.init = "equal"`;
> `configs/paper/final/`. Results: `reports/paper_final_results.md`.
> Caveat for the paper: this rule was fixed after seeing L1-L3, so L3 is not held out; results are flat for
> caps 0.02-0.07. Sections 3.6, 4 and 5 below describe the older setting.

Self-contained summary of the final Stage 1 rule, why each part exists,
how each number was chosen, and the evidence. Written 2026-12-07 from
RESEARCH_LOG entries 77, 87-95, 102-114. Single seed (42) throughout unless
stated; differences of +-2 equations are PySR search noise.

## 1. What Stage 1 does

Stage 1 decides how many encoded variables n PySR should receive. For each
candidate n, an MLP with a linear encoder bottleneck of width n
(z = W x, W in R^{n x d}, followed by a fixed MLP regressor) is trained on
(x, y). Stage 1 picks the smallest n at which the bottleneck network
predicts y about as well as possible. Stage 2 then makes the n rows of W
exact (snapped fractions / invariants), and Stage 3 runs PySR on the n
encoded variables. If Stage 1 picks no n, PySR gets the original inputs
unchanged ("no reduction"; the result is PySR alone on those inputs).

- Encoder rows are linear in the input features. On the Feynman ladder the
  features are the raw inputs, so rows are sums like m1 + m2 or
  theta1 - theta2 (they cannot form products like G*rho). On yield data the
  features are the stress-polynomial invariant pool.
- Fixed MLP (author decision): the regressor is the same for every
  dataset, hidden layers [64, 64]; the architecture is not tuned per
  dataset. (Epoch budgets still differ by config: CB/Yld 4000, Feynman and
  synthetic set a 3000, the Hill ladder configs longer.)
- Each n is trained with 3 random restarts (best validation error kept);
  restart 0 is initialized from the top gradient directions of the
  reference network (`reference_init`).

## 2. The error measure

NRMSE = RMSE / std(y), on the validation split. It is scale-free: a
dataset's units do not matter. Used only inside Stage 1 (choosing n) and
Stage 2 (accepting a snapped basis); PySR and the recovery scoring use
their own measures. Both tests below compare two NRMSEs on the same data,
so std(y) cancels; only the optional gate (section 3.4) compares NRMSE with
a fixed number.

## 3. The rule (final, one rule for all datasets)

Sweep n = 1, 2, ..., d - 1 (d = number of inputs; n = d would be no
compression). Before the sweep, train the **reference**: the same MLP with
no bottleneck (all d inputs). Then accept the smallest n that passes both:

### 3.1 Test 1, "good enough": within 2x of the reference

val(n) <= max(2 x val(reference), 1e-3).

- Why: the reference shows the best fit this MLP can reach on these data,
  so "good" is measured relative to what is attainable, not against a fixed
  threshold that would need tuning per dataset (the old rules did:
  Hill RMSE < 0.01, set a NRMSE < 0.005 tuned on 3 problems).
- The floor 1e-3 prevents demanding precision below MLP noise when the
  reference fits almost perfectly.

### 3.2 Test 2, "knee": one more variable no longer helps

val(n) <= 1.25 x val(n + 1). n + 1 is trained to check this.

- Why: test 1 alone is loose. A wrong compression that damages only a
  small part of the target can stay within 2x. Example test_7,
  H = sqrt(8 pi G rho / 3 - alpha c^2 / d^2): the second term is small, so
  merging inputs it depends on raises the error only from 0.0032
  (reference) to 0.0041 (n = 4), within 2x, but the full network is still
  1.3x better.
- How 1.25 was chosen (FEY-L1-S1, RESEARCH_LOG 90): on 21 development
  equations of Feynman L1, candidates {1.1, 1.25, 1.5, 2} gave 13, 15, 14,
  12 correct n (16 / 21 for 1.25 with the target choice of 3.5; 1.25 best
  either way). Statistical reading: the step ratio val(n)/val(n+1) for an
  unneeded extra row has median 0.96 and 95th percentile 1.27 (training
  noise); for a needed row the median is 1.54. 1.25 sits just above the
  noise of an unneeded row. The distributions overlap, so no ratio is
  perfect. Held out (98 equations, rule frozen first): correct n 88 vs 82
  for the old rule.

### 3.3 The largest-size check (knee at n = d - 1)

For the largest swept n there is no n + 1 in the sweep; the next size up is
the reference itself. The rule compares val(d - 1) <= 1.25 x val(reference).
If it fails, no reduction.

- Why: the original code accepted the last n without any comparison, an
  inconsistency in the knee rule (RESEARCH_LOG 104). Fixing it costs
  nothing elsewhere and fixes test_7 on original Feynman (n = 4 was 1.30x
  the reference; rejected, PySR gets the inputs and recovers it).
- It can never force n to its maximum; it can only say "do not compress".
- Config key: `knee_last_vs_reference = true`.

### 3.4 Why both tests are needed (RESEARCH_LOG 114)

- Knee alone (start at n = 1, stop at the first step improving < 1.25x):
  picks a smaller, wrong n on 17 / 20 / 19 Feynman equations (original /
  L1 / L2), never a larger one, at 1.9-86x the reference error. Error
  curves have plateaus: a linear encoder fits well only once it has all
  the right combinations, so adding one of several missing rows helps
  little and the error then collapses at the right n. Example I_11_19:
  0.224, 0.198, 0.149, 0.106, 0.080, then 0.0037 at n = 6; the knee alone
  stops at n = 1 (step 1.12x) with 86x the reference error.
  Probe `experiments/probes/knee_only_replay.py`, output
  `experiments/outputs/knee_only_replay.txt`.
- Test 1 alone accepts wrong compressions within 2x (test_7).
- Test 1 is the absolute check (is this n near the best attainable fit?);
  the knee is the local check (does one more variable still help?).

### 3.5 Stage 1 target: log y or y (Feynman only)

The reference is trained on log y and on y; the target with the lower
reference validation error is used for the sweep (RESEARCH_LOG 90, 91).
When y < 0 everywhere, the candidates are log(-y) and y (RESEARCH_LOG 94,
95; e.g. III_19_51). This changes only what Stage 1 trains on; PySR always
fits the original y. Config `target_choice = "reference_signed"`. The
yield runner fits y only.

### 3.6 Fit gate 0.04: on for Feynman only (author decision, 2026-12-07)

If the reference itself fits poorly, max(train, val) reference NRMSE >
0.04, Stage 1 trains no n and reports no reduction (PySR gets the inputs
unchanged). Config `reference_fit_gate = 0.04`.

- Why (author's reason): Feynman contains equations the MLP cannot fit,
  mainly oscillatory ones (sin/cos of products, sin^2 ratios). When the
  network cannot fit y, its error curve says nothing about n (every n
  passes test 1 when the reference is bad, e.g. III_8_54 =
  sin^2(2 pi E t / h), reference NRMSE 0.38), so its choice of n should not
  be trusted. The gate hands these equations to PySR unchanged.
  Evidence: of the 14 equations gated on L3, 11 contain sin/cos
  (III_8_54, III_9_52, III_15_12, I_30_3, I_29_16, I_50_26, II_6_15b,
  test_2, test_13, test_14, test_20); the other 3 are I_40_1, test_6,
  test_19. On original Feynman 5 are gated (III_15_12, III_8_54, I_30_3,
  test_14, test_19), 4 with sin/cos.
- Why not on yield surfaces and synthetic data: the MLP fits them well,
  and the gate's effect there depends on how the data are sampled, not on
  the problem. On yield data std(y) (about 0.33) comes from our scaling of
  each stress state by k in [0.5, 1.75], so a fixed NRMSE gate depends on
  that sampling choice (RESEARCH_LOG 113). On set a it only blocks correct
  reductions (section 5).
- How 0.04 was chosen (RESEARCH_LOG 105): offline replay of the saved
  Stage 1 runs on original / L1 / L2, after seeing them (an honest caveat).
  Recovered equations per gate value (with the largest-size check):
  none 90 / 91 / 79; 0.04 92 / 91 / 80; 0.03 92 / 90 / 77;
  0.02 93 / 89 / 70; 0.01 93 / 76 / 49. A stricter gate helps original
  but hurts the redundant levels, where references are weaker because of
  the redundant inputs. L3 was held out and run once with the frozen rule:
  83 vs PySR alone 52 (RESEARCH_LOG 107).
- Checked and not a reference-training artefact: 3 reference restarts do
  not lift the gated equations below 0.04, and gating on the best fit seen
  anywhere in the sweep gives the same counts (RESEARCH_LOG 111, 112).

### 3.7 Alternative considered: an absolute tolerance (supervisor, RESEARCH_LOG 116)

Rule: n* = smallest n with NRMSE <= utol; no compression if the full-input
reference misses utol. Replayed on all saved curves for utol 0.001-0.04
(`experiments/probes/utol_rule_replay.py`). No single utol works: Feynman
best 92 / 60-62 / 38 / 51-55 (utol 0.005) or 82-84 / 79-81 / 64-66 /
73-76 (utol 0.02) vs 92 / 91 / 80 / 83; set a best 45 (64 without the
reference condition) vs 67. Attainable NRMSE ranges from 0.002 to 0.05
across datasets, so a fixed tolerance either refuses correct compressions
or accepts approximate ones below the formula's gradient rank (13-16 per
Feynman level at utol 0.02, vs 0-4 for the frozen rule). The full-input
network is often not the best fit (set a d = 10-12: reference 0.016-0.05,
n = 2 0.0004-0.006).

### 3.8 Candidate simplifications (RESEARCH_LOG 117; not adopted yet)

Replayed on saved curves: floor 1e-3 -> utol (0.005-0.02) and the fit
gate judged on the chosen network (or the best fit in the sweep) instead
of the reference, on for all data: Feynman 92 / 91 / 80 (L3 unresolved,
needs the 14 gated equations rerun), set a 67, yield unchanged. One
shared ratio for test 1 and the knee costs (ratio 2: below-rank choices
3/8/10/8 vs 0/2/3/4). Probe `experiments/probes/stage1_variants_replay.py`.

### 3.9 Why r = 2 (RESEARCH_LOG 118)

Over all saved sweeps, sizes with enough variables (n >= gradient rank on
Feynman, n >= true groups on set a) have e_n / e_ref median 0.51 (95th
percentile 1.28); sizes missing a variable have median 11.9 (5th
percentile 1.58). r = 2 passes 99.2% of the first and 6.6% of the second;
the knee catches most of the rest. Results are flat for r in 1.5-3
(Feynman 92 / 89-91 / 79-80 / 82-83 vs 92 / 91 / 80 / 83; set a 67);
r = 5-10 accepts missing-variable sizes (8-14 below-rank choices per
level). Probe `experiments/probes/r_justification.py`.

## 4. Final settings per dataset

| Setting | Feynman ladder | Hill ladder, CB2001, Yld2004 | Synthetic set a |
|---|---|---|---|
| Metric | NRMSE | NRMSE | NRMSE |
| Test 1 | 2x reference, floor 1e-3 | same | same |
| Knee | 1.25, with largest-size check | same | same |
| Restarts per n | 3 (restart 0 reference-initialized) | same | same |
| Stage 1 target | log y / y / log(-y) by reference | y | log y / y / log(-y) by reference |
| Fit gate 0.04 | **on** | off | off |
| MLP (final, 2026-12-11) | [256, 256, 256], L2 1e-6, encoder init equal | same | same |
| MLP (results up to entry 126) | [64, 64] | [64, 64] | [64, 64] |

Config keys (all opt-in in `src/invariant_generator/config.py`,
`AdaptiveSweepConfig`; defaults reproduce the old behaviour, Hill check
IDENTICAL): `metric = "nrmse"`, `acceptance = "relative_to_reference"`,
`relative_factor = 2.0`, `relative_floor = 1e-3`, `restarts = 3`,
`reference_init = true`, `knee_ratio = 1.25`,
`knee_last_vs_reference = true`, `reference_fit_gate = 0.04` (Feynman) /
unset, `target_choice = "reference_signed"`.
Frozen Feynman config: `configs/feynman_redundant_linear_knee_signed_gate.toml`.
Unified rule on set a: `configs/unified_rule_sa.toml` (as run, gate on;
gate-off reruns of the 4 gated problems in
`results/feynman_benchmark/unify_sa_nogate/`). Unified rule on yield
surfaces: applied in memory by `experiments/probes/unified_rule_yield.py`.

### Network (decoder size OPEN; 127 adopt withdrawn in 128, results in 129)

Status 2026-12-12 (DEC-CMP, entry 129): the equal encoder start is what finds
the Hill tensor, with either decoder. With the equal start, the bigger
decoder gives 483 vs 470 correct n of 553 ([64, 64]) at 2x Stage 1 time;
decision waits for Stage 2 / PySR on the differing cases. The text below is
the withdrawn 2026-12-11 proposal, kept for the record.

Decoder [256, 256, 256] with decoder L2 1e-6, and the encoder starts with
all weights equal (1/sqrt(d), `encoder.init = "equal"`) instead of random.
Why: with a random start the bigger decoder misses the Hill structure
tensor in 2-3 of 5 starts (the encoder weight on I11 can start near zero);
with the equal start every start finds it (20/20, entry 124), and the full
Stage 1 gives the same n as [64, 64] on all 6 yield surfaces with the exact
Hill tensor in the selected restart (entry 126). Feynman L1 correct n 102/119
([64, 64] 98), set a 66/70 (63). Rule numbers unchanged.
Configs: `configs/final/feynman.toml`, `configs/final/sa.toml`,
`configs/final/yield/<surface>.toml` (unified rule written into the config).

## 5. Results of the unified rule

### Yield surfaces (RESEARCH_LOG 114; gate off)

| Surface | Reference NRMSE | Old n (per-dataset rule) | Unified n |
|---|---|---|---|
| vm25 | 0.0025 | 1 | 1 |
| vm100 | 0.0028 | 1 | 1 |
| hill | 0.0036 | 1 | 1 |
| rh2 | 0.0047 | 1 | 1 |
| rh3 | 0.0040 | 1 | 1 |
| CB2001 | 0.023 | 2 | 2 (Stage 2 rows: same support, coefficients agree to ~3 digits) |
| Yld2004 | 0.058 | 1 | 4 (curve 0.097, 0.046, 0.019, 0.013) |

The core rotated-Hill result and CB2001 are unchanged under the unified
rule. Yld2004 has no compact form in invariants (110-term polynomial,
RESEARCH_LOG 109), so no method gives a readable formula either way; its
Stage 3 at n = 4 has not been run.

### Synthetic set a (70 problems; correct n = true number of groups, or no reduction when that equals d)

Old absolute rule (NRMSE < 0.005): 55 (4 old runs missing, so 55-59).
Unified, gate off (final): **67**. Unified, gate on: 63 (the gate blocks
sa_d03_02 and sa_d12_04/05/06, references 0.042-0.051, all correct without
it). Remaining misses: sa_d02_01 (no reduction, true 1), sa_d02_08 (1,
true 2), sa_d04_04 (3, true 2). Stage 3 (PySR) has not been rerun with
the unified rule.

### Feynman ladder (gate on; recovered of 119, seed 42)

| Level | Ours | PySR alone (same inputs) |
|---|---|---|
| Original | 92 | 93 |
| L1 (x = w + z) | 91 | 54 |
| L2 (x = u1 + u2 + u3) | 80 | 36 |
| L3 (L1 + distractors, held out) | 83 | 52 |

Original level, before vs after the final rule: FEY-A as run 89; the
largest-size check fixes test_7, the gate fixes III_8_54 and test_19:
92. The two remaining losses, test_5 (rows G, d, m1 + m2) and I_29_16
(rows x1, x2, theta1 - theta2), have exact encodings; PySR hit its 1 h cap
on the smaller problem while PySR alone solved them (783 s, 455 s). That is
single-seed search variance (with exact encodings ours-only vs
PySR-alone-only wins are L1 8/5, L2 4/6, L3 6/6), not a Stage 1 error.

## 6. Honest caveats for the paper

- One seed for every Stage 1 and PySR run.
- 1.25 was chosen on 21 L1 equations, then frozen; 0.04 was chosen after
  seeing original / L1 / L2; L3 is the only level the frozen rule never
  saw.
- The gate is a safeguard for a known limit of an MLP-based Stage 1
  (oscillatory targets), not a tuned part of the method; it is reported
  with its trade-off (+2 on Feynman original, +1 on L2, -4 on set a if it
  were on there).
- Stage 1 decides at MLP precision (NRMSE 1e-3 to 5e-2) while recovery
  needs about 1e-6, so terms below MLP precision can be merged wrongly;
  the knee and the largest-size check reduce but do not remove this.
- With a linear encoder, equations whose only compressions are products
  (e.g. test_7) correctly get no reduction.

## 7. Where everything is

- Log entries: 90 (knee 1.25), 94-95 (log(-y)), 104 (diagnosis of
  original-level losses; test_5 part corrected in 114), 105-106 (replay
  and freeze), 107 (L3 held out), 110-112 (remaining gap, reference
  restarts), 113 (gate on yield data), 114 (unified rule everywhere), 115
  (gate on Feynman only).
- Probes: `experiments/probes/stage1_rule_replay.py`,
  `knee_only_replay.py`, `yield_reference_gate.py`,
  `unified_rule_yield.py`, `unified_rule_sa_read.py`,
  `fey_ladder_gap.py`, `fey_l1_s1_analysis.py`.
- Outputs: `experiments/outputs/stage1_rule_replay.txt`,
  `knee_only_replay.txt`, `yield_reference_gate.txt`,
  `unified_rule_yield.txt` and `unified_rule_yield/`,
  `unified_rule_sa.txt`, `fey_l3_a_score.txt`, `fey_ladder_gap.txt`,
  `fey_l1_s1_analysis_console.txt`.
- Interpretation for the results section: `experiments/ANALYSIS.md`.
