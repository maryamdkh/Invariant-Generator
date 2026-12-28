# Handoff (2026-10-17)

Read this first in a new session, then `RESEARCH_LOG.md` (entries 1-27, the
full record with numbers) and `PAPER_PLAN.md`.

## Goal

PhD project. The adaptive encoder (Stage 1 smallest bottleneck n, Stage 2
interpretable encoder rows, Stage 3 PySR on the encoded variables) was built
for anisotropic yield surfaces (rotated Hill). We generalize it into a
method-first paper for a CS/ML venue: an adaptive interpretable bottleneck
that finds a few closed-form variables and hands them to symbolic regression
(not competing with PySR; "setting the scene" for it). Yield surfaces are an
application section. Hard rule: the yield-surface core must keep working
unchanged; everything new is opt-in config, verified with
`experiments/probes/hill_regression.py` (old vs new code identical).

## Code state

Branch `feynman-generalization` on GitHub (maryamdkh/Invariant-Generator),
latest commits `6030fff` (v3) and later log updates. Key pieces:
- Feature maps: `input_transform.kind` = stress_invariants (Hill) | pairwise |
  log (power-law groups) | orthotropic_polynomial (29 degree-2/3 invariants).
- Stage 1 (`adaptive.py`): nrmse metric, restarts, encoder LR scale,
  `acceptance = "relative_to_reference"` (full-width reference model +
  gradient spectrum), log-y targets (`data.target_transform = "log"`).
- Stage 2 (`sparsify.py`): `method = "snap"` (exact rational exponents,
  rref basis, `snap_acceptance = "relative_to_dense"`) or `"graded"`
  (homogeneous rows for polynomial maps).
- Stage 3 (`adaptive_symbolic.py`): monomial inputs, expansion to original
  inputs, recovery = relative L2 < 1e-6 on fresh/official-test points
  (yield surfaces: < 3.2e-4 = loss ~1e-7, RESEARCH_LOG 68).
- Benchmarks: Feynman (`scripts/prepare_feynman_benchmark.py`, PMLB
  formulas), LLM-SRBench LSR-Transform (`scripts/prepare_llm_srbench.py`,
  data gated, downloaded to `data/llm_srbench/`), yield criteria
  (`yield_criteria.py`: CB2001, Yld2004-18p, validated vs the papers).
- Runner: `scripts/run_feynman_benchmark.py` (arms pipeline, portfolio,
  baseline = PySR alone); merge `scripts/merge_feynman_benchmark.py`.
- Frozen config: `configs/feynman_benchmark_v3.toml`.

## Cluster (Arrhenius), author submits (two-factor login)

Repo at `/nobackup/proj/disk/naiss2026-4-599/personal/maryam/projects/symbolic_regression/Invariant-Generator`
(no spaces in the path). Account `naiss2026-4-599-gpu`, partition `gpu`,
`--gpus=1` (jobs use CPUs; GPU idle). Login node x86_64, GPU nodes aarch64:
per-architecture `.venv-<arch>`, `.julia_depot-<arch>`; use
`.venv-x86_64` on the login node. `cluster/setup_env.sh` (run on login and
via `srun ... --pty bash cluster/setup_env.sh` on a GPU node),
`cluster/make_tasks.py`, `cluster/feynman_array.sbatch` (env vars CONFIG,
RUN, TASKS, MANIFEST, DATA_DIR; 16 cores, 64G, 1.5 h). Julia needs LD_PRELOAD
of its bundled libstdc++ (handled in scripts). Cost ~0.28 GPU-h per task.
Results are copied to the Mac with rsync (run on the Mac).

## Vera (C3SE), second cluster (RESEARCH_LOG 99)

Project `C3SE2026-1-12` (departmental, over allocation, ends 2027-01-01),
partition `vera` (CPU and GPU nodes; the default image has CPU torch, GPU image: `cluster/vera/invariant-generator-gpu.def`). Home quota 60,000 files, so the runtime is one
Apptainer image (`cluster/vera/invariant-generator.def`) run through
`cluster/vera/python`; submit the usual array scripts with
`PYTHON=cluster/vera/python`. Steps: `cluster/vera/README.md`. Working:
Ladder (RESEARCH_LOG 102, seed 42, of 119): PySR alone original 93 / L1 54 /
L2 36 / L3 52; ours original 89 (FEY-A, RESEARCH_LOG 103) / L1 92 / L2 79. Stage 1 rule frozen 2026-12-03 (RESEARCH_LOG 105, 106): `configs/feynman_redundant_linear_knee_signed_gate.toml` (last-n check + reference-fit gate 0.04); replayed on saved runs: original 92 / L1 91 / L2 80. FEY-L3-A done with that config (held out): 83/119 vs L3-B 52 (RESEARCH_LOG 107). Ladder, frozen rule: original 92/93, L1 91/54, L2 80/36, L3 83/52 (ours/PySR alone, seed 42). Unified Stage 1 rule checked on all data (RESEARCH_LOG 114): same n on Hill ladder and CB2001, Yld2004 n 1 -> 4 (gate 0.04 fires only there), set a 63 (gate on) / 67 (gate off) of 70 vs old 55; gate 0.04 on for Feynman only (author decision, RESEARCH_LOG 115). Full Stage 1 write-up for the paper: `experiments/STAGE1_RULE.md`. Supervisor's absolute-tolerance (utol) rule replayed (RESEARCH_LOG 116): no single utol matches the unified rule (Feynman best 82-84/79-81/64-66/73-76 at 0.02, set a best 45-64 vs 67); decision pending. Candidate simplifications replayed (RESEARCH_LOG 117): floor 1e-3 -> utol and gate on the chosen network (all data) change nothing measurable (L3 needs a rerun of 14 gated equations); one shared ratio costs; decision pending. Next: more seeds. Rare Julia GC crashes (exit 134)
on Vera: rerun the task.

## Results so far

- Feynman full run, v3, seed 42 (110 equations): recovered pipeline 85,
  portfolio 88, PySR alone 86; no difference beyond noise (PySR alone varies
  +-2 between identical runs). PySR alone solves most in ~3 s; Stage 1+2
  overhead ~3 min. Stage 1 finds the true number of groups on 93/102
  reducible equations and correctly no reduction on all 8 others.
- CB2001 yield (2090-T3): Stage 1 n = 2, learned rows span the true J2^0 and
  J3^0 (cosine 0.999999); graded Stage 2 + PySR found the right nested root
  structure, error 2e-4 (one spurious constant).
- LLM-SRBench: integrated and smoke-tested (II.36.38_1_0 recovered, PySR 1.2 s
  on groups vs 33 s raw). 91/111 problems have positive inputs.

## Latest results (RESEARCH_LOG 31)

- LLM-SRBench, 5 seeds, 91 positive-input problems: pipeline 61.2 +- 2.9,
  PySR alone 57.2 +- 1.3; pipeline ahead on every seed (+6, +7, +2, +3, +2);
  paired p = 0.0055 (trials) / 0.058 (per problem). RESEARCH_LOG 32.
- Feynman with 1% noise: no advantage; pipeline was behind because PySR's
  "best" selection can never pick a one-term formula (`J1`); offline fix
  brings symbolic recovery to 67 vs 70.

## Latest (RESEARCH_LOG 78)

SA-A done: 36/70 under 3.2e-4 (provisional), n never wrong, 11 false rejections, no
symbolic recovery. The 4 tasks without a summary ran out of memory during scoring. SA-B done (entry 79): ours better on 52/52, median 605x, with the maxsize caveat. SA-D done (entry 80): sparse linear 21/70, exact on sqrt(q1), 0/49 on non-polynomial forms. SA-E done (entry 81): PySR on the fixed term list 8/70, ours better on 52/52, median 453x. SA-C done (entry 82): distillation 0/70, ours better on 49/49, median 603x. Next: maxsize check, SA-F.

## Current open question (2026-12-09, RESEARCH_LOG 119-120)

Supervisor: Stage 1 numbers may be tied to the [64, 64] decoder; prefers a
utol main rule with a stronger decoder + L2. Author: too many data-specific
rules (Feynman-only gate in Stage 1; gated / snap / graded in Stage 2).
Two experiments: S1 (FEY-S1-DEC, Vera, steps in
`cluster/README.md`, analysis `experiments/probes/s1_bigdec_replay.py`) and
S2 (S2-GR, done: works on Hill, CB2001, Feynman 21/22; fails on set a 3/14,
see `experiments/ANALYSIS.md`). S1 done: rule not tied to [64, 64]
(Feynman 98->105, set a 63->68 with the bigger decoder), utol worse; hill and
rh3 train worse with the bigger decoder. Author decides.
Bigger decoder + A (entries 121-124): decoder L2 does not help; the encoder's
random start decides. Equal-weight encoder start finds A in 20/20 runs (hill,
rh3, vm25 bigger; hill [64, 64]). Next: opt-in `init = "equal"`, test n > 1,
Feynman, reference-init interplay.
BIGDEC-EQ done (entry 126): yield 6/6 same n as [64, 64]; Feynman 102/119,
set a 66/70 (random start 105, 68; knee-margin flips).
Entry 127 adopt WITHDRAWN (entry 128): bigger decoder vs [64, 64] is open
(confound: start changed too). DEC-CMP (entry 128) runs [64, 64] + equal and
the missing levels; also compares our n rule with Knut's utol.
DEC-CMP Stage 1 done (entry 129): our rule beats Knut's single utol on every
dataset (470 / 483 vs 374 / 391 correct n of 553; even best-in-hindsight utol
399 / 412). Bigger decoder +13 / 553 at 2x time, flips both ways; [64, 64] +
equal finds A too. Decoder still open: next is Stage 2 + PySR on the 61
differing cases and yld2004 (bigger picks 3, [64, 64] 4).
VARCHECK (entry 130, author priority): before any claim, check WHICH
variables Stages 1-2 find, all DEC-CMP experiments except Yld2004, both
decoders and rules. DONE: no case has right n but wrong variables. Hill
ladder 10/10 I11 exact; Feynman right n = exact variables always; set a
right n = true forms up to ~1% (half exact). Ours > utol in every cell
(430 / 448 vs 352 / 373 right variables of 546). Next: PySR on differing
cases (decoder), Yld2004.
PYSR-DIFF (entry 131): that PySR step, 566 tasks, ready for Vera
(`cluster/pysrdiff_array.sbatch`).
DONE: Q2 ours >> utol after PySR (63 vs 11, 59 vs 15 recovered on differing
equations); Q1 decoders tie (28 vs 25 of 95) at 2x time -> [64,64] + equal
suffices (author to confirm). Next: Yld2004.
SNAP-ONLY (entry 132, author: one Stage 2 method for the paper): snap
vs gated on the Hill ladder and snap vs graded on set a, both through
PySR; snap fixes now opt-in config (Hill IDENTICAL). Done 69/69:
Hill gated 5/5, snap 4/5 (rh2 lost); set a graded 45/59 vs snap 33/59 at
3.2e-4, but snap 10/59 exact (1e-6) vs graded 0. Stage 2 choice open.


PAPER-RUNS (entries 138-140): scored, tables in `reports/paper_runs_results.md`.
Feynman gain holds over 5 seeds (L1 +30, L2 +41, L3 +26 points). GRAD-SUB
(gradient rows, no encoder training, ours' n) ties with ours on Feynman. Yield
with the random encoder start is not seed-robust (hill 5/5, rh3 2/5, vm25 3/5,
vm100 4/5); the equal start fixes the tensor (entries 124-129, 140). OPEN,
author: rerun ours on yield with the equal start + drop negligible terms in
snap (20 tasks). One Feynman task still missing (L1 seed 43 I_44_4). On Vera
keep at most ~100 tasks running (60,000-file quota, entry 139).

PAPER-FINAL (entry 141, 2026-12-24): one setting for all data, replaces the
PAPER-RUNS settings: [256]*3 decoder, L2 1e-6, equal encoder start; Stage 1
threshold cap 0.04 instead of the Feynman-only gate; snap also drops terms
below 1%. Opt-in code (`reference_threshold_cap`, `snap_min_term_share`), Hill
IDENTICAL. Configs `configs/paper/final/`, script `cluster/paper_final.sh`,
steps in `cluster/README.md`. Reason: L1-L3 lose only where Stage 1 gives up on
a poor reference (with the right variables ours = PySR alone on the original
inputs), and yield needs the equal start. Forecast L1-L3 ~71-73% vs ceiling
74.4%; DONE (entry 142,
2026-12-26), table `reports/paper_final_results.md`: yield 5/5 on all four
surfaces, true tensor 20/20; ours L1 / L2 / L3 70.6 / 68.7 / 71.6% vs PySR alone
42.7 / 23.2 / 43.2, original inputs 74.3. These are the paper's numbers.

FEY-D (entry 143, 2026-12-27): sparse linear regression on the ladder, any of three versions: 44 / 18 / 16 / 16
of 119 (ours 73.9 / 70.6 / 68.7 / 71.6%). It solves the Hill surfaces exactly; say so in the paper.

GRAD-FINAL (entry 145, 2026-12-28), DONE: ours without encoder training (gradient directions, our n, our snap)
ties with ours on Feynman: 74.3 / 72.9 / 69.2 / 71.1% vs 73.9 / 70.6 / 68.7 / 71.6%. Report it as an ablation; never
claim encoder training is needed on Feynman. Ours keeps n (right 92% vs 85% from slopes) and yield (linear
combinations need 5 variables, ours 1). Not run: PySR on those 5 directions for hill and rh3.
PCA with the true n finds the needed variables on 0 / 367 problems (entry 144), so no PCA + PySR run.

## Next steps (agreed)

1. Done: LLM-SRBench 5 seeds (entry 32).
2. Opt-in Stage 3 selection that scores the simplest equation (from
   `experiments/probes/reselect_simplest.py`), Hill default unchanged.
3. Scaling experiment (new code): synthetic equations with 4-12 inputs that
   depend on a few power-law groups; expect PySR alone to degrade with d.
4. Optional: rerun PySR alone on the 20 non-positive LLM-SRBench problems
   (bug fixed) for a complete benchmark table.

## Paper experiments (2026-10-26, RESEARCH_LOG 33-40)

- Positioning vs symbolic distillation (Cranmer 2020) and SINDy agreed;
  plan in `PAPER_PLAN.md`, tracker in `EXPERIMENTS.md` (one row per dataset
  x method, prerequisites P1-P8).
- Done: P1 full-sphere Hill ladder (`data/hill_ladder_full/`,
  `configs/hill_ladder/`; the original positive-orthant files stay untouched
  until the supervisor explains them; paper runs use the new files), P2-P5
  (arms C, D, E, yield runner, synthetic data), P7 (quota-safe jobs), P8
  (`summary.csv`, table builder). Open: P6 Operon; dev runs for distillation
  and the SA config; a Yld2004 config.
- Arrhenius quota: 250,000 files for the whole project; jobs now keep 2
  files per task. Only `.venv-aarch64` / `.julia_depot-aarch64` are needed.
