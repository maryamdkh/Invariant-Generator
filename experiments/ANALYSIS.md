# Analysis notes for the paper

One section per experiment (or group), written right after the run, in the
form the paper needs: what the result means, why it came out that way,
caveats a reviewer may raise, and which contribution it supports. Numbers
and commands are in `experiments/runs/<ID>/README.md`; the step-by-step
record is in `RESEARCH_LOG.md`. Contributions: (1) closed-form latent, one SR
step; (2) learnable physical structure (a, A) in the library; (3) automatic
choice of n.

All results below are seed 42 only unless stated; claims need 5 seeds.

## Cross-cutting decisions

### Recovery criterion for yield surfaces (RESEARCH_LOG 49, 68)

- Recovered = relative L2 on 5000 fresh surface points < 10^-3.5 (~3.2e-4),
  the same for every method. Equation datasets keep 1e-6 (exponents
  snapped there).
- Why: the PySR community treats a loss below ~1e-7 as "found". With our
  `inverse_target_squared` weights the loss is ~ (relative error)^2, so
  loss 1e-7 = relative error ~3.2e-4. Author's decision (entry 68).
- History, to state openly: 1e-6 first (failed our pipeline only because of
  float32 precision, structure exact), then 1e-4 (entries 49-67), then
  3.2e-4. Only two of 21 seed-42 results depend on the choice between 1e-4
  and 3.2e-4: CB-A (2.9e-4, exact CB2001 form) and RH2-B (PySR alone, 3
  inputs, 1.4e-4). Both become recovered; the first is right (true
  equation found), the second matches the author's earlier observation that
  PySR alone solves rotated Hill with 3 inputs. Every RH3 result is >= 100x
  above either threshold, so the core claim does not depend on it.
- Caveat for the paper: loss thresholds in the PySR docs refer to plain MSE
  in the target's units and depend on scale; state the criterion as a
  relative error, not as a loss value.
- For the paper: main tables at 3.2e-4; appendix table with recovery at
  1e-4, 1e-5, 1e-6 next to the structure score (F'), so no reviewer can say
  the threshold was chosen for us. Symbolic recovery (right expression up
  to constants) is reported separately from numerical recovery.

Sensitivity, seed 42 (fresh relative L2; Y = recovered):

| run | fresh | 1e-6 | 1e-5 | 1e-4 | 3.2e-4 |
|---|---|---|---|---|---|
| VM25-A | 1.3e-5 | n | n | Y | Y |
| VM100-A | 1.4e-5 | n | n | Y | Y |
| HILL-A | 1.1e-5 | n | n | Y | Y |
| RH2-A | 1.2e-6 | n | Y | Y | Y |
| RH3-A | 1.0e-5 | n | n | Y | Y |
| CB-A | 2.9e-4 | n | n | n | Y |
| VM25-B | 7.4e-8 | Y | Y | Y | Y |
| VM100-B | 2.3e-6 | n | Y | Y | Y |
| HILL-B | 8.8e-3 | n | n | n | n |
| RH2-B | 1.4e-4 | n | n | n | Y |
| RH3-B | 6.0e-2 | n | n | n | n |
| RH3-B-max | 3.3e-2 | n | n | n | n |
| all C | >= 1.1e-2 | n | n | n | n |
| all D | <= 1e-8 | Y | Y | Y | Y |
| VM25-E | 1.7e-8 | Y | Y | Y | Y |
| HILL/RH2/RH3-E | >= 6e-2 | n | n | n | n |

At 1e-5 and 1e-6 our 6D results drop because of the learned-constant floor
(see next section), while the structure score stays at cosine >= 0.99999;
this is the case for a final constant refit before submission.

### Error floor of our pipeline on 6D surfaces

- A errors are ~1e-5 on all 6D Hill-ladder surfaces and ~1e-6 in 2D.
  `experiments/probes/structure_recovery.py` shows this is the learned
  tensor's own precision: the best c * sqrt(sigma:A_learned:sigma) cannot do
  better (floor 9.5e-6 HILL, 8.9e-6 RH3, 1.1e-6 RH2). PySR stopping time is
  irrelevant; longer equations change the loss only in the 4th digit.
- 2D is 10x more precise because only a 3x3 block of A is learned.
- Possible improvement (not done): a float64 refit of A at the end of Stage 2.

### Sparse linear (D) solves the whole Hill ladder

- Every Hill-ladder surface is a quadratic form, so y^2 is linear in the
  quadratic monomials (9 terms aligned, 21 rotated) and STLSQ is exact
  (~1e-11) in 0.03 s, even on RH3 where PySR alone fails.
- Consequence for the paper: on the Hill ladder our advantage over D is
  interpretability (one tensor A with physical eigenvalues, one invariant,
  a 4-node formula vs 21 unrelated coefficients), not accuracy. Accuracy
  over D must be shown on surfaces that are not polynomial in sigma
  (CB2001, Yld2004, CPFEM). A reviewer will raise this; address it upfront.

### Sparse linear (D) also solves CB2001 (RESEARCH_LOG 66)

- CB2001 is y^6 proportional to J2^0^3 - c J3^0^2, a degree-6 polynomial in
  sigma. With powers up to 6 and a degree-6 library (924 terms), STLSQ is
  exact (1.6e-9) with 138 active terms. Earlier "D fails on CB2001" (2.1e-2,
  RESEARCH_LOG 40) came from capping D at m = 3, plus a bug in the inverse
  of even powers (fixed).
- So CB2001 does not show an accuracy advantage over D either. Our
  advantage there is interpretability and compactness: n = 2 encoded
  variables (J2^0, J3^0) and a short nested formula vs 138 coefficients.
- Accuracy over D must come from surfaces that are not polynomial in sigma:
  Yld2004-18p (exponent 8 on differences of principal values of linear
  transforms: not a polynomial) and CPFEM data. Plan the paper's argument
  around that; do not claim "D cannot do CB2001".

## CB2001, 2090-T3 (seed 42)

| | CB2001 |
|---|---|
| A ours | 1.8e-4 (fresh 2.9e-4), exact form at complexity 13 |
| B PySR alone | 2.4e-2 x |
| C distillation | 3.9e-2 x |
| D sparse linear | 1.6e-9 (138 terms, m = 6) |
| E library, no encoder | 2.6e-2 x |
| F' row cosines | 0.99999993 (J2^0), 0.999994 (J3^0) |

### CB-B (PySR alone)

- Not recovered (2.4e-2; loss plateau 3.6e-4 after 697 s). PySR returns a
  sqrt-of-quadratic surface, i.e. a Hill/von Mises-like form; the cubic
  invariant J3^0, which carries CB2001's tension/compression asymmetry,
  never appears (only a tiny cbrt(s12) s23 s13 term in the longest
  equations).
- CB2001 in raw components is a degree-6 polynomial under a sixth root with
  hundreds of terms; PySR cannot assemble it. With the two encoded
  invariants it is a 13-node formula (CB-A). Second case after RH3 where
  the encoder turns an unsolvable search into an easy one; this one is
  non-quadratic and needs n = 2 (contributions 1 and 3).

### CB-C (distillation)

- Not recovered (3.9e-2). One latent kept; the network is accurate (train
  nrmse 2.8e-3), but the inner PySR search (z from 6 raw inputs, at the
  maxsize cap) returns only the quadratic, Hill-like part with an ad hoc
  (shear^2)^(1/9) divisor, without the cubic J3^0, exactly the gap of PySR
  alone (CB-B). Composed error is worse than PySR alone (3.9e-2 vs 2.4e-2):
  splitting the search adds the outer step's error on top.
- Same conclusion as RH3-C: distillation still needs a symbolic search over
  all raw inputs to explain its latent; our encoder's latents are the
  invariants by construction (contribution 1). Here, in addition, one
  latent is not enough (CB2001 needs two invariants), and distillation's
  L1 kept only one: our Stage 1 chooses n = 2 explicitly (contribution 3).

### CB-E (PySR on the 29 invariant monomials, no encoder)

- Not recovered (2.6e-2; plateau 3.9e-4 after 1962 s). PySR uses only the
  9 quadratic monomials (sqrt of a quadratic form) and never assembles the
  cubic invariant J3^0, a 20-term combination of F10-F29; same 2.4% level
  as PySR alone (CB-B).
- Unlike the Hill ladder, the library here is not missing anything (it
  contains everything CB2001 needs). So E vs A isolates the encoder's
  compression: combining 29 monomials into two invariants (n = 2) is what
  turns an unsolved search into a 13-node formula. Clean evidence for
  contributions 1 and 3 (closed-form latent of the right size); on the
  Hill ladder E vs A isolated contribution 2 (learned tensor) instead.

CB2001 story (seed 42): A finds the exact form (recovered at 3.2e-4); B, C,
E all stop at 2.4-4% with a quadratic surface and no cubic invariant; D is
exact because CB2001 is a degree-6 polynomial (138 terms).

### CB-A / CB-F (ours)

- Contribution 3 shown: Stage 1 rejects n = 1 (7.0e-2) and accepts n = 2
  (6.8e-3), the true number of generalized invariants.
- Contribution 1: the two rows are J2^0 and J3^0 (cosines 0.99999993,
  0.999994) and PySR finds the exact CB2001 form
  cbrt(sqrt((J1/c)^3 - k J2^2)) at complexity 13 within 7 minutes.
- Recovered at the main threshold 3.2e-4 (fresh 2.9e-4, selected); not at
  1e-4. The exact form itself scores 3.3e-4.
  Scoring the whole hall of fame shows no equation below 2.9e-4, so it is
  not a PySR stopping issue: the floor is the learned J3^0 coefficients
  (3.4e-3 relative error). Same pattern as the Hill ladder (exact structure,
  floor = precision of learned constants), larger here because 29
  coefficients are learned instead of a 6x6 tensor.
- Under a "loss < 1e-7 means found" reading (loss 8e-8 at the exact form)
  this counts as found; under our relative-error criterion it does not. The
  author's decision on the criterion settles it (see the criterion section).
- PySR's model_selection = "best" picked complexity 22 (loss 4.3e-8, not the
  exact form) over the exact form at 13 (8.3e-8). For the paper, report the
  hall of fame, not only the selected equation.
- Remedy worth considering for the method: a final joint refit of the
  encoder coefficients and formula constants once the structure is found
  ("constant polishing", RESEARCH_LOG 22). It would likely push CB-A (and
  the Hill-ladder 1e-5 floor) well below 1e-4 without changing structure.

## Yld2004-18p, 2090-T3 (seed 42)

### YLD-D (sparse linear) and what it means for the paper (RESEARCH_LOG 72)

- Recovered: m = 8, degree-8 library (3003 terms), 363 active terms, test
  2.6e-7, ~26 s.
- Why: with the integer exponent a = 8, sum_ij (S'_i - S''_j)^8 expands into
  products tr(X'^(8-k)) tr(X''^k) of traces of powers of linear transforms
  of the deviator, which are polynomials in sigma. Yld2004 at a = 8 is a
  degree-8 polynomial, despite being written with principal values.
- Consequence: every analytic yield surface in the paper so far (Hill
  ladder, CB2001, Yld2004 a = 8) is a polynomial in sigma, so sparse linear
  regression recovers all of them, at a cost that grows fast: 9 -> 21 ->
  138 -> 363 active terms from libraries of 84 -> 924 -> 3003 columns, and
  the user must know the right power m and degree in advance. Our pipeline
  gives 1-2 interpretable invariants and a <= 13-node formula.
- An accuracy advantage over D cannot be claimed on these surfaces. It needs
  surfaces that are not polynomial (non-integer exponent, e.g. Yld2004 with
  a = 8.5 or Hosford-type criteria, or CPFEM data without a closed form).
  The honest framing for D: "SINDy-style regression is exact when the
  surface is a polynomial and the degree is known; it yields hundreds of
  coefficients without structure. Our method recovers the structure
  (invariants, tensors, n) and a compact formula."

### YLD-A (ours, stress test)

- Not recovered (2.9e-2). Stage 1 accepted n = 1 because the reference
  model on the 29 degree-2/3 features was itself weak (5.8e-2) and the
  rule is "within 2x the reference"; Stage 2 kept all 29 terms; PySR
  returned sqrt(J1), a Hill-type surface.
- 2.94e-2 equals the best quadratic approximation of Yld2004 (2.91e-2).
  Polynomial floors by degree: 2 -> 2.9e-2, 4 -> 1.6e-2, 6 -> 8.3e-3,
  8 -> exact. The answer is outside the library (degree <= 3), so the
  pipeline returns the best structure its library allows: an honest
  limitation, not a failure of the encoder idea.
- For the paper: present Yld2004 as a limitation/stress test. The library
  determines what can be recovered; Yld2004 needs invariants of two linear
  transforms of the deviator (traces of powers up to 8, or principal
  values), i.e. a library extension in the spirit of contribution 2
  (learned linear transforms C', C'' inside the features). Future work, or a
  targeted extension if time allows.
- Also worth stating: the relative-to-reference acceptance in Stage 1
  silently inherits the reference model's weakness; with a poor reference
  it accepts too small an n. A note for the method section.

### YLD-B (PySR alone, stress test)

- Not recovered (3.4e-2). Selected equation is a sqrt-of-quadratic
  (von Mises/Hill-type, shear weight 4.15); longest equations add only small
  s12^4 terms. Best loss 8.3e-4 ~ 2.9e-2 relative error.
- Same plateau as our pipeline (YLD-A 2.94e-2) and as the best quadratic
  approximation (2.91e-2). On Yld2004 the encoder gives no advantage, but
  also no loss: both methods find the best quadratic, ours in one variable
  and complexity 5, PySR alone in six variables and complexity 27-38.
- Why PySR alone stalls: the next improvement needs degree 4-8 structure
  (floors 1.6e-2 at degree 4, 8.3e-3 at degree 6), i.e. long products that
  are hard to reach by mutation in 6 raw variables. The same reason it
  fails on RH3 and CB2001, here without a library that contains the answer.
- Caveats: run on the Mac with 8 instead of 16 processes (search settings
  unchanged, timing not comparable to the cluster runs); one seed; stopped by
  hand at a plateau, as for the other B runs.
- Contribution: none directly; it bounds the stress-test claim: "when the
  answer lies outside the library, our pipeline degrades to what PySR alone
  finds, not below it". Supports presenting Yld2004 as a limitation with a
  clear extension (invariants of learned linear transforms of the deviator).

### YLD-C (distillation, stress test)

- Not recovered (4.8e-2), the worst of A/B/C on Yld2004. The network itself
  is accurate (train nrmse 2.5e-3, ten times below the best quadratic
  2.9e-2), so a black box can represent Yld2004; the loss happens in the
  symbolic step. The latent search over the 6 raw inputs returns a
  Hill-type quadratic with an ad hoc (s11^2+s13^2+s23^2)^(1/9) divisor, as
  in CB-C, and the outer quadratic in z7 adds its own error.
- Same pattern as CB-C and RH3-C: distillation moves the hard search from y
  to a latent but does not make it easier, because the latent is not
  closed form by construction; the latent is as hard to write down as y.
  Our encoder rows are closed form by construction (contribution 1), which
  is why A is never worse than B here and much better on RH3 and CB2001.
- Honest note: on Yld2004 our A is also not recovered; the ranking
  A (2.9e-2) < B (3.4e-2) < C (4.8e-2) is within the "best quadratic"
  regime and one seed, so present it as "all symbolic methods stop at the
  quadratic; only D with the right degree is exact", not as a win for A.
- Caveats: Mac run (8 processes), timing not comparable; one seed; both
  searches stopped by hand at a plateau.

### YLD-E (PySR on the fixed library, stress test)

- Not recovered (3.4e-2); uses only the 9 quadratic monomials, a Hill-type
  quadratic form, again at the best quadratic approximation (2.91e-2).
- Together with YLD-A this isolates the cause of the Yld2004 failure: with
  or without the encoder, the degree-2/3 library cannot express a degree-8
  surface. The limit is the library, not the encoder or PySR.
- Yld2004 summary for the paper (seed 42): A 2.9e-2, B 3.4e-2, E 3.4e-2,
  C 4.8e-2, all not recovered and all (except C) at the best quadratic;
  D exact with 363 terms because a = 8 makes it a degree-8 polynomial.
  Message: "on a criterion outside its library, the pipeline is as good as
  the best competitor that also lacks the right basis; extending the
  library (invariants of learned linear transforms of the deviator) is the
  natural next step".
- Caveats: Mac run (8 processes), one seed, stopped by hand at a plateau.

## Synthetic SA (seed 42)

### SA-A (ours; RESEARCH_LOG 78)

- **Corrected by SA-B (RESEARCH_LOG 79):** note (1) below overstated the symbolic result; see SA-B.
- **Meaning.** On 70 problems the pipeline never chose a wrong n (52 of 52) and 36
  reach fresh error below 3.2e-4. Automatic n is the best-supported claim here.
- **Why.** Errors do not grow with d: 8 of 10 at d = 12 against 2 of 10 at d = 3. Once
  the encoder finds the two-dimensional space, PySR faces a two-variable problem
  whatever d is. This is what the scaling experiment is for, but B must confirm it.
- **Honest notes.** (1) Small error is not recovery of the form: the symbolic check
  passes on none, and mixed rows give long outer formulas. Report "accurate
  surrogate", not "recovered formula", unless un-mixing changes this. (2) 3.2e-4 is
  borrowed from yield surfaces and is provisional; 1e-6 gives 0/70. (3) 11 false
  rejections come from a 5e-3 threshold tuned on three d = 6 problems; it is
  brittle, some values miss by very little (sa_d10_03 at 5.0e-3 on one partition).
  (4) Low d is weakest (none at d = 2), where PySR alone should do well, so the
  fallback matters there. (5) Four scores were computed offline after the tasks ended
  during scoring. (6) One seed; the library contains the answer by design.
- **Contribution supported.** (3) automatic n, and scaling with d if SA-B degrades.
  Not yet a comparison: one arm only.

### SA-B (PySR alone; RESEARCH_LOG 79)

- **Meaning.** Ours is more accurate on all 52 problems where it chose an n, by a median
  605x. PySR alone worsens steadily with d (1.7e-3 at d = 2 to 1.1e-1 at d = 12) and
  never gets under 3.2e-4 from d = 4, while ours stays flat at about 1e-4.
- **Why.** The encoder turns a 78-term search at d = 12 into a one- or two-variable one.
  But maxsize 35 cannot hold the expanded form from d = 4, so part of the gap is the cap.
  RH3-B-max (maxsize 150, 92 min, 3.4e-2) suggests raising it may not rescue PySR on
  Hill, but that must be shown on SA. Until then: "under the same budget and size limit".
- **Honest notes.** (1) The symbolic check is too strict for fitted floats: it says False on PySR-alone
  formulas with error 2e-8 (it does pass near 1e-11, SA-D). So "no symbolic recovery"
  in SA-A is weak evidence. By reading: sqrt(q1) has the true form; n = 2 forms have long
  outer formulas from mixed rows. (2) PySR alone wins where ours has no n: all 7 of its
  successes are at d <= 3, and ours gives nothing there. Report ours with fallback, 43/70.
  (3) Our formula's size in the raw inputs is large too; ours counts J as one variable.
  (4) 18 problems are excluded from the paired count. (5) One seed; 3 of the 52 tuned the
  5e-3 threshold. (6) 3.2e-4 is provisional; ordering holds at any threshold, the counts
  do not. (7) SA-A Stage 3 times (18.5 min median) include scoring; the search limit
  was the same (SA-B 15.1 min).
- **Contribution supported.** Scaling with d, and (3) automatic n; (1) a closed form by
  construction. Not against D yet, which has a similar library advantage.

### SA-D (sparse linear; RESEARCH_LOG 80)

- **Meaning.** The first accuracy advantage over sparse linear in the project. On forms
  where no power of y is polynomial, sparse linear gets 0/49 and ours 22/49, and ours is
  more accurate on all 38 paired problems. On sqrt(q1), sparse linear is exact in under
  a second and ours is not (2.7e-5 against 1.5e-11).
- **Why.** Sparse linear is linear in a fixed list, so it succeeds exactly when the
  answer is in the span of the list. The encoder builds q1, q2 and PySR searches the
  outer function, which need not be polynomial. This answers "why not just use sparse
  regression?" from the Hill and CB2001 results.
- **Honest notes.** (1) The forms were chosen knowing this: two of three are outside the
  library on purpose. Natural non-polynomial problems (Feynman, LLM-SRBench) must confirm
  it. (2) SINDy-PI could write q1/(1+q2) implicitly; a reviewer will ask, and it was not
  tested. A larger library of ratios is also possible, at a cost. (3) Sparse linear is
  also strong where ours has no n: 7 of the 18, all sqrt(q1) at low d. (4) Six scores use
  clipping for a negative sqrt argument, the test-score convention, which favours sparse
  linear slightly; none changes a count. (5) The symbolic check passes on all 21 exact
  fits, so it works near 1e-11; it fails on 1e-8 floats (SA-B). (6) One seed.
- **Contribution supported.** (1) closed form by construction, beyond what a linear
  library can express.

### SA-E (PySR on the fixed term list; RESEARCH_LOG 81)

- **Meaning.** Giving PySR the right terms is not enough. With the same quadratic monomials
  available, fixed terms gets 8/70 and ours 36/70, and ours is more accurate on all 52 paired
  problems, by a median 453x. The gap comes from combining the terms, not from having them.
- **Why.** q1 is a weighted sum of up to 78 terms at d = 12, and PySR must still assemble it
  term by term. The encoder fits those weights by gradient descent, so PySR sees one or two
  variables. Fixed terms only slightly improves on PySR alone (55/70, 4.6e-2 against 6.2e-2).
- **Honest notes.** (1) maxsize 35 cannot hold the weighted sum from about d = 4, so part of the
  gap is the cap, as for SA-B; the larger-maxsize check must include this arm. (2) All 8
  successes are at d <= 3, where ours chose no n; at low d fixed terms beats ours, and it is
  a useful fallback there (44/70). (3) The term list contains the answer by design. (4) The
  symbolic check passes on 3 of the 8 (floats). (5) One seed; 3.2e-4 is provisional; the commit
  was not recorded on the cluster.
- **Contribution supported.** (1) closed-form variables, as on CB2001 (CB-E); here across d.
  Unlike the Hill ladder, this does not test the learned tensor (2), since no tensor is needed.

### SA-C (distillation; RESEARCH_LOG 82)

- **Meaning.** The closest prior method gets 0/70 and its best result is 1.5e-3, against 36/70
  for ours. Ours is more accurate on all 49 paired problems, by a median 603x. This extends
  RH3-C and CB-C from single surfaces to 70 problems.
- **Why.** The network is not the problem: its error stays at 1e-3 to 5e-3 at every d and is
  lowest at d = 12. Final error grows from 6.9e-3 to 1.1e-1. The hidden variables must be written
  from all raw inputs, and at d = 12 that search returns little more than an equal-weight
  sum of squares, like PySR alone. Our variables need no such search (contribution 1).
- **Honest notes.** (1) This is our baseline, a plain network with an L1 penalty, not the graph
  network setting of Cranmer et al., whose internal functions have few inputs. Claim only
  this form. (2) Network settings were not tuned on SA, while our Stage 1 threshold was tuned on
  three d = 6 problems; tuning could raise the network's accuracy but not fix the symbolic
  step. (3) maxsize 35 binds the hidden-variable searches too, and each search has only part
  of the time limit. (4) No constant refit after composition, as in the original method; it
  could lower errors but not supply missing terms. (5) n: kept count equals true n on 30/70,
  but the keep rule is ours, so do not make this a strong claim. (6) It is worse than PySR
  alone on 45/66, except on q1/(1+q2) (better on 16/26). (7) 4 NaN fresh scores; test errors are
  far above the threshold. (8) One seed; commit not recorded on the cluster.
- **Contribution supported.** (1) closed-form variables, the sharpest comparison with prior work.

## Synthetic SA, dev runs only (not results; RESEARCH_LOG 77)

- Dev numbers on 6 problems (d = 6, 12; one seed): A beats PySR alone by 20-100x
  and D by 8-40x on the two non-polynomial forms (q1/(1+q2), sqrt(q1)+q2), the
  first place with an accuracy advantage over D. D stays exact on sqrt(q1), as
  designed (SINDy control). A's accuracy does not visibly degrade from d = 6 to 12.
- Stage 2 lesson: gated sparsification assumes sparse rows and destroys dense
  quadratic forms; dense targets need the graded route. A reviewer may ask how a
  user knows which; the honest answer today is a config choice.
- Identifiability: rows recover span{q1, q2} (cosine >= 0.99993) but not q1 and q2
  individually, since any invertible mixture fits y. The structure claim for SA
  must be stated on subspaces. Mixed rows make the outer formula long, the main
  obstacle to symbolic recovery of q1/(1+q2).
- Caveats: the library contains the answer by design; maxsize 35 means B cannot
  write a d = 12 form at all (needs a larger-maxsize check, as RH3-B-max); the
  5e-3 acceptance was tuned on three d = 6 problems.

## Hill ladder (seed 42)

| | VM25 | VM100 | HILL | RH2 | RH3 |
|---|---|---|---|---|---|
| A ours | 1.3e-5 | 1.4e-5 | 1.3e-5 | 1.1e-6 | 1.1e-5 |
| B PySR alone | 7e-8 | 2.3e-6 | 7.4e-3 x | 1.5e-4 | 5.8e-2 x |
| C distillation | 3.9e-2 x | - | 1.4e-2 x | 1.1e-2 x | 5.4e-2 x |
| D sparse linear | 4e-11 | - | 5e-11 | 4e-11 | 4e-11 |
| E fixed library | 2e-8 | - | 5.8e-2 x | 6.6e-2 x | 5.7e-2 x |
| F' tensor cosine | 0.9999999995 | 0.9999999995 | 0.9999999996 | 0.99999999999 | 0.9999999997 |

(test relative L2; x = not recovered at 3.2e-4.)

Story: A recovers every surface with the exact tensor. B degrades with
anisotropy and dimension. E fails as soon as the surface is anisotropic,
which isolates the learned tensor. C never recovers: on VM, HILL, RH2 it
finds the right invariant but loses accuracy in the two-step chain or in
the 6-input inner search; on RH3 its inner search fails exactly like B. D is exact because the surfaces are
quadratic.

### VM25-A / VM100-A (ours, von Mises)

- n = 1, one invariant I11, y = c * J1 (complexity 4). Learned A equals the
  deviatoric projector (cosine 0.9999999995; hydrostatic eigenvalue 5e-5
  instead of 0). Error 1.3e-5 = tensor precision (see floor above).
- VM100 (yield stress 4x) gives the same structure and error; the overall
  constant ratio is 3.97 (the tensor's scale is free, so not exactly 4).
  The pipeline is scale-independent.

### VM25-B / VM100-B (PySR alone, von Mises)

- Recovered: exact von Mises form (constants sqrt 3, 1/3) on raw components,
  but needs complexity 32-36 vs 4 for A. Control case: PySR alone is fine on
  the isotropic surface.

### VM25-C (distillation)

- One latent kept. Inner PySR found z = 1.709 - 0.002056 [(1/2) sum of
  squared stress differences] - 0.006208 shear^2; the shear/normal ratio is
  3.02 (von Mises: 3), so the latent IS the von Mises invariant.
- But the MLP latent is only approximately affine in sigma_eq^2 (inner loss
  0.024 on the standardised latent); the outer search approximates the
  inverse sqrt with a cubic; errors compound to 3.9e-2.
- Supports contribution 1: our latent is closed form by construction, so no
  inner fit and no compounding (A: 1.3e-5, one SR step).
- Honest note: a final constant refit of the composed formula would likely
  improve C. It is not part of Cranmer et al. (2020), so it is left out to
  keep the baseline faithful; offer it as a variant if reviewers ask.
- Implementation note: the original L1 on z was dodged by rescaling (all
  latents shrank, decoder weights grew); fixed with the scale-invariant
  penalty |z_j| * ||W_j|| (RESEARCH_LOG 58). Describe this in the baselines
  section so the comparison is seen as fair.

### HILL-C (distillation, aligned Hill)

- One latent kept; inner PySR found z = c - sqrt(Hill quadratic) and the
  outer map is linear, so the latent is the right invariant and is affine
  in y: here the two-step chain costs nothing.
- The error (1.4e-2) is entirely the inner search on 6 raw components:
  complexity reaches the maxsize 40 cap before every term gets its own
  constant (s13 and s23 share one; others rounded, 5-20% off the truth).
  This is the same limit PySR alone hits (HILL-B).
- Point for the paper: distillation still has to solve a 6-input symbolic
  problem (z from x), so it inherits PySR's difficulty with dimension. Our
  encoder replaces that step with a learned tensor in a fixed invariant
  form, which is exact by construction (A: 1.3e-5). Supports contribution 1
  (one SR step on a closed-form latent) and 2 (structure learned by gradient
  descent, not searched).

### RH2-C (distillation, rotated Hill 2D)

- One latent kept; inner PySR found the rotated Hill quadratic (affine in
  y^2) with coefficients 0.6-2.7% off (s11 s22 pinned to -1: one constant
  short, as PySR alone in RH2-B); outer y = sqrt(z0 + 2.123) - 0.315 has the
  right shape but its offset does not match the latent's (1.728). Composed
  1.1e-2, worse than PySR alone (1.5e-4) on the same 3 inputs.
- Point for the paper: even in low dimension, splitting one SR problem into
  two (z from x, then y from z) lets each step's small errors compound;
  distillation is worse than PySR alone here. Our latent needs no inner
  search (RH2-A 1.1e-6). Supports contribution 1.

### RH3-C (distillation, rotated Hill 3D)

- One latent kept; the network itself is accurate (predicts y to 2.2e-3
  nrmse), so the latent contains the right information.
- The inner PySR search (z from 6 raw inputs) hits the maxsize 40 cap and
  returns a near-isotropic Hill-like form (s13, s23 share a constant; no
  rotation cross terms), exactly like PySR alone (RH3-B). Composed 5.4e-2,
  the same level as B (5.8e-2) and E (5.7e-2).
- Point for the paper: distillation moves the difficulty, it does not remove
  it: a symbolic search over all raw inputs is still needed to explain the
  latent. Our latent is a learned tensor inside a fixed invariant form, so
  there is nothing to search on the raw inputs (RH3-A 1.1e-5). This is the
  sharpest evidence for contribution 1 against the closest prior work.
- Caveat as for RH3-B: maxsize 40 binds the inner search; RH3-B-max checks
  whether a larger cap changes the picture for PySR on raw inputs (the same
  conclusion would apply to C's inner search).

### VM25-E (fixed library, von Mises)

- Recovered: y = sqrt(0.0024 F2^2 - 0.0008 F1^2) at complexity 12, i.e. von
  Mises in isotropic invariants. For isotropic surfaces the fixed library is
  enough; it shortens the formula (12 vs 32-36 on raw components).

### HILL-A / HILL-F (ours, aligned Hill)

- n = 1, I11, complexity 4, 1.3e-5. Learned A matches the Hill tensor:
  cosine 0.9999999996, all five non-zero eigenvalues to 4-5 digits.
  Anisotropy is absorbed into A without any change to the method.

### HILL-B (PySR alone, aligned Hill)

- Not recovered (7.4e-3, loss plateau 4.7e-5; the author knows from earlier
  runs that it does not go lower). The equation has the Hill shape; its
  quadratic form matches the truth within 0.1% (normal block) and 0.3%
  (s23), but s12 and s13 share one coefficient (truth 0.22 vs 0.20). One
  missing constant is the whole error; adding it costs complexity beyond
  the plateau at 38.
- First surface where A succeeds and B fails.

### HILL-E / RH2-E / RH3-E (fixed library, anisotropic surfaces)

- Not recovered (6-7%), loss plateaus at 2.5-3e-3 however long the formula.
- Expected by construction: with identity tensors every feature is
  isotropic (unchanged by rotating sigma), so no formula in them can express
  an anisotropic surface. On RH3 PySR returns exactly the closest von Mises
  form.
- E vs A is the ablation for contribution 2 (learned structural tensor):
  same library, same PySR, only the tensor is fixed. This replaces the
  "fixed A = I" ablation.

### HILL-D / RH2-D / RH3-D (sparse linear)

- Exact (see "Sparse linear solves the whole Hill ladder" above).

### RH2-A / RH2-F (ours, rotated Hill 2D)

- n = 1, I11, complexity 4, 1.1e-6 (10x better than 6D: 3x3 block).
  Cosine 0.99999999999. Time to recovery 1306 s, of which PySR 20 s: the
  cost is the encoder, PySR's part is trivial.

### RH2-B (PySR alone, rotated Hill 2D)

- Recovered at 3.2e-4, not at 1e-4 (1.4e-4 fresh, 1.5e-4 test; loss 2.1e-8).
  Same failure as HILL-B: right quadratic shape, but s11^2 and s22^2 forced
  equal while the truth differs by 0.12%. The author had seen PySR alone
  solve this case; another seed may cross the threshold. Report honestly as
  borderline.

### RH3-A / RH3-F (ours, rotated Hill 3D, the core case)

- n = 1, I11, complexity 4, 1.1e-5; PySR reached loss 1e-8 after 20 s.
  Learned A vs truth cosine 0.9999999997; eigenvalues equal HILL-A's (same
  tensor, rotated): the rotation is absorbed into the eigenvectors of A.

### RH3-B (PySR alone, rotated Hill 3D, the core comparison)

- Not recovered (5.8e-2), loss plateau 2.2e-3 after 1056 s.
- The best equations are a von Mises-like form (equal-weight squared stress
  differences + squared shears, one shear rescaled) with a fourth root and
  an offset; the rotation's cross terms (s11 s23, s13 s12, ...) never appear.
  PySR alone does not find the right form, not just the constants.
- Head-to-head: A 1.1e-5 at complexity 4 with PySR at loss 1e-8 in 20 s vs
  B 5.8e-2 at complexity 34 after 1056 s.
- PySR alone across the ladder: recovered (VM) -> one constant short (HILL,
  RH2) -> wrong form (RH3). Clean degradation with anisotropy and dimension.
- Priority: more seeds for RH3-B (and A) before the claim goes in the paper.
- Caveat (maxsize): all arms share the author's PySR config with
  maxsize = 40. The exact rotated Hill formula on raw components has 21
  quadratic terms (complexity ~80+), so B cannot express it under the cap;
  ours needs 4. Shortening the formula is part of our point, but a reviewer
  may say PySR alone only needed a larger maxsize. Planned check: RH3-B with
  maxsize 150 (RH3-B-max; the expanded exact form needs ~143 with
  constants costing 2, and fits the other constraints). If it still fails, the claim is much stronger.
- RH3-B-max (done, RESEARCH_LOG 65): with maxsize 150 and 92 min (5x
  RH3-B's time), PySR alone never went beyond complexity 80, best loss
  7.8e-4, test error 3.4e-2 (RH3-B: 5.8e-2). Not recovered, four orders of
  magnitude from the threshold. The cap was not the reason: the search does
  not find its way to a 143-node formula. Answer to the reviewer: raising
  the cap and the time helps a little; it does not solve the problem. The
  encoder turns it into a 4-node problem PySR solves in 20 s.
- Same settings for every arm (fairness). Distillation's inner searches use
  plain MSE instead of relative weights because the latents cross zero; its
  outer search uses the config unchanged.

## FEY-B: PySR alone on the original Feynman inputs (RESEARCH_LOG 84)

- **Result.** With the budget the PySR paper states for its own benchmark
  (8 cores, 1 h, 40 populations x 1000), PySR alone recovers 93 of 119
  Feynman equations (78.2%, seed 42; relative L2 < 1e-6 on fresh points).
- **Meaning.** This is the reference line for the redundancy experiment: the
  success rate PySR reaches when it is given exactly the right inputs. The
  claim to test is that ours on a redundant input space returns to this
  level while PySR alone on the same space drops below it.
- **Why the budget does not matter here.** Our earlier 15-min, 30 x 50 budget
  gave 86 of the same 109 equations vs 87 now; 7 gained and 6 lost are
  single-seed noise. Recovered equations take a median of 49 s; the 26
  failures use the full hour without success, so they are limited by search
  difficulty, not time.
- **Caveats.** One seed. Scoring is stricter than the PySR paper's (it
  counts the true form anywhere on the Pareto front, by eye; we score only
  the selected equation, numerically). test_9 ran on the Mac (queue delay),
  same config and seed.
- **Contribution supported.** Fair, literature-matched baseline; none of the
  method's claims rest on it alone.

## FEY-L1-B: PySR alone when each input is split in two (RESEARCH_LOG 86)

- **Result.** Same rows, same y, same PySR budget as FEY-B; only each input
  x is replaced by two columns w, z with x = w + z. PySR alone drops from
  93/119 (78%) to 54/119 (45%). It recovers nothing new: the 54 are a
  subset of FEY-B's 93, and 39 are lost.
- **Meaning.** A purely representational change, which leaves the formula
  and its difficulty unchanged, costs PySR 39 equations. This is the
  failure mode the method targets: the useful variables are linear
  combinations of the given inputs, and PySR has to discover the sums
  inside its own expression search.
- **Why.** Each sum adds at least 2 nodes per occurrence and doubles the
  number of input symbols, so the search space grows and the expressions
  approach maxsize 35. The loss grows with d: no losses at d = 1, one at
  d = 2, all 14 equations with d >= 6 are lost. Even the kept equations
  take ~13x longer (median 38 s -> 484 s), and 65 of 119 searches use the
  full hour (26 in FEY-B).
- **Caveats.** One seed (39 lost vs 0 gained is well beyond the +-2 noise).
  maxsize 35 is part of the effect for large d; the budget equals the
  PySR paper's. 9 of the lost are near misses (< 1e-3).
- **Contribution supported.** Motivation: redundancy in the input
  representation alone breaks PySR; sets the gap the encoder must close
  (FEY-L1-A should return toward 93).

## FEY-L1-A: ours when each input is split in two (RESEARCH_LOG 88)

- **Result.** On the same split inputs, rows and PySR budget as FEY-L1-B,
  the pipeline (linear encoder on raw inputs, exact rows, PySR on J)
  recovers 75/119 (63%) vs 54/119 (45%) for PySR alone, and the original
  baseline is 93/119 (78%). 26 gained and 5 lost vs PySR alone; the
  encoder recovers 21 of the 39 equations the redundancy cost PySR.
- **Meaning.** The encoder does what the story claims: it finds which
  linear combinations of redundant inputs matter and hands PySR the
  original variables. In 88/119 equations every snapped row is exactly one
  true sum (e.g. u3 + u8), with no supervision about the split. When Stage
  1 selects n = d, 69/85 equations are recovered (81%), at or above the
  FEY-B rate (78%): with the right n, redundancy costs almost nothing.
- **Why the gap to 93 remains.** Almost all of it is Stage 1 choosing n
  too small (n < d on 33 equations, only 5 recovered). Acceptance is
  relative_to_reference with factor 2: a model with one variable fewer is
  accepted if its val error is within 2x of the dense reference. This
  fails in two ways: (i) the reference itself fits poorly (9 equations,
  e.g. III_15_12, where log y of 2U(1-cos kd) is hard to fit, so n = 1
  passes), and (ii) n = d - 1 is genuinely within 2x of a good reference
  (24 equations). The rows are then sums of two variables, and no formula
  in the merged variables exists. The remaining 16 failures with correct
  rows are PySR budget (15 of 16 reach the 1 h cap; 11 near misses < 1e-3).
- **Caveats.** One seed. Stage 1+2 add a median 284 s before PySR. A
  stricter acceptance would likely raise the n = d share, but it is a
  tuned change and must be opt-in so the rotated-Hill defaults stay. The
  gain is largest at d = 3-4 (21 -> 30, 15 -> 22); at d >= 6 only 2/14,
  mostly due to under-selected n.
- **Contribution supported.** Main generalization claim, partially: on a
  redundant linear input space the encoder restores most of PySR's
  success (+21 net), selects exact interpretable rows, and the residual
  gap is attributed to a specific, fixable stage (n selection), not to
  the idea.

## FEY-L1-S1: choosing n in Stage 1 (RESEARCH_LOG 89, 90)

- **Result.** A knee rule chooses the bottleneck size much more reliably
  than the factor-2 rule. The knee rule accepts the first n that passes the
  old threshold only if adding one more row improves val nrmse by less than
  1.25x. It is combined with choosing log y or y by the reference's val
  error. On the 98 held-out L1 equations, n equals the true minimal
  bottleneck n* in 88 cases, vs 82 for the old rule. Under-selection, the
  failure that makes recovery impossible, drops from 15 to 5. r was chosen
  on the 21 pilot equations only (16/21 vs 8/21 for the old rule) and then
  frozen.
- **Meaning.** Choosing n is a model-selection problem. The old rule asked
  "is this n good enough compared with the full model?", which is too lax
  when the full model is good. The knee asks "does one more row still
  help?", which is scale-free: it does not depend on how well an MLP can
  fit the equation. The gap between the two kinds of step supports this.
  A row that is still missing usually reduces val error by more than 1.5x
  (dev median 1.54). An unneeded row changes it by about the restart noise
  (median 0.96, 95% 1.27).
- **Why some still fail.** 4 of the 10 held-out misses have a reference
  MLP that cannot fit the equation (val nrmse 0.13-0.56: III_19_51,
  III_8_54, test_14, test_20). With no good fit at any n, no threshold
  can select n; the problem lies in Stage 1 training, not the rule. The
  other misses are off by one, mostly one row too many (5).
- **Caveats.** One seed. The two step distributions overlap (dev: some
  missing-row steps change val by < 1.0x when n is far below n*), so the
  rule trades a few overshoots (4 new) for fewer undershoots (10 fixed).
  n* is the rank of the formula's input gradients, a property of the
  formula, so it is valid ground truth for a linear bottleneck. 10/119
  equations have n* < d (e.g. a distance needs only two differences).
  This measures Stage 1 only; recovery is not shown until FEY-L1-A is
  rerun with the rule.
- **Contribution supported.** The adaptive choice of n, the
  pipeline's first claim, works on redundant inputs when it is a
  relative-improvement (knee) test. Ground truth for n is obtained from the
  formula without supervision of the encoder. This also gives a dev /
  held-out protocol for Stage 1 hyperparameters that does not involve
  PySR.

## FEY-L1-A2: ours with the fixed Stage 1 rule (RESEARCH_LOG 92)

- **Result.** With the S1 rule (knee 1.25 + target choice), the
  pipeline on redundant inputs (x = w + z) recovers 91/118. On the same
  equations: 75 with the old Stage 1 rule, 54 for PySR alone on the
  redundant inputs, and 92 for PySR alone on the original variables. On
  the 98 held-out equations it ties PySR on the original variables (81 vs
  81).
- **Meaning.** Doubling the inputs costs PySR alone 38 equations. The
  encoder recovers 37 of those 38, i.e. almost all of the cost of
  redundancy. This is the generalization claim in its strongest form so
  far: the encoder turns an overparameterized input space back into the
  original variables (101/118 equations have every row exactly one true
  sum) without being told the split.
- **Why the gain.** It comes mainly from choosing n correctly: where the
  new rule changed n, 1 -> 11 recovered. Under-selection never recovers (0
  of 25 under the old rule, 0 of 6 now), so a Stage 1 rule that rather errs
  on one row too many is the right design. Overshoot cost nothing here (2/2
  recovered).
- **Remaining failures.** 21 of 27 have the correct n and pure rows
  but PySR hit its 1 h cap (13 near misses < 1e-3): the PySR budget limits
  them, not the encoder. 4 have a reference MLP that cannot fit the target, so
  Stage 1 cannot choose n.
- **Caveats.** One seed. About +3 of the +16 over FEY-L1-A is run-to-run
  noise (equations with identical n and target). r was chosen on 21 dev
  equations of this same level; the held-out 98 and L2/L3 are the fair test.
  test_9 is still pending.
- **Contribution supported.** Core generalization claim: the pipeline as a
  PySR front end removes the penalty of redundant linear inputs on
  Feynman (54 -> 91, vs 92 on clean inputs), with an n-selection rule
  tuned only on a dev split.

## FEY-L1 final (A2 + A3): the three-way comparison (RESEARCH_LOG 92-96)

- **Result (all 119 L1 equations, one seed).** PySR alone on the original
  inputs 93; PySR alone after splitting each input in two 54; ours (A2 rule
  + log(-y) target) 92. Held out (98 equations not used to tune Stage 1):
  ours 82, PySR on the original inputs 81.
- **Meaning.** This is the story in numbers: splitting and expanding the
  inputs breaks PySR (-39), and the encoder in front of PySR brings it back
  to its level on the original inputs. The two do not solve the same set:
  83 both, 9 only ours (the encoder hands PySR the right combinations and it
  finishes in time; e.g. I_9_18 with 9 variables but only 6 that matter),
  10 only PySR on the original inputs.
- **Why ours misses those 10.** Half are Stage 1 choosing n too small,
  each for a stated reason: a target the MLP cannot fit (III_8_54, sin^2 over
  several periods; test_20, unexplained underfit), variables too weak
  for the MLP to notice (test_7), or one row short near the knee
  threshold (test_12, test_19). The other half have the right n and exact
  rows but PySR misses: two at the time cap, one wrong formula, one
  spurious constant (III_19_51, L2 1.06e-6 vs the 1e-6 criterion).
- **Caveats.** One seed; the +-2 PySR noise means ours vs FEY-B (92 vs 93)
  is a tie. Stage 1 hyperparameters (r = 1.25, target choice) were chosen
  on the 21 dev equations; held-out and L2/L3 are the fair tests. Two
  pipeline fixes came from looking at L1 failures (scoring bug, log(-y)).
  Both are generic (no equation-specific choice), but L2/L3 must be run
  with the rule frozen.
- **Contribution supported.** Main generalization claim: as a PySR front
  end, the encoder removes the cost of a redundant linear input space
  (54 -> 92, PySR on clean inputs 93), finding exact interpretable
  combinations; the remaining misses have identified causes.

## FEY-L3-B: PySR alone with split inputs plus distractors (RESEARCH_LOG 100)

- **Result (all 119; 4 tasks rerun after a Julia GC crash).** PySR alone
  recovers 52/119; L1-B (split only) 54, FEY-B (original inputs) 93. All
  equations with d >= 6 are lost, as on L1.
- **Meaning.** Adding d irrelevant inputs on top of the split (3d inputs in
  total) does not hurt PySR measurably beyond the split itself. The cost of
  the redundant representation is the linear mixing of the inputs, not the
  extra columns: PySR seems to ignore unused inputs cheaply but cannot
  cheaply assemble sums.
- **Why.** Distractors only enlarge the leaf set; a correct expression never
  uses them, and PySR's selection drops expressions that do. The sums
  still cost 2+ nodes per occurrence, which is what pushes the expressions
  toward maxsize 35 and the time cap (64/115 full hour vs 23 for FEY-B).
- **Caveats.** One seed: 9 gained and 11 lost vs L1-B shows how much single
  equations move between runs; only the totals are meaningful. Run on Vera
  (x86_64, CPU torch) while L1-B ran on Arrhenius. 4 tasks crashed in
  Julia's GC (not memory, not the equations) and passed on rerun.
- **Contribution supported.** L3 baseline for the held-out test: the gap
  FEY-L3-A must close is 52 -> ~93. Also supports the framing that the
  harmful redundancy is mixing, which is what the linear encoder removes.

## FEY-L2-B: PySR alone when each input is split in three (RESEARCH_LOG 102)

- **Result.** 36/119, vs 54 on L1 (split in two) and 93 on the original
  inputs. Nothing is gained against FEY-B; 57 equations are lost. At d = 4
  PySR keeps 6/32 (L1 15, original 24); at d >= 5 it keeps 1/34.
- **Meaning.** The cost of redundancy grows with how finely the useful
  variables are spread over the inputs: each occurrence of a variable now
  costs a three-term sum, so PySR loses even more equations than on L1. This
  is the strongest version of the failure the encoder targets.
- **Why.** Expression size grows with the number of parts per variable and
  hits maxsize 35 and the 1 h cap sooner: 83/119 searches use the full hour
  (L1 65, original 26), and even the 36 kept take a median 847 s.
- **Caveats.** One seed. Tasks 1-105 ran on Arrhenius, 106-119 on Vera
  (same settings). The loss vs L1 (20 lost, 2 gained) is well beyond noise.
- **Contribution supported.** Motivation, scaled up: PySR degrades
  monotonically with redundancy (93 -> 54 -> 36).

## FEY-L2-A: ours when each input is split in three (RESEARCH_LOG 102)

- **Result.** 79/119 with the Stage 1 rule frozen (nothing tuned on L2, so
  all 119 are held out). PySR alone on the same inputs 36 (45 gained, 2
  lost); PySR on the original inputs 93 (4 only ours, 18 only PySR).
- **Meaning.** The encoder recovers 43 of the 57 equations the finer split
  takes from PySR, so the method generalizes to a redundancy level it was
  not tuned on. It does not fully close the gap here, unlike L1 (92 vs 93).
- **Why the gap.** Mostly Stage 1 choosing too few rows: n < d on 22
  equations (ours 5/22, PySR on original 17/22), and 12 of the 18
  PySR-only equations are in this group. When n = d the rows are almost
  always the exact sums (pure rows on 93) and ours matches PySR on the
  original inputs (71 vs 74 on those 93). With three parts per variable
  the MLP sees each variable's effect spread more thinly, so weak variables
  fall below the knee threshold more often.
- **Caveats.** One seed; tasks 1-98 on Arrhenius, 99-119 on Vera. 14 near
  misses (< 1e-3) would move the total with a looser criterion; we keep
  1e-6 throughout.
- **Contribution supported.** Held-out generalization of the front-end
  claim (36 -> 79), and an honest limit: Stage 1's choice of n is the
  bottleneck as redundancy grows. Ladder so far: PySR 93 / 54 / 36 / 52
  (original / L1 / L2 / L3), ours - / 92 / 79 / - (FEY-A and FEY-L3-A to come).

## FEY-A: ours on the original Feynman inputs (RESEARCH_LOG 103)

- **Result.** 89/119 vs PySR alone 93/119, same config as the redundancy
  ladder. Stage 1 finds no reduction on 104 equations, where the pipeline
  hands the problem to PySR unchanged (identical result by construction).
  On the 15 it reduces: ours 4, PySR alone 8 (1 gained, 5 lost).
- **Meaning.** With no redundancy to remove, the encoder mostly steps
  aside, as it should. Where it does act on clean inputs it is right when
  the physics has differences of variables (I_9_18, I_8_14, I_6_2b,
  III_9_52, test_2, test_3: rows are exactly x_i - x_j), and it gains
  I_9_18, which PySR alone misses.
- **Why the 5 losses.** Four are Stage 1 choosing n too small and merging
  variables that act separately (III_8_54, test_5, test_7, test_19); the
  same failure explains most of ours' misses on L1 and L2. One (I_29_16)
  has exact rows but PySR timed out on the encoded problem.
- **Caveats.** One seed; a net -4 is near the +-2 PySR noise. No-reduction
  rows reuse FEY-B rather than a separate PySR run (same settings and
  seed). Stage 1 adds a median 171 s per equation.
- **Contribution supported.** "Does no harm" check, with an honest
  qualification: the encoder costs little on clean inputs (89 vs 93) and
  the cost has one identified cause, Stage 1's choice of n, which is also
  the main limit on L2. Full ladder (PySR / ours): original 93 / 89,
  L1 54 / 92, L2 36 / 79, L3 52 / to run.

## Stage 1 rule after FEY-A: last-n check + reference-fit gate (RESEARCH_LOG 105, 106)

- Meaning: ours lost to PySR alone on the original inputs (89 vs 93)
  because Stage 1 compressed 15 equations it should have left alone. Two
  Stage 1 changes, replayed exactly on the saved runs, give original 92 /
  L1 91 / L2 80 (PySR alone 93 / 54 / 36): the encoder no longer hurts
  clean inputs beyond single-seed noise and keeps the redundancy gains.
- Why: (1) the knee rule accepted the largest swept n without comparing it
  with the full-input fit, which is its n + 1 (a bug); (2) when the
  full-input network itself does not fit (NRMSE > 0.04), its fit errors are
  larger than the error of a wrong merge, so Stage 1 cannot judge; handing
  the inputs to PySR unchanged is the safe default.
- Honest notes: the gate value was chosen after seeing original/L1/L2;
  FEY-L3-A is the held-out check. The remaining loss on the original inputs
  (test_5, I_29_16: the merged fit is as good as the full fit) is invisible
  to any fit-based rule; that is a limit of an MLP-precision Stage 1. Gate
  0.02 would give 93 on the original at the cost of L2 (70).
- Contribution supported: "the encoder does no harm without redundancy"
  holds up to one equation (within noise), with a rule that is a stated,
  checkable condition rather than a tuned budget split.

## FEY-L3-A: held-out level for the frozen Stage 1 rule (RESEARCH_LOG 107)

- Meaning: with the rule fixed before L3 was run, ours recovers 83/119 on
  L3 vs 52 for PySR alone on the same inputs (93 on the original inputs).
  32 gained, 1 lost (a near miss). The gate sent 14 equations to PySR
  unchanged; it never removed an equation PySR alone solved and ours lost.
- Why: same mechanism as L1/L2: the encoder collapses the redundant copies
  back to the true variables (n = d on 89) so PySR searches the original
  problem.
- Caveats: single seed; the gate value was chosen on original/L1/L2 (L3
  is the held-out check for that choice); 27 searches still hit the 1 h cap
  and 16 end as near misses, so the remaining gap to 93 is partly budget.
- Contribution supported: the redundancy result holds on a level the rule
  was not tuned on, with no-harm on clean inputs (92 vs 93, within noise).

## Yld2004 limitation, checked (RESEARCH_LOG 109)

- In the invariants of its two transformed stresses Yld2004 (a = 8) is a
  110-term polynomial (all possible monomials). Adding degree-1 features
  would let the encoder produce all six invariants exactly, but the outer
  function is still 110 terms, so no readable formula exists in invariant
  form. Its compact form uses eigenvalues of transformed stresses.
- Paper wording: a limitation of invariant-based encoders for
  eigenvalue-defined (Barlat-type) criteria, not a missing invariant; no
  method in our comparison gives a readable Yld2004 formula.

## Remaining gap to PySR-on-original (RESEARCH_LOG 110-112)

- With an exact encoding, ours and PySR alone win and lose about equally
  often (L1 8/5, L2 4/6, L3 6/6): those misses are PySR search variance, not
  the encoder.
- The rest are equations where the MLP cannot fit well enough to choose n
  (reference NRMSE 0.04-0.9). Neither more reference restarts nor gating on
  the best fit seen changes the outcome, so this is a limit of a
  neural-fit Stage 1, to state in the paper (with the counts: L1 4, L2 8,
  L3 6 such equations).

## One Stage 1 rule for all data (RESEARCH_LOG 114)

- Meaning: the same rule (fit within 2x of the bottleneck-free network,
  then a 1.25x knee, also at the largest size) gives the old answers on
  the five Hill-ladder surfaces and CB2001, and more correct n than the
  hand-tuned absolute threshold on synthetic set a (63-67 vs 55 of 70).
  So the per-dataset rules can be replaced by one rule without losing the
  core result.
- Why it transfers: both tests compare errors on the same data (the
  reference, or the next n), so the scale of y cancels. The only absolute
  number is the gate (0.04 on NRMSE), and it is the only part whose effect
  depends on the dataset: +2 on Feynman original, -4 on set a, fires only
  on Yld2004 among the surfaces.
- Why two tests: the knee alone stops on plateaus of the error curve
  (17-20 wrong small n per Feynman level, 1.9-86x the reference); the 2x
  test alone accepts wrong compressions that damage only a small term of
  the target (test_7). Each catches what the other misses.
- Caveats: single seed for every Stage 1 run; gate value chosen after
  seeing Feynman original/L1/L2; Yld2004 Stage 2 at n = 4 not scored (no
  readable formula exists, entry 109).
- Contribution supported: a dataset-agnostic, scale-free n-selection rule
  (method section); the gate is reported as an optional safeguard with its
  measured trade-off.
- Decision (RESEARCH_LOG 115): gate on for Feynman only, where the MLP
  cannot fit oscillatory targets (11 of 14 gated L3 equations contain
  sin/cos); off for yield and set a (set a 67/70 correct n). Full write-up
  with every number and its origin: `experiments/STAGE1_RULE.md`.

## Absolute tolerance (utol) instead of the 2x-reference test (RESEARCH_LOG 116)

- Meaning: an absolute tolerance on NRMSE ("smallest n with error <=
  utol", and no compression if the full-input reference misses utol) was
  replayed on all saved Stage 1 curves. No single utol matches the
  unified rule. Feynman original / L1 / L2 / L3: frozen 92 / 91 / 80 / 83;
  best absolute setting 92 / 60-62 / 38 / 51-55 (utol 0.005) or
  82-84 / 79-81 / 64-66 / 73-76 (utol 0.02). Set a: frozen 67/70; best
  45 with the reference condition, 64 without it (utol 0.01).
- Why: the attainable NRMSE differs by dataset and by level (0.002 on
  clean original Feynman, 0.003-0.03 with redundant inputs, up to 0.05 for
  d = 12 synthetic). A small utol refuses correct compressions; a large
  one accepts approximate compressions that are below the formula's
  gradient rank (number of linear combinations y needs), where an exact
  formula cannot exist: 13-16 such choices per Feynman level at utol 0.02
  against 0-4 for the frozen rule.
- Also shown: the full-input network is not the best fit in practice.
  On set a with d = 10-12 the reference reaches 0.016-0.05 while n = 2
  reaches 0.0004-0.006, so "reference must reach utol" removes correct
  compressions.
- Honest notes: the 2x factor and the reference depend on the network,
  which is why one MLP is fixed for all data; the "cannot fit -> give PySR
  everything" idea is the fit gate. Reading B (no reference condition) is
  unresolved on many Feynman equations because the saved sweeps stop at
  the chosen n. One seed.
- Contribution supported: a data-relative acceptance threshold is needed
  for one setting to transfer across datasets whose attainable error
  differs by an order of magnitude; the gradient rank gives a hard check
  that a chosen n is not an approximate compression.

## Simplifying the Stage 1 rule: utol as floor, gate on the chosen network (RESEARCH_LOG 117)

- Meaning: two changes make the rule simpler with no measurable cost on
  the saved curves. (1) The fixed floor 1e-3 becomes the user tolerance
  utol: test 1 is "e_n <= max(2 e_ref, utol)", so the supervisor's rule
  (smallest n reaching utol) is contained in ours, and the 2x-reference
  part only matters when utol is out of reach. Results identical for utol
  0.005-0.02 (one L1 equation moves to an untested n). (2) The fit gate
  judged on the chosen (or best) network instead of the reference can be
  on for every dataset: Feynman 92 / 91 / 80 (L3 needs a rerun), set a
  67, yield unchanged, so the "Feynman only" exception goes away.
- Why: the reference is an estimate of what the MLP reaches, not a
  ceiling; at high d the bottleneck network fits better (set a d = 10-12,
  0.016-0.05 vs 0.0004-0.006). A gate on the reference therefore blocks
  correct compressions on set a; a gate on the network actually handed to
  PySR does not, and still blocks the oscillatory Feynman equations the
  MLP cannot fit at any n.
- The two ratios are not redundant: one shared ratio gives more choices
  below the gradient rank (ratio 2: 3/8/10/8 per level vs 0/2/3/4).
  The 2x compares networks with and without a bottleneck (looser); 1.25
  compares neighbouring n of the same network (tighter).
- Caveats: replay only; L3 for the moved gate untested; one seed.
- Contribution supported: the Stage 1 rule can be stated as "accept the
  smallest n that is good enough for the user (utol) or close to what the
  network can reach (2x), and that the next n does not clearly improve
  (1.25x); compress only if that network fits the data (R^2 >= 0.998)".
- Reference vs bottleneck (follow-up): in capacity the reference is a
  ceiling (bottleneck = rank-n first layer), but trained on 3000 samples
  with a fixed budget the bottleneck fits better on L1 107/119, L2 114/119,
  L3 102/105, set a 59/70 (median 1.7-3.6x); on original Feynman the
  reference wins (112/119). Paper wording: the reference estimates what
  this MLP reaches on these data; it is not a guaranteed ceiling.

## Why r = 2 in test 1 (RESEARCH_LOG 118)

- Meaning: r only separates sizes n with enough variables from sizes
  missing one. Over all saved sweeps, enough sizes have e_n / e_ref median
  0.51 (95th percentile 1.28); missing sizes median 11.9 (5th percentile
  1.58). r = 2 passes 99.2% of enough sizes and 6.6% of missing ones.
- Results are flat for r in 1.5-3 (Feynman 92 / 89-91 / 79-80 / 82-83 vs
  92 / 91 / 80 / 83 at r = 2; set a 67); r = 5-10 accepts missing-variable
  sizes (below-rank choices 8-14 per level), r = 1.25 rejects some correct
  sizes.
- Contribution supported: r is not a tuned hyperparameter; it is any
  value inside a wide gap between two error populations, and 2 is in the
  middle of that gap.

## One Stage 2 method: snap on the yield data (RESEARCH_LOG 119)

- **Meaning.** Rounding the Stage 1 rows (snap) recovers the Hill invariant I11 directly on
  hill and rh3, matching gated. On vm25 and vm100 the D=1 row is I11 too, but the refit
  misses the 2x acceptance; on rh2 the basis choice (pivot on the largest raw coefficient)
  breaks rounding; on CB2001 snap is 7x worse than graded.
- **Why.** Gated retrains encoder and invariant tensor together while pushing small
  coefficients to zero, so the remaining terms can absorb what the dropped ones did.
  Snap freezes the rounded row and only refits, so it depends on a good basis, good
  scaling and a converged refit.
- **Honest notes.** Snap as coded is not yet one method for all data. The failures have
  specific causes (constant inputs, pivot rule, row scaling, refit length); fixing them
  would be new opt-in code and Hill reruns. One seed.
- **Contribution supported.** None yet; this decides whether the paper can describe a
  single Stage 2 procedure.

## One Stage 2 method: gate -> fewest terms -> round (S2-GR, RESEARCH_LOG 120)

Table: `experiments/outputs/stage2_gate_round_probe.txt`. One setting everywhere (Hill's
gate settings), acceptance <= max(2 x Stage 1 error, 1e-3). One seed.

| family | cases | pass | rounded | vs current method |
|---|---|---|---|---|
| Hill ladder | 5 | 5 | 4 (vm25 already 1 term) | same answer as gated: I11 alone |
| CB2001 | 1 | 1 | 0 | finds the degree split itself (9 degree-2 terms, 17 degree-3 terms); test 1.4e-2 vs graded 4.5e-3 |
| Feynman L1 (dev 22) | 22 | 21 | 19 | all 19 rounded span the same space as snap; 9/19 use more terms (198 vs 142 in total) |
| set a | 14 | 3 | 2 | graded passes 14/14 |

- **Meaning.** One gated method with one setting covers Hill, Feynman and CB2001. On
  CB2001 it reaches the pure-degree rows without the graded rule, which supports the
  argument that graded's answer is simply the sparsest basis. It does not cover set a.
- **Why.**
  - Feynman extra terms: k caps the largest row, not the total, and rounding without
    RREF keeps mixes such as u1+u3+u7+u10. The exact row space is right in every case.
  - Feynman misses: I_29_4 and I_9_18 have the same rows as snap but the refit misses
    the threshold narrowly (1.26e-2 vs 9.0e-3; 8.6e-3 vs 7.3e-3), so this is refit
    noise. On I_15_10 the gate did not find the 2-term rows (k=6).
  - set a: the true rows use all products (dense). L1 0.1 removes small but needed cross
    terms during gate training, so even the largest k fails (error 0.03-0.6).
- **Honest notes.**
  - CB2001 is 3x less accurate than graded and is not rounded.
  - The 22 Feynman cases are a dev subset.
  - Set a fails because of the method's prior (few terms), not because of a bug. A fixed
    L1 strength is itself a tuned number.
- **Contribution supported.** Partial: "one Stage 2 method" holds for the yield data and
  Feynman (with an exact change of basis after rounding, still to add) but not for dense
  rows. Either set a needs a fallback (keep the Stage 1 rows when no k passes) or the
  paper states the few-terms prior as a limitation.

## Is the Stage 1 rule tied to the [64, 64] decoder? (S1, FEY-S1-DEC, RESEARCH_LOG 120)

Only the decoder changed: [256, 256, 256] + L2 1e-6 vs [64, 64]. Rule numbers unchanged.
Table: `experiments/outputs/s1_bigdec_replay.txt`. One seed.

| data | frozen rule, [64,64] | frozen rule, bigger | same n | best utol, [64,64] | best utol, bigger |
|---|---|---|---|---|---|
| Feynman L1 (119) | 98 | 105 | 108/119 | 84 (0.02) | 88 (0.02) |
| set a (70) | 63 | 68 | 61/70 | 45 (0.02) | 48 (0.02) |
| yield (6) | 6 | 4 | 4/6 | - | - |

Factor 1.5 / 2 / 3 with the bigger decoder: 105 / 105 / 104 (Feynman), 68 / 68 / 68 (set a).

- **Meaning.** The rule is not tied to [64, 64]: with the same numbers it is right more
  often with a stronger decoder, and the factor can move from 1.5 to 3 without changing
  the count. utol improves with the stronger decoder but stays well below the relative
  rule (Feynman 88 vs 105, set a 48 vs 68). At 0.02 it still says "no reduction" on 15
  Feynman and 14 set a problems.
- **Why.** The relative rule compares each n with the same network without a bottleneck,
  so a stronger decoder lowers both errors together. utol compares with a fixed number,
  so any problem whose reference error is above that number can never be reduced, however
  redundant its inputs are.
- **Yield.** vm25, vm100, rh2 and CB2001 pick the same n. On hill and rh3 the bigger
  decoder trains worse at n = 1 (val 0.011 vs 0.003 with [64, 64]) under Hill's unchanged
  training settings (50000 epochs, same lr), so the rule correctly refuses n = 1 (hill: no
  n; rh3: n = 2). This is an optimization problem of the bigger decoder, not a rule
  problem. The yield runs used a Vera A40 GPU (the Mac runs used CPU), so float-level
  differences apply. Each took 0.6-4.5 h vs about 45 min with [64, 64].
- **Honest notes.**
  - One seed.
  - The Feynman gate 0.04 is still in the frozen rule. With the bigger decoder, 10/119
    Feynman references (none on set a) are above 0.04.
  - The utol values tested are the same grid on both data sets; the best one, 0.02, was
    picked after the fact.
- **Contribution supported.** An answer to the supervisor: the rule numbers are not
  specific to one network size (Feynman and set a), and utol as the main rule loses about
  17-20 correct n. The stronger decoder is not a free improvement: it needs its own
  training settings on Hill. Recommended: keep [64, 64] (Hill unchanged) and report the
  bigger decoder as a robustness check.

## Did the bigger decoder fail on Hill because A was learned badly? (RESEARCH_LOG 121)

Check: `experiments/probes/hill_structure_quality.py`, output
`experiments/outputs/hill_structure_quality.txt`. e_A = relative error between I11 = sigma:A:sigma
and the true sigma^T M sigma (best scale factor) on 20000 random stresses; 0 = true Hill tensor.

| surface, n = 1 | [64,64]: val / e_A per restart | [256,256,256]: val / e_A per restart |
|---|---|---|
| hill | 0.0030 / 0.005, 0.0083 / 0.011, 0.0707 / 0.184 | 0.0676 / 0.188, 0.0108 / 0.015, 0.0680 / 0.187 |
| rh3 | 0.0032 / 0.007, 0.0075 / 0.011, 0.0663 / 0.221 | 0.0636 / 0.222, 0.0115 / 0.018, 0.0649 / 0.228 |

- **Meaning.** Yes. The n = 1 error follows how well A was learned, with both decoders. With
  the bigger decoder on hill and rh3, 2 of 3 restarts miss A (e_A ~0.19-0.23, the same
  wrong solution the worst [64, 64] restart reaches), and the best restart's A is about 3x
  less accurate (0.015 vs 0.005). On vm25 and vm100 the bigger decoder still finds A
  (0.008, 0.004).
- **Why.** A is trained together with the decoder. With the same learning rate and
  epochs, the bigger decoder lands in the wrong-A solution more often. Without a
  bottleneck, the bigger decoder fits well even with a poor A (reference e_A 0.37 on hill
  vs 0.08), so a stronger decoder lowers the pressure on A to be right.
- **Honest notes.** One seed set (42-44). Restarts are where A is found, so their number
  matters: even [64, 64] misses A in 1 of 3 restarts.
- **Contribution supported.** Explains the S1 yield result: the bigger decoder hurts Hill
  through the structure tensor, not through the n rule. It supports keeping [64, 64] for
  the yield data.
- **Positivity.** A and a are positive semidefinite by construction in every Hill run
  (hard constraint), confirmed on all checkpoints. The true Hill tensor has one zero
  eigenvalue (pressure does not change yielding), and the restarts that found A have it
  (min/max eigenvalue ~1e-7). The wrong-A restarts do not (~0.7-0.8): they settle on an
  A that still responds to pressure.

## What decides whether the bigger decoder finds A? (RESEARCH_LOG 124)

Probe `experiments/probes/bigdec_start_probe.py`, outputs `experiments/outputs/bigdec_start/`.

| encoder start, 50000 epochs, 5 seeds | hill [256x3] | rh3 [256x3] | vm25 [256x3] | hill [64,64] |
|---|---|---|---|---|
| random (Xavier, BIGDEC-L2, L2 1e-6) | 2/5 | 2/5 | 2/5 | (2/3 in S1) |
| equal weights 1/sqrt(13) | 5/5, e_A <= 0.003 | 5/5, <= 0.002 | 5/5, <= 0.002 | 5/5, <= 0.002 |

- **Meaning.** Finding A is not luck in A or the decoder: swapping only the encoder's start
  turns a failing seed into a found one and back. With an encoder start that weights all
  invariants equally, every start finds the exact Hill tensor, including its zero
  pressure eigenvalue, with both decoders, and val is lower (hill best 0.0008 vs 0.0063).
- **Why.** A is learned only through the encoder weight on I11 (the gradient to A is
  scaled by it). A random start can put that weight near zero; the bigger decoder then
  fits through the other invariants first and A settles in a wrong, pressure-sensitive
  solution. Equal weights give every invariant, including I11, a fair share at the start.
  The sign matters too: equal size with random signs found A in 3/5 only.
- **Honest notes.** 5 seeds per surface, n = 1 only, Mac CPU, no reference initialization.
  Not yet tested: n > 1 (equal rows start identical), Feynman / set a, and the pipeline's
  restart 0 that starts from the reference network.
- **Contribution supported.** A simple, data-independent initialization makes the
  structure tensors reproducible across starts (no extra stage or loss), which removes the
  decoder-size sensitivity found in RESEARCH_LOG 121.

## Does the equal encoder start fix the bigger decoder inside the full Stage 1? (RESEARCH_LOG 126)

Replay `experiments/outputs/s1_bigdec_equal_replay.txt`; frozen rule, 3 restarts (restart 0 from the reference).

| data | [64, 64] | [256x3] random start | [256x3] equal start |
|---|---|---|---|
| yield: n same as [64, 64] | - | 4/6 (hill no n, rh3 n = 2) | **6/6** |
| hill / rh3 val at n = 1 | 0.0030 / 0.0032 | 0.0108 / 0.0115 | **0.0010 / 0.0005** |
| Feynman L1 correct n | 98/119 | 105/119 | 102/119 |
| set a correct n | 63/70 | 68/70 | 66/70 |

- **Meaning.** With the equal start the bigger decoder no longer breaks the yield surfaces: every
  surface gets the same n as with [64, 64], and the n = 1 fit on hill and rh3 is 3-6x better
  than [64, 64]. On Feynman and set a the bigger decoder stays better than [64, 64]; the equal
  start costs 3 and 2 equations against the random start.
- **Why.** The yield gain is the mechanism of entry 124 (no invariant, in particular I11, starts
  with a near-zero weight). On Feynman the changed picks sit on the knee margin (ratio 1.26-1.6
  vs threshold 1.25) with one clear training miss; they are not a systematic failure.
- **Honest notes.** One seed. Differences of 2-3 on Feynman / set a are within what we treat as
  noise; claiming "no cost" would need more seeds. A of the selected hill / rh3 restarts still to
  be measured (checkpoints not yet copied); the val values match the found-A runs.
- **A check.** Every equal-start restart finds the exact Hill tensor (e_A 0.000-0.001 on hill,
  rh3, vm25, vm100); Stage 1 selects one of them. The only misses are restart 0, started from the
  reference network (e_A 0.19-0.22 on hill and rh3), which loses on val. rh2 (plane stress)
  stays at e_A ~0.05 with every setting, a limit of the 2D data.
- **Contribution supported.** Bigger decoder + equal encoder start works for yield, Feynman L1
  and set a with the frozen rule. (Superseded for the decoder question by DEC-CMP below: this
  table changed decoder and start together.)

## DEC-CMP: does the bigger decoder help, and our n rule vs Knut's single utol (RESEARCH_LOG 129)

Replay `experiments/outputs/dec_cmp_replay.txt` (probe `experiments/probes/dec_cmp_replay.py`), Stage 1
only, one seed, saved curves. Correct n fixed in advance (entry 128). Both decoders with the equal start.

| data | N | ours [64,64] | ours bigger | utol@dev [64,64] | utol@dev bigger | utol best-in-hindsight [64,64] / bigger |
|---|---|---|---|---|---|---|
| Feynman original | 119 | 114 | 118 | 95 | 103 | 111 / 113 |
| Feynman L1 | 119 | 98 | 102 | 83 | 89 | 84 / 89 |
| Feynman L2 | 119 | 91 | 92 | 73 | 70 | 75 / 75 |
| Feynman L3 | 119 | 98 | 99 | 74 | 76 | 77 / 81 |
| set a | 70 | 62 | 66 | 43 | 48 | 46 / 48 |
| yield (7) | 7 | 7 | 6 (yld2004 3 vs 4) | 6 | 5 | 6 / 6 |
| **total** | 553 | **470** | **483** | 374 | 391 | 399 / 412 |
| Stage 1 CPU hours (Feynman + set a) | | 146 | 291 | | | |

**Q1, decoder.**
- **Meaning.** With the start held fixed, the bigger decoder gets 13 more correct n of 553 (2.4%) at
  2.0x the training time. The gain comes from Feynman original (+4), L1 (+4) and set a (+4); L2
  (+1) and L3 (+1) are a tie. Picks differ on 61 cases, in both directions (bigger only correct 37,
  [64, 64] only correct 24).
- **Why.** The bigger decoder fits better (median reference val: original 0.0025 vs 0.0043, L1 0.0059
  vs 0.0080). On the original inputs the [64, 64] misses are training misses at n = n* (e.g. test_3
  n = 3 val 0.10 vs reference 0.003); the bigger decoder reaches the reference there. On L2 / L3
  the flips are knee-margin cases both ways, so they cancel.
- **A.** The equal start, not the decoder, decides A: [64, 64] + equal finds the exact Hill tensor on
  every restart of vm25, vm100, hill, rh3 (e_A 0.000-0.006, even restart 0); bigger + equal also
  (except its restart 0). rh2 stays ~0.04-0.05 for both. `experiments/outputs/hill_structure_quality.txt`.
- **Honest notes.** One seed; 61 flips with net +13 is a small, not a decisive, effect. Stage 1 only:
  whether the 37 / 24 differing cases change what PySR recovers is not yet measured. yld2004's
  "correct n" (4) was defined as the [64, 64] answer, so that row is biased toward [64, 64]; the
  bigger decoder picks 3 with a reference val twice as good (0.028 vs 0.058), so yld2004 is open
  until Stage 2 / PySR. Yield timing exists only for yld2004 (1.0 h vs 1.8 h).
- **Contribution supported.** The method does not depend on the bigger decoder: [64, 64] + equal start
  gives the same yield result and nearly the same Feynman result. The bigger decoder is a small,
  costly improvement in Stage 1, worth keeping only if PySR confirms it.

**Q2, our rule vs Knut's single utol** (smallest n with train and val NRMSE <= utol, no reduction if none).
- **Meaning.** Our rule beats the single utol on every dataset and both decoders: 470 vs 374 ([64, 64])
  and 483 vs 391 (bigger) correct n of 553. It beats even utol with the best value chosen per
  dataset in hindsight (399 / 412), which no real user could pick.
- **Why.** The best utol moves with the dataset: 0.0025-0.006 on original Feynman, 0.02 on L1 and set
  a, 0.03-0.05 on L2 / L3, 0.03-0.06 on yield; no single value fits all. A fixed absolute tolerance
  ignores how well the data can be fitted at all; our threshold is relative to the reference. With
  utol 0.02 the original inputs get reduced when they should not (15-22 cases) and the redundant
  levels either stop too early (n too small, 14-21) or never reduce (reference above utol, 15-32).
  On the 21 L1 dev equations utol reaches 10/21, our rule 15-17/21.
- **Knut's point that a bigger decoder helps utol.** Partly true: +17 correct n (374 -> 391). The gap to
  our rule stays at ~92.
- **Honest notes.** utol grid 10 per decade (0.001-0.1); one seed; the dev set is the one that set our
  knee 1.25, which is the fairest choice available but was also used to set our rule. PySR on the
  cases where the two rules give different inputs not yet run; with gaps of 15-25 per dataset it
  is a confirmation step, not the evidence.
- **Contribution supported.** A relative, reference-based n rule with a knee is needed; a single
  absolute error tolerance does not transfer across datasets, even with a stronger decoder.

## VARCHECK: right variables, not only right n (RESEARCH_LOG 130)

Hill ladder (`experiments/outputs/varcheck_yield.txt`; Stage 2 from the DEC-CMP equal-start Stage 1 models):

| surface | [64,64] terms / e_A after Stage 1 -> Stage 2 | bigger terms / e_A after Stage 1 -> Stage 2 |
|---|---|---|
| vm25, vm100, hill, rh3 | I11 / 0.000-0.001 -> 0.000 | I11 / 0.000-0.001 -> 0.000 |
| rh2 | I11 / 0.041 -> 0.000 | I11 / 0.051 -> 0.000 |

- **Meaning.** On every Hill-ladder surface and with both decoders, Stages 1-2 find the true variable,
  not just n = 1: one invariant, I11 = sigma:A:sigma, with A the true tensor up to scale.
- **Why.** The equal start lets Stage 1 learn A (entry 124); Stage 2's gated sparsification removes
  every other invariant and its refit sharpens A. On rh2 (plane stress) Stage 1 leaves A ~5% off;
  the Stage 2 refit removes that error, so the rh2 limit reported in entry 126 was a Stage 1 limit only.
- **Honest notes.** One seed; e_A on 20000 random stresses. Decoder size does not matter here.
- **Contribution supported.** The yield result is a recovered variable, not only a recovered dimension.

Feynman and set a (`experiments/outputs/varcheck_score.txt`; Stage 1 retrained at each picked n, then
Stage 2). Right variables / right n:

| dataset | [64,64] ours | [64,64] utol | bigger ours | bigger utol |
|---|---|---|---|---|
| Feynman orig (119) | 114 / 114 | 95 / 95 | 118 / 118 | 103 / 103 |
| Feynman L1 (119) | 98 / 98 | 83 / 83 | 102 / 102 | 89 / 89 |
| Feynman L2 (119) | 91 / 91 | 73 / 73 | 92 / 92 | 70 / 70 |
| Feynman L3 (119) | 98 / 98 | 74 / 74 | 99 / 99 | 76 / 76 |
| set a (70) | 29 / 62 | 27 / 43 | 37 / 66 | 35 / 48 |

- **Meaning.** On Feynman, a right n is always the right variables: the Stage 2 rows span exactly the
  formula's own variable space (e.g. I_12_1 L2: u1+u2+u5 and u3+u4+u6). No case anywhere has the
  right n but wrong variables. On set a, right n gives the true quadratic forms up to ~1% coefficient
  error (sin 0.001-0.018); about half are exact.
- **Why.** Feynman variables are products of powers with small integer exponents, so Stage 2 snapping
  lands exactly; in 9 cases Stage 2 turns inexact Stage 1 rows into exact ones. Set a forms have
  coefficients in hundredths (e.g. 111/100), which graded snapping cannot hit exactly, so the rows stay
  at the Stage 1 accuracy; sqrt(q1) + q2 is the hardest form.
- **Honest notes.** One seed. "Approximate" on set a is a judgement (sin < 0.05); counted strictly
  (exact only) set a scores roughly half of right n. Stage 1 was retrained for VARCHECK, but it reproduced
  the sweep (0 / 959 runs off by > 1%). Yld2004 and CB2001 not included.
- **Contribution supported.** "Correct n" in DEC-CMP can be read as "correct variables" (exact on
  Feynman, near-exact on set a), so the rule comparison is fair: ours beats utol in every cell (+78 and
  +75 of 546 right variables). Decoder: bigger +18 of 546 at 2x time; still open until PySR.



## PYSR-DIFF: PySR where decoders or n rules differ (RESEARCH_LOG 131)

`experiments/outputs/pysr_diff_score.txt`. PySR (paper budget, seed 42) only on equations whose PySR input
differs between the two sides; recovered = fresh relative L2 < 1e-6.

| question | differ | A rec | B rec | A only | B only |
|---|---|---|---|---|---|
| Q1 decoder: [64,64] (A) vs bigger (B), our rule | 95 | 28 | 25 | 12 | 9 |
| Q2 rule, [64,64]: ours (A) vs utol (B) | 132 | 63 | 11 | 53 | 1 |
| Q2 rule, bigger: ours (A) vs utol (B) | 119 | 59 | 15 | 46 | 2 |

- **Meaning.** The n rule matters for the final equation; decoder size does not. Our rule recovers 5x as
  many equations as utol where they disagree, on both decoders. The two decoders tie (28 vs 25).
- **Why.** Recovery follows the right n: where only one side recovers, that side had the correct n in
  115 / 123 cases. utol typically stops one n too early (merges two true variables) or reduces original
  inputs that should not be reduced, and PySR cannot undo a lost variable. VARCHECK showed right n means
  right variables, so the chain is: right n -> exact variables -> PySR recovers.
- **Honest notes.** One seed; Q1 differences of +-3 are noise. Counts only cover differing equations
  (elsewhere both sides have identical PySR input). Set a cannot pass the 1e-6 criterion because its forms
  are ~1% off (median error 4e-4), so set a says nothing here. 24 + 1 runs crashed in Julia (GC) and were
  rerun; none missing.
- **Contribution supported.** Our selection rule is a real contribution over a single threshold (Knut's
  utol), measured on recovered equations, not only on n. The bigger decoder is not needed: [64,64] + equal
  start is enough (decoder decision by the entry-128 criterion; author to confirm).


## SNAP-ONLY: snap as the only Stage 2 method (RESEARCH_LOG 132)

`experiments/outputs/snap_only_score.txt`. One seed (42). Snap = rref + rounding to 1/q (q in 1,2,3,4,6),
kept if the refit stays within 2x of the unrounded rows, else the Stage 1 rows are kept.

| data | other method | snap | what snap loses / gains |
|---|---|---|---|
| Hill ladder, recovered (L2 < 3.2e-4) | gated 5/5 | 4/5 | loses rh2 (dense row) |
| set a, recovered (L2 < 3.2e-4) | graded 45/59 | 33/59 | loses mostly q1/(1+q2): 16 -> 6 |
| set a, exact (L2 < 1e-6) | graded 0/59 | 10/59 | gains exact sqrt(q1) equations |

- **Meaning.** One Stage 2 method (snap) keeps the core Hill result: on hill and rh3, where PySR alone
  fails, snap gives the exact invariant I11 and PySR recovers the surface. It loses rh2 (why rh2 and
  not the others is not yet understood); PySR alone solves rh2, so the "beats PySR alone"
  claim is unchanged. On set a snap is all-or-nothing: when rounding passes, the rows are exact (10
  equations become exactly recoverable, which graded never achieves); when it fails, snap returns the
  raw Stage 1 rows and PySR does worse than with graded.
- **Why.** Graded and gated always clean the rows (drop off-degree or small weights) even when the
  weights stay real numbers. Snap only cleans by rounding, so on n = 2 quadratic forms, whose true
  coefficients are not small fractions of each other after rref, it rarely passes and nothing is cleaned
  (degree-1 leakage stays). On rh2 the gated drop finds I11; snap's rref + rounding cannot remove the
  other nine small terms within the 2x tolerance.
- **Honest notes.** One seed; differences of a few equations are noise, but 45 vs 33 and 0 vs 10 are not.
  Set a PySR budget is 0.25 h (as PYSR-DIFF), Hill 1 h (not the 24 h ladder budget). One snap row rounds
  to something far from the truth (sa_d03_08). 20 set a tasks first crashed on a probe bug (fractional
  exact rows read as floats) and were rerun; none missing.
- **Contribution supported.** A single, simple Stage 2 rule is viable for the core claim (Hill) and is the
  only variant that yields exact set a formulas. The cost: weaker approximate recovery on set a and rh2.
  A drop step (zero small / off-degree weights before rounding) is what snap lacks; adding it would make
  snap close to gated/graded.

## TENSOR-SNAP: learned A vs true tensor, snap runs (RESEARCH_LOG 136)

- **Result.** On vm25, vm100, hill and rh3 the learned A after snap Stage 2
  equals the true tensor up to scale: 1 - cosine 2.4e-9 to 6.5e-9, largest
  entry difference 3e-5 to 5e-5 (unit norm), eigenvalues to 4 digits.
- **Meaning.** The pipeline recovers the physical structure, not only a
  formula that fits: the anisotropy (and on rh3 the rotation) is read off A.
  The rotated surface gives the same eigenvalues as the aligned one; the
  rotation sits in the eigenvectors.
- **Why Stage 2 sharpens A.** Stage 1 is already close (1 - cos 4e-5 to 8e-5);
  once the row is exactly I11, the refit only has to fit A, which improves
  it by four orders of magnitude.
- **Caveats.** One seed. The hydrostatic eigenvalue is 5e-5 to 1.3e-4
  instead of 0 (pressure-insensitivity is learned, not imposed). a has no
  ground truth on these surfaces (I4-I10 removed by Stage 2).
- **Contribution supported.** Interpretable structure: the learned tensor
  is the material's anisotropy tensor (Results, Figure tensor_alignment).

## PAPER-SEEDS, GRAD-SUB, PAPER-YIELD (RESEARCH_LOG 140; tables in reports/paper_runs_results.md)

### PAPER-SEEDS: Feynman ladder, 5 seeds

- **Result.** PySR alone falls from 75% (original) to 42 / 24 / 43% (L1 / L2 / L3); ours stays at 72 / 65 /
  69%. Gain +30 / +41 / +26 points, every interval far from 0; on original inputs no difference (+0.3).
- **Meaning.** The core claim holds over seeds: the front end restores most of what redundant inputs cost
  PySR and costs nothing when there is no redundancy.
- **Honest notes.** Ours does not fully return to 75%. The data split is fixed, so the spread covers training
  and search, not sampling. Seed 42 (original, L1, L2) ran on a faster machine, both arms alike. One result
  missing.
- **Contribution supported.** Main claim, now with 5 seeds.

### GRAD-SUB: is the trained encoder needed?

- **Result.** Reading the rows off the reference network's gradients, then the same snap and PySR, recovers
  236 / 322; ours 236 on average on the same machine (246 at seed 42), PySR alone 135. Same PySR inputs in
  305 / 322; all 38 disagreements have identical inputs.
- **Meaning.** On linear redundancy the gain comes from finding the subspace and rounding it, not from
  training the encoder. The paper must not claim that encoder training is needed on Feynman.
- **What remains ours.** The choice of n (the baseline was given ours' n), the exact rounding, and the case
  where the variables are not linear in the raw inputs: on Hill the variable is sqrt(s:A:s) with an unknown
  tensor A, so a gradient subspace of the raw stresses cannot give it (argument, not tested).
- **Honest notes.** One seed. Reading n off the spectrum with the largest gap is right on 259 / 316 vs 275
  for our sweep, so the sweep's advantage in n is small here.

### PAPER-YIELD: final setting, 5 seeds

- **Result.** hill 5/5 and rh3 2/5 recovered, PySR alone 0/4 on both; vm25 3/5, vm100 4/5, PySR alone 4/4.
- **Meaning.** Ours is far more accurate than PySR alone on hill and rh3 in every seed (median error ~270x and
  ~135x lower), but with the random encoder start the exact invariant is found in only 10 / 20 runs.
- **Why.** The random start often leaves I11 with almost no weight, and the network then settles on another
  solution. The equal start removes this (entries 124, 126-129). Separately, snap keeps terms that
  contribute 0.0% of the value.
- **Honest notes.** The threshold 3.2e-4 was fixed earlier and is not moved, although two rh3 seeds miss it by
  8% or less. The equal-start evidence for [64, 64] through the full sweep is one seed (42).
- **Contribution supported.** The Hill result, but not yet at the robustness the paper needs.

## PAPER-FINAL (RESEARCH_LOG 142; tables in reports/paper_final_results.md; replaces PAPER-SEEDS / PAPER-YIELD "ours")

### Yield, 5 seeds

- **Result.** 5/5 recovered on all four surfaces; the true Hill tensor in 20/20 runs. PySR alone 0/4 on hill
  and rh3, 4/4 on vm25 and vm100.
- **Why.** The equal start gives every invariant, including I11, a fair weight at the beginning, so training
  no longer depends on the luck of the random start.
- **Honest notes.** On vm25 and vm100 PySR alone also succeeds and is more accurate. In 4/20 runs the row has
  extra terms that cancel (together <= 0.35% of I11): same function, less clean formula. Do not write "I11
  alone in every run". The data split is fixed, seeds change training and search.
- **Contribution supported.** Core Hill result, now robust over seeds.

### Feynman ladder, 5 seeds

- **Result.** Ours 70.6 / 68.7 / 71.6% on L1 / L2 / L3 against PySR alone 42.7 / 23.2 / 43.2 and 74.3% on the
  original inputs: 88-91% of the loss caused by redundancy is restored. Original inputs: no difference.
- **Why.** With the right variables ours equals PySR on the original inputs (1132 vs 1144 of 1474), so the
  remaining gap comes from the 17% of runs where Stage 1-2 do not give exactly those variables.
- **Honest notes.** The Stage 1 rule and network were changed after seeing L1-L3, so no level is held out. The
  gap to 74.3% is real on L1 and L2. 74.3% is PySR's own limit under this budget, not a limit of the encoder.
- **Contribution supported.** Main claim.


## FEY-D: sparse linear regression on the Feynman ladder (RESEARCH_LOG 143)

- **Result.** 37% on the original inputs, 15 / 13 / 13% on L1 / L2 / L3; ours 74 / 71 / 69 / 72%.
- **Meaning.** The answer to "why not just use sparse regression?". It only chooses weights for a list of terms
  fixed in advance, so it works when the answer is a short sum from that list. Hill is such a case (y^2 is a
  quadratic); most Feynman equations are not (division, roots, sines, exponentials).
- **Honest notes.** (1) On Hill sparse regression is exact and faster than ours; the paper must say so and must
  not claim Hill is unsolvable without us. Its 21 coefficients on rh3 can be arranged into the Hill matrix by
  someone who knows the theory. (2) Counting any of three versions favours the baseline. (3) A library with
  ratios or sines was not tested. (4) One data split.
- **Contribution supported.** Main claim: the front end keeps the open-ended search of PySR, which a fixed list
  does not have.

## PCA-SUB: why not PCA + PySR? (RESEARCH_LOG 144)

- **Result.** Given the true n, PCA keeps the needed variables on 0 of 367 redundant problems (original, L1-L3).
  On the yield stresses all six components have similar variance, so there is nothing to drop.
- **Meaning.** PCA keeps the directions in which the INPUTS vary most and never looks at y. The needed direction is
  the one y depends on. A PCA row is readable, but it is the wrong combination.
- **Honest notes.** (1) Checked on the subspace, not by running PySR. (2) How the parts vary follows from how we
  split x; on other data PCA can happen to match, but nothing in it aims at y. (3) Our own supervised version of
  this idea is the gradient baseline (GRAD-FINAL), which is the fair competitor.
- **Contribution supported.** Main claim: the reduction must be learned from y.

## GRAD-FINAL: is training the encoder needed? (RESEARCH_LOG 145)

- **Result.** Gradient directions + our n + our snap + PySR: 72.9 / 69.2 / 71.1% on L1 / L2 / L3; ours 70.6 / 68.7 /
  71.6%; PySR alone 42.7 / 23.2 / 43.2%. Every interval of the difference includes 0. Five seeds.
- **Meaning.** Both find the same variables (exact rows in 1612 vs 1607 of 1760 runs). The gain on Feynman comes
  from handing PySR the right few variables, not from how the encoder was trained. This supports the front-end
  idea and rules out a claim about encoder training.
- **How to present it.** An ablation of ours, not an outside method: it uses our n, snap and Stage 3. Name the
  gradient step "active subspaces" and cite it.
- **What remains ours.** (1) n: our sweep is right on 92%, the slopes alone on 85%. (2) Yield: linear combinations
  of the stresses need 5 variables (exact rank), ours needs 1, because it also learns the tensor.
- **Honest notes.** (1) The n comparison uses only runs ours reduces, which favours ours. (2) Ours already starts
  its first restart from these gradient directions, so the two are related by design. (3) PySR on the 5 gradient
  directions of hill and rh3 has not been run; the formula there is close to a sum of 5 squares, so it might do
  better than PySR on the raw stresses. The 5 squares alone leave about 1% error on hill and rh3 (log 146), 30 times
  the recovery threshold, so an exact recovery is unlikely.
- **Contribution supported.** Main claim (reduce first, then search). Not supported: "a trained encoder is needed"
  on linear redundancy.

## Stage 1 ablation at the final setting (RESEARCH_LOG 148)

- **Result.** Right n on 437 of 476 equations; 402 without test 4, 367 without test 3, 338 with one fixed tolerance.
- **Meaning.** Both tests are needed: without either one, Stage 1 stops too early and merges needed variables.
- **Honest notes.** One seed, replay only (right n, not recovery); the constants were chosen on this ladder.
- **Contribution supported.** The choice of n is a real part of the method.
