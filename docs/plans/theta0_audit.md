# Audit of the boundary-damping θ₀ proposal

Audit of `docs/plans/theta0_proposal.md` (the proposal) against its source, `docs/notes/nonmyopic_metric.md` §7
(NM). Every number below was recomputed from the cited files, and Provenance lists the scripts.

**Verdict: run with changes, and only after one precondition measurement.** The reasons:
- The rule as written has a units defect that sets the normalized damping $\tilde\theta$ a factor $\sqrt r$ too high
  (Section 1, D1).
- Its largest premise, the Fisher curvature scale, disagrees with the only per-direction curvature measurement at
  the boundary by more than an order of magnitude (Section 2a).
- On most sides the run is a scalar-floor change, so one arm cannot separate the derived per-side level from a
  plain $\delta$ increase (Section 4).

Symbols as in the proposal:
- $\tau_j$, the eigenvalues of a side's gradient second moment $T$, and $q$, polon's EMA diagonal;
- $c_T$, the noise-to-curvature scale, with $\kappa_j=\tau_j/c_T$;
- $s_{\rm re}=1.2\times10^{-4}$, the same-seed rerun spread at step 9000;
- $\delta=10^{-4}$, polon's floor, and $N_{\rm tok}$, the tokens per optimizer step.

## 1. Derivation (question 1)

Each step of §7, re-derived:

| step | verdict |
|---|---|
| relaxation number $z_j=2y_j\kappa_jS$ | correct (NM Lemma 2) |
| Fisher scale $c_T=r/N_{\rm tok}$ | algebra correct **if $T$ sums the $r$ rows** (D1). The premise is the issue of Section 2a |
| boundary $z_j=2z_\theta\,\tau_j/(\tau_j+\theta)$, $z_\theta=aS/c_T$ | correct |
| matching (13) and its root condition | correct as algebra. Its principle is discussed below |
| $p=1$ integral and (14) | correct |
| $z_0=W_0(\tfrac32T\bar\sigma)$ | applied outside its domain (D2) |

**D1. Units of $\operatorname{tr}T$.** The derivation needs $T=\mathbb E[GG^\top]$ summed over the $r$ rows, so that
a row's noise variance is $\tau_j/r$ and its Fisher curvature is $N_{\rm tok}\tau_j/r$.
- The scorer's $T$, which fills the proposal's Table 1, is that sum (`SideMoments.add`).
- Polon's $q$ is the row mean (`optim.py`, the one-sided `Q` update with `alpha=(1-cb)/r`).

The proposal defines $\operatorname{tr}T=\sum_jq_j$, the derivation's trace divided by $r$. Implemented literally,

$$\tilde\theta_{\rm impl}=\frac{\theta_0(\operatorname{tr}T/r)}{\max_jq_j}=\sqrt r\;\tilde\theta .$$

At the run's rank that is a factor of 16. The fix is $\operatorname{tr}T=r\sum_jq_j$. The units preflight would
catch it, but the rule's text must be corrected before code is written against it.

**D2. The Lambert form of $z_0$.** Corollary 3 drops the drained noise price $\kappa\psi(z)$ against $\theta$.
- At the boundary $\kappa=\theta$, so its condition becomes $\psi(z_0)\ll1$. That fails at $z_0$ of order one, where
  $\psi$ is 0.42.
- The valid value is the full minimizer $z(1;Z)$, which the proposal also tabulates. It differs from the Lambert value
  by 15–35% at the window estimates of $\bar\sigma$.
- The headline should read $z(1;Z)$, with the Lambert value as its large-$Z$ limit.

**Is the matching condition principled?** It is a heuristic with a good toy record, not a derivation.
- $z(1;Z)$ is the optimum's relaxation at the direction $\tau=\theta^\star$, the unrestricted optimum's multiplier.
  The rule imposes it at $\tau=\theta_{\rm bnd}$, and the full law puts $\theta^\star\approx2.5\,\theta_{\rm bnd}$
  on the real spectra. The matching is self-consistent only when the two coincide.
- On the toy the boundary sits within 2× of the best damping inside the damped-inverse family (table below). The toy
  knows its own $c$ and has $\kappa\propto\tau$ exactly, so it validates the matching only where L1 and
  proportionality hold by construction.
- The default $z_0$ is the round value one. Its support is that it equals $z(1;Z)$ at the window estimate of
  $\bar\sigma$ on this workload (Section 3).

| toy | best $\theta$ in family / $\theta_{\rm bnd}$ | excess at best | excess at $\theta_{\rm bnd}$ |
|---|---|---|---|
| $c=30$ | 1.78 | +0.39% | +1.13% |
| $c=300$ | 0.75 | +0.05% | +0.07% |

## 2. Assumption consistency (question 2)

### 2a. $c_T$: the Fisher identity against the measurements

The proposal cites one calibration, A3, about 40× below Fisher. Two kinds of measurement of $c$ exist at cand s4500,
and they disagree with each other. Columns: the measured $c$ over the Fisher value $1/N_{\rm tok}$ (times $r$ for
per-row quantities), at both token counts.

| measurement | what it computes | ratio, $N_{\rm tok}=32768$ | ratio, $N_{\rm tok}=23456$ |
|---|---|---|---|
| $c_{\rm net}$ | $\operatorname{tr}(P\,\mathrm{Cov})/\operatorname{tr}(PG)$, whole network, step-weighted trace | 1.71 | 1.22 |
| $c_{\rm eff}$ (A3) | step-direction calibration against the whole-network GN | 0.025 | 0.018 |
| per direction, top 16 | median $\tau_j/\kappa_j$ over 224 sides | 0.0066 | 0.0047 |
| per direction, indices 200–256 | same | 0.029 | 0.021 |
| per direction, bulk | bulk $\tau$ over mean bulk $\kappa$ | 0.025 | 0.018 |
| per direction, $\tau_j$ within 2× of $\theta_0$ | same, 83 sides with such directions | 0.016 | 0.011 |

The per-direction $\kappa_j$ is the whole-network marginal curvature per unit step energy along $j$, cross-side terms
included (`kappa_tau_s4500_cand_perdir.pt`). Own-side curvature alone would raise these ratios by at most
$1/(1-\chi)=4.4$, with $\chi$ the measured cross-side share of the step's curvature.

What the table shows:
- **In trace form the Fisher identity holds on this workload.** $c_{\rm net}$ is 1.22× Fisher at the loss-bearing
  count, in the direction that token correlation predicts. The proposal omits this support for L1.
- **At the boundary it fails.** Near $\tau=\theta_0$, where the matching condition evaluates $c_T$, the per-direction
  ratio is about 0.01–0.02, and own-side curvature alone cannot lift it to one.
- **Proportionality fails as well.** Within a side, $\log\kappa_j$ against $\log\tau_j$ has median slope
  $\alpha=1.48$ with median $R^2=0.92$ (`kappa_tau_s4500_cand.log`). A single $c_T$ per side is therefore not a
  constant of the side.
- **The calibrations are unreconciled.** The factor of about 15 between $c_{\rm eff}$ and the side-diagonal
  $c_{\rm side}$ has no explanation in `c_reconcile.log` or `kappa_sigma`.

L1 should be labelled *contradicted at the boundary by the per-direction measurement, supported in trace form*, not
*assumed*. Since $\theta_0\propto c_T$, the boundary measurement would move $\theta_0$ from about 120 floor increments
to a few. Under A3 the over-budget test also fails on most sides, and the model's preferred damping is negative
(NM Table 5).

**Toy cost of a wrong $c_T$.** On NM's toy, an assumed $c_T$ a factor $m$ above the true one gives:

| toy | $m$ | $\theta/\theta_{\rm bnd}$ | excess final loss |
|---|---|---|---|
| $c=30$ | 10 | 34 | +27% |
| $c=30$ | 40 | 182 | +46% |
| $c=300$ | 10 | 15 | +2.6% |
| $c=300$ | 40 | 69 | +3.7% |

With $m<1$ the boundary equation (13) mostly has no root, as on the real sides under A3.

**Minor.** The ledger offers "NM (13) has a positive root on most sides under Fisher" as evidence that the model wants
positive damping. Equation (13) is the boundary rule, and the model's own sign is set by (12). The conclusion
survives, because the full law (11) has a root on NM Table 7's subsample, but that column is the evidence.

### 2b. Initial-displacement signal (L2)

Nothing in hand tests (Init) against (Pers).
- The windows find significant per-direction signal on a median 0.4% of sketch directions
  (`kappa_sigma_s4500_cand.log`).
- The pooled mean-gradient power matches the stationary noise floor to within a factor of 1.5 (`floor_check.log`), so
  the measured signal cannot be told apart from noise equilibrium.

Under (Pers) the boundary has no meaning (NM Remark 5). L2 is correctly labelled *assumed*.

### 2c. Fixed shape (L3) and constant statistics (L13)

The early-statistics summary (`results/early_stats/summary.log`) bears on L13, not on L3.

| quantity | behaviour |
|---|---|
| top eigenvalues and sketch subspace | nearly static after step 500 |
| modes with relaxation $z\sim10^{-3}$ | adiabatic from about step 2000 |
| ℓ | falls about 35% between steps 250 and 500, then flat |
| A-side $\operatorname{tr}T$ | grows 2.6× over the run, so $\theta_0\propto\sqrt{\operatorname{tr}T}$ grows 1.6× |

- **L13 holds after about step 500.** The rule recomputes $\tilde\theta$ at each refresh, so it tracks the trace drift.
  NM's "constant over the run" holds only up to that drift.
- **The first damped refresh is non-adiabatic.** Under I3 the first refresh lands at step 200, inside the window where
  ℓ is still falling. $S$ there rests on the first window's $\rho_p$, the least representative estimate, and
  $\tilde\theta$ jumps from zero to its full level at the same moment.
- **L3 is a policy restriction.** Adiabatic statistics make the re-optimized remaining-horizon rule well-defined
  (NM Remark 4), and that rule has a damping rising as $1/\varepsilon_t$ late in the decay. They do not favour the fixed
  shape over that rival, so L3 stays *assumed*.

### 2d. Linear step (L4)

The deployed polar gain is damped by 0.40–0.76 on noisy directions (`msign_det_equiv.md`). Every relaxation number
scales with that factor, which acts in the same direction as an overstated $c_T$. The proposal's label,
*contradicted in size*, is right.

## 3. Workload fitting (question 3)

Each constant of (15) and its source:

| constant | value | source | fitted to this workload? |
|---|---|---|---|
| $\nu$ | 0.0706 | EMA-Nesterov filter at $\beta=0.9$ | no |
| $\gamma$ | Euler's constant | | no |
| $p$ in $H_d(1)=\ln d+\gamma$ | 1 | median exponent of this workload's spectra (NM Table 4) | yes, a measured shape. A shift of 0.2 moves $\theta$ by under 20% |
| $z_0$ | 1 | round number, supported by this workload's window $\bar\sigma$ | partly: a choice, not tuned on outcomes |
| $\Lambda$ | 1 | convenience | no, but (15) sits above the root of (13) by a median 1.7–1.8× |
| $N_{\rm tok}$ | running mean of loss-bearing tokens | an online count of the run | no |

**The token count is principled.** The loss is the mean over loss-bearing tokens (`count_tokens`), so the Fisher
identity counts those, and the trace calibration agrees with it (Section 2a). The proposal's value checks: A0's final
token count over 9000 steps is 23,456 per step. The implementation must count online rather than copy A0's mean, as
I1 already says.

The rule is "no tuned constant", not "no hyperparameter". The proposal should list $p$, $z_0$ and $\Lambda$ as
committed choices with their sources.

## 4. Is the rule a larger per-side δ? (question 4)

**Mostly yes.** Off the sketch span polon's metric is diagonal, $\hat T=D=q/\max_jq_j+\delta$, so there the rule is
exactly $\delta\to\delta+\tilde\theta$. On the span it adds $\tilde\theta$ to retained eigenvalues that mostly lie
above it.

| quantity, cand s4500 | value |
|---|---|
| share of sides with $\theta_0$ below the 256th sketch eigenvalue | 0.83 |
| median $\theta_0/\tau_{256}$, $N_{\rm tok}=32768$ | 0.28 |
| median $\theta_0/\tau_{256}$, $N_{\rm tok}=23456$ | 0.38 |
| median $\tilde\theta/\delta$, $N_{\rm tok}=23456$ | 120 |
| per-side q90/q10 of $\tilde\theta/\delta$ | 28 |

The run is therefore, to first order, polon with an effective floor $\delta_{\rm eff}\approx1.2\times10^{-2}$ that
varies per side. On the span it shifts the smallest retained eigenvalue by under 40% at the median side.

**Consistency with A1.** A1 measured one point, where removing the floor cost $1.03\times10^{-3}$. A2 found the same
floor worth nothing measurable on ℓ=1. "More floor wins" two decades past the only measured point assumes a monotone
response that nothing in hand supports.

**Design.** One arm against A0 cannot separate the per-side structure from the level:
- a win is explained equally by any $\delta$ near $10^{-2}$;
- a loss could come from L1, L2, L3 or plain over-flattening, so the falsifier "the A3 calibration is right"
  over-attributes.

A scalar-$\delta$ arm at the median $\tilde\theta$ (existing `--precond_delta`, no new code) is the control that makes
the $\theta_0$ arm interpretable, not a follow-up.

**A factual error.** The proposal drops the $c_T$ pair partly because "F1 already samples" that point. F1
(`damped_inverse_audit.md` §A5) was proposed and never run: no log at this cell carries a `--precond_delta` other
than A0's and A1's (`results/polon_ablate/run{0..3}.out`, `logs/*llama32_openmath_r256_b16`).

## 5. Experiment design (question 5)

- **One run against A0** cannot answer the decision it targets (Section 4). It needs the scalar-$\delta$ arm beside
  it.
- **The dropped $c_T$ pair.** Dropping it is right, for a different reason than stated: measuring $c_T$ at the
  boundary (Section 6, P1) answers its question more cheaply than training.
- **Resolution.** The threshold uses the ℓ=1 rerun spread, and the candidate's rerun spread is 4× smaller, so
  $s_{\rm re}$ is itself uncertain by that factor. Half of the predicted win range falls in the unresolved band.
  That is acceptable for a one-seed screen if the outcome table says so.
- **Mid-run reads.** The proposal forbids them yet keeps a step-4500 falsifier. That row tests only the early-lead
  pattern and should be labelled so.
- **Credence.** At 45% for any win the run is below the bar for a primary variant, as the proposal says. A
  non-primary test must change a decision, and without the scalar control and P1 every outcome has two explanations.

## 6. Sanity checks (question 6)

The six checks are sound for numerical correctness. Missing:

1. **P1, a precondition: own-side curvature at the boundary.** At an A0 checkpoint, measure the own-side diagonal
   Rayleigh quotient $u_j^\top G_{ss}u_j$ (not the marginal curvature) on directions with $\tau_j$ near $\theta_0$,
   using the existing `kappa_sigma.py` machinery. Report $\tau_j/\kappa_j$ over the Fisher value $r/N_{\rm tok}$.
   - Ratio within 3× of one: L1 holds where it matters, so run.
   - Ratio near Section 2a's values: $\theta_0$ falls to a few floor increments and the rule predicts no change, so do
     not run.

   P1 costs GPU minutes and decides the premise the proposal itself ranks first.
2. **Units, fixing D1.** A CPU test builds $\operatorname{tr}T=r\sum_jq_j$ from polon's $q$ and matches the scorer's
   `side_basis` trace on the same gradient rows.
3. **The units preflight's reference.** Its tolerance against the proposal's table mixes a units error with L12, the
   state difference between polon and the candidate. Compare instead with the scorer run on the same A0 checkpoint, where a units bug shows as
   an exact factor.
4. **Check 2's extreme ratio.** $\tilde\theta/\delta\propto1/\sqrt{\operatorname{tr}T_A}$ is largest at the first
   damped refresh. The test should use the largest ratio the smoke logs over its first two refreshes, not a fixed
   value.
5. **The first window's $S$.** Log $\rho_p$ at every refresh in the smoke, and confirm that the first window's value
   is within 2× of a mid-run value (Section 2c).

## 7. Verdict (question 7)

**Run with changes, gated on P1.** In order:
1. Fix D1 ($\operatorname{tr}T=r\sum_jq_j$) and add the units test.
2. Run P1. If $\tau_j/\kappa_j$ at the boundary is below about a third of the Fisher value, stop: the derived level
   does not stand.
3. Relabel L1 as contradicted at the boundary and supported in trace, and add $c_{\rm net}$ and the per-direction
   rows to the ledger.
4. Add the scalar-$\delta$ arm at the median $\tilde\theta$ beside the $\theta_0$ arm, same seed.
5. Restate $z_0$ as $z(1;Z)$ and list $p$, $z_0$ and $\Lambda$ as committed choices with sources.
6. Correct the F1 statement, replace the preflight's reference and the extreme-ratio value, and log the first
   window's $\rho_p$.

If P1 passes, the two-arm pair answers both open questions: whether a damping near $10^{-2}$ pays on polon, and
whether the per-side structure adds to it.

## Provenance

- Units: polon's `Q` update in `lora_playground/optim.py` (one-sided branch, `alpha=(1-cb)/r`). The scorer's $T$:
  `SideMoments.add` and `side_basis` in `.claude/worktrees/agent-aa1141f5a2cd097b3/lora_playground/metric_score_full.py`.
- $c_{\rm net}$, $c_{\rm eff}$, $\chi$: `.../results/metric_score_full/c_reconcile.log`. Slope and bulk ratios:
  `kappa_tau_s4500_cand.log`. Signal share: `kappa_sigma_s4500_cand.log`. Floor against signal: `floor_check.log`.
- Per-direction and span-position tables: an inline CPU script over `kappa_tau_s4500_cand_perdir.pt` and
  `results/nonmyopic/rot_cache.npz` (side keys and `tau` agree), with $\theta_0$ from `mf.py`'s `theta_0`.
- Toy tables: `/tmp/th0audit/toy_scan.py`, run from `results/nonmyopic/` with `PYTHONPATH=.` in conda env `ffcv-pl`,
  under a minute on CPU. It scans $\theta$ in the damped-inverse family and misspecifies $c$ in `boundary.theta_B`.
- $\psi(1)$: `nm.phi` in `results/nonmyopic/nm.py`.
- Early statistics: `results/early_stats/summary.log`.
- Run inventory: `results/polon_ablate/run{0..3}.out` and the `logs/` listing filtered on `llama32_openmath_r256_b16`.

## Re-audit of the revised proposal

**Verdict: run the two-run pair as revised.** Every required change is applied. P1 passes the criterion this audit
set, and the scalar arm makes either final sign interpretable. Three reading notes follow, and none blocks submission.

**Required changes, checked against the revised text.**

| change | applied? | note |
|---|---|---|
| D1, $\operatorname{tr}T=r\sum_jq_j$ | yes | adds the EMA bias factor $1-c_b^t$, which is correct for a zero-initialized EMA. The gate finds the scorer's trace over $r\sum_jq_j$ at a median 0.92–0.98 on a polon state |
| P1 gate | yes, on a substitute state | see below |
| L1 relabelled, Table 2 | yes | adds L0 (Own) as a separate premise, which is the right split |
| scalar-δ arm | yes | level check below |
| $z_0$ as $z(1;Z)$, committed choices | yes | |
| F1 statement, check 4 reference, check 2 ratio, first-window $\rho_p$ | yes | the test ratio of $10^4$ sits above the smoke's per-side maximum of about 750, which meets the intent |

**Correction to Section 2a of this audit.** Section 2a bounded the own-side correction by $1/(1-\chi)=4.4$. That bound
used the step-weighted cross-side share and does not hold per direction. The gate measures a marginal-to-own factor
of 56 near $\theta_0$, and the revised proposal is right to say so.

**The gate result.** Gate data: `results/theta0_gate/`, ratios of $\tau_j/\kappa_j$ to $r/N_{\rm tok}$ on directions
with $\tau_j$ within 2× of $\theta_0$, median over sides.

| unit | sides | own-side, exact Rayleigh quotient | whole-network marginal |
|---|---|---|---|
| layers 5 and 11 | 28 | 1.27 | 0.024 |
| layer 2, short run (`smoke2.log`) | 14 | 1.05 | 0.008 |

- **L1 passes.** The exact own-side ratio is near one in both units and in every module type. The short sign-estimator
  run in `smoke.log` (0.29, with a third of own $\kappa_j\le0$) is superseded by the exact quotient on the same layer.
  The pending unit (layers 2, 8 and 14) is a confirmation, not a gate.
- **The state substitution is acceptable.** The ratio $\tau/\kappa$ is a property of the loss surface near a polon
  state, and the substitute's peak learning rate and heavy-ball momentum change it little. On that state $\theta_0$
  sits at a median 78 floor increments. That value scales as $1/S$, so A0's lower learning rate puts it near 120,
  consistent with Table 1.
- **The own-versus-marginal ambiguity does not undermine the run, but it changes what the run tests.** A
  marginal-to-own factor of 56 means that, at the boundary, the noise step's curvature comes almost entirely from
  coupling to other directions and sides. The decoupled per-side model behind (15) therefore misdescribes the network
  exactly where $\theta_0$ sits. $\theta_0$ is the own-side model's level, not a level derived for the network.
- **The pair still discriminates the sign.** The own-side view puts the best damping near $\theta_0$, and on the toy a
  damping 40× below the boundary loses about ten times more than the boundary itself. The marginal view puts it near
  polon's floor, so a level near $10^{-2}$ over-flattens. Both arms at that level therefore get opposite predicted signs
  from the two views. As the falsifiers already say, L2–L4 remain rival explanations of a loss.

**Level of the scalar arm.** Keep $\delta=1.2\times10^{-2}$.
- The smoke's first refresh gives a median $\tilde\theta/\delta$ of 59, half the 120 the scalar arm uses. That refresh
  sits in the transient where the A-side trace is still growing.
- The gate's polon state, rescaled to A0's learning rate, agrees with 120.
- Reading rule: if the θ₀ arm's logged run-median $\tilde\theta/\delta$ falls outside a factor of 2 of 120, the scalar
  arm did not match the level. The θ₀-versus-scalar difference then measures level and structure together, not
  structure alone.

**Credence and bar.** Each arm has 20% credence of a resolved win and 50% of a resolved loss. Neither is a primary
variant, and the proposal says so. The pair is justified as a mechanism test because:
- it settles whether the floor axis above $10^{-4}$ is open for polon;
- it tests the sign that the own-side and marginal views dispute;
- it costs two 4-hour runs on merged code.

The user's bar for a primary variant is not met. Submitting therefore needs the user to accept a low-credence
mechanism test explicitly.
