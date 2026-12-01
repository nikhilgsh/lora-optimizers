# Audit of the damped-inverse proposal and its sweep

Audited: `docs/plans/damped_inverse_proposal.md` (the proposal, spectral form $\theta=G\operatorname{tr}T/\sqrt d$), read
with `docs/notes/nonmyopic_metric.md` (NM), `docs/notes/nonmyopic_timevarying.md` (TV) and the evidence they cite. The
auditor wrote none of them. Appendix B is the earlier audit of `docs/plans/damped_inverse_case.md`; the proposal cites
its Tables 1–2, gaps 1–3 and risks R1, R3, which keep their names there.

**Verdict: don't run as proposed.**

- The algebra is correct, and the spectral form fixes the scale defect of the earlier form.
- The grid sits above every model's level and three decades above the only training evidence for the lever.
- The proposal's own best arm has 40% credence of beating polon, and it predicts every other arm loses. That fails
  the project's bar for a primary variant (credence above one half).
- A three-run set anchored on the measured lever (Section A5) can change a design decision. The six-run sweep cannot.

## A1. Derivation

**Re-derived and correct.**

- Section 3c: $\ln k_\star+\gamma=f(\ln d+\gamma)$ gives $k_\star=e^{-\gamma}(e^\gamma d)^f$, and $\theta=\tau_1/k_\star$ at
  $f=\tfrac12$ gives $C(d)=e^{\gamma/2}/(\ln d+\gamma)$.
- Table 1: $f=\tfrac12+\ln(C(d)/G)/\ln(e^\gamma d)$, and its three rows.
- The amplitude identity of Section 3c, and A13 as its learning-rate reading.
- The raw factor of Section 7a. With $V=\Lambda^{-1/2}U=QR_V$, the inner matrix $I+QE\Sigma E^\top Q^\top$ has inverse
  square root $I+QE((I+\Sigma)^{-1/2}-I)E^\top Q^\top$, so $SS^\top=(\hat T_t+\tilde\theta D_tD_r^{-1})^{-1}$.
  $I+\Sigma\succ0$ holds whenever $\hat R\succ0$.
- The whitened map $K_i\to(K_i+\theta')/(1+\theta')$, and the equal-trace conversion $\theta'\approx G\sqrt d$.

**Loss-scale invariance (point 5).** The claim is correct and complete for the spectral form: $\theta$ and every
$\tau_j$ scale by $\lambda^2$, so the shape of $Y$ is fixed. The proposal also states correctly that the rejected
amplitude form is invariant only through $c_T$, and only for the per-token mean loss once $c_T$ is replaced by
$1/N_{\rm tok}$.

**Omission: batch size.** The ledger names the learning-rate assumption A13 but not its batch analogue.
- Under the derived form (1), with noise $n_j\propto1/N_{\rm tok}$ and a per-gradient drift ratio $\bar\sigma\propto N_{\rm tok}$,
  the amplitude $a=\bar\sigma c_T/\bar\varepsilon$ is independent of batch size.
- Then $\theta\propto\sqrt{\operatorname{tr}T}\propto N_{\rm tok}^{-1/2}$ while $\tau_j\propto N_{\rm tok}^{-1}$, so the
  derived $\theta/\tau_j$ grows as $\sqrt{N_{\rm tok}}$.
- The spectral rule holds $\theta/\tau_j$ fixed. It therefore assumes the opposite batch dependence, untested; the
  sweep runs at one batch size and cannot see it.

**What the rule fixes on the measured spectra (point 4).** The rule fixes the index $k_\star$, not the trace position.

**Table A1.** Median $k_\star$ by width at $G=0.15$ against the $1/j$ prediction $e^{-\gamma/2}\sqrt d$, and the median
trace position $f$ (`spec.py`; states s4500 and s8500 of the candidate and s2000 of ℓ=1 agree within two in $k_\star$).

| width $d$ | 512 | 2048 | 8192 |
|---|---|---|---|
| $1/j$ prediction of $k_\star$ | 17 | 34 | 68 |
| measured median $k_\star$ | 21 | 35 | 74 |
| measured median $f$ | 0.66 | 0.58 | 0.37 |

- Across all sides $k_\star$ has q90/q10 about 4 at $G=0.15$.
- The amplitude form's per-side constant scatters 75-fold, and the spectral rule's $G_{1/2}$ 50-fold. Both figures
  measure the trace-position target, which neither rule holds; in index the spectral rule is tight.
- The proposal's opening claim "every side's damping sits at the same trace position" should read "at the same index
  $k_\star\approx0.75\sqrt d$". Which of the two positions matters is not derived.

**The amplitude-form question (point 1), moot under the spectral form.** The derivation's $\varepsilon$ is the
per-side step norm in parameter units, because (N) normalizes the gain so that the step's noise norm is $\varepsilon$.
That is $s_p$, not the learning rate.

**Table A2.** The two conventions on the fixed-input units (`eps.py`): the per-side ratio $s_p/\varepsilon_t$ and the
amplitude form's $G_0$ under each.

| quantity | step 2000 | step 4500 | step 8500 | pooled |
|---|---|---|---|---|
| median $s_p/\varepsilon_t$ | 0.68 | 0.60 | 0.58 | |
| $G_0$, learning-rate convention | 0.38 | 0.37 | 0.36 | 0.36 |
| $G_0$, step-norm convention | 0.25 | 0.23 | 0.22 | 0.22 |

The ratio drifts and varies by side (q90/q10 1.2–1.3), so the learning-rate convention folds a drifting per-pair
factor into $G$. The spectral rule reads neither.

## A2. Where the grid sits against the evidence (point 3)

**Table A3.** The damping of each arm against three references, candidate state s4500 (`spec.py`, matching the
proposal's Table 3): polon's floor $\delta\max q$, the myopic damping $\theta_{\rm my}$, and the levels the models
prefer.

| level | $\theta/(\delta\max q)$ | $\theta/\theta_{\rm my}$ |
|---|---|---|
| polon (A0) | 1 | below $10^{-2}$ |
| proposal, $G=0.05$ | 410 | 3.1 |
| proposal, $G=0.15$ | 1200 | 9.3 |
| proposal, $G=0.45$ | 3700 | 28 |
| NM Remark 4 (myopic at $\bar\varepsilon$) | about 130 | about 1 |
| TV toy correction (myopic level too high) | | about 0.2 |

The Remark-4 row is the ratio of the first two rows at $G=0.15$, which places $\theta_{\rm my}$ at s4500 in floor units.

- **The only training evidence for the lever is at the floor scale.** A1 moved $\delta$ from $10^{-8}$ to $10^{-4}$ of
  $\max q$ and gained $1.03\times10^{-3}$. Nothing is measured between one and four hundred times the floor.
- **Every model puts the level lower.** The grid's smallest arm is three times the myopic damping at mid-run.
  Remark 4 places the best constant at the myopic level, and the time-varying toy places it lower still.
- **The rationale for $f=\tfrac12$ is the late myopic value.** The proposal takes the trace position of
  $\theta_{\rm my}$ near the end of the decay and holds it for the whole run.
  - Under TV Corollary 4 that value is right only where the learning rate is a few percent of its peak.
  - Held from the start, the default exceeds the mid-run myopic damping by the factor in the last column.
- **The whitened grid extrapolates as well.** Its smallest arm has $\theta'\approx2.3$ at width 2048 and removes about
  70% of polon's excess span contrast (proposal Table 5). The whitened lever measured in training, candidate to ℓ=1,
  is on a different tracker and has no counterpart in polon's $\hat R$ units.

## A3. Does the case clear the bar (point 2)

- **Credence.** The proposal's table gives one arm (W0.05) a 40% chance of beating A0 and every other arm at least 55%
  of losing. The project's bar for a primary variant is above one half of beating the current best.
- **Decision value.** The raw arms test "identity-like bulk", which the proposal itself predicts loses at 55–70%, and
  no design decision depends on that falsifier. The whitened arms interpolate between polon ($\theta'=0$) and its
  diagonal-only limit ($\theta'\to\infty$) with no derived location for an interior optimum.
- **The interpolation rule.** The project's instructions forbid a knob that blends one rule into another as an
  experiment, because it shows only a monotone response. The whitened sweep is that knob. The raw sweep is too, between
  polon and the identity d-side metric, unless the derivation fixes where the interior optimum lies, and here it does
  not.
- **Resolution.** The proposal's predicted sizes for W0.05 and W0.15 (up to $5\times10^{-4}$) fall mostly in the
  unresolved band of its own resolution table, so even the best case would need a second seed.
- **Cost.** Six runs of 9000 steps at about 6.5 GPU-h each, plus new optimizer code, for a sweep whose likeliest
  outcome is six losses that the proposal already predicts.

## A4. Risks the sanity checks miss

1. **Division at initialization.** LoRA initializes $B$ at zero, so the A side's gradient $B^\top G$ and its diagonal
   $q$ vanish at the first step, and $\tilde\theta=G\sum q/(\sqrt d\max q)$ is undefined. Polon's `_rdinv` returns
   ones in that case. $\tilde\theta$ needs the same guard and a CPU test with $q$ identically zero.
2. **Conditioning at the largest arm.** At $G=0.45$, $\Lambda=I+\tilde\theta D_r^{-1}$ reaches about $1+\tilde\theta/\delta$
   on small-$q$ coordinates. Check 1 should run at that extreme ratio in float32, not only on random tensors, and the
   training smoke should include the largest arm, since such bugs grow with $\theta$.
3. **The smoke threshold has no source.** Check 5's stopping gap is not derived from any measurement. Exactness is
   already tested by check 2, so check 5 only needs a plausibility band. That band should be the train-loss gap
   between A0 and A1 at the same step, the measured size of a damping lever.
4. **Timing.** The refresh adds a thin QR and a $k\times k$ eigendecomposition per side. The sweep's `--time` needs a
   measured seconds per step for the raw path (`timing_registry.json` has no key for it).

Checks 1–6 of the proposal are otherwise sound. Check 3 (online trace in the units of $q$) covers risk R1.

## A5. A set that can change a decision

Three runs, each a single change to A0's command, each tied to measured evidence:

| run | change | decision it serves |
|---|---|---|
| F1 | polon with $\delta=10^{-3}$ | does A1's direction continue a decade past polon's floor? |
| F2 | polon with $\delta=10^{-2}$ | brackets F1; together with A1 and A0, a four-point ladder over six decades |
| P0 | polon with `--lowrank_rank 0`, so $\hat R=I$ (the whitened grid's limit) | does polon's span help at all? |

- All three use existing flags (`--precond_delta`; `--lowrank_rank 0`, which the constructor accepts at `optim.py`
  line 5777), so none needs new optimizer code. P0 still needs a short smoke, since rank zero is not a tested path.
- P0 has no tuning constant. If P0 is within $s_{\rm re}$ of A0, the whitened sweep cannot matter. If P0 is worse by
  at least $3s_{\rm re}$, the whitened arms, which move toward P0, are predicted worse.
- No run of either kind was found at this cell among `logs/*llama32_openmath_r256_b16`.
- None of the three has a derived credence above one half. They map the lever. If one wins, the raw spectral rule is
  placed on the measured slope, not on $f=\tfrac12$.

## A6. Changes to the proposal before any damped-inverse run

1. Restate the rule as a fixed-index rule ($k_\star\approx0.75\sqrt d$) or justify the trace position, per Table A1.
2. Add the batch-size assumption to the ledger beside A13.
3. Replace the grid by levels connected to A1 (Section A5), or derive the interior optimum's location.
4. Add the initialization guard, the extreme-ratio test, the sourced smoke threshold and the timing measurement
   (Section A4).

## A. Provenance

Scratch scripts outside the repo, conda env `ffcv-pl`, CPU, reading the worktree's
`results/metric_score_full/fx_s{2000,4500,7500,8500}_{cand,l1}.pt`:
- `/tmp/dia_audit/spec.py`: Tables A1 and A3 (`th = G*tr/sqrt(d)`, floor `1e-4*diag_max`, $\theta_{\rm my}$ from
  `rule_info.R1p[side].theta_raw`).
- `/tmp/dia_audit/eps.py`: Table A2 (`s_p` from `side_stats.raw[side].s_p`, learning rate `0.12*(1-t/9000)`).
- Log names for Section A5: `ls logs | grep llama32_openmath_r256_b16`.

## Appendix B. Audit of the earlier case

This appendix audits `docs/plans/damped_inverse_case.md`, whose rule was $\theta=G\sqrt{\operatorname{tr}T}$ fitted to
$\theta_{\rm my}$. Its verdict on that case was "run with changes". The proposal of Part A cites its Tables 1–2, gaps
1–3 and risks R1 and R3.

### Symbols

| symbol | meaning |
|---|---|
| $T$, $\hat T$ | a side's d-side gradient second moment, and polon's sketch of it |
| $\hat R$ | polon's whitened sketch $I+U(K-I)U^\top$, with bulk level one |
| $D$ | polon's damped diagonal $q/\max q+\delta$ |
| $\theta$, $\theta'$ | damping in raw and in whitened coordinates |
| $G$, $G_0$ | level constant of $\theta=G\sqrt{\operatorname{tr}T}$, and its fitted value $3.67\times10^{-6}$ |
| $\theta_{\rm my}$ | the myopic damping (scorer rule R1, R1p) that $G_0$ is fitted to |
| $k_\star$ | number of eigenvalues of $T$ above $\theta$ |
| $\Delta$ | final eval loss of a run minus its reference; positive means worse |
| $s_{\rm re}$ | same-seed rerun spread at step 9000, $1.2\times10^{-4}$ |

### 1. Derivation correctness

**Re-derived by hand and correct.**

- Fixed-shape note, Lemma 2: the mean and variance terms of (1), with $z=y\kappa\varepsilon_0T$.
- Proposition 1: $z\varphi'=\tfrac32(e^{-z}-\varphi)$ by parts, hence $\psi=\tfrac14\varphi+\tfrac34e^{-z}$ and the KKT (2).
- Corollaries 2 and 3, including $b_j$ in (5) and the transition (4).
- The slow-regime level (7), and Remark 4's re-optimized $\bar\varepsilon=\tfrac23\varepsilon_{t_0}$.
- The power-law rule (8) and its $p=1$ form (10): $\sum_ju_j/(1+u_j)^2\to k_\star\Lambda(d/k_\star)$ gives
  $\theta^2=\nu a^2\tau_1\Lambda$.
- Time-varying note: the Hamiltonian conditions, Lemma 2 and the bounds (2).

**Defects.**

1. **The case's display for $\theta$ mixes units.** The fixed-shape note's (7) is in curvature units, and that note's §7
   requires a factor $\kappa_j/\tau_j$ to place it on $T$. The case uses the display on $T$ without the factor. The arms'
   level does not come from this display, so only the motivation is affected.
2. **The case contradicts the time-varying note.** The case calls the $1/\varepsilon$ rise of $\theta_{\rm my}$ an
   artifact of the one-step objective, while Corollary 4 of the time-varying note shows it is exact in the slow-mode
   limit.
   - The stake is small: on the toy, constant and rising damping differ by under 0.08 percentage points.
   - The constant-$\theta$ choice therefore stands as harmless on the toy, not on the artifact argument.
3. **The fixed-shape note's own level contradicts the design.** On the measured spectra with the window drift
   estimate, that note finds $\theta<0$ on most sides.
   - No non-myopic derivation therefore supplies a positive $G$.
   - $G_0$ fits $\theta_{\rm my}$, which the theta audit rates "not supported as derived", so calling it the derived
     level overstates it.
4. **$G$ is not scale-free.** Rescaling the gradients by $c$ scales $T$ by $c^2$ but $G\sqrt{\operatorname{tr}T}$ by $c$.
   The derived law stays invariant only through the conversion $c_T=n/\kappa$, which the case folds into $G$.
   - $G$ must be re-fitted for any change of batch size, loss normalization or per-row normalization of $T$.
   - An online $\operatorname{tr}T$ normalized differently from the scorer's moves the damping silently (risk R1).

**Assumption consistency.** The case's ledger marks every premise of the inverse form as assumed or contradicted.
Two premises pull against each other. Noise proportional to curvature (A3) makes the inverse of $T$ an inverse of
curvature, but the measured within-side exponent of $\kappa_j$ on $\tau_j$ is about 1.5. Keeping exponent one is a
legitimate choice that leaves the form without a derivation on this workload.

### 2. What survives the failure of both models

**Both rankings fail.**

| model | result against the training order polon < ℓ=1 < candidate | source |
|---|---|---|
| per-step scorer | candidate ranked above polon at all 8 states | `pareto_fx.log` |
| final-loss evaluator, order | holds only for the measured-signal displacement model at $\bar\sigma\gtrsim1$ | `report_a3.log` |
| final-loss evaluator, gap size | ℓ=1-to-polon gap about 15× the measured gap where the order holds | `analyze_a3.log`, s2000 |
| final-loss evaluator, floor | polon's $\delta=10^{-4}$ variant ranked last, $\delta=10^{-8}$ first: the opposite of A1 | `report_*.log` |

**Table 1.** Training evidence that bypasses both models, one seed per run. "Final" is the eval loss difference at step
9000 and "early" at step 2000.

| pair | lever | $\Delta$ final | $\Delta$ early |
|---|---|---|---|
| A1 − A0 | polon's floor $\delta$ removed | +1.03e-3 | −2.20e-3 |
| A2 − ℓ=1 | polon's $\delta$ added to ℓ=1 | +9e-5 | +1.31e-3 |
| candidate − ℓ=1 | whitened damping $\theta'=1-\ell_{\rm PPCA}$ removed | +6.8e-4 | −4.67e-3 |
| A3 − A0 | sketch refreshed every 25 steps instead of 200 | +6.4e-4 | 0 |

What Table 1 supports:

- **A damping lever exists and changes sign over the run.** In all three damping pairs the less damped run leads
  early. In two of the three it finishes behind by more than $5s_{\rm re}$.
- **The lever depends on context.** A2 recovers its early deficit but gains nothing measurable at the end. Polon's
  lead over ℓ=1 is therefore not $\delta$, and the case's "order of increasing bulk damping" loses its only direct test.
- **A1 does not calibrate $G$.** $\delta$ adds $\delta\max q$ to the diagonal, about two decades below $\theta$ at
  $G_0$ (theta audit, units section), so A1 says nothing about the slope near $G_0$.
- **The $\sqrt{\operatorname{tr}T}$ scaling has no independent support.** Its only evidence is the fit to
  $\theta_{\rm my}$ (Table 2), whose derivation is rejected and whose models fail the order.

**Table 2.** Per-side scatter of $\theta_{\rm my}$ left by each form: q90/q10 over sides of
$\theta_{\rm my}/\theta_{\rm rule}$, each rule at its pooled fit. "None" is the scatter of $\theta_{\rm my}$ itself.

| state | none | $G\sqrt{\operatorname{tr}T}$ | trace fraction $f$, $1/j$ formula | $f$, measured spectrum |
|---|---|---|---|---|
| s2000 candidate | 16.2 | 5.7 | 22.4 | 40.0 |
| s2000 ℓ=1 | 15.6 | 4.9 | 19.5 | 31.6 |
| s4500 candidate | 15.5 | 6.0 | 19.7 | 33.7 |
| s4500 ℓ=1 | 12.9 | 4.4 | 16.5 | 23.5 |

- Inside the myopic model, $\sqrt{\operatorname{tr}T}$ removes about a factor of three of the scatter.
- **The trace-fraction form is rejected.** Since $\theta\propto(e^\gamma d)^{-f}$, a small spread in $f$ is a large
  spread in $\theta$, and the trace-fraction columns of Table 2 are worse than no rule.
- The $\sqrt{\operatorname{tr}T}$ residual depends on the factor width $d$ (Table 3), and a few d = 512 sides have
  $\theta_{\rm my}\approx0$.

**Table 3.** Median over sides of $\theta_{\rm my}/(G_0\sqrt{\operatorname{tr}T})$ by factor width $d$. The d = 512 sides
are the B sides of k_proj and v_proj.

| state | $d=512$ | $d=2048$ | $d=8192$ |
|---|---|---|---|
| s2000 candidate | 0.53 | 1.04 | 1.04 |
| s4500 candidate | 0.82 | 1.48 | 1.62 |
| s4500 ℓ=1 | 1.11 | 1.90 | 2.17 |

### 3. The sweep as an empirical test

**Centre.** $G_0$ fits $\theta_{\rm my}$ at the two mid-run states. Remark 4 puts the best constant damping at the myopic
damping at $\bar\varepsilon=\tfrac23\varepsilon_0$, a learning rate between those two states, so the centre is consistent
with the fixed-shape note. The other evidence places the right level below $\theta_{\rm my}$:

- the time-varying toy finds the myopic level several times too high (its Table 1);
- the fixed-shape note finds $\theta<0$ on most sides (defect 3);
- the scorer finds $\theta_{\rm my}$ not Pareto against polon-like and a quarter of it Pareto (polar score audit).

For the whitened arms the training ladder points the other way, toward more damping than polon (Table 1). A ×4 bracket
centred on $G_0$ therefore under-covers the low side for the raw arms.

**Gap 1: the whitened bulk level is undefined.** The case's contrast predictions use the candidate tracker, whose
bulk is the PPCA level, so W1's contrast lands near polon's. On polon's own $\hat R$ the bulk is one, and every
$\theta'>0$ lowers the median contrast $(K+\theta')/(1+\theta')$ below polon's (Table 4). Under that construction W½ has
less contrast than polon, and the §8 predictions for W½ and W1 do not apply.

**Gap 2: the whitened conversion mixes units.** $\hat R$ is dimensionless and polon's $D$ is normalized by $\max q$, so
$\theta'=\theta/\operatorname{mean}(D)$ carries the units of $T$.
- Converting through the raw $q$ instead gives $\theta'=Gd/\sqrt{\operatorname{tr}T}$, which falls as gradients grow.
- In whitened coordinates $\operatorname{tr}\tilde T\approx d$, so the $\sqrt{\operatorname{tr}T}$ law carries no per-side
  information there beyond $d$.
- The whitened arms should be defined directly by $\theta'$ in $\hat R$ units.

**Gap 3: the raw step has no closed-form factor.** Polon's step needs a factor $S$ with $SS^\top=Y$, and the direction
$\operatorname{msign}(mS)S^\top$ does not depend on which one.
- For the raw $Y$ with a non-scalar damped diagonal $\Lambda$, a factor is
  $S=\Lambda^{-1/2}(I+VWV^\top)^{-1/2}$ with $V=\Lambda^{-1/2}U$.
- It needs a thin QR of $V$ and a $k\times k$ eigendecomposition per side at each refresh, which is new code.
- The existing dense path (`lowrank_dense_ref`) is a $d\times d$ `eigh` marked diagnostic-only in `optim.py`.

**The raw arms are a one-parameter family through polon.** With $\hat T=D^{1/2}\hat RD^{1/2}$, the raw metric at
$\theta\to0$ is polon's, and polon's $\delta$ is a small raw damping of the diagonal. A1 and A0 are thus two points on
the raw-damping axis, and $G_0$ lies about two decades above A0. The proposed raw bracket leaves those decades unsampled;
a raw arm near $G_0/10$ connects the sweep to the one measured lever.

**Arms that add little.** On the candidate tracker W½ sits near the ℓ=1 arm's implied damping (`theta_implied.log`),
so it re-measures a known point of the ladder. R2 extends a direction the case itself predicts loses.

**Table 4.** The minimum set of four runs against the anchor A0, whose final eval loss is 0.34389. Contrast is polon's median span weight
$K$ mapped by $(K+\theta')/(1+\theta')$.

| arm | placement | level | median contrast | question |
|---|---|---|---|---|
| A0 | polon | none | 2.62 | anchor, reused |
| W-a | whitened on $\hat R$ | $\theta'=1$ | 1.81 | does less span contrast than polon keep paying? |
| W-b | whitened on $\hat R$ | $\theta'=3$ | 1.41 | brackets W-a |
| R-a | raw | $G_0/10$ | not defined | does A1's direction continue past polon's $\delta$? |
| R-b | raw | $G_0$ | not defined | the case's centre, with a nearly flat bulk |

Extend toward whichever edge wins until the best level lies strictly inside the grid.

**Resolution at one seed.** The only measured spread is $s_{\rm re}$. The commit-drift difference between A0 and the
earlier polon run is comparable, and mid-run same-configuration differences are several times larger.

| final $\lvert\Delta\rvert$ | reading at one seed |
|---|---|
| at least $3s_{\rm re}$ (3.5e-4) | resolved at this seed |
| $s_{\rm re}$ to $3s_{\rm re}$ | unresolved: measure the paired spread once, A0 and the best arm at one more seed |
| below $s_{\rm re}$ | no difference |

- The measured levers of Table 1 fall in the first row.
- The case's predictions for W1 and W2 fall mostly in the second row, so its most hoped-for result would stay
  unresolved at one seed.
- No arm in the case's prediction table has credence above one half of beating polon.

### 4. Risks

- **R1. Units of $\operatorname{tr}T$.** By defect 4, a normalization mismatch (sum or mean over the r rows, batch sum or
  mean, EMA bias correction) moves the damping by the square root of the mismatch. Change 3 guards against it.
- **R2. Mid-run read-outs mislead.** Every damping pair of Table 1 changes sign over the run, so a more damped arm that
  trails mid-run is expected. Only the final step decides.
- **R3. Confounded levers.** Changing $\delta$ or the refresh period alongside $\theta$ mixes in levers already shown to
  move the final loss (Table 1). Every arm keeps polon's $\delta$ and refresh period.
- **R4. Code drift.** Editing polon's class can shift polon itself, as an earlier commit change did.
- **R5. Fitted constant.** The winning $G$ is chosen on this workload's eval loss and depends on batch size (defect 4),
  so it cannot be presented as derived.

### 5. Changes required before running

1. Define the whitened arms by $\theta'$ in $\hat R$ units on polon's own sketch, and recompute the §8 predictions.
2. Implement the raw factor by the thin-QR route of gap 3, with a CPU test against a dense reference.
3. Preflight the units at A0's mid-run checkpoint: the online median $k_\star$ and trace fraction must match the
   scorer's (case Table F) within a factor of 1.5.
4. With the new damping disabled, the first 200 steps must reproduce A0's loss trace exactly.
5. Run the four arms of Table 4 and pre-register the resolution table.
6. Correct the case: call $G_0$ the myopic-fit level, replace "artifact" in §4 by the time-varying note's result, fill
   the "running" cells of Tables C and E, and anchor on A0.

### Provenance

- Scratch scripts, outside the repo, reading the worktree's `results/metric_score_full/{s,fx_s}{2000,4500}_{cand,l1}.pt`:
  `/tmp/dia_audit/fparam.py` (Table 2) and `/tmp/dia_audit/byd.py` (Table 3).
- Final-loss evaluator: `results/finalloss_eval/logs/report_{a3,pl,plr,plbr}.log`, `analyze_a3.log`.
- Ablations: `results/polon_ablate/run{0..3}.out` and `docs/plans/polon_lever_ablations.md` (Outcomes).
- Polon's damping: `lora_playground/optim.py`, `_rdinv` variant A, and the dense-path comment above `DENSE_STATE`.
- Whitened conversion: worktree `scripts/diag/score_metric.py`, lines 325–337.
