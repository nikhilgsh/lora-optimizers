# Damped-inverse d-side metric: design case and run plan

The proposal replaces polon's d-side metric by a damped inverse of the sketched second moment and tests it in
training against polon. Each claim below names its source and is marked as measured, derived, assumed or
contradicted.

**Status of the design.**

- **Form.** $Y\propto(\hat T+\theta I)^{-1}$ with exponent $\alpha=1$, adopted by choice. The measured within-side
  exponent is about 1.5 (Table A), and no fitted exponent enters the design.
- **Damping.** $\theta=G\sqrt{\operatorname{tr}T_{\rm side}}$ per side, with one global $G$ held constant over the run.
  The fixed-shape final-loss optimum gives this form with a time-independent $G=\bar\sigma\sqrt\nu/\bar\varepsilon$,
  $\bar\varepsilon=\sum_t\varepsilon_t^2/\sum_t\varepsilon_t$ (`docs/notes/nonmyopic_metric.md`). The constancy comes from
  holding one gain shape for the whole run: re-optimizing over the remaining horizon at step $t_0$ gives
  $\theta\propto1/\varepsilon(t_0)$ (Remark 4 there). Whether $\theta$ should change over training is open; the
  time-varying derivation (`docs/notes/nonmyopic_timevarying.md`, in progress) decides it.
- **Placement.** Raw against whitened coordinates is open (Section 1).
- **Ranking.** No model-based ranking of rules is validated. Per-step progress and noise scores fail the ordering gate
  at every scored state (Section 3), so they cannot rank rules. The final-loss evaluator (`results/finalloss_eval/`, in
  progress) is the test of a model-based ranking.
- **Sweep.** The runs of Section 5 are gated on an independent audit of the design.

**Names.**

- A state is named by its step, so s4500 is the checkpoint at step 4500.
- L1 is the arm with PPCA level $\ell=1$ (`results/long_pair/lin_cand_l1_lr0.12.out`), "candidate" the arm at the PPCA
  level.
- A0 to A3 are the polon-lever ablations of `docs/plans/polon_lever_ablations.md` (Table D).
- polon-like is the scorer's reconstruction of polon's metric (`results/polar_score_audit/audit.md` finding 5).
- σ_AdamW is the project's multi-seed AdamW spread (Table J).
- The myopic $\theta$ is the damping of the one-step objective (`optimal_metric.md` Proposition 1), evaluated per side
  by the scorer as rule R1p (`W/results/metric_score_full/derivation.md` §3).

## 1. The design

**Symbols.** Per LoRA side (one factor of one pair), on the d side:

| symbol | meaning |
|---|---|
| $T$ | the d-side gradient second moment of the side, $d\times d$ |
| $\hat T$ | polon's sketch of $T$: the top-$k$ eigenpairs ($k=256$, Nyström, refreshed every 200 steps) plus a diagonal for the rest |
| $\tau_j$ | eigenvalues of $T$, sorted from the top |
| $D$ | the running diagonal $q$ of $T$ that polon whitens by |
| $m$ | the momentum |
| $Y$ | the d-side metric |
| $\theta$, $\theta'$ | the damping, in raw and in whitened coordinates |
| $G$ | one global constant setting the damping level |
| $s_p$ | the side's step norm under the merged Frobenius rule, proportional to the learning rate (Section 4 only) |

**Step.** The step is polon's, with only $Y$ changed:

$$F=\operatorname{msign}\bigl(mY^{1/2}\bigr)\,Y^{1/2},$$

followed by the merged Frobenius scale of the pair (`lora_playground/optim.py`, `merged_fro_step`). The overall scale
of $Y$ does not reach the step, so only the shape of $Y$ matters.

**Metric, two placements.**

$$Y_{\rm raw}=(\hat T+\theta I)^{-1},\qquad Y_{\rm wh}=(\hat T+\theta' D)^{-1}=D^{-1/2}\bigl(\tilde T+\theta' I\bigr)^{-1}D^{-1/2},\qquad \tilde T:=D^{-1/2}\hat TD^{-1/2}.$$

The whitened placement is damped PPCA in the family $Y=D^{-1/2}N^{-1}D^{-1/2}$ of `polar_step_flow.md` §1b: damping
shifts the level $\ell\to\ell+\theta'$ and each span weight $K_i\to K_i+\theta'$. Which placement to deploy is open,
and the arms test both.

**Damping level.**

$$\theta_{\rm side}=G\sqrt{\operatorname{tr}T_{\rm side}}.$$

- The non-myopic sketch of `docs/notes/nonmyopic_metric.md` (in progress) gives a damping constant over the run,

  $$\theta=\bar\sigma\sqrt{\nu\operatorname{tr}T}\,\frac{S}{\int\varepsilon^2dt}.$$

- In the sketch, $\bar\sigma$ is the drift's share of $\operatorname{tr}T$ and $\nu$ the noise factor of the Nesterov
  filter. $\int\varepsilon^2dt$ is the schedule's integrated squared learning rate and $S$ a schedule factor defined
  there.
- A rough estimate from the shares of the window's first-order term and start-point progress puts the drift at
  $\bar\sigma\approx(3\text{–}5)\times10^{-4}$ of $\operatorname{tr}T$.
- The arms do not use that estimate. Their level is $G_0$, the mid-run fit of Table H.
- Variants with a per-module factor or with $\operatorname{tr}T/d$ in place of $\sqrt{\operatorname{tr}T}$ fit the myopic
  $\theta$ worse (Table H). The Marchenko–Pastur edge, a $\operatorname{tr}T/d$ form, is rejected (Section 6).

**Trace fraction, as a description only.** The myopic $\theta$ can be described by the fraction $f$ of $\operatorname{tr}T$
held by eigenvalues above it,

$$f:=\frac{\sum_{\tau_j>\theta}\tau_j}{\operatorname{tr}T}.$$

At mid-run $f\approx0.84$ (`theta_knobs.log`). $f$ is an empirical description of the myopic $\theta$, not a rule with
a derivation, and the runs do not use it.

## 2. Assumptions ledger

Status words: *measured* (a measurement on this workload supports it), *derived* (follows from stated premises),
*assumed* (no test), *contradicted* (a measurement on this workload disagrees).

| design piece | premise | status | source |
|---|---|---|---|
| inverse form $(T+\theta I)^{-1}$ | one-step optimum in the slow-mode limit | derived (Proposition 1); exact without cross-layer terms, within 12% of the optimum with them at flat signal-to-noise, 17% to over 100% off with scattered signal-to-noise | `optimal_metric.md` §11, `results/optimal_metric/check.log` |
| same | noise covariance $\propto$ curvature per direction (A3) | measured per side on the column side; contradicted on the top whole-network modes, where noise is 8–15× below $c\theta$ | `polar_step_flow.md` §5i, `gap_model.md` Table A3 |
| same | flat signal-to-noise across directions | contradicted on the top whole-network modes; per side not resolvable | `polar_step_flow.md` §5h item 20, `kappa_sigma_s4500_cand.log` |
| same | Kronecker noise | contradicted on v_proj | `polar_step_flow.md` §5h item 14 |
| same | no $A$–$B$ cross term in the merged norm | contradicted: the cross term is positive on every draw | `results/theta_audit/audit.md` F3 |
| same | cross-layer cost as a curvature rescale | contradicted: it enters as a row-dependent tax, cross-pair share $\chi=0.93$ | theta audit F2, §5h item 20 |
| same | the objective prices noise | the 40-step window objective has zero net noise cost at stationarity; only the final-loss objective prices it | theta audit F1, §5h item 19 |
| same | linear step | contradicted: the polar map damps high-noise gains by a factor 0.40–0.76 | `msign_det_equiv.md`, theta audit F8 |
| span curvature-limited, bulk norm-limited | marginal curvature $\kappa_j$ above the norm price $\mu\nu$ on the span, below it in the bulk | measured at one state (Table A) | `kappa_vs_mu_s4500_cand.log` |
| exponent one | $\kappa_j\propto\tau_j$ within a side | contradicted at one state: $\kappa_j\approx a\,\tau_j^{1.48}$ on the span (Table A); the design keeps $\alpha=1$ by choice | `kappa_tau_s4500_cand.log` |
| one cross-layer factor per side | the cross-layer cost scales each side's own cost by one factor | uniform across layers, not across modules (Table A2) | `group_share_s4500_{cand,l1}.log` |
| $\hat T$ as the curvature proxy | sketch tracks $T$'s top span | inherited from polon | none |
| noise side of the model | the window noise cost and $c$ | measured: momentum-correlated window cost, own-state ratios and $c$ from tokens all match (`optimal_metric.md` §8) | `analyze_gate1.log`, `tokens_per_step.log` |
| myopic $\theta$ as the reference | A3 with the calibrated $c_{\rm eff}$, flat signal-to-noise, window factor $G_0=0.771$ | inherits each premise above; "not supported as derived" | theta audit verdict, `derivation.md` §3 |
| $\sqrt{\operatorname{tr}T}$ scaling | non-myopic sketch | derivation in progress; also fits the myopic $\theta$ with per-side residual 4.4–6.0× (q90/q10) at mid-run | `nonmyopic_metric.md`, `theta_formulas.log` |
| one global $G$ over time | the damping is constant over the run | from the non-myopic sketch (in progress); the myopic $\theta$ rises late, an artifact of the one-step objective (Section 4) | Table I |
| one global $G$ across arms | both arms' states give one level | measured: arm ratio 1.85 at s2000, 1.06 at s4500 | Table I |
| whitened $\theta'$ from $G$ | a fixed conversion from raw $\theta$ | undefined in the proposal; two conventions differ by a median factor of 2.2 | `results/polar_score_audit/audit.md` finding 4 |
| raw placement | none beyond the form | never scored under the polar step | polar score audit finding 4 |

**Table A.** Marginal noise curvature against the norm price, candidate state s4500. $\kappa_j$ is the marginal noise
curvature of direction $j$ per unit noise and $\mu\nu$ the norm price. The exponent $\alpha$ is the slope of
$\log\kappa_j$ on $\log\tau_j$ within a side, on $\log q_j$ in the bulk.

| quantity | span | bulk |
|---|---|---|
| median $\kappa_j/\mu\nu$ | 4 | 0.26 |
| share of directions with $\kappa_j>\mu\nu$ | 0.79 | 0.15 |
| median $\alpha$ | 1.48 | 1.21 |
| IQR of $\alpha$ | 1.32–1.60 | 1.06–1.39 |
| median $R^2$ of the log-log fit | 0.92 | 0.77 |
| between-half correlation of $\log\kappa_j$ | 0.88 | not measured |

The between-half correlation near one shows that the within-side spread of $\kappa_j$ is not sampling noise
(`kappa_tau_s4500_cand.log`). The row-side factor $\rho_{\rm row}$ of each side has median 1.00, so it does not supply
the factor of about 15 between the side-diagonal noise scale and the calibrated $c_{\rm eff}$
(`kappa_tau_s4500_cand.log`, `c_reconcile.log`). That factor is unexplained.

**Table A2.** Cross-layer factor $r_g$ by group $g$ at s4500, for the candidate's noise step $\Delta$ and the
Gauss–Newton $H$: the group's row $\sum_{p\in g}\langle(H\Delta)_p,\Delta_p\rangle$ over its own block
$\Delta_g^\top H\Delta_g$, and the coefficient of variation (CV) of $r_g$ across groups. A CV below 0.3 counts as
uniform.

| grouping | CV, candidate | CV, L1 | max/min, candidate |
|---|---|---|---|
| by layer | 0.146 | 0.138 | 1.82 |
| by module | 0.767 | 0.733 | 8.39 |

A per-layer cross-layer factor is therefore close to one constant, and a per-module one is not.

## 3. Evidence for and against the form

**For.**

- Final eval losses fall in the order of increasing bulk damping, one seed each (Table B). The order is consistent
  with damping as the operative difference and is not derived from the rule (`optimal_metric.md` §11b).
- On the span the marginal curvature exceeds the norm price and in the bulk it does not (Table A). That is the
  qualitative shape of a damped inverse: inverse gains on the span, flat gains in the bulk.
- Ablation A1 removes polon's damping $\delta$ and is the training test of that lever (Tables C and D).
- In whitened coordinates the myopic damping is close to the damping implied by the L1 arm. The ratio of the two
  has medians between 1.2 and 2.2 over the scored states (`theta_implied.log`).
- The same ratio varies by module more than tenfold, lowest on v_proj and highest on gate_proj.

**Table B.** Final eval loss at step 9000, one seed per arm.

| arm | final eval loss | Δ vs polon | Δ in σ_AdamW |
|---|---|---|---|
| candidate (PPCA level) | 0.34546 | +1.41e-3 | 0.83 |
| L1 | 0.34478 | +7.3e-4 | 0.43 |
| polon | 0.34405 | 0 | 0 |

**Against.**

- **The ordering gate fails.** Under the polar step with a fixed input, the one-step scorer gives the candidate more
  progress $\pi$ and less noise cost $N$ than polon-like at all 8 scored states (Table K), so every weighting of the two
  terms ranks the candidate first. In training the candidate finishes last (Table B).
- Per-step $(\pi,N)$ scores therefore cannot rank rules. The Pareto win of the damped rule at a quarter of the myopic
  $\theta$ (R1pq) over polon-like is a statement inside the scorer only (polar score audit, verdict (i)). The myopic
  $\theta$ itself is not Pareto against polon-like (finding 4).
- The structural steps S1 and S2 fail the scorer's checklist on the noise ratio and on the largest per-side
  share ratio (`analyze_gate1.log`).
- **The measured signal is mostly floor displacement.** The pooled stationary floor of the displacement gradient over
  the measured $\|\bar g\|^2$ lies between 0.96 and 1.50 at every scored state and arm, with nothing fitted
  (`floor_check.log`).
- The progress $\pi$ therefore measures mostly the restoring gradient, not drift. The pooled signal-to-noise ratio that
  enters the myopic $\theta$ inherits the floor.
- **The exponent.** On the span the model's slow-mode optimum is $y_j\propto1/\kappa_j\propto\tau_j^{-\alpha}$ with the
  measured $\alpha$ of Table A, against the design's $\alpha=1$.
- The polar map further damps high-noise gains (ledger, linear step), which moves the realized exponent above the
  metric's by an unmeasured amount.
- **The residual of the knob.** At one $G$ the myopic $\theta$ scatters about sixfold (q90/q10) across sides at a
  fixed state (Table H). The myopic $\theta$ is the output of a derivation the theta audit does not support, so the
  residual compares the knob to a reference of unknown accuracy.

**Table K.** Ordering gate under the polar step with a fixed input: paired change against polon-like, relative to
polon-like's mean, over 10 noise samples (`pareto_fx.log`). Positive $\Delta\pi$ is more progress, negative $\Delta N$
less noise cost. Training order at step 9000 (Table B): polon ahead of L1 ahead of the candidate.

| state | candidate $\Delta\pi$ | candidate $\Delta N$ | L1 $\Delta\pi$ | L1 $\Delta N$ |
|---|---|---|---|---|
| candidate s2000 | +8.0% | −21.5% | +26.0% | +7.4% |
| L1 s2000 | +7.1% | −20.6% | +24.5% | +6.6% |
| candidate s4500 | +7.5% | −22.5% | +26.2% | +7.3% |
| L1 s4500 | +3.9% | −22.5% | +21.8% | +5.2% |
| candidate s7500 | +12.3% | −23.7% | +33.1% | +6.8% |
| L1 s7500 | +5.1% | −23.7% | +23.6% | +4.4% |
| candidate s8500 | +25.0% | −23.4% | +49.4% | +7.4% |
| L1 s8500 | +12.0% | −23.9% | +32.6% | +4.2% |

The SE is at most 1.6% on $\Delta\pi$ and 1.0% on $\Delta N$.

**Table C.** Eval loss of the polon-lever ablations (`results/polon_ablate/`, in progress) and the references, one
seed.

| step | polon ref | A0 | A1 | A2 | A3 | L1 ref | candidate ref |
|---|---|---|---|---|---|---|---|
| 1000 | 0.45509 | 0.45460 | 0.45336 | 0.45585 | 0.45320 | 0.45385 | 0.44924 |
| 2000 | 0.42262 | 0.42289 | 0.42069 | 0.42450 | 0.42289 | 0.42319 | 0.41852 |
| 4500 | 0.38127 | 0.38105 | 0.37983 | 0.38290 | 0.38136 | 0.38152 | 0.37968 |
| 6000 | 0.36475 | 0.36381 | 0.36392 | 0.36622 | 0.36473 | 0.36520 | 0.36421 |
| 7000 | 0.35510 | 0.35497 | 0.35515 | 0.35659 | 0.35544 | 0.35571 | 0.35580 |
| 9000 | 0.34405 | running | running | running | running | 0.34478 | 0.34546 |

**Table D.** The ablations. Each copies polon's or L1's resolved command and changes one flag.

| run | change |
|---|---|
| A0 | polon at HEAD |
| A1 | polon with $\delta$ at its floor value (`--precond_delta 1e-8`) |
| A2 | L1 with polon's $\delta$ (`--precond_delta 1e-4`) |
| A3 | polon with the sketch refreshed every 25 steps |

**Table E.** Differences between pairs, from Table C: eval loss of the first run minus the second. A negative value
means the first run is ahead.

| pair | 2000 | 4500 | 6000 | 7000 | 9000 |
|---|---|---|---|---|---|
| candidate − L1 | −4.67e-3 | −1.84e-3 | −9.9e-4 | +9e-5 | +6.8e-4 |
| A1 − A0 | −2.20e-3 | −1.22e-3 | +1.1e-4 | +1.8e-4 | running |
| A2 − L1 ref | +1.31e-3 | +1.38e-3 | +1.02e-3 | +8.8e-4 | running |
| A3 − A0 | 0 | +3.1e-4 | +9.2e-4 | +4.7e-4 | running |
| A0 − polon ref | +2.7e-4 | −2.2e-4 | −9.4e-4 | −1.3e-4 | running |

- **Mid-run reversals.** In both pairs that differ only in damping, the lower-damping arm leads in the first half.
  The candidate loses its lead near step 7000 and finishes behind.
- A1 trails A0 from step 6000, by less than A0 differs from the polon reference at that step, so the late order of
  that pair is not yet resolved.
- A2 adds damping to L1 and trails the L1 reference at every listed step, with the deficit narrowing.
- A0 and the polon reference share configuration and seed but differ in code commit. Their largest mid-run
  difference is the same-configuration spread used in Section 7.

## 4. The myopic θ along the decay

The one-step objective puts the damping at $\theta\propto1/s_p$ once the learning rate is small (`optimal_metric.md`
Proposition 4), so the myopic $\theta$ diverges as $\eta\to0$. That divergence is an artifact of the one-step objective,
and the design does not follow it. The non-myopic sketch (Section 1) prices the noise over the whole schedule and gives
a $\theta$ that is constant over the run.

The fit of $G$ used s2000 and s4500. The fixed-input scoring units at s7500 and s8500 carry the same myopic
$\theta$ (rule R1p, `theta_raw`), which extends the series to the late decay. Columns of Table F:

- $\eta$: the learning rate as a fraction of its peak;
- $f$: the trace fraction of Section 1 at the myopic $\theta$, median over sides, and its q90/q10 spread;
- $\theta/\sqrt{\operatorname{tr}T}$: median over sides;
- $k^\star$: the number of eigenvalues of $T$ above $\theta$, median over sides, and the share of sides where
  $k^\star$ exceeds the sketch rank, so that $\theta$ falls below the sketched span.

**Table F.** Myopic θ against the trace of $T$ along the decay.

| state | η | $f$ | $f$ spread | $\theta/\sqrt{\operatorname{tr}T}$ | $k^\star$ | share $k^\star>k$ |
|---|---|---|---|---|---|---|
| candidate s2000 | 0.78 | 0.89 | 1.43 | 3.8e-6 | 407 | 0.69 |
| candidate s4500 | 0.50 | 0.84 | 1.52 | 5.4e-6 | 305 | 0.58 |
| candidate s7500 | 0.17 | 0.76 | 1.68 | 1.0e-5 | 155 | 0.34 |
| candidate s8500 | 0.06 | 0.56 | 2.61 | 3.0e-5 | 56 | 0.09 |
| L1 s2000 | 0.78 | 0.83 | 1.64 | 5.3e-6 | 281 | 0.51 |
| L1 s4500 | 0.50 | 0.80 | 1.61 | 6.8e-6 | 236 | 0.45 |
| L1 s7500 | 0.17 | 0.71 | 1.95 | 1.3e-5 | 128 | 0.28 |
| L1 s8500 | 0.06 | 0.50 | 2.97 | 3.7e-5 | 43 | 0.04 |

**Table G.** Per-side drift between states, candidate trajectory: median over sides of the ratio of the later value
to the earlier one. $\sigma_{\rm pool}/\varepsilon$ is the measured pooled signal-to-noise ratio over the effective
learning rate.

| interval | $\theta/\sqrt{\operatorname{tr}T}$ | $\sigma_{\rm pool}/\varepsilon$ | $\operatorname{tr}T$ | $s_p$ |
|---|---|---|---|---|
| s2000 → s4500 | 1.50 | 1.02 | 1.06 | 0.57 |
| s4500 → s7500 | 2.12 | 1.61 | 1.00 | 0.32 |
| s4500 → s8500 | 6.52 | 3.78 | 0.99 | 0.11 |

**Table I.** Two rules against the myopic $\theta$, per state. Level: geometric mean over sides of myopic over rule,
the statistic the fits use. Spread: q90/q10 of that ratio over sides. The fixed rule is the design,
$G_0\sqrt{\operatorname{tr}T}$; the scaled rule is $G_s\sqrt{\operatorname{tr}T}/s_p$, both at their pooled mid-run fits (Table H).

| state | fixed, candidate | fixed, L1 | scaled, candidate | scaled, L1 | spread fixed, candidate | spread scaled, candidate |
|---|---|---|---|---|---|---|
| s2000 | 0.54 | 1.00 | 0.71 | 1.31 | 5.73 | 5.86 |
| s4500 | 1.32 | 1.40 | 1.00 | 1.07 | 6.03 | 6.21 |
| s7500 | 2.51 | 3.30 | 0.62 | 0.83 | 5.74 | 6.54 |
| s8500 | 8.60 | 9.01 | 0.71 | 0.75 | 8.39 | 9.04 |

- The myopic $\theta$ rises against $\sqrt{\operatorname{tr}T}$ while $\operatorname{tr}T$ stays flat (Table G). Per side
  it rises about 2× from s4500 to s7500 and about 6× to s8500 on both arms (`theta_late.log`).
- Over the same intervals the inverse step norm $s_p^{-1}$ rises 3× and 9×.
- The scaled rule $\propto1/s_p$, fitted at mid-run only, stays within a factor of 1.4 of the myopic $\theta$ at both late
  states (Table I).
- The myopic $\theta$ therefore follows the one-step objective's $1/s_p$ scaling. That is not evidence for a rising
  damping in training, and the scaled rule is not part of the design.
- Over the first interval of Table G, $\sigma_{\rm pool}/\varepsilon$ is flat, and later it rises because the
  measured $\sigma_{\rm pool}$ falls more slowly than $s_p$. $\sigma_{\rm pool}$ measures mostly the restoring gradient
  (Section 3), so the rise is not a measurement of drift.
- The trace fraction $f$ is stable within 4% over the first interval (`theta_knobs.log`) and falls to about one half
  by s8500, so it describes the myopic $\theta$ only at mid-run.
- At s2000 and s4500, $\theta$ falls below the sketched span on about half the sides or more. There the deployed
  $\hat T$ represents $T$ by its diagonal, while the myopic $\theta$ was set against the full spectrum. How
  $\hat T+\theta I$ differs from $T+\theta I$ below the sketched span is not measured.

## 5. The runs

The runs start only after an independent audit of the design passes.

**Common configuration** (A0's resolved command, `results/polon_ablate/run0.out`), with only the d-side metric
changed:

| setting | value |
|---|---|
| model, data | Llama-3.2-1B, OpenMathInstruct-2 (`packed_v1`) |
| LoRA rank | 256 |
| batch | B16 |
| learning rate, schedule | 0.12, linear decay from step 0 |
| steps | 9000 |
| seed | 0 |
| sketch | rank 256, refreshed every 200 steps |

**Arms.** $G_0=3.67\times10^{-6}$ is the pooled fitted level of Table H (about $4\times10^{-6}$).

| arm | placement | $G$ |
|---|---|---|
| R½ | raw, $\theta I$ | $G_0/2$ |
| R1 | raw | $G_0$ |
| R2 | raw | $2G_0$ |
| W½ | whitened, $\theta'D$ | $G_0/2$ |
| W1 | whitened | $G_0$ |
| W2 | whitened | $2G_0$ |
| anchor | polon at HEAD (A0) | none |

Each raw arm changes two things against polon: the damping level and the coordinates in which the damping is
isotropic. Each whitened arm changes the level and the span weights $K_i$.

## 6. The G bracket

**Centre.** $G_0$ is a least-squares fit in log space to the myopic $\theta$ over the four mid-run states. It sets the
level only, since the non-myopic sketch has not been evaluated for $G$.

**Table H.** Fitted level and per-side residual spread q90/q10 of candidate forms over the mid-run states
(`theta_formulas.log`, `theta_formulas2.log`). $r_m$ is a per-module row factor, $c$ the calibrated noise scale.

| form | pooled level | pooled residual | per-state level, min to max |
|---|---|---|---|
| $G\sqrt{\operatorname{tr}T}$ (design) | 3.67e-6 | 6.00 | 2.00e-6 to 5.13e-6 |
| $G\sqrt{\operatorname{tr}T}/s_p$ (myopic scaling) | 1.75e-7 | 6.07 | 1.24e-7 to 2.30e-7 |
| $G\sqrt{\operatorname{tr}T}/r_m$ | 2.70e-5 | 9.24 | 1.47e-5 to 3.78e-5 |
| $G\sqrt{\operatorname{tr}T}\,(c/r_m)/s_p$ | 1.64 | 8.17 | 1.35 to 2.12 |
| $G\operatorname{tr}T/d$ | 0.60 | 22.0 | 0.32 to 0.84 |

**Marchenko–Pastur edge, rejected.** The edge $\theta_{\rm MP}$ of the noise spectrum is a $\operatorname{tr}T/d$ form. The
myopic $\theta$ over $\theta_{\rm MP}$ scatters 13- to 19-fold (q90/q10) across sides under either sample count, and its
median depends on that count (Table H2).

**Table H2.** Myopic $\theta$ over $\theta_{\rm MP}$ under two sample counts $N$ (`theta_mp.log`).

| sample count $N$ | median | q90/q10 |
|---|---|---|
| steps, 199 | 0.040 | 13.2 |
| rows, 199·256 | 0.62 | 18.6 |

**Width.** The bracket spans a factor of four, from $G_0/2$ to $2G_0$.

- It covers the mid-run per-state levels of Table I on both arms, which lie within a factor of two of $G_0$.
- A residual spread $\rho$ puts the middle 80% of sides within a factor $\sqrt\rho$ of the fitted value, about 2.4 at
  the pooled $\rho$. The bracket's half-width is of the same size, so each step of the bracket moves the typical side
  across its own residual band, not beyond it.
- The bracket does not cover the myopic level after s4500 (Table I). That late rise is the one-step objective's
  $1/s_p$ scaling (Section 4), which the design does not follow.

**Contrast, whitened placement.** The scorer logs the median span-to-bulk weight ratio $(K_i+\theta')/(\ell+\theta')$
of the damped metric; polon's is the median $K_i$ (`fx_s*_cand.log`). R1p, R1ph and R1pq are the scorer's names for
the myopic $\theta$ at full, half and quarter level, harmonic conversion. R1pA is the myopic $\theta$ at the
arithmetic conversion.

| metric, candidate state | s2000 | s4500 | s7500 | s8500 |
|---|---|---|---|---|
| polon | 2.62 | 2.63 | 2.64 | 2.64 |
| myopic θ (R1p) | 3.03 | 2.68 | 1.96 | 1.43 |
| half θ (R1ph) | 3.74 | 3.45 | 2.60 | 1.78 |
| quarter θ (R1pq) | 4.49 | 4.18 | 3.43 | 2.32 |
| myopic θ, arithmetic (R1pA) | 2.02 | 1.80 | 1.42 | 1.17 |

- The design's $\theta$ at $G_0$ is the myopic $\theta$ divided by the fixed-rule level of Table I: about twice the
  myopic value at s2000 and between a half and a ninth of it later.
- Interpolating the rows, W1's contrast stays within roughly 2.5–3 at every state, near polon's constant value. This
  is an interpolation in the scorer's harmonic conversion, not a measurement of the W1 metric.
- The arithmetic conversion lowers the ratio by about as much as one bracket step does, so the conversion has to be
  fixed before the whitened arms are comparable to the raw arms (Section 9).

## 7. What the runs can and cannot show

**Table J.** Resolution at this cell.

| quantity | value | source |
|---|---|---|
| gap to close, L1 − polon at step 9000 | 7.3e-4 | Table B |
| same-seed rerun difference at step 9000, candidate | 3e-5 | `polon_lever_ablations.md` |
| same-seed rerun difference at step 9000, L1 | 1.2e-4 | same |
| largest same-configuration difference mid-run (A0 − polon ref) | 9.4e-4 | Table E |
| σ_AdamW, nearest `packed_v1` anchor, not this cell | 1.7e-3 | `docs/experiment_log.md` |
| paired multi-seed spread at this cell | not measured | none |

- A final difference above about twice the rerun spread is reproducible at this seed.
- Mid-run differences below the same-configuration difference are not resolved.
- No difference below σ_AdamW is shown to hold across data orders.

**What the arms can show.**

- Whether a damped inverse at a fixed level beats polon at the final step at this seed, per placement.
- Whether the final loss is monotone in $G$ over a factor of four, per placement.
- Whether raw or whitened placement wins at matched $G$.
- Whether the mid-run reversal pattern of Table E repeats: more contrast ahead early, behind at the end.

**What they cannot show.**

- Whether the non-myopic $\theta$ is right. Its derivation is in progress, and the arms' level $G_0$ comes from the
  myopic fit (Section 6).
- Which piece carries a win or a loss. Each arm changes the level together with the placement or the span weights
  (Section 5), and no arm isolates the exponent.
- Whether a model-based ranking of rules holds. Per-step scores fail the ordering gate (Table K), and the final-loss
  evaluator (`results/finalloss_eval/`, in progress) is the test.
- Whether a whitened arm's $G$ means the same damping as a raw arm's $G$, until the conversion is fixed (Section 9).

## 8. Predictions per arm

Each row gives the direction at the final step against A0, a rough size and a credence, with the predicted sign at
step 4500. The size scale is the spacing of the known contrast ladder in Table B. The basis is the reversal pattern,
the final ordering by bulk damping and the contrast estimate of Section 6, not a derivation.

| arm | final vs A0 | size | credence | at step 4500 vs A0 |
|---|---|---|---|---|
| W½ | worse | 3e-4 to 8e-4 | 60% | ahead |
| W1 | within the rerun spread | below 3e-4 | 45% | within 1e-3 |
| W2 | better | 1e-4 to 5e-4 | 40% | behind |
| R½ | worse | above 3e-4 | 60% | not predicted |
| R1 | worse | above 3e-4 | 60% | not predicted |
| R2 | worse | above 5e-4 | 65% | not predicted |

- **W1.** Its estimated contrast stays near polon's at every state (Section 6), so it should land near polon.
- **W½.** It has more contrast than polon throughout and should repeat the candidate's pattern, ahead early and
  behind late.
- **W2.** It has less contrast than polon throughout. It is the only arm predicted to beat polon, on the final
  ordering by bulk damping, and the reversal pattern puts it behind early.
- **Raw arms.** At $G_0$ the raw $\theta$ sits above all but a few hundred eigenvalues of $T$ ($k^\star$ in Table F).
  Most eigendirections of $T$ then get one flat gain $1/\theta$ instead of polon's $D$-whitened gain.
- Identity-type d-side metrics lose to $T^{-1}$-type ones (`polar_step_flow.md` §1b, first ordering). Larger $G$
  flattens more directions, hence R2 is predicted worst.
- **Monotonicity.** Whitened final loss decreasing in $G$ over the bracket (W½ above W1 above W2): 50% credence. Raw
  final loss increasing in $G$: 55%.
- **Falsifiers.** W2 behind A0 at the final step by more than 3e-4 contradicts "more bulk damping pays at the end" at
  this level. Any raw arm better than W1 contradicts the identity-bulk reading of the raw placement.

## 9. Definitions the proposal leaves open

- The conversion from $G$ to $\theta'$ in the whitened arms: the harmonic convention $\theta'=\theta/\operatorname{mean}(D)$
  or the arithmetic one $\theta'=\theta\operatorname{mean}(1/D)$. They differ by a median factor of 2.2 over sides.
- Whether polon's floor $\delta$ on $D$ stays on in the whitened arms. Removing it alone (A1) moves eval loss by up to
  2.2e-3 mid-run (Table E).
- How $\operatorname{tr}T$ is formed online: from $\hat T$ (top-$k$ plus the diagonal, exact in trace when the diagonal is
  exact) or from the EMA diagonal $q$, and over which EMA horizon.
- The value of $G$ from the non-myopic sketch, which needs the drift share $\bar\sigma$ measured beyond the rough
  window estimate of Section 1.
- Raw or whitened placement for the deployed rule.

## Provenance

Worktree `W` = `/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3`.

- Assumptions and status of the rule: `docs/notes/optimal_metric.md` §2, §11, §11b; `results/theta_audit/audit.md`;
  `results/optimal_metric_audit/audit.md`; `docs/notes/polar_step_flow.md` §5h items 13–22, §5i;
  `docs/notes/gap_model.md` Table A3.
- Ordering gate (Table K): `W/results/metric_score_full/pareto_fx.log`.
- Scorer audit: `results/polar_score_audit/audit.md`, its numbered findings, verdict (i) and the paired table.
- S1 and S2 checklist: `W/results/metric_score_full/analyze_gate1.log`.
- Non-myopic sketch of $\theta$: `docs/notes/nonmyopic_metric.md` (in progress). The rough drift share $\bar\sigma$ from
  the window $T_1$ and $P_0$ shares has no log on disk yet.
- Marginal curvature and exponent: `W/results/metric_score_full/kappa_vs_mu_s4500_cand.log`,
  `kappa_tau_s4500_cand.log`, `kappa_sigma_s4500_cand.log` (one state, eight samples). Cross-layer factor by group:
  `group_share_s4500_{cand,l1}.log`. Side-diagonal against calibrated noise scale: `c_reconcile.log`.
- Floor finding: `W/results/metric_score_full/floor_check.log`. Pooled signal-to-noise: `sigma_spread.log`.
- θ forms and the trace fraction at the mid-run states: `W/results/metric_score_full/theta_formulas.log`,
  `theta_formulas2.log`, `theta_knobs.log`; whitened-to-PPCA ratio `theta_implied.log`; late ratios
  `theta_late.log`; Marchenko–Pastur comparison `theta_mp.log`.
- Tables F, G and I come from `W/results/metric_score_full/fx_s{2000,4500,7500,8500}_{cand,l1}.pt`. The myopic θ is
  `meta.rule_info.R1p[side].theta_raw`, the spectrum `side_stats.raw[side].tau` with the residual trace appended, and
  $s_p$ is `side_stats.raw[side].s_p`.
- The formulas are those of `theta_knobs.py` ($f$, $k^\star$, $\theta/\sqrt{\operatorname{tr}T}$), `sigma_spread.py`
  ($\sigma_{\rm pool}$, with ε read as `lr_eff`) and `theta_formulas.py` / `theta_formulas2.py` (level and spread, each level
  held at its pooled mid-run fit).
- At the mid-run states the values match `theta_knobs.log` and the per-state fits of the two formula logs.
- Contrast ratios: `W/results/metric_score_full/fx_s{2000,4500,7500,8500}_cand.log` (`contrast_med`,
  `contrast_polon_med`; definition at `W/scripts/diag/score_metric.py:337-344`).
- Training curves: `results/polon_ablate/run{0..3}.out` (in progress, read at steps 7000–7250);
  `logs/mfro_lowrank_lin0_onesided_k256_llama32_openmath_r256_b16/run_info/logs/log_0.out`;
  `results/long_pair/lin_cand_l1_lr0.12.out`, `lin_cand_lr0.12.out`.
- σ_AdamW: `docs/experiment_log.md` (`packed_v1` anchors, `SIGMA = 0.0017`).
