# Boundary damping θ₀ on polon's d side: rule and two-run proposal

## The rule

Per LoRA side, polon's d-side metric becomes the damped inverse of its sketched second moment (raw placement of
`damped_inverse_proposal.md` §7a), with the damping set by the slow–stiff boundary of `docs/notes/nonmyopic_metric.md`
(NM) §7, equation (15):

$$Y=(\hat T+\theta_0I)^{-1},\qquad\theta_0=\frac{r}{N_{\rm tok}}\cdot\frac1S\cdot\sqrt{\frac{\nu\operatorname{tr}T}{\ln d+\gamma}},\qquad S=s_p(t)\,\frac{\sum_{t'}\eta(t')}{\eta(t)} .$$

Every input is either in polon's state or fixed by the loss and the run, so the rule has no tuned constant. It does
carry three committed modelling choices, the spectral exponent, the boundary relaxation and the integral factor,
listed with their values and sources in Section 1.

| input | meaning | source in the run |
|---|---|---|
| $\hat T$ | polon's sketched second moment of the side, $\hat T=D^{1/2}\hat RD^{1/2}$ | polon's state |
| $\operatorname{tr}T$ | trace of the side's d-side gradient second moment summed over the $r$ rows | $r\sum_jq_j/(1-c_b^t)$ from polon's EMA diagonal $q$ |
| $d$ | width of the side's d dimension, one of 512, 2048, 8192 | model |
| $r$ | LoRA rank | run config |
| $N_{\rm tok}$ | loss-bearing tokens per optimizer step | data loader |
| $s_p(t)$ | Frobenius norm of the side's applied update at step $t$ under the merged Frobenius rule | polon's step |
| $\eta(t)$ | schedule shape, $\eta(t)=1-t/T_{\rm run}$ for the linear decay from step 0 | run config |
| $\nu$ | noise factor of the EMA-Nesterov filter at $\beta=0.9$, $0.0706$ | NM §1 |
| $\gamma$ | Euler's constant | |

**Units of $\operatorname{tr}T$.** The derivation's $T$ sums the $r$ gradient rows of the side, so that one row's
noise variance is $\tau_j/r$. Polon's $q$ is the row mean (the one-sided `Q` update with `alpha=(1-cb)/r`), and its
EMA carries the bias factor $1-c_b^t$ with $c_b$ the EMA coefficient. The implementation therefore forms

$$\operatorname{tr}T=\frac{r\sum_jq_j}{1-c_b^t},\qquad\max_jT_{jj}=\frac{r\max_jq_j}{1-c_b^t}.$$

Taking $\sum_jq_j$ alone would set $\tilde\theta$ a factor $\sqrt r=16$ too high.
`test_trace_units_match_the_scorer_side_moments` in `tests/test_damped_inverse.py` checks the trace against the offline
scorer's `SideMoments` on the same gradient rows.

In polon's normalized units, where $D=q/\max_jq_j+\delta$, the damping is $\tilde\theta:=\theta_0/\max_jT_{jj}$, and
the raw metric is $Y^{-1}=\hat T_t+\tilde\theta D_tD_r^{-1}$, which equals $\hat T_t+\tilde\theta I$ at each refresh $r$
(`damped_inverse_proposal.md` §7a). Polon's floor $\delta=10^{-4}$, its refresh periods and every other flag stay as
in polon.

**Implementation.** The rule is merged in `lora_playground/optim.py` (`damping_theta`, rule `boundary`, and the
`damped_placement` state of `LowRankCurvatureWhitenLoRA`), behind `--damped_placement raw --damped_theta_rule
boundary`. With the flag off the optimizer is polon. The derivation does not fix the choices below, and none is fitted.
- **I1, token count.** NM §7 counts every position, $N_{\rm tok}=16\times2048$. Polon's loss averages over
  loss-bearing tokens only (`count_tokens` in `lora_playground/training_kernel.py` counts `labels != -100`).
- The anchor run logs 23,456 such tokens per step on average (`results/polon_ablate/run0.out`, final `tokens` over
  the run). The optimizer takes $N_{\rm tok}$ to be the running mean of the logged count.
- I1 raises $\theta_0$ by a factor of 1.40 over NM's tables, and Section 3 reports both.
- **I2, the step-norm sum.** With $s_p(t)=\rho_p\,\varepsilon_t$, $S=\rho_p\,\varepsilon_0\sum_{t'}\eta(t')$. At each
  sketch refresh the optimizer estimates $\rho_p$ as the side's summed update norm over the last refresh window
  divided by the summed learning rate over that window.
- I2 equals NM's $S$ when $\rho_p$ is constant within a window, and it avoids reading one step's norm.
- **I3, cadence.** $\tilde\theta$ is formed at each sketch refresh and held until the next one, as $\hat R$ is. Before
  the first refresh with a completed window, $S$ is undefined and $\tilde\theta=0$, so the run is polon until then.
- **I4, the factor.** The step needs $S_Y$ with $S_YS_Y^\top=Y$, and the thin-QR route of `damped_inverse_audit.md`
  gap 3 supplies it with one $k\times k$ inverse square root per side per refresh. The project rule against `eigh`
  in optimizer paths applies, so the $k\times k$ root uses `gram_ns_inv_sqrt` rather than an eigendecomposition.

## 1. Derivation

This section reproduces NM §7's derivation of (15) from the fixed-shape final-loss model of NM §§1–4, in labelled
steps. Symbols for one eigendirection $j$ of the side's $T$, eigenvalue $\tau_j$:

| symbol | meaning |
|---|---|
| $\kappa_j$ | per-row curvature along $e_j$ |
| $y_j$ | gain of the d-side metric along $e_j$, fixed over the run (NM assumption Shape) |
| $z_j$ | relaxation number: $e^{-z_j}$ is the share of direction $j$'s initial mean loss left at the end of the run |
| $c_T$ | noise-to-curvature scale, $\kappa_j=\tau_j/c_T$ |
| $\bar\sigma$ | drift signal-to-noise ratio of the side, one number for all directions |
| $T_{\rm run}$ | run length in steps, 9000 |

**Exact (relaxation number, NM §1).** A direction under gain $y_j$ and step-norm sum $S$ relaxes by

$$z_j=2\,y_j\,\kappa_j\,S .$$

**Assumption (Fisher, own side).** For the log-loss with independent tokens, the per-step gradient covariance is
$F/N_{\rm tok}$ with $F$ the Fisher matrix, and $F=H$ for the Gauss–Newton curvature. Taking $H$ to be the side's own
diagonal block, per row of the rank-$r$ side this gives

$$\kappa_j=\frac{\tau_j}{c_T},\qquad c_T=\frac{r}{N_{\rm tok}} .$$

**Assumption (shape and norm).** The gain is a damped inverse, $y_j=a/(\tau_j+\theta)$, with the amplitude fixed by
the merged Frobenius rule's noise budget (NM (N), with noise $n_j=\tau_j$):

$$\nu\sum_j\tau_jy_j^2=1\quad\Longrightarrow\quad a(\theta)=\Bigl(\nu\sum_j\frac{\tau_j}{(\tau_j+\theta)^2}\Bigr)^{-1/2} .$$

**Consequence (the slow–stiff boundary).** Substituting the shape and the Fisher curvature into the relaxation number,

$$z_j=\frac{2aS}{c_T}\cdot\frac{\tau_j}{\tau_j+\theta}=2z_\theta\,\frac{\tau_j}{\tau_j+\theta},\qquad z_\theta:=\frac{aS}{c_T}.$$

Directions with $\tau_j\gg\theta$ all relax by about $2z_\theta$ (stiff: the gain is inverse curvature and the
relaxation saturates). Directions with $\tau_j\ll\theta$ relax by $2z_\theta\tau_j/\theta\ll z_\theta$ (slow: the gain is
flat and relaxation is proportional to curvature). The direction at $\tau_j=\theta$ relaxes by exactly $z_\theta$, so
$\theta$ is the curvature of the boundary between the two regimes.

**Assumption (Bnd, boundary matching).** Place $\theta$ where the boundary direction relaxes by a set amount $z_0$.
Setting $z_\theta=z_0$ and squaring the normalization gives NM (13):

$$\nu\sum_j\frac{\tau_j}{(\tau_j+\theta)^2}=\Bigl(\frac{S}{z_0\,c_T}\Bigr)^2 .$$

The left side falls monotonically in $\theta$, so a root $\theta>0$ exists if and only if
$\nu\sum_j1/\tau_j>(S/(z_0c_T))^2$. Matching at one direction is a heuristic, not an optimum: the unrestricted
optimum's own multiplier sits near $2.5\,\theta$ on the real spectra (`theta0_audit.md` §1).

**Assumption (p=1 spectrum).** $\tau_j=\tau_1/j$ with $\tau_1=\operatorname{tr}T/(\ln d+\gamma)$, the measured median
exponent (NM §6, Table 4), and the sum replaced by an integral. With $k_\star:=\tau_1/\theta$ and $x=j/k_\star$,

$$\begin{aligned}
\sum_j\frac{\tau_j}{(\tau_j+\theta)^2}&=\frac1\theta\sum_j\frac{x}{(1+x)^2}\approx\frac{k_\star}{\theta}\int_0^{d/k_\star}\frac{x\,dx}{(1+x)^2}=\frac{\tau_1}{\theta^2}\,\Lambda(d/k_\star)
&&\Lambda(X):=\ln(1+X)-\frac{X}{1+X}\\
\theta&=\frac{z_0\,c_T}{S}\sqrt{\frac{\nu\,\Lambda(d/k_\star)}{\ln d+\gamma}\operatorname{tr}T}
&&\text{substitute into NM (13), giving NM (14)}
\end{aligned}$$

**Result.** Setting $z_0=1$ and $\Lambda=1$ in NM (14) gives (15). On the measured spectra $\Lambda$ ranges over about
0.4–1 (NM §7), so (15) sits above the root of NM (13), by a median factor of 1.7–1.8 (NM Table 8).

**The value of $z_0$.** On the boundary direction, the unrestricted fixed-shape optimum (NM Proposition 1) has
relaxation

$$z_0=z(1;Z),\qquad Z:=\tfrac32T_{\rm run}\bar\sigma ,$$

the full minimizer of NM §6 at unit curvature ratio. The Lambert form $W_0(Z)$ of NM Corollary 3 is only its large-$Z$
limit, $\ln Z-\ln\ln Z+o(1)$, because Corollary 3 drops the drained noise price $\kappa\psi(z)$ against $\theta$. At
the boundary $\kappa=\theta$, so that step needs $\psi(z_0)\ll1$, and $\psi(1)=0.42$. NM Table 6 tabulates both:

| $\bar\sigma$ | $Z$ | $z(1;Z)$ | $W_0(Z)$, large-$Z$ limit |
|---|---|---|---|
| 1e-4 | 1.35 | 0.50 | 0.68 |
| 3e-4 | 4.05 | 1.03 | 1.21 |
| 5e-4 | 6.75 | 1.34 | 1.50 |
| 1e-2 | 135 | 3.57 | 3.62 |

- The window estimate of $\bar\sigma$ is $3$–$5\times10^{-4}$ (NM §6), where $z(1;Z)$ is 1.03–1.34. The committed
  $z_0=1$ is the e-fold relaxation and equals $z(1;Z)$ at $Z\approx3.9$.
- The drift ratio $\bar\sigma$ enters $\theta$ only through $z(1;Z)$, which grows about logarithmically for $Z\gg1$.
  Over $\bar\sigma\in[10^{-4},10^{-1}]$ it moves $\theta$ by about one decade (NM §7).
- For $Z\lesssim1$ the boundary direction is slow, $z(1;Z)\approx Z/2$, and the dependence on $\bar\sigma$ is linear
  again.

**Committed choices.** None is tuned on training outcomes.

| choice | value | source |
|---|---|---|
| spectral exponent $p$ in $\ln d+\gamma$ | 1 | median fitted exponent on this workload, $p=1.00$–1.02 (NM Table 4); a shift of 0.2 moves $\theta$ by under 20% |
| relaxation at the boundary $z_0$ | 1 | round value, equal to $z(1;Z)$ at the window estimate of $\bar\sigma$ |
| integral factor $\Lambda(d/k_\star)$ | 1 | convenience; (15) sits a median 1.7–1.8× above the root of (13) |

**Toy check (NM §7).** On NM's diagonal toy, which knows its own $c_T$, the damped inverse at the boundary $\theta$
with $z_0=1$ loses 1.1% ($c=30$) and 0.1% ($c=300$) in final loss against the exact optimum. The damped inverse at the
optimum's own multiplier loses 3.0% and 1.3% (NM Table 1). The toy has $\kappa\propto\tau$ by construction, so it
validates the matching only where L1 and proportionality hold.

## 2. Assumptions ledger

Status words: *derived*, *measured* (on this workload), *assumed* (untested), *contradicted*. Ordered by how much each
could move the outcome.

| # | premise | status | effect on $\theta_0$ or the run |
|---|---|---|---|
| L0 (Own) | the cost that sets a side's damping is its own-side curvature, not the whole-network marginal | assumed; the run tests it (P1 below) | own-side curvature near $\theta_0$ is 1.27× Fisher. The whole-network marginal is 56× the own-side curvature there, so under the marginal view $\theta_0$ falls about 50×, to about two floor increments, close to polon's own $\delta$ |
| L1 (Fisher) | per-step gradient covariance $=H/N_{\rm tok}$ per direction, so $c_T=r/N_{\rm tok}$ | measured for own-side curvature at the boundary and in trace form. Contradicted per direction for the whole-network marginal | $\theta_0\propto c_T$. Table 2 lists the measurements |
| L2 (Init) | the signal is an initial displacement, consumed as a direction relaxes | assumed; the main open link (NM §9 item 1). The 40-step windows support neither consumption nor its absence | under the persistent-signal alternative (NM Remark 5) stiff directions take no curvature contrast, so the boundary has no meaning |
| L3 (Shape) | one gain shape for the whole run, only $\varepsilon_t$ varies | assumed (NM §9 item 2) | re-optimizing over the remaining horizon gives a damping rising as $1/\varepsilon_t$ (NM Remark 4), where $\theta_0$ is constant |
| L4 (Lin) | the polar step acts as the linear gain $y$ | contradicted in size: the deployed gain is damped by 0.40–0.76 on noisy directions (`msign_det_equiv.md`, NM §9 item 4) | the relaxation number of every direction is overstated by up to that factor |
| L5 (DC) | per-step relaxation below the momentum edge, $\varepsilon_ty_j\kappa_j\ll1-\beta$ | derived for the bulk; the real top modes reach the edge early in the decay (NM §9 item 5) | the continuum forms fail on the top modes, where $\theta_0$ matters least |
| L6 (Bnd) | the damped inverse matched to the optimum at the single direction $\tau_j=\theta$ | a matching heuristic, not an optimum; within 1.1% of the exact optimum on the toy | |
| L7 ($z_0$) | $z_0=1$ | committed choice (Section 1) | $z(1;Z)\in[1.03,1.34]$ at the window estimate |
| L8 (p=1, $\Lambda=1$) | $\tau_j\propto1/j$, $\Lambda(d/k_\star)$ set to 1 | committed choices; $p$ measured in median (NM Table 4), $\Lambda\approx0.4$–1 | (15) is 1.7–1.8× the root of (13) in median, with per-side q90/q10 spread about 11 (NM Table 8) |
| L9 (NT) | noise-dominated second moment, $n_j=\tau_j$ | derived from the 95% noise share of the step (NM ledger) | |
| L10 ($N_{\rm tok}$) | loss-bearing tokens per step | measured: 23,456 per step on A0 (I1) | NM's tables use 32,768 and understate $\theta_0$ by 1.40× |
| L11 (states) | the spectra of NM Tables 7–8 stand for polon's own | assumed: they are candidate and ℓ=1 checkpoints, not polon's | Section 3 places $\theta_0$ on those spectra only; check 4 of Section 5 measures it on a polon state |
| L12 (E), constant statistics | one basis for $T$, curvature and signal; $\kappa$, $n$, SNR constant over the run | holds after about step 500 (`results/early_stats/summary.log`); the first damped refresh at step 200 is inside the transient | the rule recomputes $\tilde\theta$ at each refresh, so it tracks the 2.6× growth of the A-side $\operatorname{tr}T$ |

**L0 and P1, the gate.** P1 measured $\tau_j/\kappa_j$ over the Fisher value $r/N_{\rm tok}$ on directions with $\tau_j$
within 2× of $\theta_0$, per side, then took the median over sides (`results/theta0_gate/s4500_L5_11.log`, layers 5
and 11, 28 sides). Two curvatures were measured on the same directions:
- **Own-side** $\kappa_j=u_j^\top G_{ss}u_j$, the exact Rayleigh quotient of the side's own Gauss–Newton block. The ratio
  is 1.27 [IQR 1.11–1.32] over the 28 sides, and every module type lies at 1.17–1.29. L1 holds for own-side curvature,
  and P1 passes by the audit's criterion (within 3× of one).
- **Whole-network marginal**, cross-side terms included. The ratio is 0.024 [0.016–0.033], so the marginal curvature is
  56× [35–74] the own-side curvature on these directions.
- The marginal-to-own factor splits by module type: 74–118× on the MLP sides, 34–43× on the attention sides.

The 56× factor exceeds the audit's bound of $1/(1-\chi)=4.4$ (`theta0_audit.md` §2a), which rests on the step-weighted
cross-side share $\chi$ and therefore does not bound the per-direction share near $\theta_0$.

**Caveat on the gate's state.** A0's checkpoints were deleted, so P1 ran on polon's recipe at peak learning rate 0.19
with heavy-ball momentum, step 4500 (`ema_polon_lin0_k256_llama32_openmath_r256_b16/task_2/ckpt_step4500`), not on A0.
The second gate unit (layers 2, 8 and 14) is pending, and the 28-side numbers stand until it lands.

**Which view the run tests.** $\theta_0$ is built on own-side curvature. If the relevant cost is the whole-network
marginal, the boundary level is about 50× lower, near polon's own $\delta$, and $\theta_0$ over-flattens the metric.
The two arms of Section 4 separate the outcomes.

**Table 2.** Measured noise-to-curvature scale over the Fisher value, $(\tau_j/\kappa_j)/(r/N_{\rm tok})$, at the
loss-bearing token count. Rows from `theta0_audit.md` §2a are at cand s4500, rows marked P1 at the gate's polon state.

| measurement | curvature | directions | ratio |
|---|---|---|---|
| $c_{\rm net}$ | whole network, step-weighted trace $\operatorname{tr}(P\,\mathrm{Cov})/\operatorname{tr}(PG)$ | all | 1.22 |
| P1, own-side | own-side Rayleigh quotient | $\tau_j$ within 2× of $\theta_0$ | 1.27 |
| P1, marginal | whole-network marginal | $\tau_j$ within 2× of $\theta_0$ | 0.024 |
| per direction | whole-network marginal | $\tau_j$ within 2× of $\theta_0$ | 0.011 |
| per direction | whole-network marginal | top 16 | 0.0047 |
| per direction | whole-network marginal | indices 200–256 | 0.021 |
| per direction | whole-network marginal | bulk | 0.018 |
| $c_{\rm eff}$ (A3) | step-direction calibration against the whole-network Gauss–Newton | step | 0.018 |

What Table 2 shows:
- The Fisher identity holds in trace form and for own-side curvature at the boundary, both slightly above one, the
  direction that token correlation predicts.
- Every whole-network per-direction measurement sits one and a half to two decades below Fisher, on both states.
- Within a side, $\log\kappa_j$ against $\log\tau_j$ has median slope 1.48 (`kappa_tau_s4500_cand.log`), so even one
  $c_T$ per side is an approximation.

**L1 also decides whether a positive damping exists.** The over-budget test NM (12) scales as $c_T^2$. With the A3
calibration, full relaxation of every direction uses a few percent of the step norm, NM (12) fails on 93–95% of
sides (NM Table 5), and the fixed-shape optimum has $\theta<0$. With the Fisher value, the full law NM (11) has a
positive root on NM Table 7's subsample. The sign of the model's preferred damping therefore turns on L0 and L1.

## 3. Where θ₀ sits

**Table 1.** $\theta_0$ on the measured spectra of NM §6 (224 sides per state), median over sides. Columns:
- $/$floor: over polon's floor $\delta\max_jT_{jj}$, $\delta=10^{-4}$, with the per-side q10 and q90 in brackets;
- $/\theta_{\rm my}$: over the myopic damping (scorer rule R1, NM §6);
- $k_\star$: eigenvalues above $\theta_0$ at $d=2048$;
- $k_\star>256$: share of sides whose $\theta_0$ lies below the sketch rank $k=256$.

The NM column uses NM's $N_{\rm tok}=32768$ and reproduces NM Table 8. The I1 column uses the measured 23,456. The
scorer's $T$ sums rows, so these values are in the corrected units.

| state | $N_{\rm tok}$ | $/$floor | $/\theta_{\rm my}$ | $k_\star$ | $k_\star>256$ |
|---|---|---|---|---|---|
| cand s2000 | NM | 81 [10, 284] | 0.54 | 544 | 0.84 |
| cand s2000 | I1 | 113 [14, 397] | 0.75 | 415 | 0.78 |
| cand s4500 | NM | 86 [11, 316] | 0.39 | 512 | 0.83 |
| cand s4500 | I1 | 120 [15, 442] | 0.54 | 392 | 0.76 |
| cand s8500 | NM | 86 [11, 340] | 0.07 | 508 | 0.83 |
| cand s8500 | I1 | 120 [15, 474] | 0.10 | 382 | 0.75 |

The ℓ=1 states follow the same pattern (`/tmp/th0p/spread.py`, Provenance).

What Table 1 shows:
- **Against polon's floor.** $\theta_0$ sits about 86× the floor at NM's token count and about 120× at the measured
  one, constant over the run. Per side it spreads about 28× (q90/q10).
- **Against the myopic damping.** $\theta_0$ is 0.07–0.54× $\theta_{\rm my}$ at NM's token count, falling along the
  decay because $\theta_{\rm my}$ rises as $1/s_p$ while $\theta_0$ stays put.
- **Index.** $k_\star\approx500$ at $d=2048$ (about 390 with I1), deep in the bulk. On about four sides in five
  $\theta_0$ lies below every eigenvalue the rank-256 sketch retains, so the damping acts mainly off the sketched span.
- **Against the proposal's grid.** The earlier grid sat at 410–3700× the floor (`damped_inverse_audit.md` Table A3),
  3–40× above $\theta_0$.
- **On a polon state.** The 260-step smoke logs a median $\tilde\theta/\delta$ of 59 at its first refresh, step 200,
  with module medians 8–176 (`results/damped_smoke/raw.out`, `damped_theta` event).

**Relation to polon's own floor.** With an empty sketch ($\hat R=I$), the raw placement is exactly a raise of polon's
floor:

$$\hat T+\tilde\theta I=D+\tilde\theta I=\frac{q}{\max_jq_j}+(\delta+\tilde\theta)\qquad(\hat R=I).$$

Off the sketch span polon's metric is diagonal, so there the rule is exactly $\delta\to\delta+\tilde\theta$. On the
span it adds $\tilde\theta$ to retained eigenvalues that mostly lie above it, shifting the smallest one by under 40% at
the median side (`theta0_audit.md` §4). To first order the run is therefore polon with an effective floor
$\delta_{\rm eff}\approx1.2\times10^{-2}$ that varies per side, and a win against A0 alone would be explained equally
by any scalar $\delta$ near that value. Section 4 adds that scalar as a second arm.

**Relation to the evidence.**
- **The one measured damping lever is at the floor scale.** Removing polon's floor ($\delta=10^{-4}\to10^{-8}$, run A1)
  cost $1.03\times10^{-3}$ at step 9000, against a same-seed spread of $1.2\times10^{-4}$
  (`polon_lever_ablations.md`, Outcomes). Adding the same floor to the ℓ=1 arm (A2) changed nothing measurable, so the
  lever depends on context.
- **Nothing is measured above the floor.** No run at this cell carries a `--precond_delta` other than A0's and A1's.
  The audit's F1 run ($\delta=10^{-3}$, `damped_inverse_audit.md` §A5) was proposed and never run
  (`results/polon_ablate/run{0..3}.out`, `logs/*llama32_openmath_r256_b16`). $\theta_0$ lies two decades past the one
  measured point.
- **Neither model validates the level.** The per-step scorer ranks the candidate above polon at all eight states,
  against the training order polon < ℓ=1 < candidate, and the final-loss evaluator ranks polon's $\delta=10^{-4}$
  variant last and $\delta=10^{-8}$ first, the opposite of A1 (`damped_inverse_audit.md` Appendix B §2, from
  `pareto_fx.log` and `report_*.log`). Per-step terms do not integrate to the measured ℓ=1-versus-candidate gap
  (`docs/notes/gap_model.md`, opening result). The level of $\theta_0$ thus rests on the derivation of Section 1 and
  on L0, not on a validated model.

## 4. Experiment

**Runs.** Two runs, same seed and data order, each against the anchor A0 and against each other.

| run | change from A0's command | role |
|---|---|---|
| θ₀ | `--damped_placement raw --damped_theta_rule boundary` | the derived per-side level |
| scalar δ | `--precond_delta 1.2e-2` | the same median level as one scalar, at θ₀'s median floor ratio of 120 (Table 1, I1) |

The scalar arm separates level from structure. If both arms move together against A0, the level decides the outcome
and the per-side structure adds nothing. If they differ, the per-side structure of the rule matters. The scalar arm
needs no new code. It differs from the θ₀ arm on the sketch span, where polon scales $\delta$ by its span weights $K$
and the raw placement adds $\tilde\theta$ unscaled.

| setting | value |
|---|---|
| command | A0's resolved command (`results/polon_ablate/run0.out`, `kl-lowrank-polar-lora`) plus each run's flags |
| model, data | Llama-3.2-1B, OpenMathInstruct-2, `packed_v1.1` |
| rank, batch | $r=256$, B16 (4 × 4 accumulation), sequence length 2048 |
| schedule | peak learning rate 0.12, linear decay from step 0, no warmup |
| steps, seed, eval | 9000, 0, every 250 steps |
| sketch, floor | rank 256 refreshed every 200 steps; $\delta=10^{-4}$ in the θ₀ run |
| checkpoints | every 500 steps, last two kept |
| hardware | one Blackwell RTX PRO 6000 per run |
| anchor | A0, polon at HEAD, final eval 0.34389, reused (`polon_lever_ablations.md`, Outcomes) |

**The $c_T$ sensitivity pair is dropped.** P1 measured $c_T$ at the boundary directly, more cheaply than a training
arm at $\theta_0/40$ would. Under the marginal view that arm sits at about two floor increments, a point the scalar-δ
ladder can sample later with existing flags if the two runs point there.

**Resolution.** The only measured spread at this cell is the same-seed rerun spread $s_{\rm re}=1.2\times10^{-4}$ at
step 9000 (`polon_lever_ablations.md`), and no multi-seed spread exists. The candidate's rerun spread is 4× smaller,
so $s_{\rm re}$ is itself uncertain by that factor. With $\Delta$ the final eval loss of one run minus another
(positive is worse):

| final $\lvert\Delta\rvert$ | reading at one seed |
|---|---|
| at least $3s_{\rm re}=3.5\times10^{-4}$ | resolved at this seed |
| $s_{\rm re}$ to $3s_{\rm re}$ | unresolved: measure the paired spread once, at one more seed |
| below $s_{\rm re}$ | no difference |

This is a one-seed screen, and half of the predicted win range of Section 6 falls in the unresolved band. Mid-run
differences are not read for the decision, because every damping pair measured so far changes sign over the run
(`damped_inverse_audit.md` Appendix B Table 1).

**Cost.**
- Timing: the registry key `blackwell/Llama-3.2-1B/r256/kl-lowrank-polar-lora/ns8/k1` gives 1.606 s/step for polon
  (`timing_registry.json`). The optimizer bench adds 1.3 ms per step and 0.18 s per refresh for the raw placement
  (`results/damped_smoke/timing.out`), so the θ₀ sbatch carries `# TIMING_MEASURED: 1.608 s/step` with that source.
  The scalar arm runs at polon's rate.
- Wall clock: $9000\times1.608\,\text{s}\approx4.0$ h per run, so the `--time` floor is $1.5\times4.0=6.0$ h, inside
  the 8 h tier of `slurm_scripts/sbatch_blackwell.sh`. The two runs take one GPU each, `# TASKS_PER_GPU: 1`.
- New code: none beyond the merged rule.

## 5. Sanity checks before submission

Each check prints its own verdict line, and submission waits for all of them. Status is recorded against each.

1. **Initialization guard (CPU test, passes).** LoRA starts with $B=0$, so the A side has $q\equiv0$,
   $\operatorname{tr}T=0$ and $s_p=0$ at the first steps. The guard sets $\tilde\theta=0$ when $\max T_{jj}\le10^{-30}$
   or the window's summed update norm is zero, matching polon's `_rdinv` (`test_q_zero_guard_at_init`).
2. **Precision and extreme ratio (CPU test, passes).** $\tilde\theta/\delta$ is largest at the first damped refresh,
   where $\operatorname{tr}T_A$ is smallest. The smoke's first refresh gives a median of 59, module medians 8–176 and a
   per-side maximum of about 750. `test_raw_factor_matches_dense_inverse` runs at $\tilde\theta/\delta=10^4$, above
   that maximum, against a dense float64 reference.
3. **Dense factor and units (CPU tests, pass).** The factor satisfies $S_YS_Y^\top=(\hat T+\tilde\theta I)^{-1}$
   against a dense float64 inverse to float32 tolerance. `test_trace_units_match_the_scorer_side_moments` fixes the
   units of $\operatorname{tr}T$ against the scorer.
4. **Units preflight against the scorer on a polon state.** At the P1 checkpoint, the online $\tilde\theta$ per side is
   compared with $\theta_0$ from the scorer's spectrum on the same checkpoint, not with Table 1, so a units bug shows as
   an exact factor and L11 does not enter. The gate log already finds the scorer's trace over $r\sum_jq_j$ at a median
   0.92–0.98 (`results/theta0_gate/*.log`). Pass: per-side ratio median within 1.5× of one.
5. **Flag off ⇒ unchanged (passes).** Through step 200, before the first damped refresh, the raw arm stays within
   $4.9\times10^{-4}$ of polon at HEAD, inside the polon-versus-A0 GPU nondeterminism of $5.8\times10^{-4}$. Bitwise
   equality does not hold across runs on the GPU (`scripts/diag/damped_smoke_compare.py`).
6. **Loss slope (smoke, passes).** The 260-step smoke of A0's command (`results/damped_smoke/`) compares train loss
   point by point with polon at HEAD. The band $B=1.9\times10^{-3}$ is A0 minus A1 over steps 210–260, and the stop
   line is $10B$, a choice rather than a derivation. The table lists the largest gap after the first refresh.

| arm | max train-loss gap over steps 210–260 | in units of $B$ | gap at step 260 | eval gap at step 250 |
|---|---|---|---|---|
| raw, boundary rule | $+6.7\times10^{-3}$ | 3.6 | $+6.7\times10^{-3}$ | $+5.8\times10^{-3}$ |
| whitened, boundary rule | $+1.8\times10^{-3}$ | 1.0 | $+1.8\times10^{-3}$ | $+7.5\times10^{-4}$ |

   The whitened placement stays within noise. The raw placement passes, but its gap widens from $+1.5\times10^{-3}$ at
   step 210 to the maximum at step 260, so the θ₀ arm trails A0 early, as Section 6 predicts.
7. **The first window's $\rho_p$ (in the run).** The `damped_theta` event logs $\rho_p$ at every refresh. The first
   window's value is read against a mid-run value, and a factor above 2 is recorded beside the outcome.

## 6. Predictions

Recorded before the runs. "Final" is step 9000, and $\Delta$ is one run minus another in eval loss.

**θ₀ against A0.**

| outcome | credence |
|---|---|
| $\Delta\le-3.5\times10^{-4}$ (better, resolved) | 20% |
| $\lvert\Delta\rvert<3.5\times10^{-4}$ | 30% |
| $\Delta\ge+3.5\times10^{-4}$ (worse, resolved) | 50% |

**Scalar δ against A0.**

| outcome | credence |
|---|---|
| $\Delta\le-3.5\times10^{-4}$ | 20% |
| $\lvert\Delta\rvert<3.5\times10^{-4}$ | 30% |
| $\Delta\ge+3.5\times10^{-4}$ | 50% |

**θ₀ against scalar δ.**

| outcome | credence |
|---|---|
| θ₀ better by at least $3.5\times10^{-4}$ | 25% |
| $\lvert\Delta\rvert<3.5\times10^{-4}$ | 50% |
| θ₀ worse by at least $3.5\times10^{-4}$ | 25% |

If θ₀ beats A0, the predicted size is $2\times10^{-4}$ to $10^{-3}$, the scale of the two late-winning damping levers
in `damped_inverse_audit.md` Appendix B Table 1.

**Basis.**
- For: removing polon's floor lost $1.03\times10^{-3}$, and removing the whitened damping of the ℓ=1 arm lost
  $6.8\times10^{-4}$, so more damping won late in both pairs. P1 confirms the Fisher scale for own-side curvature.
- Against: the whole-network marginal near $\theta_0$ is 56× the own-side curvature, which puts the boundary near
  polon's own $\delta$. $\theta_0$ is two decades past the only measured point on the floor axis, and adding polon's
  floor to ℓ=1 changed nothing measurable.
- The raw smoke trails polon by $6.7\times10^{-3}$ at step 260 with the gap widening. In all three earlier damping
  pairs the less damped run led early, so the early gap does not decide the final sign.
- Structure against level: the per-side spread is 28× (q90/q10), but the run-to-run evidence for any per-side effect is
  nil, so the even split around "no difference" is the prior.

**Against the bar.** The project's bar for a primary variant is more than 50% credence of beating the current best.
Neither run is near it. The pair is a test of which curvature sets the damping level and of whether per-side structure
adds to a scalar floor, not a primary variant.

**Falsifiers.**
- **θ₀ and scalar δ both worse than A0 by at least $3.5\times10^{-4}$:** a level near $10^{-2}$ over-flattens polon's
  metric. This is the outcome L0's marginal view predicts, with L2–L4 as rival explanations, and it closes the
  own-side boundary level for polon.
- **θ₀ and scalar δ both better than A0 by at least $3.5\times10^{-4}$:** a level near $10^{-2}$ pays at the end, as the
  own-side view predicts. The marginal view, which places the boundary near $\delta$, fails as a guide to the level.
- **θ₀ better than scalar δ by at least $3.5\times10^{-4}$:** the per-side structure of the rule adds to the level.
- **θ₀ worse than scalar δ by at least $3.5\times10^{-4}$:** the per-side spread of $\tilde\theta$ costs loss against a
  uniform floor, so the derived per-side variation is wrong in direction or size.
- **θ₀ ahead of A0 by at least $10^{-3}$ at step 4500 (early-lead pattern only):** the pattern of less damped runs
  leading early fails at this damping scale. This row does not enter the final reading.
- **Check 4 off by more than 1.5×:** the online units differ from the scorer's. Fix them before submitting.

## Provenance

- Rule, derivation, Tables 6–8, ledger: `docs/notes/nonmyopic_metric.md` §§1, 4, 6, 7, 9, and
  `results/nonmyopic/{boundary,mf,rot}.log`. Audit: `docs/plans/theta0_audit.md`.
- Implementation: `damping_theta` and the `damped_placement` state of `LowRankCurvatureWhitenLoRA` in
  `lora_playground/optim.py`; tests in `tests/test_damped_inverse.py`.
- Raw placement and factor: `docs/plans/damped_inverse_proposal.md` §7a; `docs/plans/damped_inverse_audit.md` gap 3,
  §A4 risks, §A5, Appendix B §2 and Table 1.
- P1 gate: `results/theta0_gate/p1_gate.py`, unit 2 in `s4500_L5_11.{log,json}` (layers 5 and 11), unit 1 in
  `s4500_L2_8_14.log` (layers 2, 8 and 14, pending). Checkpoint
  `/mnt/ceph/users/nghosh/lora_ckpt/ema_polon_lin0_k256_llama32_openmath_r256_b16/task_2/ckpt_step4500`.
- Table 2 cand s4500 rows: `theta0_audit.md` §2a, from `c_reconcile.log`, `kappa_tau_s4500_cand.log` and
  `kappa_tau_s4500_cand_perdir.pt`.
- Smoke and timing: `results/damped_smoke/{polon,raw,whitened,timing}.out` at commit
  `645d5273`, read with `python scripts/diag/damped_smoke_compare.py --ref results/damped_smoke/polon.out --arm
  raw=results/damped_smoke/raw.out --arm whitened=results/damped_smoke/whitened.out --a0
  results/polon_ablate/run0.out --a1 results/polon_ablate/run1.out`; bench `scripts/bench/damped_step_time.py`.
- Anchor, A1, A2, spread: `docs/plans/polon_lever_ablations.md` Outcomes; `results/polon_ablate/run{0..3}.out`.
- Gap model: `docs/notes/gap_model.md`.
- Token count: `count_tokens` in `lora_playground/training_kernel.py`; A0's final `tokens` 211,100,842 over 9000
  steps in `results/polon_ablate/run0.out`.
- Table 1: scratch script `/tmp/th0p/spread.py` (outside the repo, conda env `ffcv-pl`, CPU, seconds), run from
  `results/nonmyopic/` on `rot_cache.npz` and `diagmax_cache.npz`. It repeats `mf.py`'s `theta_0` per side at
  $N_{\rm tok}\in\{32768,23456\}$ and adds the per-side q10/q90 of the floor ratio and the share with $k_\star>256$.
- Timing: `timing_registry.json`, key `blackwell/Llama-3.2-1B/r256/kl-lowrank-polar-lora/ns8/k1`.
