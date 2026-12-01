# Damped-inverse d-side metric: default damping rule and its test sweep

## The rule and its default

Per LoRA side, the d-side metric of polon's step is the damped inverse of the sketched second moment, with the
damping placed at a fixed spectral position:

$$Y=(\hat T+\theta I)^{-1},\qquad \theta_{\rm side}=G\,\frac{\operatorname{tr}T_{\rm side}}{\sqrt d},\qquad G=0.15 .$$

The rule reads only the side's trace and width, both available in the optimizer's own state.
- **Origin.** On a spectrum $\tau_j\propto1/j$ the damping that leaves half of $\operatorname{tr}T$ above it is
  $\theta=C(d)\operatorname{tr}T/\sqrt d$ with $C(d)=e^{\gamma/2}/(\ln d+\gamma)$ (Section 3b). The default $G=0.15$ is
  $C(d)$ at $d\approx4100$, between the factor's values at the model's three widths (Table 1).
- **Status.** The rule is an ansatz for the amplitude of the derived damping, not a simplification of it (Section 3c,
  assumptions A11 and A13).
- **Advantages.** $\theta$ scales with the loss as $\tau$ does, so the shape of $Y$ is invariant to a loss multiplier
  with no unmeasured constant, and under the $1/j$ spectrum every side's damping sits at the same trace position.
- **What it gives up.** The derived damping scales as $1/\bar\varepsilon$, the inverse of the peak learning rate at
  fixed drift. The rule has no learning-rate dependence, which amounts to assuming the drift signal-to-noise ratio
  grows in proportion to $\bar\varepsilon$ (assumption A13). Transfer across learning rates is untested.

**What the document establishes.**
- The damped-inverse form follows from the slow limit of the fixed-shape final-loss optimum, under assumptions listed
  with their status (Sections 2, 3a).
- The spectral position $f=\tfrac12$ is a choice, not a derivation. Neither model that would fix the level passes its
  validation on this workload, so the level rests on the choice and on training ablations (Section 5).
- On the measured spectra the default places $\theta$ near the intended position in median, but the position depends
  strongly on width, because the spectra are not exactly $1/j$ (Section 4).
- $\theta$ at the default is over a thousand times polon's own floor and several times the myopic damping mid-run.
  Every arm of the sweep is a large move from polon, and no arm has credence above one half of beating it
  (Section 9).

## 1. Definitions

Fix one LoRA side (one factor of one pair) and its d side, of width $d\in\{512,2048,8192\}$ on Llama-3.2-1B.

| symbol | meaning |
|---|---|
| $T$ | the side's d-side gradient second moment, $d\times d$, with eigenvalues $\tau_1\ge\tau_2\ge\dots$ |
| $q$ | polon's running diagonal of $T$ (EMA, $\beta_2=0.99$), so $\operatorname{tr}T=\sum_jq_j$ |
| $D_t$ | polon's damped diagonal $q_t/\max q_t+\delta$, with floor $\delta=10^{-4}$ (`optim.py`, `_rdinv` variant A) |
| $\hat R$ | polon's whitened sketch $I+U(K-I)U^\top$, with $U$ a $d\times k$ orthonormal basis, $K$ diagonal, $k=256$, refreshed every 200 steps |
| $\hat T_t$ | polon's metric in its own units, $\hat T_t:=D_t^{1/2}\hat RD_t^{1/2}$, with which polon steps as $Y=\hat T_t^{-1}$ |
| $m$ | the side's Nesterov momentum |
| $Y$ | the d-side metric, entering the step $F=\operatorname{msign}(mY^{1/2})Y^{1/2}$ before the merged Frobenius scale of the pair |
| $\varepsilon_t$, $\bar\varepsilon$ | learning rate at step $t$, and $\sum_t\varepsilon_t^2/\sum_t\varepsilon_t$ over the schedule ($\tfrac23$ of the peak for a linear decay) |
| $\nu$ | noise factor of the EMA-Nesterov filter, 0.0706 at $\beta=0.9$ |
| $\kappa_j$, $n_j$, $\mathrm{SNR}_j$ | curvature, per-step gradient noise variance and initial signal-to-noise ratio along eigendirection $j$ |
| $\bar\sigma$ | the drift signal-to-noise ratio, $\mathrm{SNR}_j$ when it is one number for the side |
| $c_T$ | noise-to-curvature scale, $n_j=c_T\kappa_j$ under A3 |
| $\theta$ | the damping, in the units of $T$ |
| $f$ | trace position of $\theta$, $f:=\sum_{\tau_j>\theta}\tau_j/\operatorname{tr}T$ |
| $k_\star$ | number of eigenvalues of $T$ above $\theta$ |
| $\theta_{\rm my}$ | the myopic damping of the one-step objective, rule R1p of the scorer (`damped_inverse_case.md` §1) |
| $s_{\rm re}$ | same-seed rerun spread of the final eval loss, $1.2\times10^{-4}$ (`polon_lever_ablations.md` Outcomes) |

The overall scale of $Y$ does not reach the step, because the merged Frobenius rule fixes the step norm. Only the
shape of $Y$ matters, so only $\theta$ relative to the spectrum of $\hat T$ matters.

## 2. Assumptions

Status words: *derived* (follows from stated premises), *measured* (a measurement on this workload supports it),
*assumed* (untested), *contradicted* (a measurement on this workload disagrees). "NM" is
`docs/notes/nonmyopic_metric.md`, "TV" is `docs/notes/nonmyopic_timevarying.md`, "OM" is `docs/notes/optimal_metric.md`
and "PSF" is `docs/notes/polar_step_flow.md`.

| # | premise | status | source |
|---|---|---|---|
| A1 | one basis diagonalizes $T$, curvature and signal of a side | assumed | NM ledger (E) |
| A2 | a side's final loss depends on its own curvature only | assumed; about 90% of the second-order cost is cross-layer | NM ledger (Own), OM §9 |
| A3 | curvature proportional to the second moment, $\kappa_j=\tau_j/c_T$ | measured per side on the column side; within a side $\kappa_j\propto\tau_j^{1.48}$ in median, so exponent one is contradicted | NM §6 (A3), `damped_inverse_case.md` Table A |
| A4 | the polar step acts as the linear gain $y$ | contradicted: the polar map damps high-noise gains by 0.40–0.76 | NM ledger (Lin), `msign_det_equiv.md` |
| A5 | one gain shape is held over the whole schedule | assumed; Section 3d bounds what dropping it buys on a toy | NM ledger (Shape), TV §5 |
| A6 | the signal is an initial displacement consumed as the direction relaxes | assumed; the persistent-signal alternative gives different stiff gains | NM ledger (Init), NM Remark 5 |
| A7 | slow regime, every direction relaxes little over the run ($z_j\ll1$) | assumed; under polon's gains every per-side $z<0.1$ at steps 2000 and 4500 | NM Corollary 2, PSF §5h item 20 |
| A8 | one signal-to-noise ratio for every direction of a side | contradicted on the top whole-network modes, not resolvable per side | `damped_inverse_case.md` ledger |
| A9 | noise-dominated second moment, $n_j=\tau_j$ | derived from the 95% noise share of the step | NM ledger (N) |
| A10 | power-law spectrum $\tau_j=\tau_1/j$ ($p=1$), sum replaced by an integral | measured in median (fitted $p$ is 1.00–1.02 at every state); per side the spread of $p$ moves $f$ strongly (Section 4) | NM §6 Table 4 |
| A11 | across sides, the derived amplitude $\bar\sigma c_T/\bar\varepsilon$ tracks $\sqrt{\operatorname{tr}T/d}$, the square root of the mean eigenvalue (Section 3c) | assumed, untested in training; falsified if the per-side derived $\theta$ scatters around the rule as much as around no rule. Against it within the myopic model: per-side q90/q10 of $\theta_{\rm my}$ over the rule is 16–22, against 4.4–6.0 for $\sqrt{\operatorname{tr}T}$ | Section 3c; `damped_inverse_audit.md` Table 2 |
| A12 | curvature fixed in time | contradicted in scale only: $H(t)\approx s(t)H_0$ with little rotation | PSF §5h item 16, Section 3e |
| A13 | the drift signal-to-noise ratio grows in proportion to $\bar\varepsilon$ across peak learning rates, $\bar\sigma\propto\bar\varepsilon$ | assumed, untested; falsified if the derived $\theta$ at two peak learning rates scales as $1/\bar\varepsilon$ | Section 3c; `results/theta_realcheck/` Part 2 (running) |

## 3. Derivation

### 3a. The form

The fixed-shape final-loss optimum under (N), the per-step noise budget $\sum_j\nu n_jy_j^2=1$ set by the merged
Frobenius rule, satisfies NM (2). Its slow limit is NM (3):

$$\begin{aligned}
y_j&=\frac{S}{c_1}\,\frac{\mathrm{SNR}_j}{\kappa_j+\theta_\kappa},\quad S:=\sum_t\varepsilon_t,\ c_1:=\sum_t\varepsilon_t^2
&&\text{A1, A2, A4–A7; NM Corollary 2}\\
&=\frac{S}{c_1}\,\mathrm{SNR}_j\,\frac{c_T}{\tau_j+c_T\theta_\kappa}
&&\text{A3}\\
&\propto\frac{1}{\tau_j+\theta},\qquad\theta:=c_T\,\theta_\kappa
&&\text{A8; only the shape reaches the step}
\end{aligned}$$

Here $\theta_\kappa=2\mu\nu/c_1$ is the damping in curvature units, with $\mu$ the multiplier of (N). In matrix form
the last line is $Y\propto(T+\theta I)^{-1}$, and the deployed rule replaces $T$ by polon's sketch $\hat T$.

### 3b. The level on a $p=1$ spectrum

The level follows from (N). For a damped inverse $y_j=a/(\tau_j+\theta)$ on $\tau_j=\tau_1/j$, NM Proposition 6 and its
$p=1$ case NM (10) give, with $H_k:=\sum_{j\le k}1/j$ and $\Lambda(X):=\ln(1+X)-X/(1+X)$:

$$\begin{aligned}
1&=\nu a^2\sum_j\frac{\tau_j}{(\tau_j+\theta)^2}
=\frac{\nu a^2\tau_1}{\theta^2}\,\Lambda(d/k_\star),\qquad\theta=\tau_1/k_\star
&&\text{(N), A9, A10}\\
\theta&=a\sqrt{\frac{\nu\,\Lambda(d/k_\star)}{\ln d+\gamma}}\,\sqrt{\operatorname{tr}T}
&&\tau_1=\operatorname{tr}T/H_d,\ H_d\approx\ln d+\gamma\\
a&=\frac{\bar\sigma\,c_T}{\bar\varepsilon}
&&\text{slow-law amplitude, NM §6, }\mathrm{SNR}_j=\bar\sigma
\end{aligned}$$

with $\gamma$ the Euler constant. The derived damping is therefore

$$\theta_{\rm der}=\bar\sigma\sqrt{\frac{\Lambda(d/k_\star)}{\ln d+\gamma}}\;\frac{c_T\sqrt{\nu\operatorname{tr}T}}{\bar\varepsilon}.\tag{1}$$

At fixed drift signal-to-noise ratio $\bar\sigma$, (1) scales as $1/\bar\varepsilon$, the inverse of the peak learning
rate. Its level needs $\bar\sigma$, which is not measured per side: the pooled signal the scorer measures is mostly the
restoring gradient of the floor (`damped_inverse_case.md` §3, floor finding).

### 3c. From the amplitude to the spectral position

The rule replaces the unknown amplitude by the position of $\theta$ in the spectrum. Under A10 the trace position
and $k_\star$ are tied by the harmonic sums:

$$\begin{aligned}
f&=\frac{H_{k_\star}}{H_d}\approx\frac{\ln k_\star+\gamma}{\ln d+\gamma}
&&\text{A10, NM (9)}\\
k_\star&=e^{-\gamma}\bigl(e^\gamma d\bigr)^{f}
&&\text{solve for }k_\star\\
\theta&=\frac{\tau_1}{k_\star}=\frac{e^\gamma\operatorname{tr}T}{(\ln d+\gamma)\,(e^\gamma d)^{f}}
&&\tau_1=\operatorname{tr}T/(\ln d+\gamma)\\
\theta\big|_{f=1/2}&=C(d)\,\frac{\operatorname{tr}T}{\sqrt d},\qquad C(d):=\frac{e^{\gamma/2}}{\ln d+\gamma}
&&f=\tfrac12
\end{aligned}$$

The approximation $H_k\approx\ln k+\gamma$ has relative error about $1/(2k)$, at most 3% at the values of $k_\star$
in Table 1.

**Table 1.** The exact factor and the trace position that the default $G=0.15$ gives on a $1/j$ spectrum,
$f=\tfrac12+\ln(C(d)/G)/\ln(e^\gamma d)$.

| $d$ | $\ln d+\gamma$ | $C(d)$ | $k_\star$ at $f=\tfrac12$ | $f$ at $G=0.15$ |
|---|---|---|---|---|
| 512 | 6.82 | 0.20 | 17 | 0.54 |
| 2048 | 8.20 | 0.16 | 34 | 0.51 |
| 8192 | 9.59 | 0.14 | 68 | 0.49 |

Folding $C(d)$ into one $G$ therefore moves the trace position by at most 0.04 on a $1/j$ spectrum.

**Status: an ansatz, not a simplification of (1).** The rule does not approximate the derived damping. It fixes
$\theta$ at trace position $f=\tfrac12$ instead, which is the same as choosing the amplitude of Section 3b. Equating
the rule at $G=C(d)$ with the second line of the Section 3b display:

$$C(d)\,\frac{\operatorname{tr}T}{\sqrt d}=a\sqrt{\frac{\nu\Lambda(d/k_\star)}{\ln d+\gamma}}\sqrt{\operatorname{tr}T}\quad\Longleftrightarrow\quad a=\frac{e^{\gamma/2}}{\sqrt{\nu\Lambda(d/k_\star)}\sqrt{\ln d+\gamma}}\sqrt{\frac{\operatorname{tr}T}{d}} .$$

The rule therefore sets the amplitude $a=\bar\sigma c_T/\bar\varepsilon$ in proportion to $\sqrt{\operatorname{tr}T/d}$, the
square root of the mean eigenvalue. That bundles two untested claims, both in the ledger:
- **A11, across sides:** $\bar\sigma c_T/\bar\varepsilon$ tracks $\sqrt{\operatorname{tr}T/d}$. The per-side derived
  damping bears on it: within the myopic model, the rule leaves a per-side scatter several times that of
  $\sqrt{\operatorname{tr}T}$ scaling (`damped_inverse_audit.md` Table 2).
- **A13, across learning rates:** at fixed $\operatorname{tr}T$ and $c_T$, a learning-rate-independent $\theta$ needs
  $\bar\sigma\propto\bar\varepsilon$. The cross-learning-rate check of `results/theta_realcheck/` Part 2 tests it.

**Loss-scale invariance (derived).** Rescaling the loss by $\lambda$ maps every $\tau_j$ and $\operatorname{tr}T$ to
$\lambda^2$ times itself, so $\theta\to\lambda^2\theta$ and $\hat T+\theta I\to\lambda^2(\hat T+\theta I)$. The shape of
$Y$ is unchanged, and no constant has to carry the loss units. The derived amplitude (1) is invariant too, but only
through $c_T$, which the run does not measure per side.

### 3d. Time dependence

Two optima answer the question of how $\theta$ should move along the decay.
- **Fixed shape (A5).** The damping is a schedule constant, finite as $\varepsilon_t\to0$ (NM Remark 4).
- **Time-varying shape.** The optimum has $\theta(t)\approx\varepsilon_*(t)/\varepsilon(t)$ with $\varepsilon_*$
  nondecreasing, so $\theta$ rises along the decay and diverges at its end (TV Proposition 3). In the slow limit this
  is the myopic rule at the current $\varepsilon$ (TV Corollary 4).

On the toy quadratic of TV §4, the best fixed shape loses 0.16% of final loss (reference configuration) to the
time-varying optimum, and at most 0.23% over the noise-dominated configurations, while every estimated time-varying
rule tested loses more (TV Table 3). The rule therefore holds the spectral position fixed. The toy is built under A3
and A6, and its check on the measured spectra is running (`results/theta_realcheck/`, not yet on disk).

On these runs the rule's $\theta$ is nearly constant in time, because $\operatorname{tr}T$ is flat over the decay
(`damped_inverse_case.md` Table G) and the median trace position at fixed $G$ moves by at most 0.01 between states
(Table 3).

### 3e. Curvature sharpening (labelled approximation)

The curvature is not frozen. The merged-weight Hessian keeps its eigenbasis and relative spectrum while its scale
$s(t)$ grows (PSF §5h item 16 and §2, entry A9). $s(t)$ is measured, not predicted: no model of its cause exists.

**Approximation (S).** $H(t)=s(t)H_0$. Under (S) a direction relaxes on the effective schedule $\varepsilon_ts(t)$, so
in (1) the schedule sums become $S\to\sum_t\varepsilon_ts_t$ and $c_1\to\sum_t\varepsilon_t^2s_t$, and

$$\bar\varepsilon\;\to\;\bar\varepsilon_s:=\frac{\sum_t\varepsilon_t^2s_t}{\sum_t\varepsilon_ts_t}.$$

**Table 2a.** Measured $s(t)$, the scale of the top-7 curvature eigenvalues relative to step 2000
(`results/sharpen_decay/measure/summary.json`, `table5`, with steps 500 and 1000 from the $\lambda_1$ ratio of `table1`).

| step | 500 | 1000 | 2000 | 3000 | 4500 | 6000 | 7500 |
|---|---|---|---|---|---|---|---|
| candidate | 0.76 | 0.88 | 1 | 1.10 | 1.18 | 1.25 | 1.27 |
| $\ell=1$ | 0.77 | 0.94 | 1 | 1.06 | 1.09 | 1.20 | not measured |

**Table 2b.** Effect on the derived damping over the 9000-step linear decay, $s$ interpolated linearly and held flat
outside the measured steps (snippet in Provenance).

| arm | $\bar\varepsilon_s/\bar\varepsilon$ | largest $s(t)$ over its $\varepsilon$-weighted mean |
|---|---|---|
| candidate | 0.95 | 1.22 |
| $\ell=1$ | 0.96 | 1.18 |

The schedule constant moves by 5%, and the curvature at any state differs from its schedule average by at most about
30%. Both sit inside the factor-of-two accuracy asked of the level. The spectral rule does not read the curvature, so
(S) changes only how the rule's level compares with (1).

## 4. Placement on the measured spectra

The default comes from Table 1, not from a fit. This section checks where it lands on the measured spectra
(`/tmp/dip/levels.py` and `/tmp/dip/spec.py`, listed in Provenance).

**Inputs.** The scorer's fixed-input units at steps 2000, 4500, 7500 and 8500 of the candidate and $\ell=1$ runs, at
peak learning rate 0.12 (`fx_s{2000,4500,7500,8500}_{cand,l1}.pt` in the metric-score worktree). Each carries all 224
sides with the full raw spectrum, the trace and $d$. The residual trace beyond the stored eigenvalues is appended as
one bulk entry, the convention of `theta_knobs.py`.

**Table 3.** Placement of $\theta$ at each arm's $G$, candidate state s4500. Columns:
- $k_\star$ and $f$: medians over sides;
- $f$ by width: medians over the 32, 144 and 48 sides of width 512, 2048 and 8192;
- $\theta/\theta_{\rm my}$: median over sides, at s4500 and at s8500;
- $\theta/\delta\max q$: median over sides of $\theta$ over polon's floor in raw units;
- share above sketch: share of sides with $k_\star>256$, where $\theta$ falls below the sketched span.

| $G$ | $k_\star$ | $f$ | $f$ at $d=512/2048/8192$ | $\theta/\theta_{\rm my}$, s4500 | $\theta/\theta_{\rm my}$, s8500 | $\theta/\delta\max q$ | share above sketch |
|---|---|---|---|---|---|---|---|
| 0.05 | 128 | 0.71 | not computed | 3.1 | 0.48 | 410 | 0.13 |
| 0.15 | 36 | 0.55 | 0.66 / 0.58 / 0.37 | 9.3 | 1.4 | 1200 | 0 |
| 0.45 | 9 | 0.38 | not computed | 28 | 4.3 | 3700 | 0 |

Over the eight states the median $f$ at $G=0.15$ is 0.54 or 0.55, and the other columns of Table 3 move as $\theta_{\rm my}$
does (`levels.log`).

**Table 4.** The $G$ that places $\theta$ exactly at $f=\tfrac12$ on each side, $G_{1/2}:=\theta_{1/2}\sqrt d/\operatorname{tr}T$
with $\theta_{1/2}$ the eigenvalue where the cumulative trace share reaches one half. Medians over sides, candidate
s4500 (`spec.log`, the other states within 10%), against $C(d)$ of Table 1.

| width | all | 512 | 2048 | 8192 |
|---|---|---|---|---|
| measured $G_{1/2}$ | 0.21 | 0.55 | 0.26 | 0.071 |
| $C(d)$, $1/j$ spectrum | | 0.20 | 0.16 | 0.14 |

- In median over all sides the default sits slightly above $f=\tfrac12$. The measured $G_{1/2}$ pooled over the eight
  states is 0.20, so the default damps about 1.4 times more than the exact median target.
- The measured spectra are not $1/j$ per side. Narrow sides have more trace in the head and wide sides less, so at one
  $G$ the rule damps narrow sides less and wide sides more in trace position than A10 predicts. The per-side $G_{1/2}$
  spreads by a factor of about 50 (q90/q10, `spec.log`).
- The advantage claimed in the opening section, one spectral position on every side, holds under A10 and not on the
  measured spectra.

## 5. Evidence for and against

### 5a. For the form

- The form is the slow limit of the fixed-shape optimum (Section 3a). On the toy of NM §5 the damped inverse with
  the derived damping is the best closed-form rule under uniform signal-to-noise ratio, and the undamped inverse loses
  more in every configuration (NM Table 1).
- The rule's scaling with $\operatorname{tr}T$ follows from the norm constraint on a $1/j$ spectrum (Section 3c), and
  the measured spectra have $p\approx1$ in median at every width (NM Table 4).

### 5b. For the level: why $f=\tfrac12$

- **The derived trace position falls along the decay.** At $\theta_{\rm my}$ the median $f$ is 0.84 at step 4500 and 0.56
  at step 8500 (`damped_inverse_case.md` Table F). The choice takes the late value, where the reversal pattern below
  puts the decision on the final loss.
- **More damping wins at the end in two of three training pairs.** Removing polon's floor (run A1) costs
  $1.03\times10^{-3}$ at step 9000 after leading at step 2000 (`polon_lever_ablations.md` Outcomes,
  `damped_inverse_audit.md` Table 1). The candidate, with less whitened damping than $\ell=1$, leads early and
  finishes $6.8\times10^{-4}$ behind.
- The third pair, polon's floor added to $\ell=1$ (A2), moves the final loss by less than $s_{\rm re}$.

### 5c. Against

- **The per-step model fails its ordering gate.** Under the polar step with a fixed input, the scorer gives the
  candidate more progress and less noise cost than polon-like at all 8 scored states, so it ranks the candidate first
  under every weighting, while training finishes polon < $\ell=1$ < candidate
  (`.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full/pareto_fx.log`, `GATE` lines).
- **The final-loss evaluator fails too.** Its noise-only order puts polon ($\delta=10^{-4}$) last and its
  $\delta=10^{-8}$ variant first at every scored state under A3, the opposite of A1. With the measured signal the
  training order holds only at drift ratios $\bar\sigma\gtrsim1$, where the predicted gap is many times the measured one
  (`results/finalloss_eval/logs/report_a3.log`, `analyze_a3.log`).
- **The non-myopic level is negative.** Under A3 with the window drift estimate, the fixed-shape optimum is over
  budget, so its damping is negative, on 92–95% of sides at every state (NM §6 Table 5).
- **Theory points to less damping than the default.** NM Remark 4 places the best fixed damping at the myopic damping
  evaluated at $\bar\varepsilon$, a learning-rate fraction of $\tfrac23$, between steps 2000 and 4500, where
  $f\approx0.85$. The time-varying toy finds the myopic level about five times too high (TV Table 1). Both put
  $\theta$ below $\theta_{\rm my}$, and the default sits 9.3 times above it at step 4500 (Table 3).
- **A fixed trace position fits the myopic damping worse than no rule.** Per side, a $1/j$ trace-position rule leaves
  a q90/q10 scatter of $\theta_{\rm my}$ of 16–22, against 13–16 for $\theta_{\rm my}$ itself and 4.4–6.0 for
  $\sqrt{\operatorname{tr}T}$ scaling (`damped_inverse_audit.md` Table 2). $\theta_{\rm my}$ is not a validated target,
  so this counts against the rule only as far as the myopic model holds.
- **The ablation evidence lives three decades lower.** $\delta\max q$ is the scale A1 moved, and $\theta$ at the default
  is about 1200 times that floor (Table 3). A1 says nothing about the slope of the final loss near the default.
- **The raw form flattens most of the spectrum.** At the default only about 36 eigendirections per side lie above
  $\theta$ (Table 3), so the rest get a nearly flat gain $1/\theta$. Metrics of the $T^{-1}$ type beat the identity
  d-side metric (PSF §1b, ordering 1).
- **Exponent.** On the sketched span $\kappa_j\propto\tau_j^{1.48}$ in median (A3), so the slow-limit optimum is
  $y_j\propto\tau_j^{-1.48}$, not the form's exponent one.

**Conclusion.** The damped-inverse form is derived. The level is not derived from a validated model. The default
rests on the choice of $f=\tfrac12$, on the $1/j$ spectrum and on the ablation evidence, and the sweep exists to test
it.

### 5d. Rejected alternative: the derived amplitude form

The form (1), shipped as $\theta=G'\sqrt{\nu\operatorname{tr}T}/(N_{\rm tok}\bar\varepsilon)$ with $c_T$ represented by
$1/N_{\rm tok}$ (supervised tokens per step) and $G'$ absorbing $\bar\sigma$ and the log factor, was considered and
rejected.
- **What it would keep.** The $1/\bar\varepsilon$ dependence of (1), so a default that transfers across peak learning
  rates if $\bar\sigma$ is fixed. Its $\sqrt{\operatorname{tr}T}$ scaling also fits $\theta_{\rm my}$ about four times
  better than a $\operatorname{tr}T/d$ form (`damped_inverse_case.md` Table H, residual 6.0 against 22.0).
- **Why it was rejected.**
  - Its constant $G'$ carries $\bar\sigma$, which no measurement on this workload fixes, so its default would be a
    calibration ($G'\approx0.36$ at the same median target, `g0_shipped.log`) with no derived content beyond the rule.
  - Its loss-scale invariance runs through $c_T$. Replacing $c_T$ by $1/N_{\rm tok}$ makes $\theta$ scale as $\lambda$
    under a loss multiplier $\lambda$, not $\lambda^2$, so it holds only for the per-token mean cross-entropy.
  - It needs two more inputs ($N_{\rm tok}$ and the schedule), and its per-side trace positions scatter more than the
    spectral rule's (q90/q10 of the per-side constant about 75 against about 50).
- Which of the two learning-rate dependences is right is the open question A13. The cross-learning-rate check of
  `results/theta_realcheck/` Part 2 decides it.

## 6. Open issues

- **Learning-rate transfer (A13).** The rule has no learning-rate dependence, while (1) predicts
  $\theta\propto1/\bar\varepsilon$ at fixed $\bar\sigma$. At the sweep's single peak learning rate $G$ absorbs the
  difference, so the sweep cannot test it. `results/theta_realcheck/` Part 2 (running) tests it.
- **The fixed-shape premise on real spectra.** The 0.2% bound of Section 3d is from a toy under A3. Its real-spectrum
  check is running in the same directory.
- **Width dependence.** At one $G$ the measured trace position falls with width (Table 3). Keeping the exact $C(d)$
  instead of one $G$ would correct in the right direction but far too little: the measured $G_{1/2}$ falls about
  eightfold from width 512 to 8192, $C(d)$ by under 1.5-fold (Table 4). The deviation comes from the spectra, not
  from folding $C(d)$.

## 7. The sweep

### 7a. Implementation

Both placements keep polon's $\delta$, its refresh period and every other flag (`damped_inverse_audit.md` risk R3).
The rule's ratio $\theta/\operatorname{tr}T$ is dimensionless, so $\theta$ in the units of $\hat T$ is

$$\tilde\theta:=\frac{G}{\sqrt d}\,\frac{\sum_jq_{r,j}}{\max_jq_{r,j}},$$

formed at each refresh $r$ from polon's own diagonal and held until the next one, as $\hat R$ is. The trace is
$\sum_jq_j$, the exact trace of the EMA second moment, not $\operatorname{tr}\hat T$, whose diagonal exceeds $q$ on
the sketched span (`optim.py`, comment above `DENSE_STATE`).

**Raw placement.** The metric is $Y^{-1}=D_t^{1/2}\bigl(\hat R+\tilde\theta D_r^{-1}\bigr)D_t^{1/2}=\hat T_t+\tilde\theta\,D_tD_r^{-1}$,
which equals $\hat T_t+\tilde\theta I$ at each refresh. A factor $S$ with $SS^\top=Y$ comes from the thin-QR route of
`damped_inverse_audit.md` gap 3:

$$\begin{aligned}
\Lambda&:=I+\tilde\theta D_r^{-1},\quad V:=\Lambda^{-1/2}U,\quad W:=K-I
&&\hat R+\tilde\theta D_r^{-1}=\Lambda+UWU^\top\\
V&=QR_V,\qquad R_VWR_V^\top=E\Sigma E^\top
&&\text{thin QR, then a }k\times k\text{ eigendecomposition, once per refresh}\\
S&=D_t^{-1/2}\Lambda^{-1/2}\Bigl(I+QE\bigl((I+\Sigma)^{-1/2}-I\bigr)E^\top Q^\top\Bigr)
&&\Lambda+UWU^\top=\Lambda^{1/2}(I+VWV^\top)\Lambda^{1/2}
\end{aligned}$$

At $\tilde\theta=0$ the factor reduces to polon's own, $S=D_t^{-1/2}\hat R^{-1/2}$.

**Whitened placement.** The metric is $Y^{-1}=D_t^{1/2}(\hat R+\theta'I)D_t^{1/2}=\hat T_t+\theta'D_t$, implemented by
the map $K_i\to(K_i+\theta')/(1+\theta')$ on polon's span weights. The scalar $1/(1+\theta')$ drops out under the
merged Frobenius rule.

**Conversion between placements.** The whitened damping is fixed by equal trace of the two damping matrices:

$$\operatorname{tr}(\theta'D_r)=\operatorname{tr}(\tilde\theta I)\quad\Longleftrightarrow\quad\theta'=\frac{\tilde\theta\,d}{\operatorname{tr}D_r}\approx G\sqrt d .$$

The approximation drops $d\delta$ against $\sum_jq_j/\max q$ in $\operatorname{tr}D_r$. Under the spectral rule the
whitened damping depends only on $G$ and $d$. The arithmetic convention $\tilde\theta\operatorname{mean}(1/D)$ is
dropped, because at the same $G$ it adds more total damping, by the factor $\operatorname{mean}(D)\operatorname{mean}(1/D)\ge1$
(median 2.2, `results/polar_score_audit/audit.md` finding 4).

**Table 5.** The whitened damping at each arm's $G$. Contrast is the median over the sides of candidate state s4500 of
$(K+\theta')/(1+\theta')$, with each side's median polon weight $K$ (`spec.log`, all eight states within 0.02).
Polon's median contrast is 2.63.

| $G$ | $\theta'$ at $d=512/2048/8192$ | median contrast |
|---|---|---|
| 0.05 | 1.1 / 2.3 / 4.5 | 1.48 |
| 0.15 | 3.4 / 6.8 / 14 | 1.20 |
| 0.45 | 10 / 20 / 41 | 1.07 |

The whitened arms move polon toward its diagonal-only metric, $\hat R\to I$, by shrinking the span contrast.

### 7b. Runs

**Common configuration.** A0's resolved command (`results/polon_ablate/run0.out`), with only the d-side damping
changed:

| setting | value |
|---|---|
| model, data | Llama-3.2-1B, OpenMathInstruct-2, `packed_v1.1` |
| LoRA rank | 256 |
| batch | B16 (4 × 4 accumulation) |
| peak learning rate, schedule | 0.12, linear decay from step 0, no warmup |
| steps, seed | 9000, 0 |
| sketch | rank 256, refreshed every 200 steps |
| polon's floor $\delta$ | $10^{-4}$ |
| checkpoints | every 500 steps, last two kept |

| run | placement | $G$ |
|---|---|---|
| R0.05 | raw, $\hat T+\theta I$ | 0.05 |
| R0.15 | raw | 0.15 |
| R0.45 | raw | 0.45 |
| W0.05 | whitened, $\hat T+\theta'D$ | 0.05 |
| W0.15 | whitened | 0.15 |
| W0.45 | whitened | 0.45 |
| anchor | polon at HEAD, run A0, final eval 0.34389, reused | none |

If an edge arm of a placement is best, extend that placement by one further factor of three beyond the edge until the
best $G$ lies strictly inside the grid.

**Resolution.** The only measured spread is $s_{\rm re}$. The levers measured so far move the final loss by several
times $s_{\rm re}$ (`damped_inverse_audit.md` Table 1).

| final $\lvert\Delta\rvert$ vs A0 | reading at one seed |
|---|---|
| at least $3s_{\rm re}=3.5\times10^{-4}$ | resolved at this seed |
| $s_{\rm re}$ to $3s_{\rm re}$ | unresolved: run A0 and the best arm at one more seed |
| below $s_{\rm re}$ | no difference |

Mid-run differences are not read, because every damping pair measured so far changes sign over the run.

### 7c. What the sweep can and cannot show

It can show:
- whether $G=0.15$ is inside the best third of a factor-nine bracket, per placement;
- whether either placement beats polon at the final step at this seed;
- whether the reversal pattern (more damping behind early, ahead late) holds at this damping scale.

It cannot show:
- the learning-rate dependence of $\theta$ (A13, Section 6);
- which premise carries a win or loss, since each arm changes the level together with the placement;
- a difference across data orders below the AdamW spread.

## 8. Sanity checks before submission

Each check prints its own verdict line, and submission waits for all six.

1. **Dense reference (CPU test).** On small random tensors, the raw factor satisfies $SS^\top=(\hat T+\tilde\theta I)^{-1}$
   at $D_t=D_r$ against a dense float64 inverse, to float32 tolerance, and the step direction
   $\operatorname{msign}(mS)S^\top$ matches the dense one. The whitened placement is checked the same way against
   $(\hat T+\theta'D)^{-1}$.
2. **Limit $G\to0$.** Both placements at $G=0$ reproduce polon's step exactly on the CPU test. In training, the
   first 200 steps at $G=0$ reproduce A0's loss trace.
3. **Spectral placement preflight.** At an A0 checkpoint, the online $\tilde\theta$ per side, mapped back to raw
   units, gives a median $k_\star$ and $f$ on the scorer's spectra within a factor of 1.5 of Table 3 in $k_\star$.
   The check confirms that the online trace is $\sum_jq_j$ in the units of $q$.
4. **Damping below the sketch.** At $G=0.05$ about one side in eight has $k_\star$ above the sketch rank (Table 3).
   The CPU test includes a case where $\tilde\theta$ lies below the smallest retained eigenvalue of $\hat T$, and
   checks against the dense reference that the damping off the span of $U$ enters through $\Lambda$.
5. **Loss slope.** A 60-step smoke of R0.15 and W0.15 through the production launcher, compared point by point with
   A0's trace. Damped arms are expected to trail slightly early (Section 9). Divergence, a non-finite gradient or a gap
   above $10^{-2}$ stops the sweep.
6. **Checkpoint wiring.** The sweep wrapper passes `CHECKPOINT_DIR` and `--checkpoint_keep_last 2`. A resume from a
   mid-run checkpoint reproduces the next 20 losses. Any new per-side state ($\tilde\theta$, $\theta'$, $Q$, $E$,
   $\Sigma$ of the last refresh) lives in `pair_state` and round-trips through `checkpoint.py`.

## 9. Predictions

Each row gives the predicted direction of the final eval loss against A0 (positive is worse), a rough size, the
credence in the direction, and the predicted sign at mid-run (step 4500). The basis is the reversal pattern of
Section 5b, the flattening of the raw spectrum (Table 3), the contrast of the whitened arms (Table 5) and ordering 1
of PSF §1b. None is derived.

| arm | final vs A0 | size | credence | step 4500 vs A0 |
|---|---|---|---|---|
| R0.05 | worse | at least $3.5\times10^{-4}$ | 55% | behind |
| R0.15 | worse | at least $3.5\times10^{-4}$ | 65% | behind |
| R0.45 | worse | at least $10^{-3}$ | 70% | behind |
| W0.05 | better | up to $5\times10^{-4}$ | 40% | behind |
| W0.15 | worse | $10^{-4}$ to $10^{-3}$ | 55% | behind |
| W0.45 | worse | at least $3.5\times10^{-4}$ | 65% | behind |

- **Raw arms.** At the default all but about 36 eigendirections per side get a nearly flat gain, an identity-like
  bulk. Raw final loss is predicted to increase with $G$ (60%).
- **Whitened arms.** W0.05 keeps under a third of polon's span contrast above one (Table 5), so it damps more than
  polon in whitened coordinates, the direction that won late in Section 5b. W0.45 is close to polon's diagonal-only
  metric.
- **Mid-run.** All six arms behind A0 at step 4500 (60%), by the reversal pattern.

**Falsifiers.**
- Any raw arm ahead of A0 by at least $3.5\times10^{-4}$ falsifies the identity-bulk reading of the raw placement.
- $G=0.05$ best in both placements says the default is too high. The sweep then extends down by a factor of three.
- Any damped arm ahead of A0 by at least $10^{-3}$ at step 4500 falsifies the reversal pattern at this damping scale.
- W0.05 behind A0 by at least $3.5\times10^{-4}$ says that more whitened damping than polon does not pay at the end at
  this level.

## Provenance

Worktree `W` = `/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3`.

- Fixed-shape optimum, slow limit, $p=1$ level, measured $p$ and the over-budget verdict: `docs/notes/nonmyopic_metric.md`
  Proposition 1, Corollary 2, Remark 4, Proposition 6 with (9) and (10), Tables 4 and 5.
- Time-varying optimum and the fixed-shape gap: `docs/notes/nonmyopic_timevarying.md` Proposition 3, Corollary 4,
  Tables 1–3.
- Curvature scale $s(t)$: `docs/notes/polar_step_flow.md` §5h item 16 and §2 (A9), with
  `results/sharpen_decay/measure/summary.json` keys `table1` and `table5`.
- Ordering gate: `W/results/metric_score_full/pareto_fx.log`. Final-loss evaluator:
  `results/finalloss_eval/logs/report_a3.log`, `analyze_a3.log`.
- Ablations and anchor: `docs/plans/polon_lever_ablations.md` Outcomes, `results/polon_ablate/run{0..3}.out`.
- Polon's metric and floor: `lora_playground/optim.py`, `_rdinv` and the comment above `DENSE_STATE`.
- Case and audit: `docs/plans/damped_inverse_case.md` Tables A, F, G, H, and `docs/plans/damped_inverse_audit.md`
  Tables 1 and 2, gaps 1–3, risks R1 and R3.

Scratch scripts, outside the repo, conda env `ffcv-pl`, CPU, under a minute each, reading
`W/results/metric_score_full/fx_s{2000,4500,7500,8500}_{cand,l1}.pt`. Per side, `tau` is the raw spectrum
`side_stats.raw[side].tau` with the residual trace appended.
- `/tmp/dip/levels.py` → `levels.log`: Table 3, with `th = G*tr/sqrt(d)`, $\theta_{\rm my}$ from
  `meta.rule_info.R1p[side].theta_raw` and $\max q$ from `side_stats.raw[side].diag_max`.
- `/tmp/dip/spec.py` → `spec.log`: Tables 4 and 5, with `th_half = tau[searchsorted(cumsum(tau)/tr, 0.5)]`,
  `G_half = th_half*sqrt(d)/tr`, `theta' = G*sqrt(d)` and $K$ from `rule_info.R1p[side].contrast_polon_med`.
- `/tmp/dip/g0_shipped.py` → `g0_shipped.log`: the rejected amplitude form's calibration of Section 5d, with
  `amp = sqrt(0.0706*tr)/(23388*(2/3)*0.12)` and `G_side = th_half/amp`.
- Table 2b: $s$ from `summary.json`, `e = 1 - t/9000` for `t` in `0..8999`, `s_t` by `np.interp` over the measured
  steps, then `((e**2*s).sum()/(e*s).sum())/((e**2).sum()/e.sum())`, and `s.max()/((e*s).sum()/e.sum())`.
