# Final-loss optimal d-side gains over a linear decay

This note derives the per-direction gains that minimize the expected final loss of a noisy quadratic trained over a
whole linear-decay schedule, with the gain shape fixed over training and the step norm fixed by the merged Frobenius
rule. It replaces the myopic objective of `optimal_metric.md` (Proposition 1) by the final loss, and checks the
closed forms on a diagonal toy quadratic.

Section 6 places $\theta$ on the measured spectra by a power-law rule of thumb, and Section 7 derives a damping
with no free parameter. Predictions of final-loss gaps, gains
that vary in time and the early-phase statistics are outside this note.

- The stationarity condition (Proposition 1) is a damped inverse with two factors that depend on how far a direction
  relaxes over the schedule: the signal is discounted by $e^{-z_j}$ and the noise price by a drain factor $\psi(z_j)$.
- Directions that relax little ($z_j\ll1$) take the damped inverse $y_j\propto\mathrm{SNR}_j/(\kappa_j+\theta)$
  (Corollary 2). Directions that relax ($z_j\gg1$) take inverse curvature with a logarithmic factor, the form of
  Proposition 6 of `optimal_metric.md` with the horizon set to the schedule's learning-rate sum (Corollary 3).
- At fixed shape the myopic rule and the slow-regime rule are the same rule. The damping of both is the myopic damping
  evaluated at the learning rate $\bar\varepsilon:=\sum_t\varepsilon_t^2/\sum_t\varepsilon_t$, which is constant over
  the run, so it does not diverge as the learning rate decays (Remark 4).
- Re-optimizing the fixed shape over the remaining horizon at each step brings back a damping proportional to
  $1/\varepsilon_t$ (Remark 4). The time-independence of $\theta$ is therefore a property of the fixed-shape
  restriction, not of the final-loss objective.
- On the toy the stationarity condition holds at the numerical optimum to within 1% wherever the norm constraint
  binds with positive damping.
- The damped inverse with the derived $\theta$ is the best closed-form rule on the toy under uniform signal-to-noise
  ratio, and the undamped inverse loses more in every configuration (Table 1).
- On a power-law spectrum $\tau_j\propto j^{-p}$ the damping sits at the index $k_\star$ fixed by (8). At $p=1$, the
  measured median, $\theta\propto a\sqrt{\operatorname{tr}T}$ with $a$ the rule's amplitude, and the trace fraction above
  $\theta$ is $f\approx(\ln k_\star+\gamma)/(\ln d+\gamma)$ (Proposition 6).
- With the myopic amplitude this reproduces the derived per-side $\theta$ in median within the factor of Table 4, and
  its mid-run trace fraction.
- With the window estimate of the drift, the non-myopic fixed-shape optimum is over budget on most sides. Full
  relaxation of every direction uses a few percent of the step norm, so its damping is negative (Table 5).
- A damping with no free parameter, (15), places $\theta$ where a direction relaxes by $z_0=1$ over the run, with the
  curvature from the Fisher identity. It depends on the step-norm sum, $\operatorname{tr}T$, $d$ and the tokens per
  step, and on the drift signal-to-noise ratio only through the logarithm in $z_0$.
- On the measured spectra (15) is constant over the run at 80–90× polon's floor, and 0.3–0.5× the myopic damping at
  mid-run (Table 8).

## 1. Setup and symbols

Fix one LoRA side and work in the eigenbasis $e_j$ of its gradient second moment $T$. Each direction is an
independent noisy quadratic, and the step along it is the linear preconditioned momentum step with a gain fixed over
training. The symbols map onto `optimal_metric.md` as $\kappa_j\leftrightarrow h_j$, $n_j\leftrightarrow v_j$ and
$y_j\leftrightarrow p_j$, with the norm weights of that note set to one.

| symbol | meaning |
|---|---|
| $x_j(t)$ | displacement of direction $j$ from its minimum at step $t$; $x_{j0}:=x_j(0)$ |
| $\kappa_j$ | curvature: the loss along $j$ is $\tfrac12\kappa_jx_j^2$ |
| $n_j$ | per-step gradient noise variance along $j$ |
| $s_j^2:=\kappa_j^2x_{j0}^2$ | initial signal power, the squared mean gradient along $j$ at $t=0$ |
| $\mathrm{SNR}_j:=s_j^2/n_j$ | per-gradient signal-to-noise ratio at $t=0$ |
| $y_j$ | gain shape along $j$, fixed over training |
| $\varepsilon_t$ | learning rate, $\varepsilon_t=\varepsilon_0(1-t/T)$ for $t=0,\dots,T-1$ |
| $\beta$, $\nu$ | momentum coefficient $0.9$ and the noise factor $\nu=0.0706$ of the EMA-Nesterov filter |
| $S$, $c_1$ | learning-rate sum $\sum_t\varepsilon_t=\varepsilon_0T/2$ and squared sum $\sum_t\varepsilon_t^2=\varepsilon_0^2T/3$ (continuum values) |
| $z_j:=2y_j\kappa_jS$ | relaxation number: $e^{-z_j}$ is the share of the initial mean loss of direction $j$ left at the end |
| $\mu$, $\theta:=2\mu\nu/c_1$ | multiplier of the norm constraint, and the damping it induces |

The step is $\Delta x_j=-\varepsilon_ty_ju_{j,t}$, where $u$ is the EMA-Nesterov filter of the gradient
$g_{j,t}=\kappa_jx_j(t)+\xi_{j,t}$, $\operatorname{Var}\xi_{j,t}=n_j$:

$$m_t=\beta m_{t-1}+(1-\beta)g_t,\qquad u_t=\beta m_t+(1-\beta)g_t .$$

The step is noise-dominated, so the merged Frobenius rule fixes the per-step noise energy of the shape:

$$\sum_j\nu\,n_jy_j^2=1.\tag{N}$$

The objective is the expected final loss

$$\mathcal L(y):=\sum_jL_j(y_j),\qquad L_j(y_j):=\tfrac12\kappa_j\,\mathbb E\bigl[x_j(T)^2\bigr].$$

## 2. Assumption ledger

Each line is a premise of the derivation, its status, and the results that use it.

| label | condition | status | used by |
|---|---|---|---|
| (E) | one basis diagonalizes $T$, the curvature and the signal of the side | assumed | all |
| (Own) | a side's final loss is its own curvature only, without cross-layer terms | assumed; about 90% of the second-order cost is cross-layer (`optimal_metric.md` §9) | all |
| (Lin) | the polar step acts as the linear gain $y$ | measured at step 250 up to the deterministic-equivalent damping (`optimal_metric.md` ledger) | all |
| (Shape) | the shape $y$ is fixed over the schedule and only $\varepsilon_t$ varies | assumed; the subject of this note | all |
| (Init) | the signal is an initial displacement: the minimum does not move and the gradient mean decays as the direction relaxes | assumed; the alternative (Pers) is in Remark 5 | Proposition 1, Corollaries 2 and 3 |
| (N) | the step norm is set by its noise part | derived from the 95% noise share (`optimal_metric.md` (N)) | all |
| (DC) | per-step relaxation $\varepsilon_ty_j\kappa_j\ll1-\beta$, so the momentum filter acts through its unit gain at zero frequency | derived, with the closed-loop factor of Lemma 3 as the correction; tested on the toy (§5) | Lemma 2 onward |

## 3. The final loss

**Lemma 1 (exact discrete loss).** Under (E), (Lin) and (Init), the state $(x_j,m_{j,t-1})$ is a linear Gaussian
recursion, and $L_j$ is exact from its mean and covariance:

$$\begin{aligned}
x' &= \bigl(1-\varepsilon_ty_j(1-\beta^2)\kappa_j\bigr)x-\varepsilon_ty_j\beta^2m-\varepsilon_ty_j(1-\beta^2)\xi
&&\text{substitute }m_t\text{ into }u_t\\
m' &= (1-\beta)\kappa_jx+\beta m+(1-\beta)\xi
&&\text{the buffer update}\\
L_j &= \tfrac12\kappa_j\bigl(\mathbb E[x_j(T)]^2+\operatorname{Var}x_j(T)\bigr)
&&\text{Gaussian state}
\end{aligned}$$

with $x_j(0)=x_{j0}$ and $m_{-1}=0$. `results/nonmyopic/nm.py:loss_mom_exact` iterates this recursion. ∎

**Lemma 2 (continuum loss on a linear decay).** Under (DC), the momentum filter's unit gain at zero frequency makes
the dynamics those of the momentum-free step with gain $\varepsilon_ty_j$. In the continuum limit of the linear decay,

$$L_j(y)=\frac{s_j^2}{2\kappa_j}e^{-z_j}+\tfrac12\kappa_j\,y^2n_j\,c_1\,\varphi(z_j),\qquad\varphi(z):=3\int_0^1x^2e^{-zx^2}dx .\tag{1}$$

*Proof.* With $E_t:=\sum_{s>t}\varepsilon_s$ the learning rate remaining after step $t$:

$$\begin{aligned}
\mathbb E[x_j(T)]^2&=x_{j0}^2\,e^{-2y\kappa_jS}=\frac{s_j^2}{\kappa_j^2}e^{-z_j}
&&\textstyle\prod_t(1-\varepsilon_ty\kappa_j)^2\approx e^{-2y\kappa_j\sum_t\varepsilon_t}\\
\operatorname{Var}x_j(T)&=y^2n_j\sum_t\varepsilon_t^2e^{-2y\kappa_jE_t}
&&\text{injection, then drain}\\
&=y^2n_j\frac{\varepsilon_0^2}{T^2}\int_0^Tu^2e^{-y\kappa_j\varepsilon_0u^2/T}du=y^2n_jc_1\varphi(z_j)
&&u=T-t,\ E=\varepsilon_0u^2/(2T),\ u=Tx
\end{aligned}$$

and $\tfrac12\kappa_j$ times their sum is (1). ∎

The function $\varphi$ has the closed form

$$\varphi(z)=\tfrac{3\sqrt\pi}{4}z^{-3/2}\operatorname{erf}\sqrt z-\tfrac32z^{-1}e^{-z},\qquad\varphi(0)=1,\qquad\varphi(z)\approx\tfrac{3\sqrt\pi}4z^{-3/2}\ (z\gg1).$$

On a single direction over $T=2000$ steps with $z_j$ from
0.2 to 6, (1) matches the exact momentum-free recursion within 0.13% and the exact momentum recursion within 0.53%
(the self-check lines of `results/nonmyopic/toy.log`).

**Lemma 3 (closed-loop factor).** At constant per-step relaxation $\zeta:=\varepsilon y_j\kappa_j$, the stationary
variance of $x_j$ under the momentum recursion of Lemma 1 is $f(\zeta)$ times the momentum-free continuum value
$\varepsilon y_jn_j/(2\kappa_j)$. The factor $f$ comes from the Lyapunov equation of the two-state recursion
(`nm.py:closed_loop_factor`, the same system as `lora_playground/window_noise.py`), and it falls from one at
$\zeta=0$ as the closed loop starts to cancel noise:

| $\zeta$ | 0.01 | 0.1 | 0.3 | 1 | 3 | 10 |
|---|---|---|---|---|---|---|
| $f(\zeta)$ | 0.993 | 0.936 | 0.837 | 0.644 | 0.485 | 0.884 |

The recursion is unstable from $\zeta=13.6$. ∎

The closed forms below use (1). The toy evaluates every rule with the exact recursion of Lemma 1 as well, which
measures what (DC) leaves out.

## 4. The fixed-shape optimum

**Proposition 1 (stationarity).** Under the assumptions of Lemma 2, every minimizer of $\mathcal L$ subject to (N)
with $y_j>0$ satisfies, for each $j$,

$$S\,\mathrm{SNR}_j\,e^{-z_j}=c_1\,y_j\bigl(\kappa_j\psi(z_j)+\theta\bigr),\qquad\psi(z):=\tfrac14\varphi(z)+\tfrac34e^{-z},\tag{2}$$

with $\theta=2\mu\nu/c_1$ and $\mu$ fixed by (N).

*Proof.* The Lagrangian is $\sum_jL_j+\mu(\sum_j\nu n_jy_j^2-1)$, and $dz_j/dy_j=2\kappa_jS$:

$$\begin{aligned}
\partial_{y}\Bigl[\frac{s_j^2}{2\kappa_j}e^{-z_j}\Bigr]&=-S\,s_j^2e^{-z_j}
&&\text{signal term}\\
\partial_{y}\Bigl[\tfrac12\kappa_jy^2n_jc_1\varphi(z_j)\Bigr]&=\kappa_jn_jc_1\,y\bigl(\varphi+\tfrac12z_j\varphi'\bigr)
&&\text{noise term}\\
\varphi+\tfrac12z\varphi'&=\tfrac14\varphi+\tfrac34e^{-z}=\psi
&&z\varphi'=-\tfrac32\varphi+\tfrac32e^{-z}\text{ (integrate }x^4e^{-zx^2}\text{ by parts)}
\end{aligned}$$

Setting the sum of the two derivatives plus $2\mu\nu n_jy$ to zero and dividing by $n_j$ gives (2). ∎

The objective is separable up to the one constraint, so the global minimizer is found by minimizing
$L_j(y)+\mu\nu n_jy^2$ in one dimension per direction and bisecting $\mu$ to meet (N). Proposition 1 is necessary,
not sufficient: $y^2\varphi(z)$ grows only as $y^{1/2}$ for large $z$, so $L_j$ need not be convex.

Equation (2) is a damped inverse with two schedule factors. The factor $e^{-z_j}$ discounts signal that the direction
has already consumed, and $\psi(z_j)$, which falls from one to $\tfrac{3\sqrt\pi}{16}z_j^{-3/2}$, discounts injected
noise that the remaining decay drains.

**Corollary 2 (slow regime).** If $z_j\ll1$, then $e^{-z_j}\approx\psi(z_j)\approx1$, with corrections of order
$z_j$, and

$$y_j=\frac{S}{c_1}\,\frac{\mathrm{SNR}_j}{\kappa_j+\theta}=\frac{3}{2\varepsilon_0}\,\frac{\mathrm{SNR}_j}{\kappa_j+\theta}.\tag{3}$$

The transition out of the slow regime follows from substituting (3) into $z_j=2y_j\kappa_jS$:

$$z_j=\tfrac32\,T\,\mathrm{SNR}_j\,\frac{\kappa_j}{\kappa_j+\theta}.\tag{4}$$

The learning rate cancels from (4). A direction leaves the slow regime when $T\,\mathrm{SNR}_j\,\kappa_j/(\kappa_j+\theta)$
reaches order one, which depends only on the horizon in steps, the signal-to-noise ratio and the curvature relative
to the damping.

**Corollary 3 (stiff regime).** If $z_j\gg1$ and the drained noise price is small, $\kappa_j\psi(z_j)\ll\theta$, then

$$y_j=\frac{W_0(b_j)}{2\kappa_jS}\approx\frac{\ln b_j}{2\kappa_jS},\qquad b_j:=\frac{\kappa_jS^2\,\mathrm{SNR}_j}{\mu\nu}=\frac{2\kappa_jS^2\,\mathrm{SNR}_j}{c_1\theta},\tag{5}$$

with $W_0$ the principal branch of the Lambert function.

*Proof.* With $\kappa_j\psi$ dropped, (2) reads $S\,\mathrm{SNR}_je^{-z_j}=c_1\theta z_j/(2\kappa_jS)$, that is
$z_je^{z_j}=b_j$. ∎

Equation (5) is Proposition 6 of `optimal_metric.md` with that note's horizon $E$ replaced by the schedule sum $S$
and the norm weights set to one. The dropped noise price is the fraction
$\kappa_j\psi(z_j)/\theta\approx\tfrac{3\sqrt\pi}{16}(\kappa_j/\theta)z_j^{-3/2}$ of the damping, so (5) needs
$z_j^{3/2}\gg\kappa_j/\theta$. For $b_j\ll1$ the same expression gives $y_j\approx S\,\mathrm{SNR}_j/(c_1\theta)$,
the limit $\kappa_j\ll\theta$ of (3), so (5) is a uniform approximation wherever the drained noise is negligible.

**The equation for $\theta$.** With $y_j(\theta)$ the root of (2), $\theta$ solves

$$\sum_j\nu\,n_j\,y_j(\theta)^2=1 .\tag{6}$$

The left side falls with $\theta$. When the budget exceeds what the loss can use, the root is $\theta<0$, as in the
myopic case of `optimal_metric.md`. In the slow regime with uniform signal-to-noise ratio $\mathrm{SNR}_j=\bar\sigma$
and $\theta\gg\kappa_j$ on the directions that carry the norm, (3) and (6) give

$$\theta=\frac{S}{c_1}\,\bar\sigma\sqrt{\nu\textstyle\sum_jn_j}=\frac{\bar\sigma\sqrt{\nu\operatorname{tr}T}}{\bar\varepsilon},\qquad\bar\varepsilon:=\frac{c_1}{S}=\frac{\sum_t\varepsilon_t^2}{\sum_t\varepsilon_t}=\tfrac23\varepsilon_0,\tag{7}$$

using $\operatorname{tr}T\approx\sum_jn_j$ for a noise-dominated second moment. Stiff directions take less gain than
(3) assigns them, which frees norm for the others, so (7) overstates $\theta$ once some directions are stiff. On the
toy the overstatement is a factor of 4 (§5, Table 1, the configuration with $c=30$).

**Remark 4 (myopic damping and schedule constancy).**
- The myopic objective of `optimal_metric.md` (2), with the shape fixed and $\varepsilon$ the learning rate at which
  it is evaluated, gives $y_j\propto\mathrm{SNR}_j/(\kappa_j+\theta_{\rm m})$ with $\theta_{\rm m}$ fixed by (N). This
  is the family of (3), and (N) fixes the same member, so at fixed shape the myopic rule and the slow-regime
  final-loss rule coincide exactly.
- Under (6) the slow-regime damping (7) is the myopic damping $\bar\sigma\sqrt{\nu\operatorname{tr}T}/\varepsilon$
  evaluated at $\varepsilon=\bar\varepsilon$, a constant of the schedule. It stays finite as $\varepsilon_t\to0$,
  unlike the per-step myopic damping, which grows as $1/\varepsilon_t$.
- Re-optimizing the fixed shape at step $t_0$ over the remaining horizon replaces $S$ and $c_1$ by their remaining
  sums, so $\bar\varepsilon$ becomes $\tfrac23\varepsilon_{t_0}$ on a linear decay to zero. The damping then grows
  as $1/\varepsilon_{t_0}$ again, with a factor $\tfrac32$ over the per-step myopic damping. The constancy in (7)
  comes from holding one shape for the whole run.

**Remark 5 (persistent signal).** If instead the signal persists, so that progress is linear in the gain over the
whole schedule, (Pers) of `optimal_metric.md`, the signal term of (1) becomes $-S\,y_js_j^2$. Its stationarity
condition is (2) without the factor $e^{-z_j}$:

$$S\,\mathrm{SNR}_j=c_1\,y_j\bigl(\kappa_j\psi(z_j)+\theta\bigr).$$

Since $\psi\to0$ for stiff directions, the stiff limit is $y_j\to S\,\mathrm{SNR}_j/(c_1\theta)$, proportional to the
signal-to-noise ratio and without curvature contrast. The two signal models therefore disagree exactly on the stiff
directions, where (Init) asks for inverse curvature and (Pers) for no contrast.

## 5. Toy check

`results/nonmyopic/toy.py` builds a diagonal quadratic with $d=200$ directions:
- second-moment spectrum $\tau_j=j^{-1.2}$ and noise $n_j=\tau_j$, so the second moment is noise-dominated;
- curvature $\kappa_j=n_j/c$, proportional to $\tau_j$, with the scale $c$ set per configuration;
- signal $s_j^2=\bar\sigma n_jw_j$ with $\bar\sigma=0.05\nu$, the 5% signal share of the step, and $w_j=1$ (uniform)
  or log-normal with log-spread 1 and mean 1 (scattered);
- a linear decay over $T=2000$ steps from $\varepsilon_0=1$.

The exact optimum tabulates the exact momentum loss of Lemma 1 on a grid of 240 gains per direction and bisects
$\mu$ (Section 4). The run takes about 11 s on CPU:
`source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl && (cd results/nonmyopic && python toy.py)`,
output in `toy.log` and `toy.json`.

The rules compared, each normalized by (N):
- opt: the exact optimum of the momentum loss;
- slow: (3) with $\theta$ from (6), which is also the fixed-shape myopic rule (Remark 4);
- damped inverse: $y_j\propto1/(\kappa_j+\theta^\star)$ with $\theta^\star=2\mu\nu/c_1$ from the continuum optimum,
  without signal-to-noise weighting;
- polon-like: $y_j\propto1/n_j$, the undamped inverse of $T$, which is what the level-1 PPCA metric reduces to when
  $T$ is diagonal and whitened by its own diagonal;
- identity: $y_j=1$.

**Table 1.** Final loss relative to the exact optimum, $L(\text{rule})/L(\text{opt})-1$, under the exact momentum
recursion. $\theta^\star$ is the damping of the optimum, $\max\kappa$ the top curvature, and the $z$ range the
minimum, median and maximum relaxation number at the optimum.

| configuration | $\theta^\star$ | $\max\kappa$ | $z$ at opt | slow (= myopic) | damped inverse | polon-like | identity |
|---|---|---|---|---|---|---|---|
| uniform SNR, $c=30$ | 3.2e-4 | 3.3e-2 | 0.77 / 1.2 / 3.7 | +17.0% | +3.0% | +12.0% | +66.9% |
| scattered SNR, $c=30$ | 2.6e-4 | 3.3e-2 | 0.12 / 1.1 / 3.9 | +34.7% | +22.2% | +37.0% | +102.5% |
| uniform SNR, $c=300$ | 1.3e-3 | 3.3e-3 | 0.04 / 0.09 / 2.2 | +1.8% | +1.3% | +5.6% | +4.1% |
| uniform SNR, $c=3$ | −5.7e-7 | 3.3e-1 | 11 / 11 / 11 | +47.6% | +48.3% | +48.3% | +66.6% |

**Table 2.** Per-direction closed forms at the continuum optimum's multiplier, by band of $z$ at the optimum. Each
entry is the median over the band of the closed-form gain over the optimal gain. KKT is the ratio of the two sides
of (2).

| configuration | band | directions | slow (3) / opt | stiff (5) / opt | KKT |
|---|---|---|---|---|---|
| uniform, $c=30$ | $0.3\le z<3$ | 195 | 2.64 | 1.08 | 0.992 |
| uniform, $c=30$ | $z\ge3$ | 5 | 3.01 | 1.25 | 0.995 |
| scattered, $c=30$ | $z<0.3$ | 12 | 1.19 | 1.20 | 1.005 |
| scattered, $c=30$ | $0.3\le z<3$ | 183 | 2.29 | 1.10 | 0.998 |
| uniform, $c=300$ | $z<0.3$ | 170 | 1.09 | 1.01 | 1.002 |
| uniform, $c=300$ | $0.3\le z<3$ | 30 | 1.68 | 1.04 | 0.993 |

What the tables show:
- Proposition 1 holds at the optimum to within 1% in every configuration where $\theta>0$ (KKT column).
- The momentum correction is small at these gains. The continuum optimum and the exact momentum optimum agree in
  final loss to $10^{-6}$ relative and in gain to a median of 0.1% or better (`toy.log`).
- The slow form (3) is accurate only for $z\lesssim0.3$. Above that it overstates the gain 1.7–3×, because it omits
  the discount $e^{-z}$ of consumed signal.
- The stiff form (5) stays within 25% of the optimal gain in every band. Its error is the dropped noise price
  $\kappa_j\psi(z_j)$, which is largest where $\kappa_j$ is not small against $\theta$.
- The damped inverse with the derived $\theta^\star$ is the best of the closed-form rules under uniform
  signal-to-noise ratio. It loses 22% under scattered signal-to-noise ratio, where it lacks the $\mathrm{SNR}_j$
  weight of (2).
- The configuration with $c=3$ is over budget ($\theta<0$). There the exact momentum optimum puts gain near the
  momentum edge, outside (DC), and the continuum optimum loses 48% against it, so the continuum forms do not apply.

## 6. Order of magnitude of $\theta$ on a power-law spectrum

This section turns the equation for $\theta$ (6) into a rule of thumb. Each side's spectrum is replaced by a power
law and the sum over directions by an integral, and the result is checked against the toy optimum and against the
derived per-side $\theta$ of `damped_inverse_case.md` (rule R1, the myopic window rule). Code:
`results/nonmyopic/rot.py` (`python rot.py extract` once, then `python rot.py`, under a minute on CPU), output in
`rot.log`.

**Approximations**, each used below with its label:
- (PL) power-law spectrum $\tau_j=\tau_1j^{-p}$, $j=1,\dots,d$;
- (NT) noise-dominated second moment, $n_j=\tau_j$, and the signal dropped from the step norm;
- (A3) curvature proportional to the second moment, $\kappa_j=\tau_j/c_T$, with $c_T=rc$ the per-row noise scale times
  the rank, as in rule R1;
- (U) one signal-to-noise ratio for every direction of a side;
- (Ct) the sum over $j$ replaced by an integral.

All gains in this section have the shape of a damped inverse in units of $T$,

$$y_j=\frac{a}{\tau_j+\theta},$$

with an amplitude $a$ that depends on the rule:
- derived (myopic window rule R1): $a=\sigma_{\rm pool}c_T/(G_0s_p)$, with $\sigma_{\rm pool}$ the side's pooled
  signal-to-noise ratio of the mean gradient, $G_0=0.771$ the window factor and $s_p$ the side's step norm;
- non-myopic slow law, Corollary 2 in units of $T$: $a=\bar\sigma c_TS/c_1$. Measuring the learning rate by the step
  norm, $S/c_1=\tfrac32\eta/s_p$ at a state where the learning rate is the fraction $\eta$ of its peak.

**Proposition 6 (spectral position of $\theta$).** Under (PL), (NT), (U) and (Ct), write $\theta=\tau_1k_\star^{-p}$,
so that $k_\star$ is the index at which the spectrum crosses $\theta$. The step-norm constraint fixes $k_\star$ by

$$\tau_1k_\star^{-(p+1)}=\nu a^2\,I(p,d/k_\star),\qquad I(p,X):=\int_0^X\frac{x^p}{(1+x^p)^2}\,dx,\tag{8}$$

and the fraction of $\operatorname{tr}T$ held by eigenvalues above $\theta$ is

$$f=\frac{H_{k_\star}(p)}{H_d(p)},\qquad H_k(p):=\sum_{j\le k}j^{-p}.\tag{9}$$

*Proof.* With $u_j:=\tau_j/\theta=(k_\star/j)^p$, the norm is
$\nu a^2\sum_j\tau_j/(\tau_j+\theta)^2=(\nu a^2/\theta)\sum_ju_j/(1+u_j)^2$. Under (Ct) the sum is
$k_\star\int_0^{d/k_\star}x^{-p}/(1+x^{-p})^2dx=k_\star I(p,d/k_\star)$, and the norm equal to one with
$\theta=\tau_1k_\star^{-p}$ is (8). The trace fraction (9) is the definition under (PL). ∎

Two limits of (8) give closed forms:
- $p>1$ and $k_\star\ll d$, where $I\to\pi/(p^2\sin(\pi/p))$:

$$\theta=\tau_1^{1/(p+1)}\Bigl(\frac{\pi\nu a^2}{p^2\sin(\pi/p)}\Bigr)^{p/(p+1)}.$$

- $p=1$, where $I(1,X)=\ln(1+X)-X/(1+X)=:\Lambda(X)$ and $\tau_1=\operatorname{tr}T/H_d(1)$ with $H_d(1)\approx\ln d+\gamma$
  ($\gamma$ the Euler constant):

$$\theta=a\sqrt{\frac{\nu\,\Lambda(d/k_\star)}{\ln d+\gamma}}\,\sqrt{\operatorname{tr}T},\qquad f\approx\frac{\ln k_\star+\gamma}{\ln d+\gamma}.\tag{10}$$

At $p=1$ the damping is the empirical form $G\sqrt{\operatorname{tr}T}$, with $G$ proportional to the amplitude $a$ and
only logarithmically dependent on $d$ and $k_\star$. With the derived amplitude $a\propto1/s_p$ this is the scaled rule
$G\sqrt{\operatorname{tr}T}/s_p$ of `damped_inverse_case.md`. The trace fraction depends on the inputs only through
$\ln k_\star$, and since $k_\star\propto1/a$ at $p=1$, $f$ falls by $1/(\ln d+\gamma)\approx0.12$ per e-fold of $a$ at
$d=2048$.

**The stiff directions.** The slow law ignores the consumption of signal. The full stationarity condition (2) in the
same units is a universal per-direction function. With $u=\tau/\theta$ and $Z:=2S^2\bar\sigma/c_1=\tfrac32T\bar\sigma$,
the relaxation number of a direction minimizes

$$e^{-z}+\frac{z^2}{2Z}\Bigl(\varphi(z)+\frac1u\Bigr)$$

over $z$, which is the Lagrangian of Proposition 1 divided by $s_j^2/(2\kappa_j)$. Call the minimizer $z(u;Z)$. The gain
is $y_j=c_Tz(u_j;Z)/(2S\tau_j)$, and the norm constraint becomes

$$\tau_1k_\star^{-(p+1)}=\nu\Bigl(\frac{c_T}{2S}\Bigr)^2K(p,Z,d/k_\star),\qquad K(p,Z,X):=\int_0^Xx^p\,z(x^{-p};Z)^2\,dx.\tag{11}$$

The slow limit $z=Zu/(1+u)$ gives $K=Z^2I$, which is (8). As $\theta\to0^+$ every direction takes its head value
$z_h:=z(\infty;Z)$, so (11) has a root $\theta>0$ only if the step norm exceeds what full relaxation of every
direction uses:

$$\nu\Bigl(\frac{c_Tz_h}{2S}\Bigr)^2\sum_j\frac1{\tau_j}>1.\tag{12}$$

When (12) fails the run is over budget, and the fixed-norm optimum has $\theta<0$ (Section 4).

**Table 3.** The laws against the toy's exact continuum optimum (Section 5), $\theta$ in units of $T$. The toy has
$p=1.2$, $d=200$ and $Z=10.6$.

| configuration | slow law (8) | toy, slow rule | full law (11) | toy optimum | $k_\star$ | $f$ |
|---|---|---|---|---|---|---|
| uniform SNR, $c=30$ | 3.83e-2 | 3.83e-2 | 9.38e-3 | 9.51e-3 | 49 | 0.85 |
| uniform SNR, $c=300$ | 6.44e-1 | 6.40e-1 | 4.00e-1 | 4.00e-1 | 2 | 0.37 |

Equation (11) reproduces the exact optimum within 1.5%, so (Ct) and the universal function $z(u;Z)$ cost nothing on a
true power law. The slow law (8) overstates $\theta$ by up to 4× once directions are stiff.

**Table 4.** The derived $\theta$ on the measured spectra (`fx_*.pt` of the metric-score worktree,
224 sides per state). Columns:
- $p$: power-law exponent fitted to $\ln\tau_j$ on $3\le j\le d/4$, median over sides;
- $f$ derived and $f$ (8): trace fraction above the derived $\theta$, and from (8) with the fitted power law;
- the four ratio columns give the rule's $\theta$ over the derived $\theta$, median over sides, with the derived
  amplitude in every rule:
  - measured sum: (6) summed on the measured spectrum, which isolates (NT);
  - (8) fit: (8) with the fitted $(\tau_1,p)$;
  - $p=1.2$: (8) with $\tau_1=\operatorname{tr}T/H_d(1.2)$;
  - (10): the $p=1$ closed form;
- spread: q90/q10 over sides of the ratio for (10), and of $\theta s_p/\sqrt{\operatorname{tr}T}$, the constant of the
  scaled rule.

| state | $p$ | $f$ derived | $f$ (8) | measured sum | (8) fit | $p=1.2$ | (10) | spread (10) | spread scaled rule |
|---|---|---|---|---|---|---|---|---|---|
| cand s2000 | 1.02 | 0.89 | 0.79 | 0.97 | 1.19 | 0.99 | 1.22 | 1.9 | 6.8 |
| cand s4500 | 1.01 | 0.84 | 0.75 | 0.98 | 1.17 | 0.95 | 1.19 | 1.9 | 6.2 |
| cand s7500 | 1.01 | 0.76 | 0.68 | 0.99 | 1.15 | 0.88 | 1.13 | 1.9 | 6.5 |
| cand s8500 | 1.01 | 0.56 | 0.51 | 0.99 | 1.11 | 0.83 | 1.08 | 2.0 | 9.0 |
| L1 s4500 | 1.00 | 0.81 | 0.72 | 0.98 | 1.15 | 0.92 | 1.15 | 1.9 | 4.9 |
| L1 s8500 | 1.00 | 0.50 | 0.47 | 0.99 | 1.10 | 0.81 | 1.06 | 2.0 | 7.3 |

L1 at s2000 and s7500 follows the same pattern (`rot.log`).

What Table 4 shows:
- The measured spectra have $p\approx1.0$ in median, not 1.2, with a q90/q10 spread of 2 across sides, and the median
  is the same for $d=512$, 2048 and 8192.
- Every closed form reproduces the derived $\theta$ within 0.8–1.2× in median. The $p=1$ form (10) needs only
  $\operatorname{tr}T$, $d$ and the amplitude, and its per-side spread is 2×. The scaled rule's constant
  $\theta s_p/\sqrt{\operatorname{tr}T}$ spreads 5–9× across sides. Most of that scatter is the per-side amplitude,
  through $\sigma_{\rm pool}$, which the scaled rule omits.
- $f\approx0.84$ comes out of (9), with the derived amplitude, as the logarithmic position of $k_\star$ on a spectrum
  with $p\approx1$. The power law puts less trace in the head than the measured spectra, so (8) gives $f$ about 0.08
  low. The fall of $f$ along the decay (0.84 at s4500 to 0.56 at s8500) follows from the amplitude growing as
  $\sigma_{\rm pool}/s_p$, and (8) tracks it (0.75 to 0.51).
- Which input dominates: at the median side of cand s4500, $d\ln\theta/d\ln a=1.33$, $d\ln\theta/d\ln\tau_1=0.33$ and
  $d\ln\theta/d\ln d=0.41$. Changing $p$ by ±0.2 at fixed $\operatorname{tr}T$ moves $\theta$ by less than 20% but
  moves $f$ from 0.25 to 0.67. So $\theta$ is set by the amplitude to first order and by $\sqrt{\operatorname{tr}T}$ to
  second, while $f$ is set by $p$.

**The non-myopic amplitude on the real spectra.** With the window estimate $\bar\sigma=3$–$5\times10^{-4}$ of the
drift, the two amplitudes differ by $\bar\sigma\cdot\tfrac32\eta G_0/\sigma_{\rm pool}$, and the measured
$\sigma_{\rm pool}$ is 4e-3 to 1.4e-2 (Table 5). The slow law with $\bar\sigma$ therefore needs a $\bar\sigma$ 30–150×
the window estimate to reproduce the derived $\theta$. With the stiff directions included, (11) has no positive root on
most sides at any $\bar\sigma$ from 1e-5 to 0.3: condition (12) fails.

**Table 5.** The non-myopic law on the measured spectra, for a run of $T=9000$ steps.
- $\bar\sigma^\star$ slow: the $\bar\sigma$ at which the slow law equals the derived $\theta$, which is
  $\sigma_{\rm pool}/(\tfrac32\eta G_0)$, median over sides;
- over budget: share of sides on which (12) fails at $\bar\sigma=3\times10^{-4}$ and at $5\times10^{-4}$.

| state | $\eta$ | $\sigma_{\rm pool}$ | $\bar\sigma^\star$ slow | over budget, $3\times10^{-4}$ / $5\times10^{-4}$ |
|---|---|---|---|---|
| cand s2000 | 0.78 | 1.3e-2 | 1.5e-2 | 0.95 / 0.94 |
| cand s4500 | 0.50 | 8.6e-3 | 1.5e-2 | 0.94 / 0.93 |
| cand s7500 | 0.17 | 4.6e-3 | 2.4e-2 | 0.94 / 0.93 |
| cand s8500 | 0.06 | 3.6e-3 | 5.6e-2 | 0.95 / 0.93 |

At cand s4500 and $\bar\sigma=4\times10^{-4}$ the head value is $z_h=2.9$. The left side of (12) has median 0.038 on
the measured spectrum, 0.018 with the bottom 10% of eigenvalues dropped and 0.008 on the fitted power law. The verdict
therefore does not come from the sampled tail of $T$.

Under (Init) with the (A3) curvature scale, relaxing every direction fully uses at most a few percent of the run's
step norm. The fixed-norm final-loss optimum then has negative damping, not the positive $\theta$ the runs use. The
left side of (12) scales as $c_T^2$, so this verdict needs the curvature scale of (A3) to within a factor of about 5.
A positive $\theta$ of the derived size needs signal that the step does not consume, as under (Pers) (Remark 5), or a
noise cost not drained by the schedule. This points again at the signal model (open link 1).

## 7. A parameter-free damping from the slow–stiff boundary

**Default formula.** For each side, with $\operatorname{tr}T$ its gradient second-moment trace, $d$ its width, $r$ the
rank, $N_{\rm tok}$ the tokens per optimizer step and $s_p(t)$ the side's step norm under the merged Frobenius rule:

$$\theta_0=\frac{r}{N_{\rm tok}}\cdot\frac{1}{S}\cdot\sqrt{\frac{\nu\operatorname{tr}T}{\ln d+\gamma}},\qquad S:=\sum_ts_p(t)=s_p(t)\,\frac{\sum_{t'}\eta(t')}{\eta(t)}.\tag{15}$$

On a linear decay from step 0, $\sum_{t'}\eta(t')=T/2$. In learning-rate units $s_p(t)=\rho_p\,\varepsilon_t$, so
$S=\rho_p\,\varepsilon_0\,T\,\bar\eta$, with $\bar\eta$ the mean of the schedule shape and $\rho_p$ the per-side ratio
of step norm to learning rate. That ratio is 0.58–0.68 in median and drifts (`damped_inverse_audit.md`, Table A2), and
it is not derived, so (15) is stated in $s_p$, which the optimizer has. The formula has no constant fitted to any
workload.

Approximations, each derived below:
1. **Boundary matching.** $\theta$ is the curvature at which the damped-inverse gain relaxes a direction by $z_0=1$
   over the run (Proposition 7, equation (13)).
2. **Fisher curvature.** The per-row curvature is $\kappa_j=N_{\rm tok}\tau_j/r$, from the Fisher identity with
   independent tokens.
3. **Spectrum.** The spectrum is $\tau_j\propto1/j$, the measured median exponent (Section 6), and the logarithmic
   factor $\Lambda(d/k_\star)$ of (14) is set to one. On the measured spectra $\Lambda$ ranges over about 0.4–1.
4. **Noise-dominated second moment and fixed shape.** These are (NT) and (Shape), with the ledger of Section 2.

**Limits.**
- Initialization, $B=0$: the A side's gradient is $B^\top G=0$, so $\operatorname{tr}T_A=0$, $\theta_0=0$ and
  $\theta_0/\bar\tau\propto1/\sqrt{\operatorname{tr}T}\to\infty$ for the mean eigenvalue $\bar\tau=\operatorname{tr}T/d$.
  The shape $y_j\propto1/(\tau_j+\theta_0)$ then tends to the identity. The limit is a metric without contrast until
  the A side's second moment builds up, and it needs no special case beyond guarding $\operatorname{tr}T=0$.
- No root of (13): on a side where the run's step norm can relax every direction past $z_0$, (13) has no positive
  root and (15) still returns a positive value. This happens on 8–11% of the measured sides (Table 8).

**Scalings** at a fixed spectrum shape:
- Learning rate and horizon: $\theta_0\propto1/S\propto1/(\varepsilon_0T)$.
- Width: $\theta_0\propto(\ln d+\gamma)^{-1/2}$.
- Trace: $\theta_0\propto\sqrt{\operatorname{tr}T}$.
- Batch: $\theta_0\propto c_T\sqrt{\operatorname{tr}T}\propto N_{\rm tok}^{-1}\cdot N_{\rm tok}^{-1/2}$ for a
  noise-dominated $T\propto1/N_{\rm tok}$. So $\theta_0/\tau_j\propto N_{\rm tok}^{-1/2}$, the opposite sign to the
  slow law, where a drift signal-to-noise ratio $\propto N_{\rm tok}$ gives $\theta/\tau_j\propto N_{\rm tok}^{+1/2}$
  (`damped_inverse_audit.md`, point 2). The boundary rule sees $N_{\rm tok}$ in the drift only through $z_0$,
  logarithmically.
- Loss scale: not invariant, by design (the dependences list below).

**Table 8.** The default (15) and its refinements on the measured spectra ($N_{\rm tok}=16\times2048$), median over
sides with the per-side q90/q10 spread in brackets. Columns:
- $/\theta_{\rm my}$: over the derived (myopic, rule R1) damping;
- $/$floor: over polon's floor $\delta\max_jT_{jj}$ with $\delta=10^{-4}$;
- $/$(13): over the exact root of (13) on the measured spectrum;
- $k_\star$: eigenvalues above $\theta$ at $d=2048$;
- no root: share of sides where the rule returns no positive value.

The refinements need nothing the optimizer lacks:
- $p=1$: the fixed point (14) in $\Lambda$, from $\operatorname{tr}T$ and $d$;
- $p$ fit: (8) with the side's fitted $(\tau_1,p)$ and $a=c_T/S$;
- exact: (13) on the sketch plus bulk.

| state | rule | $/\theta_{\rm my}$ | $/$floor | $/$(13) | $k_\star$ | no root |
|---|---|---|---|---|---|---|
| cand s2000 | default (15) | 0.54 [6] | 81 | 1.8 [11] | 544 | 0 |
| cand s2000 | $p=1$ | 0.43 [10] | 81 | 1.3 [1.9] | 545 | 0.28 |
| cand s2000 | exact (13) | 0.25 [14] | 39 | 1 | 959 | 0.11 |
| cand s4500 | default (15) | 0.39 [6] | 86 | 1.8 [11] | 512 | 0 |
| cand s4500 | $p=1$ | 0.36 [8] | 86 | 1.2 [1.8] | 516 | 0.26 |
| cand s4500 | $p$ fit | 0.34 [15] | 73 | 1.2 [1.7] | 485 | 0.21 |
| cand s4500 | exact (13) | 0.22 [18] | 41 | 1 | 962 | 0.08 |
| cand s7500 | default (15) | 0.22 [6] | 86 | 1.7 [10] | 510 | 0 |
| cand s8500 | default (15) | 0.07 [9] | 86 | 1.7 [10] | 508 | 0 |
| cand s8500 | exact (13) | 0.04 [39] | 42 | 1 | 950 | 0.08 |
| L1 s4500 | default (15) | 0.31 [5] | 88 | 1.7 [11] | 508 | 0 |

The other rows are in `results/nonmyopic/mf.log`.

What Table 8 shows, as checks and not fits:
- **Against the myopic damping.** At mid-run (15) is 0.3–0.5× the derived myopic $\theta$, within a factor of 6
  per side. The myopic damping rises about 6× from s4500 to s8500, following $1/s_p$, while (15) stays put.
- **Against polon's floor.** (15) sits at 80–90× polon's floor $\delta\max_jT_{jj}$ at every state, and the exact root
  of (13) at about 40×. The derived myopic damping is 105–200× the floor at s2000–s4500 and 900–1260× at s8500. The
  proposal's grid sits at 410–3700× (`damped_inverse_audit.md`, Table A3). The boundary rule thus lies between the only
  trained evidence (1× the floor, A1) and the myopic level, 5–40× below the proposal's grid.
- **Index.** The boundary puts $k_\star\approx500$ at $d=2048$ for (15) and about 960 for (13), deep in the bulk.
  The grid's $k_\star\approx0.75\sqrt d=34$ (`damped_inverse_audit.md`, Table A1) is the index of a larger damping, and
  the derived myopic damping has $k_\star\approx260$ at mid-run. In the index picture the boundary rule asks for
  contrast over most of the spectrum.
- **Refinements.** The $p=1$ fixed point and the fitted exponent bring the default to within 1.2× of the exact root
  of (13), and shrink the per-side spread against it from 11× to under 2×. They do not improve the per-side match to
  the myopic damping: its spread grows from 5–6× to 8–39×. The myopic damping's per-side variation comes from the
  side's pooled signal-to-noise ratio, which no parameter-free rule contains. The default stays (15), and the
  refinements are optional for an optimizer that trusts (13) itself.

The rest of this section derives (15).


The slow-regime damping (7) is linear in the drift signal-to-noise ratio $\bar\sigma$, which is not measured online.
The stiff gain (5) depends on $\bar\sigma$ only through $\ln b_j$. This section places $\theta$ at the curvature where
a direction's relaxation over the run is of order one. The resulting rule uses only the optimizer's own quantities and
the Fisher identity, with $\bar\sigma$ left inside a logarithm. Code: `results/nonmyopic/boundary.py` (seconds on CPU,
after `rot.py extract`), output in `boundary.log`.

**Inputs.** All are known to the optimizer or fixed by the loss:
- the side's spectrum $\tau_j$ of $T$ (sketch plus bulk) and its rank $r$;
- the side's step norm $s_p(t)$ under the merged Frobenius rule, and the run's sum
  $S:=\sum_ts_p(t)$, which is $s_p(t)\,T/(2\eta(t))$ on a linear decay from step 0;
- the noise scale from the Fisher identity, $c_T:=r/N_{\rm tok}$, with $N_{\rm tok}$ the tokens per optimizer step.
  Under independent tokens the per-step gradient covariance of the log-loss is $F/N_{\rm tok}$ with $F$ the Fisher
  matrix, and $F=H$ for the Gauss–Newton curvature, so the per-row curvature along $e_j$ is $\kappa_j=\tau_j/c_T$.

**Proposition 7 (boundary damping).** Take the damped-inverse shape $y_j=a/(\tau_j+\theta)$ normalized by
$\sum_j\nu\tau_jy_j^2=1$, so that $a=a(\theta):=\bigl(\nu\sum_j\tau_j/(\tau_j+\theta)^2\bigr)^{-1/2}$. The direction with
$\tau_j=\theta$ relaxes over the run by $z_\theta=aS/c_T$. Requiring $z_\theta=z_0$ gives

$$\nu\sum_j\frac{\tau_j}{(\tau_j+\theta)^2}=\Bigl(\frac{S}{z_0\,c_T}\Bigr)^2 .\tag{13}$$

*Proof.* At $\tau_j=\theta$ the per-row curvature is $\kappa_\theta=\theta/c_T$ and the gain is $y_\theta=a/(2\theta)$.
The run applies the gain $y_\theta s_p(t)$ at step $t$, so the relaxation number of Section 1 is
$z_\theta=2\kappa_\theta y_\theta S=aS/c_T$. Setting it to $z_0$ and squaring the normalization gives (13). ∎

The left side of (13) falls monotonically from $\nu\sum_j1/\tau_j$ at $\theta=0$, so (13) has one root $\theta>0$ if and
only if $\nu\sum_j1/\tau_j>(S/(z_0c_T))^2$. Otherwise no direction can be relaxed only to $z_0$ within the step norm.
On a power law with $p=1$ (Section 6), (13) has the closed form

$$\theta=\frac{z_0\,c_T}{S}\sqrt{\frac{\nu\,\Lambda(d/k_\star)}{\ln d+\gamma}\operatorname{tr}T},\qquad k_\star=\frac{\operatorname{tr}T}{(\ln d+\gamma)\,\theta},\tag{14}$$

which the optimizer can evaluate online as a fixed point in the slowly varying factor $\Lambda$.

**The value of $z_0$.** On the direction at $\tau_j=\theta$ the optimum of Section 4 has relaxation $z(1;Z)$, the
universal function of Section 6 at $u=1$, with $Z=\tfrac32T\bar\sigma$. Where the drained noise price is small, it is
the Lambert value $W_0(Z)$ (Corollary 3). For $Z\gg1$,

$$z_0=W_0(Z)=\ln Z-\ln\ln Z+o(1),$$

so $\bar\sigma$ enters $\theta$ only logarithmically. For $Z\lesssim1$ the boundary direction is in the slow regime,
$z(1;Z)\approx Z/2$, and the dependence is linear again. The default $z_0=1$ is the e-fold relaxation, and it equals
the optimum's $z(1;Z)$ at $Z\approx3.9$.

**Table 6.** $z_0$ against $\bar\sigma$ for a run of $T=9000$ steps.

| $\bar\sigma$ | $Z$ | $z(1;Z)$ | $W_0(Z)$ |
|---|---|---|---|
| 1e-5 | 0.14 | 0.065 | 0.12 |
| 1e-4 | 1.35 | 0.50 | 0.68 |
| 3e-4 | 4.05 | 1.03 | 1.21 |
| 5e-4 | 6.75 | 1.34 | 1.50 |
| 1e-3 | 13.5 | 1.81 | 1.94 |
| 1e-2 | 135 | 3.57 | 3.62 |
| 1e-1 | 1350 | 5.49 | 5.50 |

Over the three decades $\bar\sigma\in[10^{-4},10^{-1}]$, $z_0$ changes 11×, against 1000× for the amplitude of the slow
law. $\theta$ from (13) scales close to linearly in $z_0$ at $p\approx1$ (Section 6, elasticity 1.0–1.3), so the
uncertainty in $\theta$ from an unknown $\bar\sigma$ in that range is about one decade. Over the window estimate
$\bar\sigma=3$–$5\times10^{-4}$ it is a factor of 1.7 (Table 7).

**Toy check.** The toy knows its own curvature scale, so (13) is evaluated there with $c_T=c$. The damped inverse at
the boundary $\theta$ loses 1.1% ($c=30$) and 0.1% ($c=300$) against the exact optimum with $z_0=1$, and 1.3% and
0.4% with $z_0=z(1;Z)$. The damped inverse at the optimum's multiplier $\theta^\star$ loses 3.0% and 1.3%
(Table 1). Within the damped-inverse family the boundary value is the better choice: $\theta^\star$ is the multiplier
of the unrestricted optimum, not the best damping of the restricted shape.

**Table 7.** The boundary damping on the measured spectra (Section 6 data; $N_{\rm tok}=16\times2048$, so
$c_T=7.8\times10^{-3}$). Ratios are to the derived per-side $\theta$ (rule R1), median over sides, with the q90/q10
spread in brackets. Columns:
- $z_0=1$: the root of (13); $p=1$ form: (14) at $z_0=1$;
- $\bar\sigma$ columns: (13) with $z_0=z(1;Z)$ at the window estimates;
- $f$: trace fraction above the boundary $\theta$ at $z_0=1$;
- no root: share of sides on which (13) has no positive root at $z_0=1$;
- full law: the root of (11) with the same Fisher curvature at $\bar\sigma=4\times10^{-4}$, over the boundary $\theta$
  at the same $\bar\sigma$, on a subsample of 27–28 sides.

| state | $z_0=1$ | $p=1$ form | $\bar\sigma=3\times10^{-4}$ | $\bar\sigma=5\times10^{-4}$ | $f$ | no root | full law / boundary |
|---|---|---|---|---|---|---|---|
| cand s2000 | 0.25 [15] | 0.29 | 0.27 | 0.46 | 0.96 | 0.11 | 2.5 |
| cand s4500 | 0.22 [18] | 0.24 | 0.24 | 0.40 | 0.96 | 0.08 | 2.6 |
| cand s7500 | 0.11 [25] | 0.13 | 0.12 | 0.19 | 0.95 | 0.08 | 2.6 |
| cand s8500 | 0.04 [39] | 0.04 | 0.04 | 0.07 | 0.95 | 0.08 | 2.6 |
| L1 s4500 | 0.17 [15] | 0.20 | 0.18 | 0.31 | 0.95 | 0.08 | 2.5 |
| L1 s8500 | 0.03 [28] | 0.03 | 0.03 | 0.05 | 0.95 | 0.08 | 2.5 |

What Table 7 shows, as a check and not a fit:
- At mid-run the boundary $\theta$ is 0.2–0.5× the derived (myopic) $\theta$ in median, so the two agree in order of
  magnitude. The per-side ratio spreads 15–40× (q90/q10), so they disagree side by side.
- The boundary $\theta$ is nearly constant over the run: its per-side median rises 1.35× from s2000 to s8500
  (`boundary.log`), through the drift of the spectrum. The derived $\theta$ rises about 6× over the same interval,
  following $1/s_p$, which is why the ratio falls.
- The boundary sits deeper in the spectrum than the derived $\theta$: $f\approx0.95$ and $k_\star\approx1100$,
  against $f\approx0.84$ and $k_\star\approx300$ at mid-run.
- The $p=1$ form (14) is within 15% of the root of (13).
- The full law (11) puts the unrestricted multiplier 2.5× above the boundary value at every state, the same direction
  as on the toy.
- With the Fisher curvature, 8–11% of sides have no root. With the (A3) calibration of Section 6, which is 40× below
  the Fisher value ($c_T^{\rm A3}/c_T^{\rm F}=0.022$–0.030), most sides would have none.

**Dependences.**
- Learning rate and horizon: $\theta\propto c_T/S\propto1/(\varepsilon_0T)$ at a fixed spectrum, through the run's
  step-norm sum. A larger or longer run moves the boundary to lower curvature and gives more contrast.
- Spectrum: $\theta\propto\sqrt{\operatorname{tr}T}$ at $p=1$, with $d$ only through $\sqrt{\Lambda/(\ln d+\gamma)}$.
- Batch: $\theta\propto c_T\propto1/N_{\rm tok}$ at fixed $S$ and $T$.
- Time: (13) uses the whole run's $S$, so $\theta$ is constant under (Shape) up to the drift of $T$. Using the remaining
  sum instead (Remark 4) makes $S$ fall to zero at the end of the decay and $\theta$ grow as $1/\eta$.
- Loss scale: multiplying the loss by $\lambda$ scales $\tau_j$ by $\lambda^2$ and the curvature by $\lambda$, so the
  Fisher identity $\kappa_j=N_{\rm tok}\tau_j/r$ holds only for the log-loss in nats. With $S$ fixed by the
  normalized step, $\theta\propto\sqrt{\operatorname{tr}T}\propto\lambda$ while $\tau_j\propto\lambda^2$, so the rule is
  not invariant to rescaling the loss. That is intended, because the Fisher identity sets the noise temperature only at
  the log-likelihood scale.

**Assumptions of Proposition 7.** Status words as in Section 2.

| label | condition | status |
|---|---|---|
| (Fisher) | per-step gradient covariance $=H/N_{\rm tok}$ along each direction | assumed: independent tokens and $F=H$; correlated tokens raise $c_T$. The A3 calibration against the whole-network Gauss–Newton is 40× lower (Table 7), so this is the input with the largest uncertainty |
| (Own) | a side's relaxation uses its own curvature only | assumed; the gap between the Fisher value and the network calibration is a measure of the cross-layer term it drops |
| (Bnd) | the damped inverse matches the optimum at the one direction $\tau_j=\theta$ | derived as a matching condition, not an optimum; on the toy it is within 1.1% of the exact optimum |
| $z_0$ | $z_0=1$, or $z(1;Z)$ when $\bar\sigma$ is known | derived up to the logarithm of $\bar\sigma$ (Table 6) |
| (Shape), (Init), (Lin), (E), (DC) | as in Section 2 | as in Section 2 |
| (NT) | $n_j=\tau_j$ and the signal dropped from the norm | derived from the noise share of the step |
| $N_{\rm tok}$ | $16\times2048$ tokens per step, every position counted | from the run configuration; padding or masked positions would lower it |

## 8. Consequences for the real optimizer

What $\theta$ depends on, from (6) and (7):
- schedule totals $S$ and $c_1$, through $\bar\varepsilon=c_1/S$, known in advance;
- the noise spectrum $n_j$, which the sketch of $T$ estimates online, and through (7) only its trace;
- the drift signal-to-noise ratio $\bar\sigma$ of the persistent part of the gradient, which is not measured per
  side (`docs/plans/damped_inverse_case.md`, floor finding);
- the curvature scale relative to $T$, $\kappa_j/\tau_j$, which enters only through the transition (4) and the stiff
  form (5). It is not estimated online.

In the slow regime with uniform signal-to-noise ratio and $\theta\gg\kappa_j$, the only unknown constant is
$\bar\sigma$, and (7) has the form $G\sqrt{\operatorname{tr}T}$ with $G=\bar\sigma\sqrt\nu/\bar\varepsilon$.
- The form $\theta=G\sqrt{\operatorname{tr}T}/s_p$ of `damped_inverse_case.md` divides by the current step norm
  $s_p(t)\propto\varepsilon_t$, which is the per-step myopic damping. Under (Shape) the consistent form divides by the
  schedule's $\bar\varepsilon$ instead, and $\theta$ is constant up to the drift of $\operatorname{tr}T$ and
  $\bar\sigma$ (in curvature units, so a conversion $\kappa_j/\tau_j$ is needed to place it on $T$).
- A time-independent $G\sqrt{\operatorname{tr}T}$ with constant $G$ also needs $\bar\sigma$ constant over the run.
- Once directions are stiff, (7) overstates $\theta$, and the gains on stiff directions follow (5), which needs the
  curvature scale as a second constant. By (4), with $\bar\sigma=0.05\nu$ and $T=9000$, $\tfrac32T\bar\sigma\approx47$,
  so every direction with $\kappa_j\gtrsim\theta/47$ is past the transition under (Init). Whether the measured
  directions are stiff depends on that signal model (open link 1).

## 9. Open links

1. **Signal model.** (Init) treats the signal as an initial displacement consumed as the direction relaxes. A moving
   minimum supplies persistent signal (Remark 5), and the two models give opposite gains on stiff directions:
   inverse curvature under (Init), no contrast under (Pers). The 40-step windows support neither consumption nor its
   absence (`optimal_metric.md` §5h item 9). This is the main open link.
2. **Fixed shape.** (Shape) holds one shape over the run. Remark 4 shows that re-optimizing over the remaining
   horizon restores a $1/\varepsilon_t$ damping, so the time dependence of the true optimum is not settled here.
3. **Own curvature only.** (Own) drops the cross-layer cost, which is most of the second-order cost on the real
   network (`optimal_metric.md` §5, §9).
4. **Linear step.** (Lin) replaces the polar step by a linear gain. The deployed gain is
   $\Gamma(Y)\circ Y$ with a damping $\Gamma$ of 0.40–0.76 on noisy directions (`msign_det_equiv.md`).
5. **Momentum near the edge.** (DC) and Lemma 3 hold below the momentum edge. The over-budget toy shows the
   continuum forms failing where the optimum approaches the edge, which the real top modes reach early in the decay
   (`optimal_metric.md` §9b).
6. **Constant statistics.** $\kappa_j$, $n_j$ and $\mathrm{SNR}_j$ are held constant over the schedule. On the real
   runs they drift, fastest early in training.
