# Time-varying per-direction gains on a linear decay

The question is how the optimal per-direction gains of a LoRA side should change along a linear learning-rate decay
when the target is the expected final loss. The answer, under the noisy-quadratic model of Section 1:

- The optimal gain is a damped inverse in the *surviving* curvature $\kappa_jD_j(t)$, multiplied by the current
  displacement-to-noise ratio of the direction (Proposition 1). The damping $\theta(t)$ is fixed at each step by the norm
  constraint.
- $\theta(t)$ rises along the decay and diverges at its end like $1/\varepsilon(t)$. An exact two-sided bound pins it to
  $\varepsilon_*(t)/\varepsilon(t)$ within the curvature range, with $\varepsilon_*$ nondecreasing (Proposition 3).
- In the slow-mode limit the time-varying optimum *is* the myopic rule (Corollary 4), so the $1/\varepsilon$ rise of the
  myopic damping is the correct time dependence, not an artifact of myopia. What the myopic rule gets wrong is the level
  of $\theta$ and its inputs: it ignores signal consumption and the survival factor $D_j$.
- On the toy (Section 4), time variation buys 0.16% of final loss over the best fixed shape at the reference
  configuration. Every partial or estimated time-varying rule tested loses more than that.

The fixed-shape companion is `docs/notes/nonmyopic_metric.md` (being written in parallel); its toy is
`results/nonmyopic/toy.py`, whose configurations this note reuses.

## 1. Model

Fix one LoRA side and work in the eigenbasis of its gradient second moment $T$. Each direction $j$ is an independent
noisy quadratic, and $\varepsilon(t)$ carries the whole step scale.

| symbol | meaning |
|---|---|
| $\kappa_j$ | curvature of direction $j$ (`h` in the code) |
| $n_j$ | per-gradient noise variance; $n_j\approx\tau_j$, the eigenvalue of $T$, since the step is noise-dominated |
| $x_{j0}$ | initial displacement; the initial gradient signal is $s_j^2=\kappa_j^2x_{j0}^2$, and $\mathrm{SNR}_j:=s_j^2/n_j$ |
| $\varepsilon(t)=\varepsilon_0(1-t/T_{\rm end})$ | learning rate on the linear decay, $T_{\rm end}$ the horizon |
| $y_j(t)$ | gain shape; the per-step gain is $\varepsilon(t)y_j(t)$ |
| $\nu$ | noise reduction of the EMA-Nesterov filter, $0.0706$ at $\beta=0.9$ |
| $u_j(t):=\mathbb E[x_j^2]$ | displacement energy, mean squared plus fluctuation |

The merged Frobenius rule fixes the shape's noise norm at every step,

$$\nu\sum_jn_jy_j(t)^2=1 .\tag{N}$$

The steps from the discrete recursion to the control problem:

$$\begin{aligned}
u_j(t+1)&=(1-\varepsilon y_j\kappa_j)^2u_j+\varepsilon^2y_j^2n_j
&&\text{exact, SGD on the quadratic}\\
\dot u_j&=-2\varepsilon y_j\kappa_ju_j+\varepsilon^2y_j^2n_j
&&\text{approx: drops }\varepsilon^2y_j^2\kappa_j^2u_j\text{ against }\varepsilon^2y_j^2n_j\text{ and }(\varepsilon y_j\kappa_j)^2\text{ terms of the drain}\\
L&=\tfrac12\sum_j\kappa_ju_j(T_{\rm end})
&&\text{exact, the expected final loss above the minimum}
\end{aligned}$$

The control problem is to minimize $L$ over the functions $y_j(t)\ge0$ subject to (N) at every $t$.

**Assumptions.**

- (A1) One basis diagonalizes curvature, noise, signal and the norm weights. *Assumed*, inherited from
  `optimal_metric.md` (E).
- (A2) Momentum enters only through $\nu$ in (N). *Checked on the toy*: scoring every rule with the exact EMA-Nesterov
  recursion leaves the order of the rules in Table 3 unchanged; the largest shift is the online rule's.
- (A3) The step is linear in the gradient. *Contradicted* on the real optimizer, whose polar map damps high-noise gains
  (`msign_det_equiv.md`).
- (A4) The signal is an initial displacement that the step consumes, with no persistent drift. *Assumed*; it is
  (Cons) of `optimal_metric.md`, the alternative to persistent signal.

## 2. Optimality conditions

**Proposition 1 (stationary gains).** Let $D_j(t):=\exp\bigl(-2\kappa_j\int_t^{T_{\rm end}}\varepsilon y_j\,ds\bigr)$, the
share of displacement energy present at $t$ that survives to the end. An optimal control satisfies, at every $t$,

$$y_j(t)=\frac{\kappa_ju_j(t)}{\varepsilon(t)\,n_j}\cdot\frac{\kappa_jD_j(t)}{\kappa_jD_j(t)+\theta(t)},\qquad\theta(t)>-\min_j\kappa_jD_j(t),\tag{1}$$

with $\theta(t)$ the unique value that makes (1) satisfy (N).

*Proof.* With costate $\lambda_j$ for $u_j$ and multiplier $\mu(t)$ for (N), the Hamiltonian and its conditions are

$$\begin{aligned}
\mathcal H&=\sum_j\lambda_j\bigl(-2\varepsilon y_j\kappa_ju_j+\varepsilon^2y_j^2n_j\bigr)+\mu\Bigl(\nu\sum_jn_jy_j^2-1\Bigr)
&&\\
\dot\lambda_j&=-\partial_{u_j}\mathcal H=2\varepsilon y_j\kappa_j\lambda_j,\quad\lambda_j(T_{\rm end})=\tfrac12\kappa_j
&&\Rightarrow\ \lambda_j=\tfrac12\kappa_jD_j\\
0&=\partial_{y_j}\mathcal H=-2\lambda_j\varepsilon\kappa_ju_j+2y_j\bigl(\lambda_j\varepsilon^2+\mu\nu\bigr)n_j
&&\Rightarrow\ y_j=\frac{\lambda_j\varepsilon\kappa_ju_j}{n_j(\lambda_j\varepsilon^2+\mu\nu)}
\end{aligned}$$

Substituting $\lambda_j$ and $\theta:=2\mu\nu/\varepsilon^2$ gives (1). $\mathcal H$ restricted to the sphere (N) has its
minimum where every coefficient $\lambda_j\varepsilon^2+\mu\nu$ is positive (the trust-region condition), which is the
bound on $\theta$. On that range the norm of (1) falls strictly from infinity to zero as $\theta$ rises, so one $\theta$
meets (N). ∎

The first factor of (1) is the unconstrained one-step minimizer of the projected final loss; it does not depend on
$D_j$. The second factor damps it, so (1) is a damped inverse in the surviving curvature $\kappa_jD_j$. At $\theta=0$
the squared norm of (1) is $\varepsilon_g^2/\varepsilon^2$, with

$$\varepsilon_g(t):=\Bigl(\nu\sum_j\kappa_j^2u_j(t)^2/n_j\Bigr)^{1/2},$$

so $\theta(t)>0$ exactly when $\varepsilon(t)<\varepsilon_g(t)$, the learning rate at which the greedy step fills the
budget.

**Lemma 2 (projected loss is nondecreasing).** $Q_j:=\lambda_ju_j=\tfrac12\kappa_jD_ju_j$, the share of the final loss
already fixed by the state at $t$, obeys

$$\dot Q_j=\dot\lambda_ju_j+\lambda_j\dot u_j=\lambda_j\varepsilon^2y_j^2n_j\ \ge0 .$$

**Proposition 3 (bounds on the damping).** Let

$$\varepsilon_*(t):=\Bigl(4\nu\sum_j\kappa_j^2Q_j(t)^2/n_j\Bigr)^{1/2}=\Bigl(\nu\sum_jn_j\hat s_j(t)^2\Bigr)^{1/2},\qquad\hat s_j:=\frac{\kappa_j^2D_ju_j}{n_j}.$$

Then $\varepsilon_*$ is nondecreasing, and

$$\frac{\varepsilon_*(t)}{\varepsilon(t)}-\max_j\kappa_jD_j(t)\ \le\ \theta(t)\ \le\ \frac{\varepsilon_*(t)}{\varepsilon(t)}-\min_j\kappa_jD_j(t).\tag{2}$$

*Proof.* Monotonicity follows from Lemma 2. Writing (1) through $Q_j$ and inserting it in (N),

$$y_j=\frac{2\kappa_jQ_j}{\varepsilon n_j(\kappa_jD_j+\theta)},\qquad\varepsilon^2=4\nu\sum_j\frac{\kappa_j^2Q_j^2}{n_j(\kappa_jD_j+\theta)^2}.$$

Replacing every $\kappa_jD_j+\theta>0$ by its smallest or largest value bounds the sum, giving
$\theta+\min_j\kappa_jD_j\le\varepsilon_*/\varepsilon\le\theta+\max_j\kappa_jD_j$. ∎

The width of (2) is at most $\max_j\kappa_j$. So once $\theta$ exceeds the curvature range, which happens before the
end of any decay to zero, $\theta(t)\approx\varepsilon_*(t)/\varepsilon(t)$ and grows at least as $1/\varepsilon(t)$. Since
$\varepsilon_*$ never falls, $\theta$ rises at least about as fast as $1/\varepsilon$ in that regime. Before it, (2) allows a
dip, and the over-budget toy shows one (Section 4).

In the late regime $\theta\gg\kappa_j$, and (1) becomes $y_j\propto\hat s_j$: the shape follows the surviving
displacement signal-to-noise ratio and loses its curvature inverse.

**Corollary 4 (slow-mode limit).** If no direction relaxes ($D_j\approx1$) and the injected fluctuation is small against
the initial displacement ($u_j\approx x_{j0}^2$), then (1) becomes

$$y_j(t)=\frac{\mathrm{SNR}_j}{\varepsilon(t)\bigl(\kappa_j+\theta(t)\bigr)},\qquad\varepsilon_*=\varepsilon_{\rm my}:=\Bigl(\nu\sum_jn_j\mathrm{SNR}_j^2\Bigr)^{1/2}.$$

This is the myopic optimum of `optimal_metric.md` (Proposition 1) evaluated at the current $\varepsilon(t)$, with
$\varepsilon_{\rm my}=\bar\sigma\sqrt{\nu\operatorname{tr}T}$ at flat $\mathrm{SNR}_j=\bar\sigma$. The fixed-shape damping
$\bar\sigma\sqrt{\nu\operatorname{tr}T}\,S/\int\varepsilon^2$, with $S=\int\varepsilon$, is the same expression with
$\varepsilon(t)$ replaced by $\int\varepsilon^2/\int\varepsilon$.

The divergence of the myopic damping as $\varepsilon\to0$ is therefore exact in this limit. Away from it the level differs:
$D_j<1$ and the consumed signal make $\varepsilon_*$ smaller than $\varepsilon_{\rm my}$ (Table 1).

## 3. Status of each link

| link | status |
|---|---|
| discrete recursion for $u_j$ and the final loss | exact under (A1), (A3), (A4) |
| continuum dynamics | approx: drops terms of relative order $\varepsilon y_j\kappa_j$ and $\kappa_j^2u_j/n_j$; the numerics use the exact discrete recursion and its exact discrete costate |
| momentum through $\nu$ only | assumed (A2); checked on the toy |
| Proposition 1, Lemma 2, Proposition 3 | derived (exact for the continuum problem) |
| Corollary 4 | approx: the slow-mode limit $D_j\approx1$, $u_j\approx x_{j0}^2$ |
| $\theta\approx\varepsilon_*/\varepsilon$ late in the decay | derived from (2) once $\theta>\max_j\kappa_j$ |
| a closed form for $\theta(t)$ before that | none: $\varepsilon_*$ and $D_j$ depend on the whole solution |

## 4. Numerical check

**Setup.** The configurations reuse `results/nonmyopic/toy.py`. Every loss is the exact discrete SGD loss, and Table 3
also gives the momentum loss.

| quantity | value |
|---|---|
| directions $d$ | 200 |
| spectrum | $\tau_j=j^{-1.2}$, $n_j=\tau_j$, $\kappa_j=\tau_j/c$ |
| signal | $s_j^2=0.05\,\nu\,n_jw_j$, 5% of the step's noise energy |
| schedule | $\varepsilon_0=1$, linear decay over 2000 steps |
| reference configuration | $c=30$, uniform $w_j=1$ |
| scattered signal | $c=30$, log-normal $w_j$ with unit log-spread |
| mostly slow modes | $c=300$, uniform |
| over budget | $c=3$, uniform: the budget exceeds what slow relaxation can use |

The rules compared, all normalized by (N) at every step:

- **per-step optimum**: forward-backward sweep of the discrete Pontryagin conditions, one shape per step. It is a
  stationary point; the direct optimizer below confirms it is the minimum except at $c=3$;
- **direct, $K$ blocks**: L-BFGS on $y$ piecewise constant in $K$ equal blocks, from two starting points; $K=1$ is the
  best fixed shape;
- **myopic**: Corollary 4's form at the current $\varepsilon(t)$, with the initial $\mathrm{SNR}_j$;
- **myopic with state**: (1) with $D_j=1$ and the current $u_j$;
- **online**: (1) with the current $u_j$ and $D_j$ estimated from the previous step's shape and the remaining schedule;
- **(1) at constant $\theta$**: (1) with the optimum's own $u_j$ and $D_j$ but one $\theta$ for all steps, best on a grid;
- **$1/n_j$**: polon's undamped inverse of $T$.

**θ(t) along the decay.** The two independent solvers agree. In every block of the noise-dominated configurations,
the $\varepsilon^2$-weighted block mean of the per-step $\theta(t)$ matches the block multiplier of the direct $K=20$
optimum to three significant figures, from either starting point (`tv.log`). In the same configurations $\theta(t)$ is
nondecreasing at every step, and (2) holds at every step of all four (`analyze.log`).

**Table 1.** $\theta(t)$ of the per-step optimum at $c=30$, uniform signal. $\varepsilon_*$ is defined in Proposition 3,
$\theta_{\rm my}$ is the myopic rule's damping, $\varepsilon_{\rm my}=1.84\times10^{-3}$.

| step | $\varepsilon$ | $\theta$ | lower bound (2) | upper bound (2) | $\theta\varepsilon$ | $\varepsilon_*/\varepsilon_{\rm my}$ | $\theta_{\rm my}$ |
|---|---|---|---|---|---|---|---|
| 0 | 1.0 | 2.0e-4 | −4.8e-4 | 2.2e-4 | 2.0e-4 | 0.135 | 7.4e-4 |
| 1000 | 0.5 | 4.2e-4 | −1.1e-2 | 5.7e-4 | 2.1e-4 | 0.166 | 1.9e-3 |
| 1800 | 0.1 | 2.7e-3 | −2.5e-2 | 3.4e-3 | 2.7e-4 | 0.188 | 1.3e-2 |
| 1950 | 0.025 | 1.2e-2 | −1.9e-2 | 1.4e-2 | 3.0e-4 | 0.190 | 6.5e-2 |
| 1999 | 0.0005 | 0.69 | 0.67 | 0.70 | 3.5e-4 | 0.190 | 3.7 |

- $\theta\varepsilon$ rises 1.7-fold while $\varepsilon$ falls 2000-fold, so $\theta(t)\approx\varepsilon_*(t)/\varepsilon(t)$
  is a close description over the whole decay, not only at its end.
- The myopic damping has the right time dependence and a level about five times too high. Its $\varepsilon_{\rm my}$
  exceeds $\varepsilon_*$ because it counts unconsumed initial signal and no survival discount.
- At $c=300$, $\theta\varepsilon$ rises by under 10%, the slow-mode limit of Corollary 4 with
  $\varepsilon_*\approx\varepsilon_{\rm my}/2$ (`analyze.log`).

**Over-budget configuration ($c=3$).** Directions relax deeply (median $2\kappa_j\int\varepsilon y_j\approx8$), so
$D_j$ underflows early in the run and the early shape barely affects $L$.

- The forward-backward sweep converges to a stationary point that the direct optimizer beats from both starting points,
  so the sweep's solution is not the minimum there.
- The bounds (2) still hold.
- The direct optimum's $\theta$ is near zero or slightly negative for most of the run and positive in the last blocks.

## 5. What time variation buys

**Table 2.** Gain in final loss of the direct optimum with $K$ time blocks over $K=1$, the best fixed shape. Each $K$
is warm-started from the previous row (`k_trend.log`).

| $K$ | gain at $c=30$ | gain at $c=3$ |
|---|---|---|
| 2 | 0.041% | 0.40% |
| 5 | 0.126% | 5.6% |
| 20 | 0.155% | 7.6% |
| 100 | 0.158% | 7.8% |

**Table 3.** Excess final loss over the per-step optimum, SGD recursion, with the momentum recursion in parentheses
where computed (`tv.log`).

| rule | $c=30$ uniform | $c=30$ scattered | $c=300$ |
|---|---|---|---|
| best fixed shape ($K=1$) | 0.159% (0.159%) | 0.233% (0.234%) | 0.003% (0.003%) |
| direct $K=20$ | 0.003% | 0.004% | 0.000% |
| myopic | 19.4% (19.4%) | 36.4% (36.3%) | 1.96% (1.94%) |
| myopic with state | 1.15% (1.08%) | 2.89% (2.72%) | 0.23% (0.21%) |
| online | 1.47% (1.01%) | 7.47% (6.33%) | 0.031% (0.021%) |
| (1) at constant $\theta$ | 0.46% | 0.60% | 0.009% |
| $1/n_j$ | 12.2% | 37.3% | 5.6% |

- Time variation buys at most 0.23% in the noise-dominated configurations, almost all of it from about five blocks.
- Every time-varying rule with an error in one input (no survival factor, a lagged survival factor, or a frozen
  $\theta$) does worse than the best fixed shape. Following the optimum's $u_j$ and $D_j$ while holding $\theta$ fixed
  costs three times the whole time-variation gain, so $u_j$, $D_j$ and $\theta(t)$ have to move together.
- The myopic rule's loss comes from its static inputs, not its rising damping. With the current state in place of the
  initial signal ("myopic with state") most of the loss disappears, and its $\theta$ still diverges as $1/\varepsilon$.
- In the over-budget configuration time variation buys 7.8%, because the fixed shape cannot both relax the fast
  directions early and stop injecting into them late.

**Within the damped-inverse family.** With static inputs, $y_j\propto1/(\kappa_j+\theta(t))$ with
$\theta(t)=\theta_0\varepsilon_0/\varepsilon(t)$ scores within 0.08 percentage points of the constant-$\theta$ version in
every noise-dominated configuration (`family.log`, $\theta_0$ on a grid of tenth-decade spacing). It is ahead only at the
reference configuration. Letting the damping rise as $1/\varepsilon$ is worth nothing unless the shape's other inputs
also move.

## 6. What an online optimizer would need

To follow (1), each step needs four inputs per direction and one scalar solve.

1. **The displacement energy $\kappa_j^2u_j$.** It is the gradient second moment minus the noise variance,
   $\kappa_j^2u_j=T_j-n_j$, and in a noise-dominated step it is a small difference of two large numbers. It needs a
   separate noise estimate, for example from the difference of two half-batch gradients.
2. **The noise variance $n_j$**, from the same estimator.
3. **The curvature $\kappa_j$**; under the noise-proportional-to-curvature assumption (A6) of `optimal_metric.md`,
   $\kappa_j=n_j/c$ with one scalar $c$.
4. **The survival factor $D_j(t)$.** It depends on the remaining schedule and on the optimizer's own future gains,
   $D_j=\exp(-2\kappa_j\int_t^{T_{\rm end}}\varepsilon y_j)$, so it requires a look-ahead fixed point. The one-step-lagged
   estimate of the online rule loses up to 7% in Table 3, more than the time variation gains.
5. **$\theta(t)$ itself is not an input.** Given the first four, it is the root of (N) in one scalar, and it rises as
   $1/\varepsilon$ automatically. The solve needs the absolute scale of the gains, so the optimizer must know $\varepsilon(t)$
   and $\nu$.

On this model the time-varying optimum is worth a fraction of a percent of final loss, and every approximation of its
inputs tested costs more than that. The best fixed shape of `nonmyopic_metric.md` remains the practical target. The
over-budget regime is the exception and the one place where a schedule-aware shape could pay.

## Provenance

All under `results/nonmyopic_tv/` (conda env `ffcv-pl`, CPU):

- `tv.py` → `tv.log`, `tv.json`, `tv_<config>.npz`: per-step optimum, direct block optima, rules, θ comparison.
- `analyze.py` → `analyze.log`: bounds (2), $\varepsilon_*$, $\theta\varepsilon$, monotonicity.
- `k_trend.py` → `k_trend.log`: loss against $K$.
- `family.py` → `family.log`: damped-inverse family with constant or $1/\varepsilon$ damping.
