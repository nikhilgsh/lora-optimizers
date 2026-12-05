# The final-loss optimal d-side metric: exact gradient and a coupled model on real statistics

**Status.** Revision 3, in progress; not yet audited. Revisions 1 and 2 derived a per-direction optimum and were
refuted by audit: 94–99.6% of the curvature a direction sees comes from other sides ($m_j$ = 16–256), so no
per-direction formula is a solution. This revision works with the whole network in function space, where the coupling
is explicit, and evaluates metrics on a model driven by the real per-side statistics.

## 1. Function-space form of the final loss

Linear step $w_s\leftarrow w_s-\varepsilon_tY_sg_s$ on all sides, per-step gradient $g=J^\top r+\xi$ with
$\operatorname{Cov}\xi=J^\top J/N_{\rm tok}$ (Fisher identity), $J_s$ the side's Jacobian to the outputs, $r$ the
output residual. Define the metric-weighted kernel

$$K:=\sum_sJ_sY_sJ_s^\top.\tag{1}$$

- The nonzero spectrum of $M=Y^{1/2}HY^{1/2}$ equals that of $K$ ($H=J^\top J$), so Proposition 1 of
  `theta_derivation.md` reads $L_{\rm noise}=(c_1/2N_{\rm tok})\operatorname{tr}f(K)$.
- The residual obeys $r_{t+1}=(I-\varepsilon_tK)r_t-\varepsilon_tJY\xi_t$, so the expected final loss
  $L_T=\tfrac12(|\mathbb Er_T|^2+\operatorname{tr}\operatorname{Cov}r_T)$ depends on the metric only through $K$.
- $\partial\operatorname{tr}f(K)/\partial Y_s=J_s^\top f'(K)J_s$: the coupling enters a side's gradient only through a
  sandwich of a whole-network operator.

Verified on a random three-side linear model (`results/fspace/identities.py`, `identities.log`): spectra agree to
9e-15; the sandwich gradient matches finite differences to 4e-10.

## 2. Exact metric gradient as a gradient autocovariance

With $\Phi_t=\prod_{t'=t+1}^{T-1}(I-\varepsilon_{t'}K)$,

$$\frac{\partial L_T}{\partial Y_s}=-\sum_t\varepsilon_t\,\mathbb E\bigl[J_s^\top\Phi_t r_T\,g_{s,t}^\top\bigr].\tag{2}$$

$J_s^\top\Phi_tr_T$ is the side's gradient after a further propagation by $\Phi_t$, so each term of (2) is a lagged
autocovariance of the side's own gradient, at a lag of twice the remaining cumulative step. Its noise part is
$\mathbb E[g_{s,t+\ell}g_{s,t}^\top]\ni-(\varepsilon/N_{\rm tok})J_s^\top K(I-\varepsilon K)^{\ell-1}J_s$, negative (the
restoring gradient), and its persistent-signal part is positive.

Verified: (2) matches finite differences of the exact moment recursion to 2–4e-9 on every side
(`results/fspace/adjoint.py`, `adjoint.log`); the lag identity holds to Monte Carlo error, halving at 4× samples
(`identities_4x.log`).

**Consequence.** With the per-side step norm $\operatorname{tr}(Y_sT_sY_s)$ fixed, stationarity is

$$T_sY_s+Y_sT_s=P_s/\lambda_s,\qquad P_s:=-\partial L_T/\partial Y_s,\tag{3}$$

a Lyapunov equation in two per-side statistics: the gradient second moment $T_s$ the optimizer already tracks, and a
schedule-weighted lagged gradient autocovariance $P_s$. No spectrum of $M$ enters. Damping-like behaviour arises where
the restoring part of $P_s$ outweighs its signal part.

## 3. Coupled model on real per-side statistics

Section 2 is exact but needs $P_s$; to evaluate metrics before building an estimator, the model below drives (1) with
the measured per-side statistics of polon s4500 (`results/matched_states/fx_s4500_polon.pt`: $\tau_j$, $n_j$, $s2_j$,
deployed gains, 224 sides).

**Structure (assumed).** Direction $u=(s,j)$ has output vector $\sqrt{\kappa_u}\,(c\,e_{\ell(u)}+\sqrt{1-c^2}\,e_u)$:
a shared output mode $\ell$ at the direction's τ-quantile within its side, plus an own channel. Per shared mode the
nonzero run relaxations are the eigenvalues of

$$G_\ell=(1-c^2)\operatorname{diag}(\zeta)+c^2\sqrt\zeta\sqrt\zeta^\top,\tag{4}$$

with $\zeta_u$ the own-side run relaxation of the side_traj convention. One constant, $c$.

**Calibration and out-of-sample checks** (`results/fspace/real_coupled_calib.log`). $c=0.610$ from the cross-fit
$\mu_2$ of the near-undamped metric th1e-08:

| check | model | measured |
|---|---|---|
| $\mu_2$ of th1e-06 | 9.24e9 | 8.88e9 ± 0.35e9 |
| head $m$, 28 sides (`results/head_xf/`) | 7.7–123, log-corr 0.90 | 16–256 |
| model / measured head $m$, median | 0.68 | — |
| $\mu_2$ of th0.01 / th1 | 6× / 34× over | — |

The last row bounds the model's scope: for strongly damped metrics the polar map breaks the linear-step premise
(measured only near polon), so the model is used for inverse-like metrics only.

**Signal.** The single-checkpoint signal $s2_j$ contains the noise floor's restoring gradient $H\delta$. The model
predicts its share with no new constant, $\mathrm{SNR}_{\rm floor,u}=2\sum_i(\hat a_u\cdot v_i)^2e_{z_i}(t)$: 31–61% of
the measured SNR in every z-band (`real_coupled_floor.log`). Persistent signal is taken net of it, coherent in the
shared mode.

**Drop check.** Predicted loss drop over steps 4500–9000 against the realized 0.0366 (`results/polon_seed1/ref.out`):
0.0835 with the raw $s2$, 0.0636 net of the floor (1.7×). Open; the cross-fit per-direction statistics
(`results/head_xf/dir_*.json`, job 7599145) replace the in-sample $s2$.

## 4. Metric comparison inside the model (running)

Final loss at $T$ with the global lr scale tuned per metric: polon/cand, the raw damped inverse $1/(\tau+\theta\bar\tau)$
on a decade grid, and the unrestricted per-direction optimum within ×8 of polon (`results/fspace/coupled_opt.py`,
analytic gradient checked against finite differences to 5 digits, `coupled_opt_check.log`).

## 5. Premise ledger

| premise | status |
|---|---|
| linear step | measured near polon (gain ratio 0.89–0.96); fails for strongly damped metrics (Section 3) |
| Fisher identity per direction, including the head | measured, 1.1–1.5 (`results/t_vs_gn/tables.md` Table 3) |
| statistics held at s4500 over the run | assumed |
| τ-quantile alignment of shared modes, one $c$ | assumed; checked by $\mu_2$ and head $m$ |
| signal coherent in the shared mode | assumed; the own-channel alternative overshoots the drop bound (2.75 nats) |
| per-side norm constraint | derived from `merged_fro_step` (separate A and B normalization) |
