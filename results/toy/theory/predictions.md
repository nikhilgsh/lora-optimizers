# Theory predictions for the toy program (short note)

Derivation and checks: `results/toy/theory/derivation.md`. Per-mode recursion: `results/toy/theory/permode_cf.py`;
random search over fixed quadratics: `results/toy/theory/search_regime.py` → `search_regime.json`.

## Symbols

- $U$: merged first-order step, $S=\|U\|_F$, $\bar S$ its run mean; probe $f(t)=at+bt^2$, $t^*=-a/(2b)$.
- $D=-(a+b)$: mean per-step decrease of the probe loss in the late window.
- $F$: the noise floor, $F=\tfrac12\langle H,\Sigma\rangle$ at the end of the run.
- $\nu=\mathrm d\ln F/\mathrm d\ln\bar S$: the floor's exponent.
- $\beta_{\rm p}=-\partial L_{\rm mean}/\partial\ln\bar S$: progress per e-fold of $\bar S$ at fixed $T$, where $L_{\rm mean}$ is the loss of the averaged iterate.
- $\omega_{\rm eff}=\beta_{\rm p}/(TD)$: the share of the late descent that runs on the $\bar S$-clock.
- $s_m=(1-\beta_1)/(1+\beta_1)$: the EMA-momentum variance factor, $1/19$ at $\beta_1=0.9$.
- $\langle\lambda\rangle_C=\operatorname{tr}(HC)/\operatorname{tr}C$, with $H$ the curvature and $C$ the gradient-noise covariance, both in the step metric.
- $\ell$: the per-mode effective rate, with $\tau_C=1/(2\ell\langle\lambda\rangle_C)$ the iterate's noise relaxation time in steps at that rate.

## P1. The value of $t^*$ at $\eta^*$ (derived; checked in the per-mode model)

$$t^*(\eta^*)-\tfrac12=\frac{D^*}{2b^*}=\frac{\nu F^*}{2\,\omega_{\rm eff}\,T\,b^*}
=\frac{\nu\,\tau_C}{2\,\omega_{\rm eff}\,s_m\,T}.$$

- The first equality is an exact identity.
- The second uses only the optimality condition $\beta_{\rm p}=\nu F^*$.
- The third uses the stationary per-mode closure $b=s_mF/\tau_C$, which holds to within 3% in `permode_cf.py`.

**Toy requirement.** To land at $t^*(\eta^*)\approx0.6$ with $\beta_1=0.9$, $T=2000$ and $\nu=1$–2, the toy needs
$\tau_C/(\omega_{\rm eff}T)\approx(0.5$–$1)\times10^{-2}$. Two conditions follow:
- the floor must equilibrate within about 10–20 steps at $\eta^*$;
- the modes still carrying signal at $T$ must be about 2–3.5 decades flatter than $\langle\lambda\rangle_C$:
  $\langle\lambda\rangle_C/\lambda_T\approx\nu/(2\,\omega_{\rm eff}\,s_m\,(t^*-\tfrac12))$, with $\lambda_T=1/(2\ell^*T)$.

The toy F's $t^*\approx8$–11 is 16–20 times the toy v0's value of about 0.5 above $\tfrac12$. That ratio is the $1/s_m=19$ factor of the formula.

**Measurement for the toy agents.** Compute $\tau_C$ and $\omega_{\rm eff}$ at $\eta^*$ and check the formula. If it holds, the toy's large $t^*$ means that its floor is not stationary ($\tau_C$ of order $T$).

## P2. $p<2$ with a fixed landscape: only through the factor state (revised after the H3 toy N4)

$$p=2+\frac{\mathrm d\ln\kappa}{\mathrm d\ln\bar S},\qquad \kappa=\frac{2b}{\bar S^2}.$$

**What still holds.**
- If the step is a fixed per-mode map of the momentum, a fixed $H$ and $C$ give $p\ge2$.
- Evidence: 152 power-law quadratics with an interior optimum; the smallest $p$ among those with $t^*(\eta^*)<0.8$ was 2.00.

**What the first version got wrong.** It said that no linear MSE toy can reach $p<2$. LoRA breaks the per-mode assumption: $U=\mathrm dB\,A+B\,\mathrm dA$ passes through the factor state, and that state depends on $\eta$. N4 has $p=1.64$ with fixed $H$.

**Mechanism, derived and checked** (`factor_state_sim.py`, which reproduces N4 on CPU):
- **The output side does not move.** $\kappa_{\rm out}=\operatorname{tr}(W^\top\Omega W)/r$, with $W=\operatorname{polar}(m_B)$, stays at 16.0 ± 0.1 (r16) and 2.9 (r256) over 27× in $\eta$. A leverage model gives 15.1 and 2.76 with no fit.
- **$A$'s rows lose their initial mass, stiffest directions first.** Along $\Sigma$-mode $j$ the retained amplitude of $A_0$ is $c_j=e^{-\lambda_j\Lambda}$, saturating at the stiff end, with
  $$\Lambda=\sum_t\frac{\rho_t\,\bar b_t}{\sqrt{s_m s\operatorname{tr}\Sigma}}\propto\eta^{1.4\text{–}1.7},$$
  where $\bar b$ is the typical eigenvalue of $(B^\top\Omega B)^{1/2}$.
  - $\|A\|_F$ falls with $\eta$: at r16 it goes 4.02 → 2.94 at $4\eta^*$.
  - The noise mass grows in proportion to $\lambda_j$ and then flattens. So it sits in **stiff** directions, not flat ones: $A$ retreats to the flat directions rather than diffusing into them.
- **$\kappa_{\rm in}(A)=\operatorname{tr}(A\Sigma A^\top)/\|A\|^2$ falls**: 1.42 → 0.63 at r16 between $\eta^*/2$ and $4\eta^*$. This gives $p=1.63$.
- **Freezing $A$ makes $\kappa$ flat (15.9) and $p=2.00$.**
- **Rank.** $\Lambda$ at a fixed $\eta$ is about the same at both ranks. The toy's r256 $\eta^*$ is 5× lower, so $\Lambda(\eta^*)$ is 0.02 against 0.16, $A$ is not eroded at the r256 optimum, and $p_{256}$ is 1.84–1.88. Rule: the rank with the smaller $\Lambda(\eta^*)\operatorname{Var}(\lambda)/\langle\lambda\rangle$ has $p$ closer to 2.
- **$\Omega$ exponent.**
  - At $\Omega^2$ r16, $b$ is carried by the $A$ rows paired with the top 1–2 output modes. Those rows hold signal, so $p=1.96$ although $\kappa_{\rm in}$ falls.
  - $\Omega=I$ gives $p=1.87$.

**Toy requirement.** $p\approx1.3$ at a given rank needs $A$ to be eroded at that rank's $\eta^*$, that is, $\Lambda(\eta^*)\lambda_{\rm mid}\gtrsim1$, with $b$ carried by the eroding rows.

## P3. Three channels for $p<2$, and the test that separates them

1. **Factor state** (P2): derived and checked in the toy.
2. **Edge pinning** (conjecture): $p\approx1+w_{\rm free}$, with top curvatures moving as $1/\eta$.
3. **Noise-regulated curvature** (conjecture): $\langle\lambda\rangle_C$ moves as $\eta^{-0.7}$ while the top stays flat.

Discriminators, in order:
- **(a) A freeze-$A$ ladder.** Channel 1 predicts $p\to2$ (checked in the toy); channels 2 and 3 predict no change.
- **(b) Cross-evaluation.** Evaluate $\kappa$ for run $i$'s step under run $j$'s Hessian. If it follows the step, the channel is 1; if it follows the Hessian, 2 or 3.
- **(c) Lanczos along the ladder.** Top eigenvalues against $\langle\lambda\rangle_C$ separates 2 from 3.

**Real-model prediction** (M6, from existing adapters plus $\Sigma_x$):
- $\operatorname{tr}(A_T\Sigma_xA_T^\top)/\|A_T\|_F^2$ falls with $\eta$, with elasticity in $\bar S$ of about $p-2$ if channel 1 is all of $p$.
- $\|A_T\|_F$ decreases with $\eta$.
- At $\eta^*$, the r256 erosion $\Lambda$ is about 0.1× r16's. This follows from $\eta^*$ ratio 0.5, $\sigma_{\max}(A_0)$ ratio 0.74, and per-direction $\|B\|$ ratio 0.25 at shared $\|BA\|^*$.
- So channel 1 predicts $p_{256}$ much closer to 2 than $p_{16}$. The real values 1.35 against 1.23 then mean a landscape channel carries part of $p$ at r256.
- Caveat: real PoLoRA's diagonal $Q$ whitening of the $A$ step may weaken channel 1.

## P4. $\bar S^*$ (derived from the optimality condition)

$$\bar S^{*\,\nu}=\frac{\beta_{\rm p}}{\nu\,q},\qquad q=F/\bar S^\nu.$$

- With $\nu=2$ this is the ansatz in `docs/notes/shared_step_size.md` §2.1.
- The value is shared across rank if and only if $\beta_{\rm p}/q$ does not depend on rank.
- $\mathrm d\ln\bar S^*/\mathrm d\ln T=\nu^{-1}\,\mathrm d\ln\beta_{\rm p}/\mathrm d\ln T$. For a power-law progress term $A(\bar S^\omega t)^{-\alpha}$ this gives $\bar S^*\propto T^{-\alpha/(\nu+\omega\alpha)}$. The real exponent of about $-0.1$ means $\alpha\approx0.1$–0.25.
