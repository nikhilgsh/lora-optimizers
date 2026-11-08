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

## P2. A fixed curvature cannot give $p<2$ together with $t^*\approx\tfrac12$ (derived, plus a numerical search)

$$p=2+\frac{\mathrm d\ln\kappa}{\mathrm d\ln\bar S},\qquad \kappa=\frac{2b}{\bar S^2}=\sum_i\lambda_i\pi_i,$$

where $\pi_i$ is the share of step energy in mode $i$. When the step is dominated by stationary noise,
$\pi_i\propto c_i(s_m+\ell\lambda_i/2)$, so $\kappa$ does not decrease as $\ell$ grows, and $p\ge2$.

- Signal depletion can lower $\kappa$, but only when signal dominates the step energy, and then $t^*\gg\tfrac12$.
- Search over 152 random power-law quadratics with an interior optimum (exponents of $C$ and signal, noise level, spectral range, $\beta_1\in\{0,0.9\}$):
  - minimum $p$ among those with $t^*(\eta^*)<0.8$: $2.00$;
  - none with $p<1.6$ has an interior optimum.
- **Toy requirement:** $p\approx1.3$ needs a curvature that depends on the state, so that the curvature along the step falls with $\bar S$. A linear MSE toy with a fixed $\Sigma_x$ cannot do this, whatever its knobs.

## P3. What would produce $p\approx1.3$ (conjecture; one test decides it)

Edge pinning. Directions at the preconditioned stability edge have curvature $\lambda_{\rm edge}\propto1/\ell$, so they contribute $b\propto\bar S$.

$$p\approx1+w_{\rm free},$$

with $w_{\rm free}$ the share of $b$ from directions below the edge. The real $p=1.23$–1.35 would mean that 65–77% of $b$ comes from edge-pinned directions.

Toy implication: the toy needs a landscape that sharpens progressively (a nonlinear student, or a curvature that grows with $\|BA\|$) so that its top directions can sit at the edge. A linear-regression student cannot.

## P4. $\bar S^*$ (derived from the optimality condition)

$$\bar S^{*\,\nu}=\frac{\beta_{\rm p}}{\nu\,q},\qquad q=F/\bar S^\nu.$$

- With $\nu=2$ this is the ansatz in `docs/notes/shared_step_size.md` §5.
- The value is shared across rank if and only if $\beta_{\rm p}/q$ does not depend on rank.
- $\mathrm d\ln\bar S^*/\mathrm d\ln T=\nu^{-1}\,\mathrm d\ln\beta_{\rm p}/\mathrm d\ln T$. For a power-law progress term $A(\bar S^\omega t)^{-\alpha}$ this gives $\bar S^*\propto T^{-\alpha/(\nu+\omega\alpha)}$. The real exponent of about $-0.1$ means $\alpha\approx0.1$–0.25.
