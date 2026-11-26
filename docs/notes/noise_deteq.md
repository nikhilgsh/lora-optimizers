# Polar-step error of a damped, sample-estimated metric

Code: `lora_playground/noise_deteq.py` (`noise_deteq`, `j_small_r`, `small_r_kappa_form`, `delta_star`), tests
`tests/test_noise_deteq.py`, synthetic validation `python scripts/noise_deteq_validate.py --out results/noise_deteq/validate.json`,
real toy `scripts/diag/noise_deteq_toy_{spectra,compare,table}.py`. Builds on `docs/notes/polar_deteq.md` (J given A).

## Setting

- $T$ ($d\times d$, SPD): true metric, eigenvalues $\lambda_i$. Everything below is diagonal in $T$'s eigenbasis except the estimate.
- Estimate: $n$ rows $g_i \sim N(0,T)$, $S = \frac1n\sum_i g_i^\top g_i$, $\gamma = d/n$; damped $\hat Q = S + \mu I$, $\mu = \delta\,\mathrm{tr}S/d \approx \delta\,\overline{\lambda}$ ($\overline\lambda$ = mean eigenvalue; $\mathrm{tr}S/d$ concentrates).
- Reference metric $T_{\rm ref}$, eigenvalues $t_i$, commuting with $T$ (toy: $T_{\rm ref} = c_aT + c_bI$, the target damped as polon's diagonal; $\delta_{\rm ref} = c_b/(c_a\overline\lambda)$).
- Momentum $M = GT_{\rm ref}^{1/2}$, $G$ $r\times d$ iid $N(0,1)$. Step $\Delta = \mathrm{msign}(M\hat Q^{-1/2})\hat Q^{-1/2}$, reference $\Delta_{\rm ref} = \mathrm{msign}(MT_{\rm ref}^{-1/2})T_{\rm ref}^{-1/2}$.
- Geometry $W$ (diagonal): $\langle X,Y\rangle_W = \mathrm{tr}(XWY^\top)$. Frobenius $W=I$; T-weighted $W = T_{\rm ref}$ (what `damping_toy.py` uses). $F = T_{\rm ref}^{-1/2}WT_{\rm ref}^{-1/2}$, $F_i = w_i/t_i$.
- Error $J = 1 - \mathbb E\cos_W(\Delta,\Delta_{\rm ref})$. $A = T_{\rm ref}^{1/2}\hat Q^{-1}T_{\rm ref}^{1/2}$, $K = A^{-1}$.

## Result

**1. Reduction to traces (exact given polar_deteq).** polar_deteq's $J$ depends on $(a_j, w_j)$, $w_j = u_j^\top F u_j$, only through
$\sum_j w_j\varphi(a_j)$ and $\sum_j\varphi(a_j)$ for $\varphi(a) = a/(1+ma)$, i.e. through
$$g_F(m) = \mathrm{tr}\,F(K+m)^{-1},\qquad g_1(m) = \mathrm{tr}(K+m)^{-1},\qquad m \ge 0 .$$
Explicitly: $\tau$ solves $\tau g_1(\tau) = r$; $P_{\hat Q} = g_F(0) - g_F(\tau)$; $P_{\rm ref} = (r/d)\,\mathrm{tr}F$; $m_A(t)$ solves $t\,m + m g_1(m) = r$; $S_0 = d - m g_1(m)$;
$N = \pi^{-2}\int_0^\infty dt\, t^{-1/2}\, m_A\, g_F(m_A) \int_0^\infty ds\, s^{-1/2}/(s(1+m_I(s)) + S_0)$; $J = 1 - N/\sqrt{P_{\hat Q}P_{\rm ref}}$.

**2. Deterministic equivalent of the traces.** $(K+m)^{-1} = T_{\rm ref}^{1/2}(S + \mu + mT_{\rm ref})^{-1}T_{\rm ref}^{1/2}$, and for $B$ commuting with $T$,
$(S+B)^{-1} \simeq (B + T/(1+e))^{-1}$ (generalised Marchenko–Pastur / Silverstein). Hence
$$g_F(m) = \sum_i \frac{F_i t_i}{D_i(m)},\quad D_i(m) = \mu + m t_i + \frac{\lambda_i}{1+e(m)},\quad e(m) = \frac{\gamma}{d}\sum_i \frac{\lambda_i}{D_i(m)} .$$
No eigenvector-overlap (Ledoit–Péché) approximation is needed: the overlaps of $\hat Q$'s eigenvectors with $T$'s enter only through these first-order traces, which the equivalent gives directly. The small-$r$ limit needs $\mathrm{tr}(FA^2) = -g_F'(0)$, the derivative of the equivalent:
$g_F' = -\sum_i F_it_i\,(t_i - \lambda_i e'/(1+e)^2)/D_i^2$, $e' = -\frac{\gamma}{d}\sum_i \lambda_it_i/D_i^2 \big/ \bigl(1 - \frac{\gamma}{d}\sum_i \lambda_i^2/(D_i^2(1+e)^2)\bigr)$.

**3. Small $r$, closed form.** Let $\kappa = \mu(1+e(0))$ (effective damping), $x_i = \lambda_i/(\lambda_i+\kappa)$, $\phi_k = \mathrm{mean}(x^k)$. The fixed point is $e/(1+e) = \gamma\phi_1$, so $\mu = \kappa(1-\gamma\phi_1)$, and ($1+e$ cancels)
$$J_{\rm small} = 1 - \frac{\sum_i F_it_i/(\lambda_i+\kappa)}{\sqrt{\mathrm{tr}F\,\Bigl[\sum_i \frac{F_it_i^2}{(\lambda_i+\kappa)^2} + \frac{\gamma}{1-\gamma\phi_2}\,\mathrm{mean}\frac{\lambda t}{(\lambda+\kappa)^2}\,\sum_i\frac{F_i\lambda_it_i}{(\lambda_i+\kappa)^2}\Bigr]}} .$$
For $T_{\rm ref} = T$, $W = T_{\rm ref}$ ($J_{T,w} = 1 - \mathrm{mean}(c)/\mathrm{rms}(c)$, $c = \mathrm{eig}(\hat Q^{-1}T_{\rm ref})$):
$$J_{T,w} = 1 - \sqrt{\phi_1^2/\phi_2 - \gamma\,\phi_1^2}\,,$$
damping bias ($\phi_1^2/\phi_2 \le 1$, $=1$ at $\kappa = 0$) minus sampling noise ($\gamma\phi_1^2$).

**4. Noise-optimal damping $\delta^*(\gamma)$.** $\delta^* = \kappa^*(1-\gamma\phi_1(\kappa^*))/\overline\lambda$, $\kappa^* = \arg\max_\kappa(\phi_1^2/\phi_2 - \gamma\phi_1^2)$ (one-dimensional, needs only $T$'s spectrum). Small $\gamma$ ($\kappa^* \ll \lambda_{\min}$): expanding $x_i = 1 - \kappa/\lambda_i + \dots$,
$\phi_1^2/\phi_2 - \gamma\phi_1^2 = 1 - \gamma - \kappa^2\mathrm{var}(\lambda^{-1}) + 2\gamma\kappa\,\mathrm{mean}(\lambda^{-1}) + \dots$, so
$$\kappa^* \approx \gamma\,\frac{\mathrm{mean}(\lambda^{-1})}{\mathrm{var}(\lambda^{-1})},\qquad \delta^* \approx \kappa^*(1-\gamma\phi_1)/\overline\lambda ,$$
linear shrinkage computed on the *inverse* spectrum. Classical (Frobenius-loss) Ledoit–Wolf in this parametrisation is
$\delta_{\rm LW} = \mathbb E\|S-T\|_F^2/\|T-\overline\lambda I\|_F^2 = \gamma(\mathrm{mean}\lambda^2 + d\overline\lambda^2)/(d\,\mathrm{var}\lambda) \approx \gamma/\mathrm{CV}^2(\lambda)$: built on the forward spectrum's spread, so it disagrees with $\delta^*$ when the spectrum's bulk and its small eigenvalues disagree (power law, below).
With reference damping ($c_b > 0$), $\delta^* \to \delta_{\rm ref}$ as $\gamma \to 0$ (test).

**Derived / approximated / fitted.** Derived: items 1–4 at leading order in $1/d$ (deterministic equivalents; the derivative of the equivalent is the equivalent of the derivative by analyticity). Approximated: polar_deteq's quadratic-form concentration and ratio of expectations; $\mathrm{tr}S/d \to \mathrm{tr}T/d$; Gaussian $g_i$ and Gaussian momenta. Nothing fitted. Numerics: $e$ by monotone Newton from an upper bound (convex residual), $\tau$ by bisection, residuals asserted; cross integral as a uniform trapezoid in $v$, $m = \tau\,\mathrm{expit}(v)$, closed-form tails, error $\sim 10^{-10}$.

## Validation, synthetic (`results/noise_deteq/validate.json`)

Spectra normalised to mean 1: power law $\lambda_i \propto i^{-1}$, log-normal $\lambda_i = e^{z_i}$; $T_{\rm ref} = T + 0.01I$; $\gamma \in \{4,1,1/4,1/16\}$, $\delta \in \{10^{-3},10^{-2},0.1,1\}$, $r = 8$ (and $r = 64$ at $d = 512$). $J_{\rm MC}$: exact SVD msign, 2–6 draws of $S$ × 8–16 of $G$.

| $d$ | max $\lvert J_{\rm MC}-J_{\rm pred}\rvert$, T-weighted | Frobenius |
|---|---|---|
| 256 | 0.0026 | ≤ 0.0043 (all $d$) |
| 512 (r = 8 and 64) | 0.0024 | |
| 1024 | 0.0021 | |

Sample rows ($d = 512$, $r = 64$, power law, T-weighted): γ = 1: δ = 0.001: 0.6106 ± 0.0006 vs 0.6101; δ = 0.1: 0.2156 vs 0.2156; δ = 1: 0.1926 vs 0.1931. γ = 4, δ = 0.1: 0.3093 vs 0.3080.

$\delta^*$, $d = 512$, $r = 8$ (MC on the grid $\{1,3\}\times10^{k}$; prediction continuous, finite $r$):

| spectrum | γ | geometry | δ*_MC | δ*_pred | J_MC(δ*_MC) | J_pred(δ*_pred) | δ_LW |
|---|---|---|---|---|---|---|---|
| power law | 4 | Fro / T | 1 / 0.3 | 1.6 / 0.42 | 0.238 / 0.339 | 0.237 / 0.340 | 0.24 |
| power law | 1 | Fro / T | 1 / 0.3 | 0.64 / 0.36 | 0.147 / 0.186 | 0.143 / 0.185 | 0.061 |
| power law | 1/4 | Fro / T | 0.3 / 0.1 | 0.24 / 0.16 | 0.067 / 0.081 | 0.066 / 0.078 | 0.015 |
| power law | 1/16 | Fro / T | 0.1 / 0.03 | 0.081 / 0.057 | 0.024 / 0.027 | 0.023 / 0.025 | 0.0038 |
| log-normal | 4 | Fro / T | 3 / 3 | 3.5 / 2.8 | 0.336 / 0.269 | 0.335 / 0.270 | 2.7 |
| log-normal | 1 | Fro / T | 1 / 1 | 0.74 / 0.95 | 0.266 / 0.191 | 0.261 / 0.191 | 0.67 |
| log-normal | 1/4 | Fro / T | 0.01 / 0.3 | 0.015 / 0.20 | 0.117 / 0.096 | 0.118 / 0.093 | 0.17 |
| log-normal | 1/16 | Fro / T | 0.01 / 0.03 | 0.010 / 0.030 | 0.028 / 0.029 | 0.028 / 0.029 | 0.042 |

Every predicted δ* is within one grid step of the MC argmin.

$\delta^*(\gamma)$ law, small $r$, T-weighted, $T_{\rm ref} = T$, $d = 1024$ (full table in the JSON):

| spectrum | γ | δ* | J* | δ*_asym | δ_LW | J(δ_LW) |
|---|---|---|---|---|---|---|
| power law | 1/256 | 0.0031 | 0.0019 | 0.0031 | 0.00014 | 0.0020 |
| power law | 1/16 | 0.037 | 0.023 | 0.040 | 0.0019 | 0.026 |
| power law | 1/4 | 0.13 | 0.082 | 0.17 | 0.0089 | 0.123 |
| power law | 1.19 | 0.34 | 0.213 | 0.62 | 0.042 | 0.322 |
| power law | 3.4 | 0.38 | 0.335 | — | 0.12 | 0.343 |
| log-normal | 1/256 | 0.00059 | 0.0020 | 0.00055 | 0.0028 | 0.0020 |
| log-normal | 1/4 | 0.21 | 0.096 | (invalid) | 0.18 | 0.096 |
| log-normal | 1.19 | 1.13 | 0.204 | (invalid) | 0.84 | 0.206 |
| log-normal | 16 | 5.1 | 0.323 | — | 11.3 | 0.325 |

Reading: δ* grows about linearly in γ at small γ (the asymptote holds while κ* ≪ λ_min: γ ≲ 1/16 for the power law, γ ≲ 1/256 for the log-normal), then saturates. Ledoit–Wolf is near-optimal for the log-normal spectrum (J within 0.002) but 10–20× too small for the power law, costing up to 0.11 in J at γ ≈ 1 (0.32 vs 0.21): its small eigenvalues are what the inverse-spectrum rule protects. For the power law at γ ≥ 9.5 the optimiser hits the δ grid floor and J is flat in δ to ~0.005 (no damping preference).

## Validation, real toy (`results/noise_deteq/toy_compare_step8000.json`)

Truth spectra and $(c_a, c_b)$ of the six sides of `results/oracle_window/damping_toy_step8000.json` (extraction `scripts/diag/noise_deteq_toy_spectra.py`, data `/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/{moms8000_every10_live,acc8000_p1,acc8000_p2}.pt`), stored in `results/noise_deteq/toy_spectra_step8000.npz`. The toy's momenta have $r = 256$ rows (the LoRA rank), so $r/d \in \{1/32, 1/8, 1/2\}$ and the finite-$r$ formula is required ($J_{\rm small}$ overstates $J$ by up to 0.17 at $r/d = 1/2$). γ = 1/mult. For $d \le 2048$ a CPU Monte Carlo on the same spectrum with Gaussian momenta ("gauss") and with the recorded momenta ("real") separates the formula's error from the real-momentum offset.

Columns: δ*_toy is the argmin on the toy's grid $\{1,3\}\times10^k$; δ*_pred is continuous (finite $r$); J* is each curve's minimum; max ΔJ = $\max_\delta\lvert J_{\rm pred}-J_{\rm toy}\rvert$ over the 9 toy δ's; "vs gauss MC" is the same against the Gaussian-momentum Monte Carlo on the same spectrum ($d \le 2048$ only).

| side | d | γ | δ*_toy Fro | δ*_pred Fro | δ*_toy T | δ*_pred T | J*_toy T | J*_pred T | max ΔJ Fro | max ΔJ T | max ΔJ T vs gauss MC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3.k_proj.B | 512 | 0.0625 | 0.003 | 0.00534 | 0.01 | 0.00693 | 0.017 | 0.016 | 0.003 | 0.003 | 0.000 |
| 3.k_proj.B | 512 | 0.25 | 0.01 | 0.0117 | 0.03 | 0.0187 | 0.057 | 0.055 | 0.010 | 0.003 | 0.000 |
| 3.k_proj.B | 512 | 1 | 0.1 | 0.0675 | 0.1 | 0.0693 | 0.136 | 0.134 | 0.033 | 0.017 | 0.004 |
| 3.k_proj.B | 512 | 4 | 0.3 | 0.319 | 0.1 | 0.158 | 0.235 | 0.232 | 0.005 | 0.004 | 0.002 |
| 3.o_proj.A | 2048 | 0.0625 | 0.01 | 0.0055 | 0.01 | 0.00616 | 0.023 | 0.022 | 0.047 | 0.031 | 0.000 |
| 3.o_proj.A | 2048 | 0.25 | 0.01 | 0.00477 | 0.01 | 0.00972 | 0.086 | 0.088 | 0.047 | 0.024 | 0.001 |
| 3.o_proj.A | 2048 | 1 | 0.03 | 0.0265 | 0.1 | 0.0773 | 0.226 | 0.244 | 0.086 | 0.023 | 0.001 |
| 3.o_proj.A | 2048 | 4 | 0.3 | 0.27 | 0.3 | 0.29 | 0.386 | 0.408 | 0.043 | 0.022 | 0.000 |
| 3.q_proj.A | 2048 | 0.0625 | 0.01 | 0.0147 | 0.01 | 0.0161 | 0.023 | 0.022 | 0.002 | 0.007 | 0.000 |
| 3.q_proj.A | 2048 | 0.25 | 0.03 | 0.0353 | 0.03 | 0.037 | 0.078 | 0.077 | 0.006 | 0.007 | 0.000 |
| 3.q_proj.A | 2048 | 1 | 0.1 | 0.131 | 0.1 | 0.115 | 0.201 | 0.203 | 0.012 | 0.008 | 0.001 |
| 3.q_proj.A | 2048 | 4 | 0.3 | 0.488 | 0.3 | 0.283 | 0.354 | 0.359 | 0.003 | 0.006 | 0.000 |
| 3.up_proj.B | 8192 | 0.0625 | 0.03 | 0.0219 | 0.03 | 0.0248 | 0.028 | 0.027 | 0.002 | 0.006 | nan |
| 3.up_proj.B | 8192 | 0.25 | 0.1 | 0.091 | 0.1 | 0.0861 | 0.092 | 0.090 | 0.005 | 0.006 | nan |
| 3.up_proj.B | 8192 | 1 | 0.3 | 0.343 | 0.3 | 0.268 | 0.228 | 0.224 | 0.011 | 0.007 | nan |
| 3.up_proj.B | 8192 | 4 | 1 | 1.12 | 1 | 0.67 | 0.396 | 0.387 | 0.008 | 0.008 | nan |
| 11.down_proj.A | 8192 | 0.0625 | 0.1 | 0.0582 | 0.03 | 0.0567 | 0.022 | 0.017 | 0.003 | 0.012 | nan |
| 11.down_proj.A | 8192 | 0.25 | 0.1 | 0.0973 | 0.1 | 0.087 | 0.063 | 0.062 | 0.012 | 0.012 | nan |
| 11.down_proj.A | 8192 | 1 | 0.3 | 0.253 | 0.3 | 0.185 | 0.180 | 0.179 | 0.025 | 0.013 | nan |
| 11.down_proj.A | 8192 | 4 | 1 | 0.746 | 0.3 | 0.317 | 0.346 | 0.357 | 0.018 | 0.014 | nan |
| 11.gate_proj.B | 8192 | 0.0625 | 0.03 | 0.026 | 0.03 | 0.0338 | 0.025 | 0.025 | 0.020 | 0.005 | nan |
| 11.gate_proj.B | 8192 | 0.25 | 0.03 | 0.037 | 0.1 | 0.103 | 0.088 | 0.090 | 0.020 | 0.005 | nan |
| 11.gate_proj.B | 8192 | 1 | 0.3 | 0.387 | 1 | 0.555 | 0.207 | 0.203 | 0.020 | 0.005 | nan |
| 11.gate_proj.B | 8192 | 4 | 1 | 2.01 | 1 | 1.11 | 0.316 | 0.319 | 0.023 | 0.006 | nan |

| side | δ_polon | max ΔJ Fro | max ΔJ T |
|---|---|---|---|
| 3.k_proj.B | 0.0043 | 0.033 | 0.017 |
| 3.o_proj.A | 0.0058 | 0.086 | 0.031 |
| 3.q_proj.A | 0.0098 | 0.012 | 0.008 |
| 3.up_proj.B | 0.0042 | 0.011 | 0.008 |
| 11.down_proj.A | 0.0466 | 0.025 | 0.014 |
| 11.gate_proj.B | 0.0246 | 0.023 | 0.006 |

Reading:
1. The formula is exact for Gaussian momenta on the real spectra: max |J_pred − J_gauss| ≤ 0.004 over all 12 cells with $d \le 2048$, at $r/d$ up to 1/2.
2. All curve error against the toy is the real-momentum offset: a CPU Monte Carlo with the recorded momenta reproduces the toy to ≤ 0.0065 (q_proj.A 0.0065, k_proj.B 0.0055, o_proj.A 0.0023), while the prediction is off by up to 0.086 (o_proj.A, Frobenius). The offset is largest in the Frobenius geometry and on o_proj.A, smallest T-weighted (≤ 0.017 except o_proj.A 0.031).
3. δ*: in all 48 (side, n, geometry) cells the predicted δ* lies within one toy grid step (ratio ≤ 3.4) of the toy's grid argmin; the largest ratio is 2.0 (11.gate_proj.B, γ = 4, Frobenius). J at the predicted optimum matches the toy's best grid value to ≤ 0.04 (worst o_proj.A, the momentum offset).
4. δ* (T-weighted) grows with γ = d/n: 0.006–0.06 at γ = 1/16, 0.16–1.1 at γ = 4. Relative to polon's own level δ_polon (0.004–0.05), δ*/δ_polon is 1.7–20 at γ = 1/4 and 7–160 at γ = 4 (T-weighted; per side from the table).

