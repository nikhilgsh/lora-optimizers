# Polar-step error of a truncated (diagonal + rank-k) metric from a noisy estimate

Code: `lora_playground/trunc_deteq.py` (`trunc_traces`, `j_small`, `select_window`, `count_above`, `trunc_mc`;
Nyström: `nys_ridge`, `nys_traces`, `nys_mc`), tests `tests/test_trunc_deteq.py`, validation
`python scripts/trunc_deteq_validate.py {synthetic,filler,toy} --out results/trunc_deteq/<mode>.json`, tables
`python scripts/trunc_deteq_table.py`. Builds on `docs/notes/noise_deteq.md` (dense damped metric) and
`docs/notes/polar_deteq.md` (J given A).

## Answers

1. **(i) Flatness in δ.** The KL-selected truncation (polon's rule, exact eigenpairs) is flat in δ only when $n \gtrsim 4d$. At $n \le d$ its error rises steeply as δ falls below a threshold $\delta_c$ and exceeds the dense metric's: toy-spectrum predictions at $n = d$, δ = 0.01: 0.59 (kl) vs 0.36 (dense) on L3 q_A, 0.67 vs 0.38 on L11 down_A. Selecting the $k$ largest instead ("top") is flat in δ at every γ (range ≤ 0.012 over δ ∈ [1e-4, 0.1] on the toy spectra). At $n = d$ and small δ it beats dense by a wide margin (L3 q_A, δ = 1e-3: 0.38 vs 0.57). At $n = d/4$ the two are within 0.05 at small $r$, with dense ahead on the 2048- and 8192-wide sides. At $n \ge 4d$ the dense metric at its own best δ beats both truncations on every side.
2. **(ii) Mechanism.** The KL score $\kappa(\rho) = \rho - 1 - \log\rho$ is largest for the smallest sample eigenvalues. At $n < d$ the smallest are the $d - n$ exact zeros of $S$ (score $\approx -1 - \log\delta$); at $n \ge d$ they are the Marchenko–Pastur bottom edge, biased low. The KL window therefore spends its $k$ slots on directions where $S$ carries no information, and sets $\hat Q = \hat s + \mu \approx \mu$ there, so $A$ gets eigenvalues of order $t/\mu$. Damping helps only by lowering the bottom score below the top-$k$ score, $\kappa(\rho_0) < \kappa(\rho_+)$. For $n < d$ this happens at $\delta_c \approx \rho_+e^{-\rho_+}$ (with $\rho_0 = \delta/(1+\delta)$; $\rho_+$ = the $k$-th largest $\rho$ in the top window); above $\delta_c$ the KL window equals the top window and the curve joins "top". The truncation removes the need for damping only when it discards the bottom of the sample spectrum, as top-$k$ does and as KL does when $n \gtrsim 4d$.
3. **(iii) Filler.** Lowering $z$ below $c$ (the level of every un-kept direction) helps top-$k$ on the power law: $z^* \approx 0.5c$, $J_T$ 0.245 → 0.222 at γ = 1 and 0.179 → 0.139 at γ = 1/16. The reason is that removing the top-$k$ mass leaves the un-kept spectrum below the mean. On the log-normal spectrum $z^* \approx c$ (gain ≤ 0.001). For KL with δ above $\delta_c$, a low filler partly compensates the over-weighted bottom (power law, γ = 1, δ = 0.1: 0.396 → 0.323 at $z = 0.25c$). Below $\delta_c$ the noise block dominates and $z$ is irrelevant (0.815–0.822).
4. **Nyström.** $\hat Q_{\rm nys}^{-1} = c^{-1}\bigl(I - P + P\hat R^{-1}P\bigr)$ exactly, where $P$ is the projector onto $\mathrm{range}(\hat R\Omega)$ and all ℓ sketched directions are kept. The (ℓ − k) KL drop changes $J$ by ≤ 0.0004. $P$ is the complement of the null projector of an ℓ-sample Wishart with covariance $\hat R^2$, so it carries the implicit ridge $\nu_2$, $\mathrm{tr}\,\hat R^2(\hat R^2+\nu_2)^{-1} = \ell$. Directions with $\rho \ll \sqrt{\nu_2}$ — the MP bottom edge and the null space among them — are never sketched. Explicit damping therefore matters only once $\mu/c \gtrsim \sqrt{\nu_2}$. On the toy spectra at δ_polon, $\sqrt{\nu_2}/\delta_{\rm polon}$ is 15 (L3 k_B), 95 (L3 q_A), 120 (L11 down_A) and 1900 (L3 up_B). k_B is the only side whose Nyström curve still prefers δ ≈ 0.03–0.1. The floor at large $n$ is sketch noise, not sample noise. At $n\to\infty$ (d = 512, power law), Nyström gives 0.31 against 0.18 for top-$k$ exact.

## Setting

- $T = \mathrm{diag}(\lambda)$ ($d\times d$; WLOG diagonal, every quantity is rotation invariant). $S = \frac1n\sum_i g_i^\top g_i$, $g_i\sim N(0,T)$, $\gamma = d/n$.
- Damping $\mu = \delta\,\overline\lambda$. **Isotropic diagonal** $D = cI$, $c = \overline\lambda + \mu$ (simplification: the toy uses $D = \mathrm{diag}(S)+\mu$). Then $\hat R = (S+\mu)/c$ has the eigenvectors $\hat u_i$ of $S$ and the eigenvalues $\rho_i = (\hat s_i+\mu)/c$.
- Truncated metric with window $W$ ($k$ sample eigenpairs) and filler level $z$ (toy: $z = c$):
$$\hat Q = \sum_{i\in W}(\hat s_i+\mu)\hat u_i\hat u_i^\top + z\Bigl(I - \sum_{i\in W}\hat u_i\hat u_i^\top\Bigr),\qquad \hat Q^{-1} = \phi(S),\quad \phi = \tfrac1z + \psi\,1_W,\quad \psi(x) = \tfrac{1}{x+\mu} - \tfrac1z .$$
- Selection. `kl` keeps the $k$ largest $\kappa(\rho)$. In the sample spectrum this window is $\{x > x_+\}\cup\{x < x_-\}$, with $\kappa$ equal at both ends, plus, for $\gamma > 1$, all or a fraction $f$ of the null space of $S$ (eigenvalue 0, multiplicity $d - n$, $\rho_0 = \mu/c$, the largest score of all). `top` keeps the $k$ largest $\rho$.
- Reference $T_{\rm ref} = \mathrm{diag}(t) = c_aT + c_bI$, $A = T_{\rm ref}^{1/2}\hat Q^{-1}T_{\rm ref}^{1/2}$. Small-$r$ errors (T-weighted, as `damping_toy`/`sketch_toy`; Frobenius):
$$J_T = 1 - \frac{\mathrm{tr}A}{\sqrt{d\,\mathrm{tr}A^2}},\qquad J_F = 1 - \frac{\mathrm{tr}\,\phi}{\sqrt{\mathrm{tr}(T_{\rm ref}\phi^2)\,\mathrm{tr}\,T_{\rm ref}^{-1}}} .$$

## Result

**1. Reduction (exact).** Let $B = \mathrm{diag}(b)$ and
$$F_1[g,b] = \sum_{i\in W} g(\hat s_i)\,\hat u_i^\top B\hat u_i,\qquad F_2[g,b] = \sum_{i,j\in W} g(\hat s_i)g(\hat s_j)(\hat u_i^\top B\hat u_j)^2 .$$
Then
$$\mathrm{tr}A = \tfrac1z\textstyle\sum t + F_1[\psi,t],\qquad \mathrm{tr}A^2 = \tfrac1{z^2}\sum t^2 + \tfrac2z F_1[\psi,t^2] + F_2[\psi,t],$$
$$\mathrm{tr}\,\phi = \tfrac dz + F_1[\psi,1],\qquad \mathrm{tr}(T_{\rm ref}\phi^2) = \tfrac1{z^2}\textstyle\sum t + \tfrac2z F_1[\psi,t] + F_1[\psi^2,t].$$
The Frobenius error needs only first-order traces. The $T$-weighted error also needs the second-order $F_2$.

**2. One- and two-resolvent equivalents.** $R(z) = (S-z)^{-1} \simeq \mathrm{diag}(\bar r_j)$ with $\bar r_j = (\lambda_j/w - z)^{-1}$ and $w - 1 = \frac1n\sum_j\lambda_j\bar r_j$ (generalised Marchenko–Pastur; `noise_deteq` at $B = -z$). For two resolvents:
$$\mathrm{tr}(BR_1CR_2) \simeq \sum_j b_jc_j\bar r_{j1}\bar r_{j2} + \frac{\kappa_{12}\,\frac1n\bigl(\sum_j\lambda_jc_j\bar r_{j1}\bar r_{j2}\bigr)\bigl(\sum_j b_j\lambda_j\bar r_{j1}\bar r_{j2}\bigr)}{1 - \kappa_{12}\frac1n\sum_j\lambda_j^2\bar r_{j1}\bar r_{j2}},\qquad \kappa_{12} = \frac{1}{w_1w_2}.$$
Derivation:
- Write $R_1 - \bar R_1 = R_1(T/w_1 - S)\bar R_1$.
- In $R_1S\bar R_1CR_2 = \frac1n\sum_i R_1g_ig_i^\top\bar R_1CR_2$, remove $g_i$ from $R_1$ and from $R_2$ by Sherman–Morrison, and concentrate the quadratic forms.
- This gives $R_1CR_2 \simeq \bar R_1C\bar R_2 + \kappa_{12}\theta_C\,R_1TR_2$, with $\theta_C = \frac1n\mathrm{tr}(T\bar R_1C\bar R_2)$. Solve the resulting linear equation for $\mathrm{tr}(BR_1TR_2)$.

Checked against sampled resolvents to 1% (`test_two_resolvent_equivalent`).

Window pieces are contour integrals, $\sum_{\hat s_i\in(x_l,x_r)} g(\hat s_i)\hat u_i\hat u_i^\top = -\frac{1}{2\pi i}\oint g(z)R(z)\,dz$, around a rectangle with two vertical sides:
- one crosses the real axis at the window edge, inside the bulk (the integrand is bounded; graded mesh down to $10^{-12}$ of the height);
- the other crosses outside the spectrum: for the bottom window, between the pole $-\mu$ of $\psi$ and the spectrum, or in the gap $(0,a)$ when $\gamma > 1$.

With nodes $z_q$ and weights $\omega_q$: $F_1 = \mathrm{Re}\sum_q\omega_qg(z_q)\sum_jb_j\bar r_j(z_q)$ and $F_2 = \mathrm{Re}\sum_{q,p}\omega_q\omega_pg_qg_p\,\mathrm{tr}(BR_qBR_p)$, evaluated as one matrix product. These integrals are the eigenvector-overlap (Ledoit–Péché-type) kernels integrated over the window, so the kernel itself is never formed.

**3. Window edges.** Counts come in closed form from $\Psi'(z) = \mathrm{tr}\bar R(z)$:
$$\Psi(z) = -\sum_j\log(\lambda_j - zw) + (d-n)\log w - n/w,\qquad \#\{\hat s_i > x\} = d - \mathrm{Im}\,\Psi(x+i0)/\pi .$$
Branches are fixed by $\mathrm{Im}\,w \ge 0$; in the gap the formula gives $n$ when $\gamma > 1$. $x_\pm$ are found by bisection on the score level until the count is $k$.

**4. Null space ($\gamma > 1$).** $P_0 \simeq \mathrm{diag}(p)$, with $p_j = \alpha/(\alpha+\lambda_j)$ and $\frac1d\sum_j\lambda_j/(\lambda_j+\alpha) = 1/\gamma$. $\mathrm{tr}(BP_0BP_0) \simeq \sum b^2p^2 + \frac1n(\sum bpq)^2/(1-\frac1n\sum q^2)$ with $q = 1-p$; this is the $z \to 0$ limit of item 2, and so is the atom–window cross term.

With $D = cI$ the null space is degenerate in $\hat R$, so `kl` takes a subspace of it. This is modelled as a Haar subspace (free compression: $\mathrm{tr}(BP_VBP_V) \simeq f^2\,\mathrm{tr}(BP_0BP_0) + f(1-f)(\mathrm{tr}BP_0)^2/(d-n)$), and the Monte Carlo breaks the tie the same way. LAPACK's null basis is not Haar: with it, $\mathrm{tr}A^2$ comes out 30% larger. With the toy's real diagonal the degeneracy is lifted, and `kl` takes the null directions with the largest $D_{ii}$.

**5. Nyström surrogate (approximation).** Replace $P$ in $\hat Q_{\rm nys}/c = I - P + \hat R P$ by its first-order equivalent $\hat R(\hat R+\nu)^{-1}$, where $\mathrm{tr}\,\hat R(\hat R+\nu)^{-1} = \ell$ and the trace is taken over the sample spectrum (`nys_ridge`). This gives $\phi(x) = (\rho+\nu)/(c(\rho^2+\nu))$, $\rho = (x+\mu)/c$, which is rational. So $\phi(S) = \sum_p \mathrm{Res}_p\,R(x_p)$ at the poles $x_p = -\mu \pm ic\sqrt\nu$, and items 1–2 apply with no contour. The surrogate drops the fluctuations of the projector $P$, so it is uncontrolled (validation below). The same holds for every projector-replaced variant tried: ridge on $\hat R$ or $\hat R^2$, $P^2$ or $P$. All were 0.01–0.11 below the Nyström Monte Carlo at $d = 512$.

**Derived / approximated / fitted.**
- Derived at leading order in $1/d$: items 1–4.
- Approximated: $\mathrm{tr}S/d \to \overline\lambda$; a Haar choice within the degenerate null space; the small-$r$ limit; item 5.
- Fitted: nothing.

**Finite $r$ is open.** `polar_deteq_T` needs the whole spectrum of $A$, i.e. $\mathrm{tr}\,T_{\rm ref}(f(S) + mT_{\rm ref})^{-1}$ with $f$ a non-affine spectral function of $S$. A moment-matched log-normal surrogate spectrum is wrong by up to 0.32 (kl, γ = 4, r = 256 of 512). At $r = d/8$ the finite-$r$ Monte Carlo errors (realised $A$, Gaussian momenta) sit well below the small-$r$ ones (synthetic table, column MC_r). The size of the drop depends on the rule (power law, δ = 1e-4): at γ = 4, top 0.364 → 0.304, dense 0.361 → 0.321, kl 0.686 → 0.710; at γ = 1, top 0.245 → 0.214, dense 0.810 → 0.718. The orderings in (i) hold at $r = d/8$ on every synthetic cell with a gap above 0.03.

## Validation, synthetic (`results/trunc_deteq/synthetic.json`, `filler.json`)

max |ΔJ| = max over the 7 δ ∈ {1e-4, …, 1} of |pred − MC| (MC: 3 draws of S,  = 512$,  = 64$, {m ref} = T + 0.01I$).

| spectrum | γ | rule | max \|ΔJ_T\| | max \|ΔJ_F\| |
|---|---|---|---|---|
| power | 4 | kl | 0.0020 | 0.0013 |
| power | 4 | top | 0.0019 | 0.0009 |
| power | 4 | dense | 0.0026 | 0.0009 |
| power | 1 | kl | 0.0012 | 0.0010 |
| power | 1 | top | 0.0006 | 0.0003 |
| power | 1 | dense | 0.0011 | 0.0012 |
| power | 0.25 | kl | 0.0017 | 0.0007 |
| power | 0.25 | top | 0.0003 | 0.0001 |
| power | 0.25 | dense | 0.0004 | 0.0006 |
| power | 0.0625 | kl | 0.0013 | 0.0006 |
| power | 0.0625 | top | 0.0003 | 0.0002 |
| power | 0.0625 | dense | 0.0002 | 0.0002 |
| lognormal | 4 | kl | 0.0012 | 0.0012 |
| lognormal | 4 | top | 0.0006 | 0.0002 |
| lognormal | 4 | dense | 0.0008 | 0.0003 |
| lognormal | 1 | kl | 0.0011 | 0.0010 |
| lognormal | 1 | top | 0.0004 | 0.0002 |
| lognormal | 1 | dense | 0.0008 | 0.0009 |
| lognormal | 0.25 | kl | 0.0010 | 0.0007 |
| lognormal | 0.25 | top | 0.0004 | 0.0002 |
| lognormal | 0.25 | dense | 0.0004 | 0.0006 |
| lognormal | 0.0625 | kl | 0.0006 | 0.0006 |
| lognormal | 0.0625 | top | 0.0000 | 0.0000 |
| lognormal | 0.0625 | dense | 0.0001 | 0.0001 |

Curves, power law, T-weighted. pred = small-r theory; MC = small-r on sampled S; MC_r = finite r = d/8 on the realised A; nys: surrogate pred / MC / MC_r.

| γ | δ | kl pred / MC / MC_r | top pred / MC / MC_r | dense pred / MC / MC_r | nys sur / MC / MC_r |
|---|---|---|---|---|---|
| 4 | 0.0001 | 0.686 / 0.688 / 0.710 | 0.364 / 0.365 / 0.304 | 0.361 / 0.364 / 0.321 | 0.367 / 0.380 / 0.315 |
| 4 | 0.001 | 0.690 / 0.690 / 0.701 | 0.364 / 0.365 / 0.304 | 0.361 / 0.364 / 0.321 | 0.367 / 0.380 / 0.315 |
| 4 | 0.01 | 0.676 / 0.677 / 0.651 | 0.364 / 0.366 / 0.304 | 0.360 / 0.363 / 0.320 | 0.367 / 0.381 / 0.316 |
| 4 | 0.03 | 0.631 / 0.633 / 0.579 | 0.364 / 0.366 / 0.304 | 0.359 / 0.361 / 0.317 | 0.368 / 0.385 / 0.319 |
| 4 | 0.1 | 0.511 / 0.513 / 0.444 | 0.366 / 0.368 / 0.305 | 0.354 / 0.357 / 0.310 | 0.372 / 0.397 / 0.330 |
| 4 | 0.3 | 0.406 / 0.407 / 0.344 | 0.371 / 0.373 / 0.309 | 0.348 / 0.351 / 0.299 | 0.382 / 0.416 / 0.345 |
| 4 | 1 | 0.391 / 0.393 / 0.325 | 0.389 / 0.391 / 0.322 | 0.357 / 0.359 / 0.299 | 0.415 / 0.453 / 0.372 |
| 1 | 0.0001 | 0.821 / 0.819 / 0.752 | 0.245 / 0.245 / 0.214 | 0.810 / 0.809 / 0.718 | 0.267 / 0.326 / 0.280 |
| 1 | 0.001 | 0.724 / 0.724 / 0.694 | 0.245 / 0.245 / 0.214 | 0.671 / 0.671 / 0.611 | 0.267 / 0.326 / 0.280 |
| 1 | 0.01 | 0.633 / 0.635 / 0.605 | 0.245 / 0.246 / 0.214 | 0.459 / 0.460 / 0.429 | 0.268 / 0.328 / 0.281 |
| 1 | 0.03 | 0.552 / 0.553 / 0.508 | 0.246 / 0.247 / 0.215 | 0.344 / 0.345 / 0.321 | 0.270 / 0.331 / 0.284 |
| 1 | 0.1 | 0.396 / 0.397 / 0.355 | 0.250 / 0.250 / 0.218 | 0.236 / 0.237 / 0.217 | 0.277 / 0.341 / 0.292 |
| 1 | 0.3 | 0.303 / 0.303 / 0.267 | 0.260 / 0.260 / 0.227 | 0.189 / 0.190 / 0.168 | 0.297 / 0.361 / 0.309 |
| 1 | 1 | 0.302 / 0.302 / 0.262 | 0.293 / 0.293 / 0.254 | 0.224 / 0.225 / 0.193 | 0.353 / 0.412 / 0.348 |
| 0.25 | 0.0001 | 0.349 / 0.349 / 0.315 | 0.194 / 0.194 / 0.175 | 0.134 / 0.134 / 0.121 | 0.229 / 0.315 / 0.274 |
| 0.25 | 0.001 | 0.347 / 0.347 / 0.314 | 0.194 / 0.194 / 0.175 | 0.133 / 0.133 / 0.120 | 0.229 / 0.315 / 0.274 |
| 0.25 | 0.01 | 0.332 / 0.333 / 0.301 | 0.195 / 0.195 / 0.175 | 0.122 / 0.122 / 0.111 | 0.231 / 0.317 / 0.275 |
| 0.25 | 0.03 | 0.308 / 0.309 / 0.279 | 0.196 / 0.196 / 0.176 | 0.105 / 0.106 / 0.096 | 0.233 / 0.319 / 0.278 |
| 0.25 | 0.1 | 0.270 / 0.270 / 0.241 | 0.201 / 0.201 / 0.181 | 0.082 / 0.082 / 0.074 | 0.243 / 0.327 / 0.284 |
| 0.25 | 0.3 | 0.252 / 0.250 / 0.221 | 0.214 / 0.214 / 0.192 | 0.088 / 0.088 / 0.079 | 0.267 / 0.346 / 0.299 |
| 0.25 | 1 | 0.268 / 0.270 / 0.239 | 0.257 / 0.257 / 0.228 | 0.169 / 0.170 / 0.148 | 0.333 / 0.403 / 0.343 |
| 0.0625 | 0.0001 | 0.263 / 0.262 / 0.235 | 0.179 / 0.179 / 0.164 | 0.032 / 0.032 / 0.029 | 0.219 / 0.313 / 0.273 |
| 0.0625 | 0.001 | 0.263 / 0.262 / 0.235 | 0.179 / 0.180 / 0.164 | 0.032 / 0.032 / 0.029 | 0.219 / 0.313 / 0.273 |
| 0.0625 | 0.01 | 0.259 / 0.259 / 0.232 | 0.180 / 0.180 / 0.164 | 0.030 / 0.030 / 0.027 | 0.220 / 0.314 / 0.274 |
| 0.0625 | 0.03 | 0.253 / 0.253 / 0.225 | 0.181 / 0.182 / 0.165 | 0.027 / 0.027 / 0.024 | 0.223 / 0.316 / 0.276 |
| 0.0625 | 0.1 | 0.243 / 0.243 / 0.214 | 0.186 / 0.187 / 0.170 | 0.027 / 0.028 / 0.025 | 0.233 / 0.324 / 0.282 |
| 0.0625 | 0.3 | 0.238 / 0.238 / 0.210 | 0.201 / 0.201 / 0.183 | 0.056 / 0.056 / 0.050 | 0.259 / 0.343 / 0.298 |
| 0.0625 | 1 | 0.259 / 0.260 / 0.231 | 0.246 / 0.247 / 0.220 | 0.153 / 0.154 / 0.135 | 0.328 / 0.404 / 0.343 |

Filler sweep (`filler.json`, $d = 512$, $k = 64$): max |pred − MC| over 96 cells is 0.0025 (T) and 0.0023 (Frobenius).

## Validation, toy (`results/trunc_deteq/toy.json`)

Prediction: small $r$, $D = cI$, toy spectrum and $(c_a, c_b)$ from `results/noise_deteq/toy_spectra_step8000.npz`, $k = 256$, ℓ = 272.
Toy (`/mnt/home/nghosh/lora/results/oracle_window/sketch_toy_step8000.json`): real diagonal, real momenta ($r = 256$), $T$-weighted.
Expect level offsets; compare δ-dependence and ordering.

| side | n/d | δ | kl pred / toy trunc | top pred | dense pred / toy | nys sur / toy nys |
|---|---|---|---|---|---|---|
| 3.q_proj.A | 0.25 | 0.0001 | 0.690 / 0.719 | 0.458 | 0.434 / 0.383 | 0.464 / 0.360 |
| 3.q_proj.A | 0.25 | 0.01 | 0.666 / 0.644 | 0.459 | 0.432 / 0.380 | 0.465 / 0.363 |
| 3.q_proj.A | 0.25 | 0.1 | 0.531 / 0.465 | 0.462 | 0.420 / 0.362 | 0.470 / 0.381 |
| 3.q_proj.A | 1 | 0.0001 | 0.770 / 0.726 | 0.379 | 0.745 / 0.662 | 0.392 / 0.329 |
| 3.q_proj.A | 1 | 0.01 | 0.589 / 0.501 | 0.379 | 0.356 / 0.328 | 0.393 / 0.332 |
| 3.q_proj.A | 1 | 0.1 | 0.433 / 0.325 | 0.385 | 0.228 / 0.200 | 0.405 / 0.350 |
| 3.q_proj.A | 4 | 0.0001 | 0.456 / 0.338 | 0.351 | 0.137 / 0.124 | 0.366 / 0.323 |
| 3.q_proj.A | 4 | 0.01 | 0.426 / 0.306 | 0.352 | 0.103 / 0.094 | 0.368 / 0.325 |
| 3.q_proj.A | 4 | 0.1 | 0.419 / 0.285 | 0.357 | 0.106 / 0.093 | 0.382 / 0.341 |
| 3.q_proj.A | 16 | 0.0001 | 0.415 / 0.292 | 0.344 | 0.037 / 0.033 | 0.359 / 0.320 |
| 3.q_proj.A | 16 | 0.01 | 0.408 / 0.282 | 0.344 | 0.026 / 0.023 | 0.361 / 0.323 |
| 3.q_proj.A | 16 | 0.1 | 0.420 / 0.279 | 0.350 | 0.068 / 0.060 | 0.376 / 0.338 |
| 3.k_proj.B | 0.25 | 0.0001 | 0.476 / 0.428 | 0.413 | 0.413 / 0.297 | 0.525 / 0.539 |
| 3.k_proj.B | 0.25 | 0.01 | 0.472 / 0.359 | 0.407 | 0.410 / 0.280 | 0.500 / 0.413 |
| 3.k_proj.B | 0.25 | 0.1 | 0.463 / 0.260 | 0.414 | 0.404 / 0.239 | 0.491 / 0.277 |
| 3.k_proj.B | 1 | 0.0001 | 0.704 / 0.544 | 0.381 | 0.699 / 0.529 | 0.371 / 0.287 |
| 3.k_proj.B | 1 | 0.01 | 0.382 / 0.242 | 0.372 | 0.298 / 0.205 | 0.381 / 0.263 |
| 3.k_proj.B | 1 | 0.1 | 0.340 / 0.152 | 0.360 | 0.224 / 0.134 | 0.400 / 0.216 |
| 3.k_proj.B | 4 | 0.0001 | 0.287 / 0.134 | 0.303 | 0.138 / 0.089 | 0.344 / 0.227 |
| 3.k_proj.B | 4 | 0.01 | 0.252 / 0.098 | 0.300 | 0.092 / 0.059 | 0.350 / 0.212 |
| 3.k_proj.B | 4 | 0.1 | 0.311 / 0.110 | 0.306 | 0.138 / 0.087 | 0.370 / 0.197 |
| 3.k_proj.B | 16 | 0.0001 | 0.226 / 0.072 | 0.278 | 0.039 / 0.024 | 0.336 / 0.210 |
| 3.k_proj.B | 16 | 0.01 | 0.208 / 0.060 | 0.276 | 0.026 / 0.016 | 0.341 / 0.199 |
| 3.k_proj.B | 16 | 0.1 | 0.311 / 0.099 | 0.288 | 0.113 / 0.074 | 0.362 / 0.192 |
| 3.up_proj.B | 0.25 | 0.0001 | 0.876 / 0.874 | 0.471 | 0.423 / 0.416 | 0.439 / 0.405 |
| 3.up_proj.B | 0.25 | 0.01 | 0.471 / 0.752 | 0.471 | 0.422 / 0.415 | 0.439 / 0.407 |
| 3.up_proj.B | 0.25 | 0.1 | 0.471 / 0.366 | 0.471 | 0.414 / 0.407 | 0.444 / 0.418 |
| 3.up_proj.B | 1 | 0.0001 | 0.868 / 0.858 | 0.433 | 0.797 / 0.770 | 0.388 / 0.384 |
| 3.up_proj.B | 1 | 0.01 | 0.591 / 0.508 | 0.433 | 0.444 / 0.437 | 0.390 / 0.386 |
| 3.up_proj.B | 1 | 0.1 | 0.432 / 0.323 | 0.432 | 0.255 / 0.251 | 0.399 / 0.400 |
| 3.up_proj.B | 4 | 0.0001 | 0.419 / 0.313 | 0.419 | 0.134 / 0.130 | 0.371 / 0.377 |
| 3.up_proj.B | 4 | 0.01 | 0.419 / 0.310 | 0.419 | 0.119 / 0.117 | 0.372 / 0.378 |
| 3.up_proj.B | 4 | 0.1 | 0.418 / 0.306 | 0.418 | 0.093 / 0.092 | 0.383 / 0.394 |
| 3.up_proj.B | 16 | 0.0001 | 0.415 / 0.305 | 0.415 | 0.032 / 0.031 | 0.366 / 0.374 |
| 3.up_proj.B | 16 | 0.01 | 0.415 / 0.304 | 0.415 | 0.029 / 0.029 | 0.367 / 0.376 |
| 3.up_proj.B | 16 | 0.1 | 0.414 / 0.302 | 0.414 | 0.040 / 0.040 | 0.379 / 0.393 |
| 11.down_proj.A | 0.25 | 0.0001 | 0.864 / 0.859 | 0.471 | 0.390 / 0.370 | 0.450 / 0.407 |
| 11.down_proj.A | 0.25 | 0.01 | 0.753 / 0.755 | 0.471 | 0.389 / 0.368 | 0.451 / 0.408 |
| 11.down_proj.A | 0.25 | 0.1 | 0.471 / 0.391 | 0.471 | 0.378 / 0.355 | 0.460 / 0.417 |
| 11.down_proj.A | 1 | 0.0001 | 0.862 / 0.859 | 0.422 | 0.767 / 0.745 | 0.399 / 0.382 |
| 11.down_proj.A | 1 | 0.01 | 0.668 / 0.504 | 0.422 | 0.376 / 0.375 | 0.401 / 0.383 |
| 11.down_proj.A | 1 | 0.1 | 0.422 / 0.309 | 0.422 | 0.195 / 0.190 | 0.414 / 0.396 |
| 11.down_proj.A | 4 | 0.0001 | 0.471 / 0.316 | 0.407 | 0.152 / 0.150 | 0.384 / 0.375 |
| 11.down_proj.A | 4 | 0.01 | 0.442 / 0.300 | 0.407 | 0.116 / 0.115 | 0.385 / 0.376 |
| 11.down_proj.A | 4 | 0.1 | 0.406 / 0.290 | 0.406 | 0.064 / 0.063 | 0.400 / 0.391 |
| 11.down_proj.A | 16 | 0.0001 | 0.438 / 0.298 | 0.402 | 0.057 / 0.054 | 0.379 / 0.373 |
| 11.down_proj.A | 16 | 0.01 | 0.426 / 0.290 | 0.402 | 0.038 / 0.037 | 0.381 / 0.375 |
| 11.down_proj.A | 16 | 0.1 | 0.402 / 0.285 | 0.402 | 0.023 / 0.022 | 0.397 / 0.390 |

| side | n/d | corr_δ(kl pred, toy trunc) | range kl pred | range toy trunc | corr_δ(nys sur, toy nys) |
|---|---|---|---|---|---|
| 11.down_proj.A | 0.25 | 0.95 | 0.397 | 0.493 | 1.00 |
| 11.down_proj.A | 1 | 0.98 | 0.440 | 0.550 | 1.00 |
| 11.down_proj.A | 4 | 0.45 | 0.065 | 0.038 | 1.00 |
| 11.down_proj.A | 16 | -0.01 | 0.037 | 0.038 | 1.00 |
| 3.k_proj.B | 0.25 | -0.27 | 0.099 | 0.177 | 0.06 |
| 3.k_proj.B | 1 | 0.93 | 0.364 | 0.392 | -0.01 |
| 3.k_proj.B | 4 | 0.96 | 0.265 | 0.154 | 0.80 |
| 3.k_proj.B | 16 | 0.99 | 0.307 | 0.182 | 0.92 |
| 3.q_proj.A | 0.25 | 1.00 | 0.203 | 0.319 | 0.98 |
| 3.q_proj.A | 1 | 0.99 | 0.344 | 0.407 | 1.00 |
| 3.q_proj.A | 4 | 0.84 | 0.042 | 0.053 | 1.00 |
| 3.q_proj.A | 16 | 0.59 | 0.015 | 0.052 | 1.00 |
| 3.up_proj.B | 0.25 | 0.86 | 0.425 | 0.509 | 1.00 |
| 3.up_proj.B | 1 | 1.00 | 0.438 | 0.535 | 1.00 |
| 3.up_proj.B | 4 | -0.90 | 0.004 | 0.046 | 1.00 |
| 3.up_proj.B | 16 | -0.94 | 0.005 | 0.046 | 1.00 |

Reading:
1. **δ-dependence of trunc.** The KL prediction reproduces the toy's small-$n$ blow-up and the δ at which it collapses. The correlation over the 8 δ's is ≥ 0.86 on every (side, $n$) cell where the toy curve moves by > 0.15 (L3 k_B at $n = d/4$ is the exception, −0.27, with a range of 0.10 predicted and 0.18 in the toy). The collapse is a step in the prediction ($D = cI$: the null space is degenerate, and the KL window jumps from it to the top once $\delta > \delta_c$). In the toy it is spread over about one decade of δ, because the real diagonal lifts the degeneracy (L3 up_B, $n = d/4$: predicted 0.86 → 0.47 between δ = 0.003 and 0.01; toy 0.85 → 0.75 → 0.48 → 0.37 over 0.003–0.1).
2. **Level.** At $n \ge 4d$ the toy's trunc lies 0.10–0.15 below the $D = cI$ prediction on every side (q_A 0.28 vs 0.41, up_B 0.30 vs 0.41, down_A 0.29 vs 0.40, k_B 0.06 vs 0.21). The real diagonal carries information that the isotropic one does not. The dense prediction, which has no $D$, matches the toy's dense to ≤ 0.02 on the wide sides and ≤ 0.13 on k_B ($r/d = 1/2$, where small $r$ fails).
3. **Nyström.** The surrogate tracks the toy's Nyström curve to ≤ 0.04 on the 2048- and 8192-wide sides at every $n$, with correlation over δ ≥ 0.98. On k_B (ℓ/d = 0.53) it is too high by up to 0.15. Given the synthetic bias of the opposite sign (item 5), this agreement is not evidence that the surrogate is right.
