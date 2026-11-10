# Per-mode central-flow theory of $t^*$, $p$ and $\bar S^*$ for normalized-step LoRA training

The short version for the toy agents is in `predictions.md`.
- Code: `permode_cf.py`, an exact moment recursion with no sampling, and `search_regime.py`, a random search over fixed quadratics.
- Status labels: **[identity]** is exact; **[derived]** follows from the stated assumptions; **[checked]** has been verified numerically in the per-mode model; **[conjecture]** is not derived.

## 0. Setup and symbols

- **Step metric.** These are coordinates in which the optimizer's step is $u=-\ell\,m$ before normalization. Here $m$ is the EMA momentum $m\leftarrow\beta_1m+(1-\beta_1)\tilde g$, with $\tilde g$ the minibatch gradient. For PoLoRA, $\ell$ along a singular direction $k$ of $m$ is $\rho/\sigma_k(m)$, where $\rho=\eta/(\sigma_{\max}A+\sigma_{\max}B)$. In the noise-dominated isotropic limit this reduces to a Frobenius normalization $\ell=S/\|m\|$.
- **Modes.** $H$ is the curvature in the step metric, with eigenpairs $(\lambda_i,v_i)$. $C$ is the per-step gradient-noise covariance (batch included), with $c_i=v_i^\top Cv_i$. $e_i(t)$ is the mean error along mode $i$, and $Q_i$ the variance of the iterate along it.
- **Momentum.** $s_m=(1-\beta_1)/(1+\beta_1)$ is the stationary variance of the EMA of white noise per unit input variance.
- **Probe.** $f(t)=at+bt^2$ along the factor path. Then $D=-(a+b)$ is the late-window mean per-step loss decrease, and $t^*=-a/(2b)$.
- **Floor and progress.** $F=\tfrac12\sum_i\lambda_iQ_i$ is the noise floor. $L_{\rm mean}=\tfrac12\sum_i\lambda_ie_i^2$ is the loss of the averaged iterate, so $\mathbb EL=L_{\rm mean}+F$ (`cf_mpl.md` eq. 2).
- **Exponents.** $\nu=\mathrm d\ln F/\mathrm d\ln S$ and $\beta_{\rm p}=-\partial L_{\rm mean}(T)/\partial\ln S$, the progress per e-fold of $S$. $\omega_{\rm eff}=\beta_{\rm p}/(TD)$.
- **Curvature summaries.** $\langle\lambda\rangle_C=\operatorname{tr}(HC)/\operatorname{tr}C$, and $\tau_C=1/(2\ell\langle\lambda\rangle_C)$ is the floor's relaxation time in steps at rate $\ell$. $\kappa=2b/S^2$ is the curvature along the step.

**Assumptions** (A1–A4 are the central-flow assumptions of `cf_mpl.md`):
- A1: linear response at fixed $H$ and $C$.
- A2: $\ell\lambda_i(1-\beta_1)\ll1$, which is $\ell\lambda_i\ll1$ in the EMA form used here.
- A3: the noise modes are stationary by $T/2$.
- A4: the noise dominates the momentum in the modes that carry $F$.
- A5: a normalized step means $\ell\propto S$ at a fixed state. This is true for PoLoRA by construction, since $U=\eta\,f(\text{state})$.

**Flag.** A2 and A4 have no direct real-model counterpart yet; see §7, measurements M2 and M4. Also, the polar step is not a linear map of $m$. The per-mode model replaces it by its isotropic linearization.

## 1. The value of $t^*$ comes from an identity plus the late descent

**[identity]** Since $a+b=\Delta\ell(1)$ is the per-step change of the probe loss,

$$t^*=\tfrac12+\frac{D}{2b}.\tag{1}$$

This is already written in `docs/notes/shared_step_size.md` §3.1.
- On its own it says nothing about the optimum: it moves the question to $D$ and $b$.
- The theory has to say why $D/(2b)$ takes the value 0.06–0.1 at $\eta^*$, and how $b$ scales with $S$.

## 2. Per-mode closure for $a$, $b$ and $F$, with momentum

Mode $i$, writing $x$ for the iterate's deviation along it:
$$m'=\beta_1m+(1-\beta_1)(\lambda_ix+\xi),\qquad x'=x-\ell m',\qquad u=-\ell m',\qquad \operatorname{Var}\xi=c_i.$$

**[derived]** Under A1–A4, at stationarity:
$$Q_i=\frac{\ell c_i}{2\lambda_i},\qquad F_i=\tfrac14\ell c_i,\qquad
b_i=\tfrac12\lambda_i\,\mathbb Eu_i^2=\tfrac12\lambda_i\ell^2c_i\,s_m\bigl(1+O(\ell\lambda_i(1-\beta_1))\bigr),\qquad a_i=-b_i\ \text{(stationary)}.$$
(Correction to the first version, which had $s_m+\tfrac12\ell\lambda_i$. The exact closed-loop stationary $\operatorname{Var}(m)/c$ at $\beta_1=0.9$ is 0.0526, 0.0528, 0.0541 and 0.0714 at $\ell\lambda$ = 0.01, 0.1, 1 and 10, so the restoring term is small. None of the conclusions change.)

At leading order in $\ell\lambda$, summing over modes gives
$$\boxed{\,\frac{F}{b}=\frac{\tau_C}{s_m},\qquad\tau_C=\frac1{2\ell\langle\lambda\rangle_C}\,}\tag{2}$$

**[checked]** In `permode_cf.py`, with 400 log-spaced modes, $T=2000$ and $\beta_1=0.9$, $F/b$ matches $\tau_C/s_m$ to within 0–3% in every run where the floor is stationary. It is off by 23% in one run where low-curvature noise modes had not equilibrated (gc = 0.19).

- **Meaning.** The floor equals $1/s_m$ relaxation times' worth of per-step curvature injection.
- **Role of momentum.** Momentum shrinks $b$ by $s_m$, since the step's noise is filtered. It leaves $F$ unchanged, since the injected noise is correlated over $1/(1-\beta_1)$ steps.

## 3. Optimality condition at $\eta^*$

Hold $T$ fixed, and write $L_T(S)=L_{\rm mean}(S,T)+F(S)$.

**[derived]** At the loss-optimal $S$, $\partial L_T/\partial\ln S=0$, so
$$\beta_{\rm p}=\nu F^*,\qquad\text{equivalently}\qquad \omega_{\rm eff}\,T\,D^*=\nu F^*.\tag{3}$$

- If progress runs on the clock $S^{\omega}t$, that is, $L_{\rm mean}=\Phi(S^\omega t)$, then $\omega_{\rm eff}=\omega$ exactly.
- **[checked]** In the per-mode model, with log-uniform loss mass per curvature decade, $\nu=1.00$ and $\omega_{\rm eff}=0.72$ (the finite spectral range keeps it below 1), and (3) holds to the precision of the grid derivative.
- With $\nu=2$, (3) is exactly the ansatz $S^*=\sqrt{\beta/2q}$ of `shared_step_size.md` §2.1, which predicted Llama $\bar S^*$ to within 6% (r16) and 17% (r256).
- **Real-model reading.** On Llama, $\beta_{\rm p}=0.011$–0.013 against $TD\approx0.09$–0.23 (drift 1–2.5×10⁻⁵ per step × 9000), so $\omega_{\rm eff}\approx0.05$–0.15.
  - Most of the late descent is on the update-count clock, not the $S$-clock. This also explains why $D$ hardly depends on the rate (Qwen r16: $D$ = 6.6–6.9×10⁻⁶ over 16× in $\eta$).
  - $\nu=\beta_{\rm p}/F^*\approx1.9$ for both ranks, the floor law $F\propto S^2$ used there.

**Consequence for $t^*$.** Combining (1), (2) and (3):
$$\boxed{\,t^*(\eta^*)-\tfrac12=\frac{\nu F^*}{2\,\omega_{\rm eff}\,T\,b^*}=\frac{\nu\,\tau_C(\eta^*)}{2\,\omega_{\rm eff}\,s_m\,T}\,}\tag{4}$$

**[checked]** In the per-mode model, `t_closure` against the measured $t^*$ agrees to within 0.01 in absolute terms (0.519 vs 0.515, 0.535 vs 0.525, 0.506 vs 0.504). Over the 152-spectrum search, every case with $t^*(\eta^*)\approx0.6$ has $F/b=\tau_N=150$–320 steps. That matches $2\omega_{\rm eff}T(t^*-\tfrac12)/\nu=2\cdot0.72\cdot2000\cdot0.1\approx290$.

**Off the optimum.** From (1), $t^*(\eta)-\tfrac12=D(\eta)/(2b(\eta))$.
- With $D$ independent of the rate (the real r16 case) and $b\propto S^p$, $t^*-\tfrac12\propto S^{-p}$. This is the monotone fall to $\tfrac12$ above $\eta^*$.
- For r256, $D$ grows as about $\eta^{0.17}$. In the per-mode model that happens when part of the loss mass sits in modes that have not yet resolved, where $\ell\lambda T<1$ and $D\propto\ell$. So r256 has more unresolved slow mass at $T=2000$ than r16, which fits its later relaxation in the swap test.

**Toy versus real.**
- The momentum toy F has $t^*(\eta^*)\approx8$–11. The no-momentum toy v0 has about 0.8–1.1.
- The ratio of $t^*-\tfrac12$ between them, about 16–20, is the $1/s_m=19$ of (4).
- In both toys $t^*-\tfrac12\gtrsim0.3$. By (4), the toy's floor is not stationary at $\eta^*$: $\tau_C$ is comparable to $\omega_{\rm eff}s_mT$.

**Spectral condition for the real value.**
- The real value, about 0.09 at $\beta_1=0.9$, needs $\tau_C/(\omega_{\rm eff}T)\approx0.18\,s_m/\nu\approx(0.5$–$1)\times10^{-2}$.
- In spectral terms, with $\lambda_T\equiv1/(2\ell^*T)$ the curvature being resolved at the end of the run,
  $$\frac{\langle\lambda\rangle_C}{\lambda_T}\approx\frac{\nu}{2\,\omega_{\rm eff}\,s_m\,(t^*-\tfrac12)}\approx10^{2}\ (\nu=1,\ \omega_{\rm eff}=0.7)\ \text{to}\ 4\times10^{3}\ (\nu=2,\ \omega_{\rm eff}=0.1).$$
- So the noise must be weighted 2–3.5 decades above the curvature the run is still resolving.

## 4. The exponent $p$ with $b\propto\bar S^p$

**[identity]** $b=\tfrac12\kappa S^2$, so
$$p=2+\frac{\mathrm d\ln\kappa}{\mathrm d\ln S},\qquad\kappa=\sum_i\lambda_i\pi_i,\qquad\pi_i=\mathbb Eu_i^2/S^2.$$

Equivalently, since $b\approx-a=g_\parallel S$ near stationarity, with $g_\parallel$ the probe gradient's component along the step, $p\approx1+\mathrm d\ln g_\parallel/\mathrm d\ln S$.

**[derived] With fixed $H$ and $C$ and a step that is a fixed per-mode map of the momentum, $p\ge2$ in the stationary noise-dominated regime.**
- From §2, $\pi_i\propto c_i\,s_m(1+O(\ell\lambda_i))$. Step energy does not move away from stiff modes as $\ell$ grows, so $\kappa$ does not decrease.
- **The assumption that fails for LoRA.** The argument takes the step to be $u_i=-\ell_i m_i$ with $\ell_i/\ell$ independent of $\eta$. Then the step's distribution over $H$-modes is set by $C$ and each mode's own closed loop. For LoRA, $U=\mathrm dB\,A+B\,\mathrm dA$ is bilinear in the optimizer output and the factor state. The map from momentum to weight space, meaning $A$'s row Gram on the input side and $B$'s column Gram on the output side, is an iterate whose state depends on $\eta$, and the step is confined to rank $r$ on each side. The result therefore covers only per-mode steps. §4a gives the counter-example and its mechanism.
- Signal makes $\pi_i$ larger by $\lambda_i^2e_i(T)^2$. Raising $\ell$ depletes the stiff signal first, which lowers $\kappa$. But signal-dominated step energy means $|a|\gg b$, hence $t^*\gg\tfrac12$.

**[checked]** `search_regime.py` covered 200 random power-law quadratics, 152 of them with an interior $\eta^*$. They varied the spectral range $10^{-8}$–$10^{-4}$ to 1, $c(\lambda)\propto\lambda^{-0.5\ldots2.5}$, $e^2(\lambda)\propto\lambda^{-1.5\ldots0.5}$, $\operatorname{tr}C$ over $10^{-6}$–$10$, and $\beta_1\in\{0,0.9\}$.
- Minimum $p$ among cases with $t^*(\eta^*)<0.8$: **2.00**.
- No case with $p<1.6$ had an interior optimum.
- This agrees with the existing toys ($b\propto S^{\sim2}$) and with `shared_step_size.md` §4.1, where $\kappa$ rises with $S$ in every fixed-landscape toy.

**Conclusion (revised).** The real $p$ of 1.23 (Qwen r16), 1.35 (Qwen r256) and about 0.9 (Llama, $\kappa\propto S^{-1.1}$) requires the curvature along the step to fall with $S$ through **state dependence**.
- That state can belong to the landscape (§4b) or to the optimizer: the LoRA factors (§4a).
- The first version wrongly said that a fixed-$\Sigma_x$ linear MSE toy cannot reach $p<2$. The H3 toy N4 is a counter-example: fixed $H=\Omega\otimes\Sigma$ with $p=1.64$ (r16). The factor-state channel explains it.

## 4a. The factor-state channel: erosion of $A$'s initial rows (derived and checked)

**Code and data.** `factor_state_sim.py` reproduces N4 in $H$'s eigenbasis, on CPU, with synthetic noise of covariance $s\,\Omega\otimes\Sigma$ (the toy's N5 c = 1 form). Outputs: `fs_r16.json`, `fs_r256.json`, `fs_r16_freezeA.json`, `fs_r16_om{0,2}.json`, and `fsb_r{16,256}.json`, the last pair binned by input mode.

**Readouts** (end of run, $T=2000$):
- $\kappa_{\rm in}(A)=\operatorname{tr}(A\Sigma A^\top)/\|A\|_F^2$, the input-side curvature of $A$'s rows.
- $\kappa_{\rm out}(W)=\operatorname{tr}(W^\top\Omega W)/r$, with $W=\operatorname{polar}(m_B)$, the output-side curvature of the column space of $\mathrm dB$.

**[checked] Where $\kappa$ moves** (r16, $\eta^*=10^{-3}$, $\Omega\propto k^{-1}$):

| $\eta$ | 3e-4 | 6e-4 | 1e-3 | 2e-3 | 4e-3 |
|---|---|---|---|---|---|
| $\kappa$ (step) | 24.6 | 24.6 | 22.0 | 15.6 | 12.9 |
| $\kappa_{\rm in}(A_T)$ | 1.40 | 1.42 | 1.17 | 0.81 | 0.63 |
| $\kappa_{\rm out}(W)$ | 16.0 | 16.1 | 16.1 | 16.0 | 16.0 |
| $\|A_T\|_F$ (init 4.02) | 4.02 | 3.96 | 3.85 | 3.53 | 2.94 |
| $\kappa$, $A$ frozen at init | 16.0 | 16.0 | 15.9 | 15.9 | 15.9 |

- $p$ over $[\eta^*/2,4\eta^*]$ is 1.63, against N4's 1.64.
- $\kappa_{\rm out}(W)$ is flat over 27× in $\eta$, as H3 found on seed 2.
- With $A$ frozen, $\kappa$ is flat and $p=2.00$. **The whole of $p<2$ comes from $A$'s state.**
- $\kappa_{\rm out}(W)$ matches a leverage (deterministic-equivalent) model with no fit: 15.1 at r16 and 2.76 at r256, against 16.0 and 2.9 measured. In that model the column space of a noise-dominated $d\times r$ matrix with row variances $\omega_k$ puts weight $\ell_k=\omega_k/(\omega_k+\mu_r)$ on output mode $k$, with $\sum_k\ell_k=r$. That weighting depends on $r$ and on $\Omega$'s exponent, not on $\eta$.

**[checked] What happens to $A$ is erosion, not diffusion into flat directions.** This differs from the coordinator's reading. Split $A_T$ along each input eigen-octave $j$ of $\Sigma$ as $A_T=c_jA_0+\delta A$, where $c_j=1+\langle\delta A,A_0\rangle_j/\|A_0\|^2_j$ is the retained amplitude of the initial rows:
- r16, $\eta=10^{-3}$: $-\ln c_j/\lambda_j$ = 0.16, 0.16, 0.16, 0.13, 0.12, then $\to0$ for $\lambda\gtrsim10$. So $-\ln c_j\approx\Lambda\lambda_j$ with $\Lambda=0.16$, saturating at the stiff end.
- r16, $\eta=4\times10^{-3}$: $\Lambda=1.4$.
- r256, $\eta=1.6\times10^{-3}$: $\Lambda=0.28$.
- **$\|A_T\|_F$ falls with $\eta$.** The cross term $2\langle\delta A,A_0\rangle$ is negative and dominates $\|\delta A\|^2$ in every soft bin.
- The noise part $\|\delta A\|^2_j/\|A_0\|^2_j$ rises in proportion to $\lambda_j$ and then saturates (r16, $\eta^*$: 0.006, 0.014, 0.04, 0.11, 0.27, 0.5, 0.6, 1.0, …). So the noise accumulates in the **stiff** input directions, up to a flat floor, not in the flat ones.
- $\kappa_{\rm in}$ falls because $A$ loses the stiff-to-mid part of its initial mass while its initial soft-direction mass survives. $A$'s mass retreats to the flat directions; it does not diffuse into them.

**[derived] Dynamics of $A$'s rows.**

The gradient on $A$ is $G_A=B^\top G_W$. Its mean is $K_B(A-A^\star)\Sigma$, with $K_B=B^\top\Omega B$ and $A^\star$ the minimizer for the current $B$. Its noise has covariance $s\,K_B\otimes\Sigma$, so it is aligned with $\Sigma$ on the input side.

For a wide noise-dominated $m_A$ ($r\ll d$), polar normalization acts only on the $r$-side: $\operatorname{polar}(m_A)\approx(m_Am_A^\top)^{-1/2}m_A$, with $m_Am_A^\top\approx s_m s\operatorname{tr}\Sigma\,K_B$. Projecting onto input eigenvector $q_j$:
$$\mathbb E\,\mathrm dA\,q_j=-\gamma_j\,(A-A^\star)q_j,\qquad
\gamma_j=\frac{\rho\,\lambda_j\,\bar b}{\sqrt{s_m s\operatorname{tr}\Sigma}},\qquad \bar b\equiv\text{typical eigenvalue of }K_B^{1/2}.$$

1. **Initial rows.** The initial rows decay as $c_j=e^{-\lambda_j\Lambda}$, with
   $$\Lambda(\eta,T)=\sum_{t\le T}\frac{\rho_t\,\bar b_t}{\sqrt{s_m s\operatorname{tr}\Sigma}}.$$
2. **Saturation.** The decay saturates where $\gamma_j\gtrsim1$ per momentum time, or where the signal $A^\star$ dominates.
3. **Noise.** The polar step injects energy $\rho^2r\lambda_j/\operatorname{tr}\Sigma$ per step into input $j$ (its share of the noise). Momentum correlation multiplies this by $1/s_m$. Hence
   $$v_j=\min\Bigl(\frac{\rho^2r\lambda_jT}{s_m\operatorname{tr}\Sigma},\ \frac{\rho\,r\sqrt{s}}{2\bar b\sqrt{s_m\operatorname{tr}\Sigma}}\Bigr),$$
   which rises as $\lambda_j$ and then is flat. This matches the binned $\|\delta A\|^2$ profile.
4. **Result.**
   $$\kappa_{\rm in}(A_T)=\frac{\sum_j\lambda_j\bigl(a_{0j}^2e^{-2\lambda_j\Lambda}+v_j+a^{\star2}_j\bigr)}{\sum_j\bigl(a_{0j}^2e^{-2\lambda_j\Lambda}+v_j+a^{\star2}_j\bigr)}.\tag{4a}$$
   - $a_{0j}^2=r/d$ per mode for an isotropic init.
   - The $a^\star$ term is why $\kappa_{\rm in}$ first rises at low $\eta$: r16 goes from 0.91 at init to 1.42, as $A$ aligns to informative directions.
5. **Order-of-magnitude check of $\Lambda$.** r16, $\eta^*$: $\rho\approx8.9\times10^{-4}$, $\bar b\approx0.065$ averaged over the run, $\sqrt{s_ms\operatorname{tr}\Sigma}=0.92$. This gives $\Lambda\approx0.12$ against the measured 0.16.
6. **$\eta$-scaling.** With $\rho\propto\eta$ and $\|B\|\propto\eta^{0.68}$ (measured), $\Lambda\propto\eta^{1.7}$. The fitted exponent is 1.4–1.6 at r16 and 1.1–1.4 at r256.

**[derived] $p$ from this channel.** Write $\kappa=\operatorname{tr}(W^\top\Omega W\,A\Sigma A^\top)/\|A\|_F^2$, which is exact for $U=\mathrm dB\,A$ and has $\eta$-flat output weights. For the exponentially eroding part of (4a),
$$p-2=\frac{\mathrm d\ln\kappa}{\mathrm d\ln\kappa_{\rm in}^{(\Omega)}}\cdot\Bigl(-2\Lambda\,\frac{\operatorname{Var}_w(\lambda)}{\langle\lambda\rangle_w}\Bigr)\cdot\frac{\mathrm d\ln\Lambda}{\mathrm d\ln\bar S},\qquad\frac{\mathrm d\ln\Lambda}{\mathrm d\ln\bar S}\approx1+\frac{\mathrm d\ln\bar b}{\mathrm d\ln\bar S}\approx1.5\text{–}1.7.\tag{4b}$$
- $w$ is $A_T$'s own energy distribution over $\Sigma$-modes, restricted to the unsaturated part.
- $\kappa_{\rm in}^{(\Omega)}$ is $\kappa_{\rm in}$ taken over the $r$-space directions weighted by $W^\top\Omega W$. Only the $A$ rows paired with stiff output directions count. For a steep $\Omega$, few $r$-directions carry $b$. If those rows hold signal and are not eroded, as at $\Omega^2$ r16, $\kappa$ decouples from $\kappa_{\rm in}$ and $p\to2$.
- **[checked]** At r16, $\mathrm d\ln\kappa_{\rm in}/\mathrm d\ln\bar S=-0.47$ and $\mathrm d\ln\kappa/\mathrm d\ln\bar S=-0.37$ over $[\eta^*/2,4\eta^*]$, so $p=1.63$.
- **[checked] The $\Omega$ exponent.**

  | $\Omega$ exponent | $\eta^*$ | $p$ | $\kappa_{\rm in}$ from $\eta^*/2$ to $4\eta^*$ |
  |---|---|---|---|
  | 0 | 6e-4 | 1.87 | falls 1.95 → 0.62, but with $\Omega=I$ the output weights are uniform and the B·dA share grows |
  | 1 | 1e-3 | 1.63 | falls |
  | 2 | 2.5e-3 | 1.96 | falls 0.77 → 0.57, but $\kappa$ (68 → 55 → 64) is carried by signal-aligned rows paired with the top 1–2 $\Omega$ modes |

**[derived] Why r16 and r256 differ.**
- In $\Lambda$, both $\rho=\eta/(\sigma_A+\sigma_B)$ and $\bar b$ are per-direction factor scales.
- At fixed $\eta$, $\Lambda$ is about the same at both ranks: 0.16 at r16 against about 0.14 interpolated at r256, both at $\eta=10^{-3}$.
- But the toy's $\eta^*$ is 5× lower at r256, and $\sigma_{\max}(A_0)=1+\sqrt{r/d}$ is larger there. So $\Lambda(\eta^*)$ is about 0.16 at r16 against about 0.02 at r256: $A$ is barely eroded at the r256 optimum (‖A‖ 15.92 against 16.0).
- Erosion turns on only above $\eta^*$, which gives the smaller $p$-deficit at r256 (1.84–1.88 against 1.63).
- The same erosion profile also sets $t^*$. Erosion lowers $b$ relative to $D$, and r256 at $\eta^*$ keeps the larger $t^*$ because its $b$ is not reduced.
- General rule: **the rank with the smaller $\Lambda(\eta^*_r)\,\operatorname{Var}(\lambda)/\langle\lambda\rangle$ has $p$ closer to 2.**

## 4b. Landscape channels (conjecture)

1. **Edge pinning.** Directions at the preconditioned stability edge are held at $\lambda_{\rm edge}=\theta/\ell$, the analogue of central-flow self-stabilization; for EMA momentum, $\theta=2(1+\beta_1)/(1-\beta_1)$. Each contributes $b\propto\ell^2\lambda_{\rm edge}\propto S$. Directions below the edge contribute $\propto S^2$. Hence
   $$p\approx1+w_{\rm free},\qquad w_{\rm free}=\frac{b_{\rm below\ edge}}{b}.$$
   - Real $p=1.23$–1.35 means 65–77% of $b$ is carried by pinned directions.
   - Pinned directions also oscillate stationarily, which gives $t^*=\tfrac12$ for free.
   - As a continuum version, suppose the step-energy density over curvature falls as $\lambda^{-1-\zeta}$ above the edge, with $0<\zeta<1$, and every direction above the edge is pinned. Then $\kappa\propto\lambda_{\rm edge}^{1-\zeta}\propto S^{-(1-\zeta)}$, so $p=1+\zeta$, and $\zeta\approx0.3$.
2. **Noise-regulated curvature (central-flow drift).** The mean flow descends $L+\tfrac12\langle H,\Sigma\rangle$, so a coordinate $y$ on which $H$ depends drifts by $-\tfrac12\partial_y\langle H(y),\Sigma\rangle$.
   - With Fisher-like noise ($c_i\propto\lambda_i$), the stationary floor $\tfrac14\ell\sum c_i$ grows with the curvature. A persistent sharpening force of size $\gamma$ is then balanced when $\sum_i\lambda_i\propto\gamma/\ell$.
   - The regulated part of $\kappa$ then falls as $1/\ell$.
   - $p$ lies between 0 (the whole spectrum regulated) and 2 (none regulated). The real value says about half of $b$ is in regulated directions.
   - This mechanism does not depend on a stability edge.

### Telling the three channels apart

The three channels are factor state (§4a), edge pinning (§4b.1) and noise-regulated curvature (§4b.2).

1. **Freeze $A$ (B-only LoRA) and rerun a short PoLoRA ladder over $[\eta^*/2,4\eta^*]$.**
   - Factor state predicts $p\to2$, with $\kappa$ flat. In the toy this is **[checked]**: $p=2.00$.
   - Both landscape channels predict $p$ unchanged, since the loss surface still flattens.
   - A partial move splits $p-2$ between the channels.
2. **Cross-evaluate.** Take each $\eta_i$ run's endpoint step $U_i$. Evaluate $\kappa_{ij}=\langle U_i,H_jU_i\rangle/\|U_i\|^2$ with the Hessian $H_j$ at a different run's endpoint, using one fixed probe set.
   - Factor state: $\kappa$ follows the step ($i$) and not the Hessian ($j$).
   - Landscape: $\kappa$ follows $j$.
3. **Only if the landscape carries it:** Lanczos on $H_j$ along the ladder.
   - Edge pinning: the top eigenvalues move as $1/\eta$.
   - Regulation: $\langle\lambda\rangle_C$ moves while the top stays flat.

Supporting readout for the factor-state channel: $\kappa_{\rm in}(A_T)$ and $\|A_T\|_F$ against $\eta$ (§7 M6). These come from the final adapters plus activation statistics, with no new training.

## 5. $\bar S^*(r,T)$ and when it is shared across rank

From (3), with $F=qS^\nu$:
$$\boxed{\,\bar S^{*\,\nu}=\frac{\beta_{\rm p}(T)}{\nu\,q}\,}\tag{5}$$

**[derived] Closure for $q$.** Write $f^2$ for the share of the step energy that is noise, and $\kappa_n$ for the curvature along the noise part. Then (2) gives $F=\tau_C\,b_n/s_m$ with $b_n=\tfrac12\kappa_nf^2S^2$, so
$$q\,S^{\nu}=\frac{f^2\kappa_n\tau_C}{2s_m}S^2,\qquad \bar S^{*2}=\frac{2s_m\,\beta_{\rm p}}{\nu f^2\kappa_n\tau_C}\quad(\nu=2).$$

**Sharing condition.** $\bar S^*$ is shared across rank if and only if
$$\frac{\beta_{\rm p}}{f^2\kappa_n\tau_C/s_m}\ \text{does not depend on }r.$$

- Every factor here is a property of the merged step $U$ in weight space ($\kappa_n$ and $f$ along $U$, $\tau_C$ as the iterate's relaxation, $\beta_{\rm p}$ as progress per e-fold of $\|U\|_F$).
- None of them depends on the scale of the factors $A$, $B$.
- Measured so far:
  - $f$ is rank-free (noise/signal ratio 1.03 against 1.01);
  - $F^*$ is rank-free to 15%;
  - $\beta_{\rm p}$ rises 1.14× from r16 to r256;
  - $q$ rises 1.38× from r16 to r256.
- Why $\beta_{\rm p}$ and $\kappa_n\tau_C$ co-vary with rank is **not derived** here; it is the same open item as "$\beta_r\propto g_r$" in the note.

**[derived] Why unnormalized SGD with momentum breaks the sharing.**
- In SGD the W-space rate along mode $i$ is $\ell_i=\eta\,\mu_i$, where $\mu_i$ are eigenvalues of the factor-Gram metric (input side $A^\top A$, output side $BB^\top$). The step norm is $S=\eta\|G_\text{proj}\|$.
- At fixed $\eta$, the scale of the factors enters $\ell$ directly. That scale grows during training, and differently per rank ($\lambda_{\max}(A_T\Sigma_xA_T^\top)\propto r^{0.3\text{–}0.65}$ in the note).
- More importantly, SGD has a hard divergence edge $\eta\lambda_{\max}<2(1+\beta_1)/(1-\beta_1)$. Its up-side cost grows as $2/(2-\eta\lambda)$, so its $\eta^*$ sits a fixed fraction below the edge: the note's toy law $\eta^*\lambda_{\max}(A_T\Sigma_xA_T^\top)=$ const.
- Then $\bar S^*_{\rm SGD}=\eta^*g_{\rm SGD}\propto g_{\rm SGD}/\lambda_{\max}$, which carries the rank dependence of a factor-metric eigenvalue.
- The normalized step has no divergence in $\eta$: the factor step is set to $\rho$, and the merged update is bounded by $\eta$. Its optimum is the interior balance (5) between quantities in weight space.
- That is a necessary condition for sharing, not a sufficient one. The real SGD-momentum ratio of 1.57 is what (5) gives when $\eta^*$ is pinned by $\lambda_{\max}$ instead of by (3). I have not derived that number.

**[derived] Horizon dependence.**
$$\frac{\mathrm d\ln\bar S^*}{\mathrm d\ln T}=\frac1\nu\frac{\mathrm d\ln\beta_{\rm p}}{\mathrm d\ln T}\quad(q\text{ fixed}).$$
- With $L_{\rm mean}=A(S^\omega t)^{-\alpha}$, $\beta_{\rm p}=\omega\alpha A(S^\omega T)^{-\alpha}$, so $\bar S^*\propto T^{-\alpha/(\nu+\omega\alpha)}$.
- Real exponents are about −0.1 (Qwen) and −0.14 (Llama, 0.0363 → 0.0294 from 2000 to 9000 steps). With $\nu=2$ and small $\omega$, these imply $\alpha\approx0.2$–0.28.
- With $\nu=1$ and $\omega=0.8$ they imply $\alpha\approx0.11$–0.16.
- **[checked]** In the per-mode model with log-uniform loss mass ($\alpha\to0$), $\ell^*$ moves only from 0.316 to 0.282 between $T=2000$ and $T=8000$.

## 6. Real-model consistency checks (existing numbers, no new runs)

| check | formula | inputs | result |
|---|---|---|---|
| optimality, Llama | $\beta_{\rm p}=\nu F^*$ | $\beta_{\rm p}$ = 0.0114 / 0.0130, $F^*$ = 0.0058 / 0.0067 (r16 / r256, §3(d,e)) | $\nu$ = 1.97 / 1.94; consistent with the shed-floor exponents 1.1–2.0 |
| closure (2), Llama r16 | $\tau_C=s_mF^*/b^*$ | $b^*=D/(2(t^*-\frac12))\approx1.5\times10^{-5}/0.2$, $F^*=0.006$ | $\tau_C\approx4$ steps at $\eta^*$, so a drain at $\eta^*/10$ should take about 40 steps against the measured single-$\tau$ 97–117: within 2.5×, unresolved (multi-timescale floor; $D$ per cell is not pinned) |
| $t^*$ off the optimum, Qwen r16 | $t^*-\frac12=D/(2b)$, $D$ independent of rate | $D$ = 6.6–6.9×10⁻⁶, $b\propto S^{1.23}$ | the fall from 0.66 to 0.51 is reproduced; this is the identity (1) plus a $D$ that does not depend on the rate |

## 7. Measurements on the real model (Qwen2.5-0.5B r16/r256, three rates $\eta^*/2,\eta^*,4\eta^*$, endpoint checkpoints)

1. **M1. Lanczos on $H$ in the step metric**, as in auto-lr, on the probe set. Report the top 20 eigenvalues and the share of $b$ captured by each Lanczos bin, $\pi$-weighted.
   - Edge pinning (§4.1) predicts top eigenvalues $\propto1/\eta$ between $\eta^*$ and $4\eta^*$, with $\theta/\ell$ fixed, and 65–77% of $b$ in the top bins.
   - Noise-regulated curvature (§4.2) predicts that $\langle\lambda\rangle_C$ falls as about $\eta^{-0.7}$ while the top eigenvalues stay flat.
   - If neither the spectrum nor the bin shares move with $\eta$, both conjectures are dead.
2. **M2. Noise-started Lanczos for $C$** gives $\langle\lambda\rangle_C$ and then $\tau_C=1/(2\ell\langle\lambda\rangle_C)$. Check the closure $b^*=s_mF^*/\tau_C$. If $b^*$ is closer to $F^*/\tau_C$, without the $s_m$, then the polar step does not keep the momentum's noise filtering, and (4) loses its $1/s_m$. That would also mean the toy's momentum makes it behave unlike the real run.
3. **M3. Floor and swap tests on Qwen**, already run on Llama, give $F^*$ and $\beta_{\rm p}$. Predictions:
   - $\nu=\beta_{\rm p}/F^*\in[1,2]$;
   - $\omega_{\rm eff}=\beta_{\rm p}/(TD^*)$ small (≲0.2);
   - (4) reproduces $t^*(\eta^*)-\tfrac12=0.094$ (r16) and 0.089 (r256).
   - Implied by (3) with $T=2000$: $F^*=\omega_{\rm eff}\cdot0.0135/\nu$ (r16) and $\omega_{\rm eff}\cdot0.0177/\nu$ (r256).
4. **M4. Fast autocorrelation time of the iterate at $\eta^*$.** Correlate $\langle w_t-\bar w,w_{t+k}-\bar w\rangle$ from snapshots every step for about 200 steps. Prediction: a fast component of 4–15 steps, equal to $s_mF^*/b^*$.
5. **M5. Horizon.** Extend Qwen r16 at $\eta^*$ to $T=8000$.
   - Prediction from (4) with $\tau_C$ and $\omega_{\rm eff}$ unchanged: $t^*(\eta^*)-\tfrac12$ falls about 4×.
   - If $\omega_{\rm eff}$ falls with $T$, as it does on the update-count clock, the fall is smaller. The size of the drop measures $\mathrm d\ln\omega_{\rm eff}/\mathrm d\ln T$.

6. **M6. Input-side state of $A$.** No training needed. Use the final adapters of the existing e4d Qwen ladders together with each adapted layer's input-activation covariance $\Sigma_x$, as in `scripts/diag/lora_input_spectrum.py`. Readouts:
   - $\kappa_{\rm in}(A_T)=\operatorname{tr}(A_T\Sigma_xA_T^\top)/\|A_T\|_F^2$;
   - $\|A_T\|_F/\|A_0\|_F$, with $A_0$ rebuilt from the PEFT init seed;
   - the retained amplitude $c_j=\langle A_Tq_j,A_0q_j\rangle/\|A_0q_j\|^2$ along the eigenvectors $q_j$ of $\Sigma_x$.

   Predictions, if the factor-state channel acts:
   - $\kappa_{\rm in}(A_T)$ falls with $\eta$ at both ranks. Where $U\approx\mathrm dB\,A$, $\mathrm d\ln\kappa_{\rm in}/\mathrm d\ln\bar S\approx p-2$: −0.77 at r16 and −0.65 at r256 if this channel is all of $p$.
   - $\|A_T\|_F$ **decreases** with $\eta$, because the initial rows erode. If it increases instead, the cause is diffusion, which this derivation rules out in the toy.
   - $-\ln c_j\approx\Lambda\lambda_j$ for soft-to-mid $\lambda_j$ and saturates at the top, with $\Lambda\propto\eta^{1.4\text{–}1.7}$.
   - **Rank.** $\Lambda\propto\rho\,\bar b$, with $\rho=\eta/(\sigma_A+\sigma_B)$ and $\bar b\sim\|B\|_F/\sqrt r$. Real $\eta^*_{256}/\eta^*_{16}=0.5$. $\sigma_{\max}(A_0)$ is about 1.35× larger at r256 (PEFT init, $d_{in}=896$). With $\|BA\|^*$ shared, $\bar b$ is 4× smaller at r256. So $\Lambda(\eta^*_{256})/\Lambda(\eta^*_{16})\approx0.5\times0.74\times0.25\approx0.1$. The channel then predicts r256 erosion at $\eta^*$ about 10× weaker, and $p_{256}$ much closer to 2 than $p_{16}$.
   - The real values are 1.35 against 1.23. So at r256 this channel can carry only part of $p-2$, and a landscape channel (§4b) has to make up the rest. That holds unless M6 shows the predicted $\Lambda$ ratio is wrong.
   - **Caveat.** Real PoLoRA whitens the $A$ step with the diagonal $Q$ fitted to the input side. That flattens the $\lambda_j$-dependence of $\gamma_j$ along coordinate axes, though not along the off-diagonal spike of $\Sigma_x$, and would weaken the channel. M6 measures the net effect. The existing observation that trained $A$ has 0.04–0.5 of the random overlap with $\Sigma_x$'s top direction (`shared_step_size.md` §5) is the erosion signature.
7. **M7. Freeze-$A$ ladder plus cross-evaluation.** These discriminate between the three channels; see "Telling the three channels apart" in §4b.

## 8. What I could not derive

- **$p$ on the real model.** In the toy, §4a derives and checks $p<2$ from $A$-erosion. On the real model I cannot tell how $p-2$ divides between factor state and landscape; M6 and M7 decide. The erosion law $-\ln c_j=\Lambda\lambda_j$ and the $\eta$-scaling of $\Lambda$ rest on a linearized polar step and a measured $\|B\|\propto\eta^{0.68}$. I did not derive $B$'s growth exponent.
- **Rank sharing.** Why $\beta_{\rm p}/(f^2\kappa_n\tau_C)$ does not depend on rank under the normalized step. The note's open item ($\beta_r\propto g_r$) is not closed here.
- **The SGD ratio.** The value 1.57 for SGD with momentum. I only give the structural reason it is not 1: its optimum is set by a factor-metric stability edge.
- **The polar map.** The per-mode model linearizes the polar step and treats momentum as a linear EMA. The note's §3(e) finds that the linear EMA model misprices PoLoRA's one-step scatter by $10^4$. So the $s_m$ in (2), (4) and (5) is the least secure factor, and M2 tests it directly.
