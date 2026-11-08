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

This is already written in `docs/notes/shared_step_size.md` §3(a).
- On its own it says nothing about the optimum: it moves the question to $D$ and $b$.
- The theory has to say why $D/(2b)$ takes the value 0.06–0.1 at $\eta^*$, and how $b$ scales with $S$.

## 2. Per-mode closure for $a$, $b$ and $F$, with momentum

Mode $i$, writing $x$ for the iterate's deviation along it:
$$m'=\beta_1m+(1-\beta_1)(\lambda_ix+\xi),\qquad x'=x-\ell m',\qquad u=-\ell m',\qquad \operatorname{Var}\xi=c_i.$$

**[derived]** Under A1–A4, at stationarity:
$$Q_i=\frac{\ell c_i}{2\lambda_i},\qquad F_i=\tfrac14\ell c_i,\qquad
b_i=\tfrac12\lambda_i\,\mathbb Eu_i^2=\tfrac12\lambda_i\ell^2c_i\bigl(s_m+\tfrac12\ell\lambda_i\bigr),\qquad a_i=-b_i\ \text{(stationary)}.$$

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
- With $\nu=2$, (3) is exactly the ansatz $S^*=\sqrt{\beta/2q}$ of `shared_step_size.md` §5, which predicted Llama $\bar S^*$ to within 6% (r16) and 17% (r256).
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

**[derived] With fixed $H$ and $C$, $p\ge2$ in the stationary noise-dominated regime.**
- From §2, $\pi_i\propto c_i(s_m+\tfrac12\ell\lambda_i)$. The $\ell$-dependent term moves step energy towards stiff modes, so $\kappa$ does not decrease.
- Signal makes $\pi_i$ larger by $\lambda_i^2e_i(T)^2$. Raising $\ell$ depletes the stiff signal first, which lowers $\kappa$. But signal-dominated step energy means $|a|\gg b$, hence $t^*\gg\tfrac12$.

**[checked]** `search_regime.py` covered 200 random power-law quadratics, 152 of them with an interior $\eta^*$. They varied the spectral range $10^{-8}$–$10^{-4}$ to 1, $c(\lambda)\propto\lambda^{-0.5\ldots2.5}$, $e^2(\lambda)\propto\lambda^{-1.5\ldots0.5}$, $\operatorname{tr}C$ over $10^{-6}$–$10$, and $\beta_1\in\{0,0.9\}$.
- Minimum $p$ among cases with $t^*(\eta^*)<0.8$: **2.00**.
- No case with $p<1.6$ had an interior optimum.
- This agrees with the existing toys ($b\propto S^{\sim2}$) and with `shared_step_size.md` §5, where $\kappa$ rises with $S$ in every fixed-landscape toy.

**Conclusion.** The real $p$ of 1.23 (Qwen r16), 1.35 (Qwen r256) and about 0.9 (Llama, $\kappa\propto S^{-1.1}$) requires the curvature along the step to fall with $S$ through **state dependence**. Either the landscape the run ends in is flatter at larger $\eta$, or the optimizer's state redirects the step towards flatter directions at larger $\eta$. A fixed-$\Sigma_x$ linear MSE toy cannot reach $p\approx1.3$ for any knob setting.

**[conjecture] Two mechanisms, each with an exponent.**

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

The two mechanisms differ in one place. Under mechanism 1, only the **top** curvatures of $H$ in the step metric move as $\propto1/\eta$ across the ladder. Under mechanism 2, the **noise-weighted mean** $\langle\lambda\rangle_C$ moves while the top need not (measurement M1).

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

## 8. What I could not derive

- **$p$ itself.** I only show that $p<2$ cannot come from a fixed landscape, and give two state-dependent mechanisms with their exponent relations. Which one acts, and why the share is 65–77%, is open (M1).
- **Rank sharing.** Why $\beta_{\rm p}/(f^2\kappa_n\tau_C)$ does not depend on rank under the normalized step. The note's open item ($\beta_r\propto g_r$) is not closed here.
- **The SGD ratio.** The value 1.57 for SGD with momentum. I only give the structural reason it is not 1: its optimum is set by a factor-metric stability edge.
- **The polar map.** The per-mode model linearizes the polar step and treats momentum as a linear EMA. The note's §3(e) finds that the linear EMA model misprices PoLoRA's one-step scatter by $10^4$. So the $s_m$ in (2), (4) and (5) is the least secure factor, and M2 tests it directly.
