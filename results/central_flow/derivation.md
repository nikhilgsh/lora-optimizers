# Central flow of the normalized, d-side-preconditioned step

Labels: **[D]** derived here, **[A]** approximation without an error bound, **[S]** assumption or choice, **[M]** measured in the toy (`toy.py`, `predict.py`, outputs in this directory).
Sources read: `docs/papers/central_flows_2410.24206.txt` §3.2, §4.2–4.3, §5 (eqs. 32–34), App. A.3 (eqs. 102–110, Def. 6–7); `~/auto-lr/docs/sgd-central-flow/main.tex` §"Deriving the central flow", §"The Regimes of SGD", §"Self-stabilization"; `docs/notes/dside_metric_coherent.md` §5 eq. (7); `lora_playground/polar_deteq.py`.

## 0. Setting and symbols

- One adapter side $X\in\mathbb R^{r\times d}$. The other factor is fixed. $w=\mathrm{vec}(X)$, with loss $L(w)$, gradient $g$, Hessian $H$ (Gauss–Newton, $H\succ0$ [S]).
- $Y$ is the $d\times d$ d-side metric, fixed over the window [S]. $P:=I_r\otimes Y$ is the preconditioner on $w$, so that $P\,\mathrm{vec}(G)=\mathrm{vec}(GY)$.
- Momentum: $m_t=\beta m_{t-1}+(1-\beta)g_t$, and the Nesterov momentum is $\hat m_t=\beta m_t+(1-\beta)g_t$, with $\beta=0.9$.
- Linear step: $\Delta_t=\eta\,P\hat m_t/\lVert P\hat m_t\rVert_F$. The polar step is in §3.
- Effective scalar step $\varepsilon_t:=\eta/\lVert P\hat m_t\rVert$. Under it the update is preconditioned GD with step $\varepsilon_t P$.
- Effective Hessian $\tilde H:=P^{1/2}HP^{1/2}=\sum_i\lambda_iv_iv_i^\top$, with $\tilde S:=\lambda_1$. Raw oscillation directions $e_i:=P^{1/2}v_i/\lVert P^{1/2}v_i\rVert$.
- Central-flow quantities: $\bar w(t)$ is the mean (time-averaged) iterate, $\delta_t=w_t-\bar w$, $\Sigma=\mathbb E\,\delta\delta^\top$ (raw coordinates), and $\bar g=\nabla L(\bar w)$.
- Momentum gains [D]:
  - $\gamma:=(1-\beta)(1+2\beta)/(1+\beta)=0.147$: the gain of $\hat m$ on a period-2 (alternating) signal.
  - $\kappa_n:=(1-\beta)^2[(1+\beta)^2+\beta^4/(1-\beta^2)]=0.0706$: the per-step variance gain of $\hat m$ on white noise.
  - The gain on a constant (DC) signal is 1.

## 1. Deterministic, linear step

**Stability (M1) [D].** On a mode with curvature $\lambda$ of $\tilde H$, the state $(x_t,m_{t-1})$ evolves by $F=\begin{pmatrix}1-\varepsilon\lambda(1-\beta^2)&-\varepsilon\beta^2\\(1-\beta)\lambda&\beta\end{pmatrix}$ (gradient units for $m$).
- The spectral radius crosses 1 through the eigenvalue $-1$ (period 2) at $\varepsilon\lambda=2/\gamma=13.57$.
- Numerically, $\rho(F)$ is 0.9997 at 13.57 and 1.006 at 13.60.
- With this momentum, the edge is therefore $\varepsilon\gamma\tilde S=2$, not $\varepsilon\tilde S=2$.

**Which directions go unstable [D].** Under $z=P^{-1/2}w$ the step is GD with step $\varepsilon$ on $\tilde H$. The directions that go unstable are the top eigenvectors $v_i$ of $\tilde H=Y^{1/2}H_dY^{1/2}$ (d-side) with $\varepsilon\gamma\lambda_i\ge2$, mapped back to raw weights as $e_i=P^{1/2}v_i$. They are neither the top eigenvectors of $H$ nor the update direction.

**Time averages.**
- $\mathbb E\,g(w_t)\approx\bar g+\tfrac12\nabla\langle H,\Sigma\rangle$ (paper eq. 102) [A: 2nd-order Taylor].
- $\mathbb E\lVert P\hat m_t\rVert^2\approx\lVert P\bar g\rVert^2+\gamma^2\,\mathbb E\lVert PH\delta\rVert^2$ [A]. This takes the oscillation to be period-2 and drops the EMA lag of the mean gradient.
- If $\delta\in P^{1/2}\ker(\tilde H-\tfrac{2}{\gamma\varepsilon}I)$ (complementarity, as in A.3), then $PH\delta=\tfrac{2}{\gamma\varepsilon}\delta$ [D]. So $\gamma^2\mathbb E\lVert PH\delta\rVert^2=4\,\mathrm{tr}\Sigma/\varepsilon^2$ [D].
- With $\nu:=\mathbb E\lVert P\hat m\rVert^2$ adapting instantly (the $\beta_2=0$ limit of A.3, here exact, since the normalization uses the current $\hat m$):
$$\nu=\lVert P\bar g\rVert^2+\frac{4\nu}{\eta^2}\mathrm{tr}\,\Sigma .\tag{CF0}$$

**(a) Mean flow [D under the ansatz; P frozen].**
$$\frac{dw}{dt}=-\varepsilon\,P\Bigl[\nabla L(w)+\tfrac12\nabla_w\langle H(w),\Sigma(t)\rangle\Bigr],\qquad \varepsilon=\begin{cases}\eta/\lVert P\nabla L\rVert & \text{stable: }\eta\gamma\tilde S<2\lVert P\nabla L\rVert\\ 2/(\gamma\tilde S(w)) & \text{EOS}\end{cases}\tag{CF1}$$
- At EOS, $\eta$ drops out of the step size, which is set by $\tilde S(P)$ alone. $\eta$ only sets $\Sigma$, and with it the curvature penalty.
- This is the matrix-$P$ extension of the paper's NGD result (eqs. 28–29, 110).

**(b) Σ [D].**
- Conditions: $\Sigma\succeq0$; $\mathrm{span}\,\Sigma\subseteq P^{1/2}\,\mathrm{span}\{v_i:\varepsilon\gamma\lambda_i=2\}$; and the trace fixed by (CF0) with $\sqrt\nu=\eta\gamma\tilde S/2$:
$$\mathrm{tr}\,\Sigma=\frac{\eta^2}{4}-\frac{\lVert P\bar g\rVert^2}{(\gamma\tilde S)^2}\ \ (\ge0,\ \text{else stable}).\tag{CF2}$$
- With one critical eigenvalue, $\Sigma=\mathrm{tr}\Sigma\,e_1e_1^\top$.
- With a degenerate critical set, the split within it is the A.3 SDCP (Def. 7) at $\beta_2\to0$: the trace is pinned by (CF2), and the split keeps every critical eigenvalue at the common edge. I have not solved this case in closed form.

**(c) Energy split [D, 2nd order].** $\lVert\Delta_t\rVert=\eta$ exactly. Averaged over the oscillation,
$$1=f_{\rm prog}+f_{\rm osc},\quad f_{\rm prog}=\frac{\varepsilon^2\lVert P\bar g\rVert^2}{\eta^2}=\Bigl(\frac{2\lVert P\bar g\rVert}{\eta\gamma\tilde S}\Bigr)^2,\quad f_{\rm osc}=\frac{4\,\mathrm{tr}\Sigma}{\eta^2}.\tag{CF3}$$
- The mean-flow loss rate at EOS is $-\tfrac{2}{\gamma\tilde S}\bar g^\top P\bar g$, plus the penalty term.
- Because $\tilde S=\lambda_{\max}(P^{1/2}HP^{1/2})$ implies $P\preceq\tilde S H^{-1}$, the rate obeys
$$q(P):=\frac{\bar g^\top P\bar g}{\tilde S(P)\,\bar g^\top H^{-1}\bar g}=\frac{h^\top\bar A h}{\lambda_{\max}(\bar A)\lVert h\rVert^2}\le1,\qquad \bar A:=H^{1/2}PH^{1/2},\ h:=H^{-1/2}\bar g. \tag{D1}$$
- Equality holds iff $P\propto H^{-1}$ on $\bar g$ [D].
- So P's spectrum relative to H is the spectrum $\{a_i\}$ of $\bar A$, which is the same as that of $\tilde H$. At the edge, the merit is the signal-weighted mean of $a$ divided by its maximum.

## 2. Minibatch noise

- $\hat m=\bar g+(\text{oscillation})+\xi$, with $\mathrm{Cov}\,\xi_{\rm step}=C/B$. Then
$$\nu\approx\lVert P\bar g\rVert^2+\gamma^2\mathbb E\lVert PH\delta_{\rm osc}\rVert^2+\kappa_n\,\mathrm{tr}(PCP)/B,\qquad 1=f_{\rm prog}+f_{\rm osc}+f_{\rm noise},\ f_{\rm noise}=\varepsilon^2\kappa_n\mathrm{tr}(PCP)/(B\eta^2). \tag{N1}$$
  [A: cross terms averaged out, and $\varepsilon$ treated as slow.]
- Covariance (SGD-central-flow draft, coupled flow, with step $\varepsilon P$, in $z$-coordinates):
$$\frac{d\tilde\Sigma}{dt}=\varepsilon\bigl[-\mathcal T_\varepsilon[\tilde\Sigma]+\tfrac{\varepsilon}{B}\tilde C\bigr],\quad \mathcal T_\varepsilon=2\mathcal L-\varepsilon\mathcal Q-\tfrac{\varepsilon}{B}\mathcal V,\quad \tilde C=P^{1/2}CP^{1/2}. \tag{N2}$$
  The mean flow is (CF1) with $\Sigma=P^{1/2}\tilde\Sigma P^{1/2}$ [A, as in the draft]. Momentum moves the discretization pole to $\varepsilon\lambda_i=2/\gamma$ (M1). In the SDE limit, noise enters $\Sigma$ with DC gain 1, not $\kappa_n$ [D, linear filter].
- Per mode in the eigenbasis of $\tilde H$, the stationary covariance is the exact discrete Lyapunov solution of the $F$ in M1 driven by $\tilde C_{ii}/B$ (N3, `predict.py:per_mode_var`).
- Self-stabilization works through two channels [D from N1–N2]:
  1. The curvature penalty $\tfrac12\nabla\langle H,\Sigma\rangle$, as for SGD.
  2. The step-size channel, which is algebraic and fast: any growth of oscillation or noise energy raises $\nu$ and lowers $\varepsilon$. SGD has no such channel.
- **Noise-regime merit (D2) [D per mode, under three assumptions].** The assumptions: linearized about the minimum, $C=cH$, and the whitened signal isotropic.
  - Mode $i$ has rate $z_i=\varepsilon a_i$ and per-mode loss $\tfrac12 s_ie^{-2z_iT}+\tfrac{c}{4B}z_i$. P enters only through $z_i$.
  - The optimum is a common $z^*$, so $a$ should be flat ($P\propto H^{-1}$).
  - At the tuned $\eta$ the excess is $\approx T\tfrac{c}{4B}z^{*2}\sum_i(a_i/\bar a-1)^2$, i.e. it grows with $d\cdot\mathrm{Var}(a)/\mathbb E[a^2]$.
  - Below the tuned $\eta$ (progress-limited), more gain on high-$a$ modes helps, because it raises their rate.

## 3. msign

- Exact [D]: $\operatorname{msign}(\hat mY^{1/2})Y^{1/2}=(\hat mY\hat m^\top)^{-1/2}\hat mY$. This is a two-sided preconditioner $Y\otimes Q_t$ with $Q_t=(\hat m_tY\hat m_t^\top)^{-1/2}$, which depends on the current momentum.
- In the noise-dominated regime the deterministic equivalent (`polar_deteq.py`) applies [A, iid rows]:
  - It gives $\mathbb E[\Delta^\top\Delta]\propto T^{-1/2}A\,\psi(A)\,A\,T^{-1/2}$ with $\psi(a)=\tau/(1+\tau a)$ and $\sum_j\tau a_j/(1+\tau a_j)=r$, for $A=T^{1/2}YT^{1/2}$.
  - The linear step gives $T^{-1/2}A^2T^{-1/2}$.
  - So msign replaces $a^2$ by $a^2\tau/(1+\tau a)$, which compresses only the directions with $\tau a\gtrsim1$.
  - For $r\ll d$ and a moderately spread $a$ (flat $a$ at $r=256$, $d=8192$ gives $\tau a\approx0.03$), msign acts on the d-side as the linear step up to a scalar, and §1–2 apply.
- At a coherent EOS oscillation the response of msign to a low-rank spike saturates (singular values are capped at 1), so the period-2 growth is bounded, as for sign methods.
  - A central flow for that case would need the Jacobian of msign at the bulk (Dang et al.). It is **not derived** here [open].
  - The toy runs a polar arm to check whether the ranking from the linear theory survives.

## 4. (d) Predictions for Y_Φ vs Y_cand and the level ℓ

Premise [S]: $H_d\propto T$ on the d-side (Fisher ≈ GN, KFAC-type d-side marginal), so $\bar A$'s spectrum is that of $A=T^{1/2}YT^{1/2}$.

1. **Which regime.** The full-update directional sharpness you measured is the energy-weighted mean of $a$, not $\lambda_{\max}$.
   - A value of $\eta_{\rm eff}\lambda_{\rm dir}\approx10^{-3}$ therefore says the update as a whole is far from the edge. It says nothing about the top few $v_i$, and the edge is $\varepsilon\gamma\lambda_i=2$, i.e. $\varepsilon\lambda_i=13.6$.
   - If every $\varepsilon\gamma\lambda_i\ll2$, the relevant merit is D2 (noise), not D1 (edge). The toy's SGD runs are in this regime ($\varepsilon\gamma\lambda_{\max}/2\le0.13$ [M]), and the real model likely is too.
2. **Φ vs cand.**
   - The KL criterion is $\Phi(Y;T)-\text{const}=\sum_j(a_j-\log a_j)$. It punishes small $a$ without bound and large $a$ only linearly.
   - Both step merits (D1, D2) are scale-free and are driven by the large $a$: $\lambda_{\max}$, or $\mathbb E a^2$.
   - A KL-moment-matched $Y_\Phi$ can therefore accept over-gained high-κ directions to avoid under-gained ones.
   - **Prediction:** $\mathrm{Var}(a)/\mathbb E a^2$ and $\lambda_{\max}(A)/\bar a$ are larger for $Y_\Phi$ than for $Y_{\rm cand}$ on the sides where $\Phi$ trains slower. The candidate then wins at the tuned lr.
   - The measured +5–16% curvature cost $c$ of Φ's unit step is consistent with this but is a different statistic: $c\propto\mathrm{tr}(A^2)/\mathrm{tr}(A^2T^{-1})$.
   - **Secondary prediction (D2):** Φ's deficit shrinks, then reverses, toward the low-lr (progress-limited) end of the ladder.
3. **Level ℓ.**
   - Lowering ℓ multiplies $Y$ on the complement of $U$ by $\ell_{\rm old}/\ell_{\rm new}$, which raises the bulk $a$.
   - If the span's $a$ exceed the bulk's, lowering ℓ flattens $A$ and speeds training, up to the ℓ where the two equalize. Past that point it slows training: the dependence is unimodal, with $\ell^*=\arg\min\mathrm{Var}(a)/\mathbb E a^2$.
   - For a normalized step, a top boost by ρ is the same knob as scaling ℓ by 1/ρ, by scale invariance.
4. **Many steps.** With the other factor fixed, the d-side curvature is set by the frozen base's input statistics. $\nabla\langle H,\Sigma\rangle$ acts mainly on the output-side curvature, so "acceleration via regularization" should not reorder the d-side metrics [S]. The test: the spectrum of $A$ is stable along both runs.

## 5. Toy validation [M]

- Model: $f=\tanh(BAx)$, $d=64$, $r=8$, $m=16$, $n=4096$, input spectrum $\lambda_j=j^{-1.5}$, label noise 0.3.
- Optimizer: Nesterov 0.9, normalized step.
- Arms: $Y=\mathrm{diag}(\lambda^{-\alpha})\times(\rho$ on the top-10% curvature coordinates$)$, for $\alpha\in\{0.5,1,1.5\}$ and $\rho\in\{\tfrac14..4\}$, with η over a ×2 grid. All configurations are batched; each grid runs in about 15 s.

1. **Target phenomenon reproduced** (α=1, the base $Y\propto T^{-1}$; SGD B=64; 3000 steps; 4 minibatch seeds; η tuned per arm, optimum inside the grid). Values are final eval losses:

   | step map | ρ=2 (Φ-like) | ρ=1 (cand) | ρ=0.5 | gap, ρ=2 − ρ=1 |
   |---|---|---|---|---|
   | linear | 0.00947 | 0.00914 | 0.00906 | +3.6%, 4/4 seeds |
   | polar | 0.00729 | 0.00716 | 0.00737 | +1.8%, 4/4 seeds |

   (`seeds_a1.json`.)
   - At the smallest η, Φ-like is better (linear 0.423 against 0.440), as D2 predicts for the progress-limited regime.
2. **Sign test of D2.** The sign of the effect of more top gain follows where the large $a$ sit:
   - α=0.5: less top gain wins, monotonically.
   - α=1: optimum at ρ≈0.5–1.
   - α=1.5: more top gain wins.
   - This holds in both the linear and the polar arms (`grid.json`).
   - The linearized stochastic central flow (`predict.py`, no fitted parameters) reproduces the ρ-ordering within each α. The log correlation with the observed tuned final eval over all 105 configurations is 0.98. Its absolute level is about 2× low, likely because the nonlinear early phase is not modelled.
3. **Deterministic EOS (CF1–CF2)**, full batch, α=1, η=0.04, ρ∈{1,2} (`diag_a1.0_eta0.04.json`):
   - At the end, the smoothed iterate has $\varepsilon\gamma\tilde S=2.002/2.003$ and $\mathrm{tr}\Sigma=0.998\,\eta^2/4$.
   - 100% of the oscillation lies on $e_1=P^{1/2}v_1$.
   - In this toy, $\tilde S$ decreases during training (no progressive sharpening), so the edge binds only at the terminal oscillation.
   - I did not validate the full ODE integration of CF1: the Hessian-per-step implementation was too slow and was stopped.

## 6. Measurement on the real model that tests (d)

1. From the saved blocks of `results/energy_offline/` (same $\hat T$, $U,K,\ell$, $D_\Phi$, $D_{\rm cand}$), per side:
   - compute the spectrum of $A=\hat T^{1/2}Y\hat T^{1/2}$ for each rule (or the top-k by Lanczos, plus $\mathrm{tr}A$, $\mathrm{tr}A^2$);
   - report $\mathrm{Var}(a)/\mathbb E a^2$ and $\lambda_{\max}/\bar a$, Φ against cand;
   - the prediction is that both are larger for Φ on the d=8192 sides.
2. Repeat with ℓ scaled by {½, 1, 2}. The prediction is a minimum of $\mathrm{Var}(a)/\mathbb E a^2$ near the ℓ that trains fastest.
3. Edge check per direction:
   - compute $\varepsilon\gamma\lambda_i$ for the top 10 eigenpairs of $\tilde H$ (frozen Y, GN), with $\varepsilon=\eta/\lVert P\hat m\rVert$ from the logs;
   - also compute the lag-1 autocorrelation of the projections of successive steps onto $e_i$;
   - EOS predicts values near 2 and a negative autocorrelation; otherwise use D2.
4. Lr-ladder check from runs already on disk: the Φ − cand gap should shrink or flip sign at the lowest lr.
