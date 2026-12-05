# One-step optimal ridge θ* for the d-side damped inverse

**Status.** Derivation and numeric test on the 28 on-disk sides; not audited. Code and logs:
`results/theta_onestep/` (`onestep.py`, `aggregate.py`, `PREDICTIONS.md` written before the real-T numbers,
`validate.log`, `run_*.log`, `aggregate.log`).

## 1. Symbols

| symbol | shape | meaning |
|---|---|---|
| $d$ | scalar | side dimension ($d_{\rm in}$ for A, $d_{\rm out}$ for B) |
| $T$ | $d\times d$, PSD | true second moment of the side's rows $x$ ($x=B^\top G$ rows for A, $AG^\top$ for B); eigenvalues $t_1\ge\dots\ge t_d$ |
| $\bar\tau$ | scalar | $\operatorname{tr}T/d$ |
| $\langle f(t)\rangle$ | scalar | $\frac1d\sum_i f(t_i)$, uniform average over $T$'s eigenvalues |
| $\hat T=T+E$ | $d\times d$ | the optimizer's EMA estimate; $E$ the estimation noise |
| $\theta$ | scalar | ridge |
| $\hat P$ | $d\times d$ | $(\hat T+\theta I)^{-1}$, the d-side preconditioner |
| $g$ | $d$ | gradient direction the step acts on |
| $H$ | $d\times d$ | local curvature seen by the side |
| $\eta$ | scalar | learning rate |
| $n$ | scalar | effective number of rank-one samples in $\hat T$; on disk $n_{\rm eff}=r_{\rm eff}(1+\beta)/(1-\beta)$, β = 0.99 |
| $r_{\rm eff}$ | scalar | rows per B16 block that give the measured block noise if rows were Gaussian: $r_{\rm eff}=((\operatorname{tr}T)^2+\operatorname{tr}T^2)/V_{\rm blk}$ |
| $\gamma$ | scalar | $d/n$ |
| $M$ | $d\times d$ | $T^{1/2}\hat PT^{1/2}$, the preconditioner in whitened coordinates |
| $\kappa$ | scalar | effective ridge of the Wishart deterministic equivalent, eq. (6) |
| $\mathrm{df}_k(\kappa)$ | scalar | $\operatorname{tr}[T^k(T+\kappa I)^{-k}]$, $k=1,2$ |

## 2. Objective and model choices

**Step and decrease.** On the quadratic $L(w-u)=L(w)-g^\top u+\tfrac12u^\top Hu$ with $u=\eta\hat Pg$ and the lr
chosen optimally per step, $\eta^*=g^\top\hat Pg/(g^\top\hat PH\hat Pg)$ and

$$\Delta L^*=\frac{(g^\top\hat Pg)^2}{2\,g^\top\hat PH\hat Pg}.\tag{1}$$

$\Delta L^*$ is invariant to rescaling $\hat P$, so only the shape of $\hat P$ matters.

**Model choices.**
- (M1) Curvature $H=hT$, $h>0$ a scalar. This is the d-side premise that the ideal metric is $T^{-1}$; $h$ drops out
  of (1).
- (M2) Gradient $g\sim\mathcal N(0,T)$, independent of $\hat T$. The signal-plus-noise variant $g=\mu+\xi$ with
  $\mathbb E\mu\mu^\top=sT$, $\operatorname{Cov}\xi=T$ and the lr optimal for the expected loss gives
  $\Delta L^*\propto s^2(\operatorname{tr}\hat PT)^2/((1+s)\operatorname{tr}\hat PT\hat PT)$, the same function of θ as (2)
  below, so θ* does not depend on the SNR $s$. θ* moves only if $\mu$, $\xi$ and $H$ have different shapes.
- (M3) Noise $E$: (i) measured, $\hat T=\bar T\pm aD$ with $D=T_1-T_2$ and
  $a=\sqrt{N_{\rm ema}/N_{\rm half}}/\sqrt2$ (the EMA's Frobenius noise), divided by $\sqrt s$ for an $s$-fold
  larger $n$; (ii) Wishart, $\hat T=\frac1n\sum_{j=1}^nx_jx_j^\top$, $x_j\sim\mathcal N(0,T)$.
- (M4) Truth: $T:=\bar T=(T_1+T_2)/2$ (plug-in). $\bar T$ carries the noise of 96 blocks, about half the EMA's
  per-entry variance; Section 5.3 bounds the effect.

**Objective.** Write $D(\theta):=\mathbb E[(g^\top\hat Pg)^2/(g^\top\hat PT\hat Pg)]$. Cauchy–Schwarz with
$T^{1/2}\hat Pg$ and $T^{-1/2}g$ gives $D\le\mathbb E\,g^\top T^{-1}g=d$, with equality iff $\hat P\propto T^{-1}$.
For $g\sim\mathcal N(0,T)$ independent of $\hat P$, both quadratic forms concentrate:

$$\frac{D(\theta)}{d}\simeq\frac{(\operatorname{tr}M)^2}{d\operatorname{tr}M^2}
=\frac{(\operatorname{tr}\hat PT)^2}{d\operatorname{tr}(\hat PT\hat PT)}\in(0,1].\tag{2}$$

(2) is the squared mean over the mean square of $M$'s eigenvalues: the one-step objective rewards an isotropic $M$.
Checked: a Monte Carlo over 4000 draws of $g$ matches (2) to 0.2% on three synthetic spectra (`validate.log`, lines
"g-MC").

## 3. Wishart case: closed forms

**Deterministic equivalents** (Wishart rows, $n,d\to\infty$ at fixed γ). Define κ by

$$\theta=\kappa\Bigl(1-\frac{\mathrm{df}_1(\kappa)}{n}\Bigr).\tag{3}$$

Then

$$\operatorname{tr}\hat PT\simeq\frac\kappa\theta\,\mathrm{df}_1,\qquad
\operatorname{tr}(\hat PT\hat PT)\simeq\Bigl(\frac\kappa\theta\Bigr)^2\frac{\mathrm{df}_2}{1-\mathrm{df}_2/n},\tag{4}$$

$$\frac{D_W}{d}=\frac{\mathrm{df}_1^2\,(1-\mathrm{df}_2/n)}{d\,\mathrm{df}_2}.\tag{5}$$

(4) is the first- and second-order resolvent equivalent of ridge regression. Checked against Wishart Monte Carlo on
three synthetic spectra at $d=512$, γ ∈ {0.064, 0.256}: $|\Delta D/d|\le2.7\times10^{-3}$ and θ* agrees to 1%
(`validate.log`). The map θ ↦ κ is increasing, so θ* is found by maximizing (5) over κ.

**Limits.**
- θ → 0 with γ < 1: κ/θ → 1/(1−γ), and $D_W/d\to1-\gamma$ for every $T$.
- θ → ∞: $D_W/d\to(\operatorname{tr}T)^2/(d\operatorname{tr}T^2)$, the identity preconditioner's value.
- $T=\bar\tau I$: $D_W/d=(1-\gamma\beta_\kappa^2)$ with $\beta_\kappa=\bar\tau/(\bar\tau+\kappa)$, increasing in κ, so
  θ* = ∞. A finite θ* exists only because $T$ is anisotropic.

**Stationarity.** With $s_1=\operatorname{tr}[T(T+\kappa)^{-2}]$ and $s_2=\operatorname{tr}[T^2(T+\kappa)^{-3}]$,
$d\ln D_W/d\kappa=0$ reads

$$\frac{s_1}{\mathrm{df}_1}=\frac{s_2/\mathrm{df}_2}{1-\mathrm{df}_2/n}.\tag{6}$$

**Small-ridge closed form.** For κ ≪ $t_d$, expand $\mathrm{df}_1=d-\kappa d\langle t^{-1}\rangle+\kappa^2d\langle t^{-2}\rangle$
and $\mathrm{df}_2=d-2\kappa d\langle t^{-1}\rangle+3\kappa^2d\langle t^{-2}\rangle$. To second order in κ,

$$\ln\frac{D_W}{d}=\ln(1-\gamma)+\frac{2\gamma\langle t^{-1}\rangle}{1-\gamma}\kappa-\operatorname{Var}(t^{-1})\,\kappa^2,
\qquad\operatorname{Var}(t^{-1})=\langle t^{-2}\rangle-\langle t^{-1}\rangle^2.$$

The linear term is the noise the ridge removes; the quadratic term is the bias it adds by flattening $T^{-1}$. With
θ = κ(1−γ) from (3),

$$\boxed{\theta^*=\gamma\,\frac{\langle t^{-1}\rangle}{\operatorname{Var}(t^{-1})}+O(\gamma^2)},\qquad
\frac{\theta^*}{\gamma\bar\tau}=\frac{1}{\bar\tau\langle t^{-1}\rangle\,\mathrm{CV}^2(t^{-1})}.\tag{7}$$

$\mathrm{CV}(t^{-1})$ is the coefficient of variation of the inverse eigenvalues, and
$\bar\tau\langle t^{-1}\rangle$ is the arithmetic over the harmonic mean of $T$'s spectrum.

What (7) predicts:
- θ* ∝ γ = d/n: linear in $d$ and in $1/n$ at a fixed spectrum shape.
- The prefactor is set by the shape of the spectrum's bottom. A wide spectrum with AM/HM ≫ 1 and CV(1/t) ≳ 1 gives
  θ* ≪ γτ̄. The empirical rule θ = γτ̄ holds only for spectra with AM/HM · CV²(1/t) = 1.
- (7) needs κ* ≪ $t_d$. For sides with near-null eigenvalues the expansion fails ($\langle t^{-2}\rangle$ diverges) and
  (5)–(6) must be solved directly.

## 4. Numeric protocol

Per side (28 sides, polon_seed1 s4500, `/mnt/ceph/users/nghosh/theta_origin_T/`):
1. $\bar T,D$ in fp64, $\bar\tau$, $r_{\rm eff}$, $n_{\rm eff}$ exactly as `side_stats.py`
   (`.claude/worktrees/agent-a5b6c9b86105d0038/results/theta_rmt/`).
2. Measured noise (M3-i): two draws $\hat T=\bar T\pm aD$. These are the only sign resamples of one $D$: a random
   sign flip $S$ in $\bar T$'s eigenbasis commutes with $\bar T$, so $\bar T+SDS=S(\bar T+D)S$ gives the same $D(\theta)$.
   There are no per-block matrices on disk, so block permutation is not possible. $|a|\le\tfrac12$, so
   $\hat T=(\tfrac12+a)T_1+(\tfrac12-a)T_2$ is PSD. $D(\theta)$ is (2) evaluated exactly in $\hat T$'s eigenbasis, averaged over the
   two draws.
3. Grid θ/τ̄ ∈ $10^{[-6,1]}$, 20 points per decade (extended below the requested 1e-4 so the smallest optima are
   bracketed); θ* refined by a parabola in ln θ through the three points around the grid maximum.
4. Wishart arm (M3-ii): (5) on eig($\bar T$), maximized over κ (3601-point grid). Truth-noise arm: (5) on eig($T_1$).
5. Both at $n=n_{\rm eff}$ and $n=8n_{\rm eff}$ ($r_{\rm eff}\times8$).
6. Added rules, on the same sides and draws:
   - R3 (Granziol–Baskerville 2011.08181 (15), target $\bar\tau I$): $\theta_{R3}=N_{\rm ema}/\operatorname{tr}T$, with
     $N_{\rm ema}=\mathbb E\lVert\hat T-T\rVert_F^2$. Through the definition of $r_{\rm eff}$ this equals
     $\gamma\bar\tau(1+1/\mathrm{PR})$, where $1/\mathrm{PR}=\operatorname{tr}T^2/(\operatorname{tr}T)^2$.
   - R5 (Wang–Pan–Tong–Zhu 2015, Stat. Sinica 25:993, Thm 4): the data-driven loss $L_n(\lambda)=1-\hat R_1^2/\hat R_2$,
     computed from eig($\hat T$) and $\hat y=\gamma$ only. Their loss $p^{-1}\operatorname{tr}(\alpha\hat P\Sigma-I)^2$, after optimizing α,
     equals $1-$(2). Their Thm 3 population form $L_H=1-f_1^2(f_2^{-1}-y)$ is (5). So R5 is a closed-form estimate of the
     same θ*, built without the truth.
   - Linear shrinkage $\tilde T(\beta)=\beta\hat T+(1-\beta)\hat\tau I$, with $\hat\tau=\operatorname{tr}\hat T/d$, reported as
     $\theta/\bar\tau=(1-\beta)/\beta$ (`shrink.py`). Three losses:
     - L1, Frobenius (Ledoit–Wolf form).
     - L2, Frobenius on the bulk $Q=I-U_kU_k^\top$, with $k_{\rm flat}=\#\{t_i>\bar\tau\}$ and $k\in\{16,64,256\}$.
     - L3, Stein $\operatorname{tr}(\tilde T^{-1}T)-\ln\det(\tilde T^{-1}T)-d$, minimized over β.
     - L3s, Stein with a free overall scale, which scores the shape only.
7. Truth-noise calibration (`truth_noise_check.py`): treat $S=$ eig($\bar T$) as a known spectrum and draw Wishart
   "truths" with $\bar T$'s noise ($96\,r_{\rm eff}$ rows). The factor
   $\mathrm{cal}=\theta^*_W(S)/\theta^*_W(\text{noisy }S)$ undoes the plug-in bias of (M4); `emp_cal` = emp × cal.

Runs: $d\le2048$ on the workstation CPU (4 threads); $d=8192$ on GPU allocation 7617682 (RTX PRO 6000, fp64 eigh
2.8 s at d = 8192, `eigh_time.log`). All 28 sides are in every arm (`aggregate.log`: "sides: 28").

## 5. Results

Predictions were frozen in `results/theta_onestep/PREDICTIONS.md` before the real-T numbers.
- One-step: (a) FAIL low, (b) PASS, (c) PASS with a slope below 1, (d) FAIL.
- Shrinkage block: L1 fails (a), (b), (d); L2 passes all four; L3 is within 2× of γτ̄ (the coordinator's frozen
  prediction).

### 5.1 Per-d medians [min, max] (`aggregate.log`)

Columns, all in units of $\bar\tau$:
- emp: the one-step θ* with measured noise.
- emp_cal: emp times the truth-noise calibration.
- wde: the Wishart deterministic-equivalent θ*.
- R5, R3: the two rules of item 6.
- L1, L2(k=64), L3: the linear-shrinkage optima.
- θ*/(γτ̄): emp divided by γ.

| d | n | γ | emp | emp_cal | wde | R5 | R3 | θ*/(γτ̄) | L1 | L2 (k=64) | L3 Stein |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 4 | 0.046 | 0.0068 [0.0011, 0.031] | 0.0078 | 0.0071 | 0.0073 | 0.050 | 0.27 [0.017, 1.17] | 0.0125 | 0.016 | 0.0071 |
| 2048 | 18 | 0.086 | 0.0060 [9.8e-5, 0.045] | 0.0089 | 0.0095 | 0.0100 | 0.092 | 0.049 [7e-4, 0.63] | 0.0012 | 0.014 | 0.0034 |
| 8192 | 6 | 0.31 | 0.0126 [0.0085, 0.021] | 0.052 | 0.041 | 0.051 | 0.32 | 0.043 [0.025, 0.067] | 0.013 | 0.072 | 0.021 |

**The one-step optimum is 10–20× below γτ̄ and below the c basin at d = 2048.** Every estimator of the
same objective agrees on this: measured noise, the Wishart equivalent, and R5 from $\hat T$ alone.

- R5 vs emp: Spearman 0.92, median ratio R5/emp = 1.8.
- One-step objective at the reference rules (median over d = 2048 sides): D(γτ̄)/D* = 0.87 and D(R3)/D* = 0.86;
  D(0.028τ̄)/D* = 0.98 and D(0.1125τ̄)/D* = 0.87.
- So this objective is not flat across the measured basin. It prefers its low end and below it.

### 5.2 Verdicts

| criterion | one-step emp | emp_cal | R5 / wde | R3 | L1 | L2 (k_flat / 16 / 64 / 256) | L3 / L3s |
|---|---|---|---|---|---|---|---|
| (a) d = 2048 median in [0.028, 0.1125] | FAIL (0.0060) | FAIL (0.0089) | FAIL (0.010 / 0.0095) | PASS (0.092) | FAIL (0.0012) | FAIL (0.0039 / 0.015 / 0.014 / 0.0043) | FAIL (0.0034 / 0.0028) |
| (b) median increases with d | weak: 0.0068, 0.0060, 0.0126; Spearman 0.23 | PASS: 0.0078, 0.0089, 0.052 | PASS | PASS | FAIL (0.0125, 0.0012, 0.013) | PASS at k = 256 only | weak (0.0071, 0.0034, 0.021) |
| (c) decreases at 8·n_eff | PASS 28/28; d ln θ*/d ln γ = 1.17 [1.06, 1.63] | — | PASS 28/28; 1.14 / 1.10 | PASS by construction (exponent 1) | PASS (1) | PASS (1) | PASS 26/28 (2 edge optima); 1.10 |
| (d) θ within 2× of γτ̄ per side | FAIL 4/28 | FAIL 5/28 | FAIL 5/28 | PASS 28/28 (ratio 1.00–1.26) | FAIL 2/28 | FAIL 1 / 6 / 6 / 4 of 28 | FAIL 4/28 (median ratio 0.052) |

Prediction scorecard:
- One-step (a) FAIL: confirmed, magnitude 0.006 as predicted.
- One-step (b): weak on the raw numbers, PASS once calibrated.
- One-step (c): confirmed in sign. The "slope below 1" (sub-linear) part is refuted: the slope is 1.17, consistent with (7)'s linear law.
- One-step (d) FAIL: confirmed.
- L1: confirmed.
- L2 "≈ γ": refuted. The noise in the bulk–bulk block is small: Wishart noise has $\operatorname{Var}E_{ij}\propto t_it_j/n$, and the
  measured noise follows the top eigenvalue (theta_rmt). So $N_b\ll N$. Granziol's premise of uniform (Wigner)
  noise fails on this data.
- L3 within 2× of γτ̄: refuted, median ratio 0.05. Stein's optimum sits within 2× of the one-step θ*, not of γτ̄.

**Low-rank premise**, median share of tr T in the top k eigenvalues:

| d | top 1 | top 10 | top 64 | top 256 | $k_{\rm flat}$ |
|---|---|---|---|---|---|
| 512 | 0.09 | 0.42 | 0.63 | 0.89 | 102 |
| 2048 | 0.18 | 0.38 | 0.62 | 0.81 | 264 |
| 8192 | 0.04 | 0.13 | 0.29 | 0.47 | 1554 |

T is not low-rank in trace. 64 directions hold 62% of tr T at d = 2048 and 29% at d = 8192. The prediction
of > 80% in the top 64 at d = 2048 is refuted.

### 5.3 Reliability

- **Trace approximation (2) and the Wishart equivalent (4)–(5)**: checked to 0.2% and $|\Delta D/d|\le3\times10^{-3}$
  on synthetic spectra (`validate.log`).
- **Measured vs Wishart noise**: emp vs wde, median ratio wde/emp = 1.6, Spearman 0.95 at d ≤ 2048. The measured
  noise asks for a somewhat smaller ridge than Wishart noise of equal Frobenius size. At n_eff the two draws ±D give θ* within 25% of each other on every side
  (worst: L5 k_proj|B, ratio 0.80). At 8·n_eff the worst ratios are 0.5 (L5 k_proj|B) and 1.98 (L11 o_proj|A).
- **Plug-in truth (M4)**: using the noisy $\bar T$ as the truth biases θ* down.
  - The median calibration factor is 1.24 at d = 512 and 1.47 at d = 2048; at d = 8192 it ranges 3.2–5.3 (`truth_noise.jsonl`). $\bar T$'s own
    $d/(96r_{\rm eff})$ is about 0.6 at d = 8192, so its bottom spectrum is mostly noise.
  - The calibrated d = 8192 values (0.05) are the right order but uncertain by about 2×.
  - The d = 8192 shrinkage losses (L1–L3) use the plug-in truth uncalibrated and inherit the same downward bias.
  - None of the d = 2048 verdicts changes under the calibration.
- **Stein edge optima**: L5 gate_proj|A and up_proj|A reach the grid floor 1e-6. Their $\bar T$ has near-null
  eigenvalues (HM(q)/τ̄ ≈ 0.003 in theta_rmt), and Stein's $\ln\det$ term then favours no ridge.
- **Coverage**: one checkpoint (polon_seed1 s4500), two layers, β = 0.99.

## 6. What the one-step objective leaves out

(7) explains why θ* ∝ γ (it is linear, slope 1.1–1.2 measured). It does not explain the scale γτ̄. Its prefactor
$1/(\bar\tau\langle t^{-1}\rangle\mathrm{CV}^2(t^{-1}))$ is 0.05 at the median side. The 6.3e-4 training-loss gain of
γτ̄ therefore has to come from something the one-step objective omits:

1. **Fixed lr, not optimal per step.** (1) re-optimizes η each step, so the overall scale of $\hat P$ never matters. With
   one lr for the run, θ also sets the step norm in the bulk ($\hat P\approx\theta^{-1}$ there). A larger θ shrinks the
   bulk step at fixed lr, which (1) cannot reward.
2. **Accumulated gradient noise.** Over many steps, the noise injected along a direction with metric weight $p_i$
   leaves an excess loss of about $\eta\,p_i t_i/4$ per direction in the noisy-quadratic steady state, the
   $\operatorname{tr}(\hat PT)$ noise floor. That floor is largest where $\hat P$ is large, at the bottom of the spectrum, the
   directions a small θ amplifies. A final-loss objective adds a penalty that grows as θ falls, so it shifts θ* up.
   `theta_derivation.md` treats this window cost.
3. **Signal shape.** (M2) gives every direction the same SNR ($\mathbb E\mu\mu^\top\propto T$), and that is why θ* is
   SNR-independent. Measured band signal grows with τ (`theta_derivation.md` ledger, L8). If the signal lives in the
   top directions, bulk directions carry noise only, and a larger θ is better.
4. **Independence of g and $\hat T$.** Momentum and the EMA share samples. (2) assumes they are independent.
5. **Stationarity.** $E$ is measured at one checkpoint. The EMA also averages over a drifting T, which adds a bias
   term absent here.
6. **H ∝ T.** (M1) is the d-side premise itself. The whole-network curvature couples sides
   (`y_theta_derivation.md`), and (1) is per side.

**Verdict.** Under (M1)–(M4) the one-step optimal ridge is
θ* ≈ γ⟨t⁻¹⟩/Var(t⁻¹), the WPTZ optimum, measured at 0.006–0.01·τ̄ at d = 2048.
- It reproduces the linear γ scaling of the rule θ = tr T/n_eff and its decrease with n_eff.
- It does not reproduce the magnitude: it is 10–20× below γτ̄ and below the training-loss basin, and the objective
  itself scores γτ̄ 13% worse than its optimum.
- Of the rules tested, only R3 = N_ema/tr T (Frobenius noise over trace, ≡ γτ̄(1+1/PR)) lands in the basin. Its
  derivation (estimator MSE against a target τ̄I, with T negligible in the noise subspace) rests on a premise the data
  refute: Wigner-like noise in a low-rank T.
- The magnitude therefore needs a multi-step (non-myopic) objective, item 2 or 3 above.

## 7. Why does R3 land in the basin? Leakage check

Setup: same 28 sides, plug-in truth $\bar T$ and ±aD noise as in Section 4. Code `results/theta_onestep/leak.py`;
summary `aggregate_leak.py` → `aggregate_leak.log`. Predictions were frozen in `PREDICTIONS.md`, "Leakage block".

Quantities:
- Index sets: top $k$ eigenvectors of $\bar T$, with $k=k_{\rm flat}=\#\{t_i>\bar\tau\}$ or $k=64$; $P_b$ projects on the rest (the bulk).
- Noise shares: fractions of $\lVert E\rVert_F^2$, $E=\hat T-\bar T$, in the spike–spike (ss), spike–bulk (sb, both off-diagonal blocks) and
  bulk–bulk (bb) blocks.
- Leakage: $L=\sum_{s\le k}\lVert P_b\hat u_s\rVert^2$ over the top-$k$ eigenvectors $\hat u_s$ of $\hat T$, and
  $c_{\rm leak}=\sum_s\hat t_s\lVert P_b\hat u_s\rVert^2/\operatorname{tr}(P_b\bar TP_b)$: the leaked spike mass over the bulk trace.
- Inverse-ridge losses, minimized over θ:
  - abs: $\lVert P_b[(\hat T+\theta I)^{-1}-\bar T^{-1}]P_b\rVert_F^2$.
  - rel: the same sandwiched by $\bar T_b^{1/2}$.
  - full: the unrestricted controls ($k=0$).
  - Band shares split each loss at its optimum into rows (in $\bar T$'s basis) in the top $k_{\rm flat}$, the bottom 10% of
    $\bar T$'s eigenvalues, and the middle.
- "cal" multiplies by the one-step truth-noise factor of Section 5.3. That factor was derived for the one-step objective, so
  applying it here is approximate.

### 7.1 Results (medians at d = 512 / 2048 / 8192)

| quantity | 512 | 2048 | 8192 |
|---|---|---|---|
| $k_{\rm flat}$ | 102 | 264 | 1554 |
| ss / sb / bb, $k_{\rm flat}$ | 0.67 / 0.27 / 0.06 | 0.75 / 0.23 / 0.02 | 0.73 / 0.25 / 0.03 |
| ss / sb / bb, k = 64 | 0.55 / 0.28 / 0.17 | 0.52 / 0.38 / 0.10 | 0.12 / 0.41 / 0.47 |
| $L$, $k_{\rm flat}$ | 3.9 | 9.8 | 151 |
| $c_{\rm leak}$, $k_{\rm flat}$ | 0.031 | 0.035 | 0.13 |
| $c_{\rm leak}$, k = 64 | 0.024 | 0.010 | 0.007 |
| θ*/τ̄ bulk abs ($k_{\rm flat}$) | 0.0024 | 0.00097 | 0.0050 |
| θ*/τ̄ bulk rel ($k_{\rm flat}$) | 0.0077 | 0.0091 | 0.042 |
| θ*/τ̄ bulk rel (k = 64) | 0.0090 | 0.010 | 0.067 |
| θ*/τ̄ full abs | 0.0025 | 0.00097 | 0.0050 |
| θ*/τ̄ full rel | 0.010 | 0.010 | 0.069 |
| full rel, calibrated | 0.012 | 0.014 | 0.28 |

**Findings.**
1. **Spike–bulk noise does not dominate.** Its share is 0.23 at d = 2048 with $k_{\rm flat}$, and no side exceeds 0.42.
   At k = 64 it is 0.38, and 2/28 sides exceed 0.5. The prediction "sb > 50%" is refuted; spike–spike carries 0.73–0.75.
2. **Leakage is small in trace terms.** The leaked spike mass is 3.5% of the bulk trace at d = 2048 and 13% at d = 8192
   ($k_{\rm flat}$). My "O(1)" prediction is refuted. $L$ is large in count at d = 8192 (151 of 1554 eigenvector norms), but
   each leaked direction carries little mass.
3. **The bulk-inverse ridge lands with Stein, not with γτ̄.** The relative version is 0.009 at d = 2048, 0.0125
   calibrated; the absolute version is 0.001.
   - The kill condition (≤ 0.01 at d = 2048) fires on the raw value and is marginal (0.0125) once calibrated.
   - (a) FAIL in every variant.
   - (b) Spearman(θ, d) 0.25 (abs) and 0.50 (rel).
   - (c) PASS: 28/28 (rel) and 26/28 (abs; the 2 edge optima are L5 gate/up_proj|A), slope 1.07–1.17.
   - (d) FAIL: θ/(γτ̄) median 0.011 (abs) and 0.11–0.14 (rel). Within 2× of γτ̄ on 0–5 of 28 sides, 9–10 calibrated.
4. **The bulk restriction changes almost nothing.** The full-space and bulk optima agree: abs identically, and rel 0.010
   vs 0.009 at d = 2048. Restricting to the bulk drops only the top-$k_{\rm flat}$ rows, which hold 0% (abs) and 16% (rel)
   of the full loss at its optimum.
5. **Band shares at the optimum (d = 2048).** abs: middle 0.63, bottom 10% 0.37, so the abs loss is driven by the smallest
   eigenvalues through $1/t$. rel: middle 0.84 and bottom 0.16 (bulk); top 0.16, middle 0.71, bottom 0.14 (full).

**Verdict.**
- The leakage mechanism does not explain R3's position. The noise sits in the spike block, leaked mass is a few percent
  of the bulk trace, and every inverse-error loss tested, restricted or not, puts θ* at the one-step/Stein scale
  (~0.01·τ̄ at d = 2048), 10× below γτ̄.
- R3's agreement with the basin is consistent with R3 being γτ̄(1+1/PR) by construction. It does not follow from any
  estimation-error objective measured here.
- Caveat: one checkpoint; the d = 8192 values are plug-in-biased (Section 5.3).
