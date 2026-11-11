# Central-flow derivation of the shared optimal step size $\bar S^*$

Written 2026-11-09. This note derives the loss as a function of the step size from the stochastic central flow, written in merged-weight space for an optimizer whose step has a fixed length. It states what must hold for $\bar S^*$ to be shared across LoRA rank, and checks each prediction against numbers already in `docs/notes/shared_step_size.md` (cited below as "the measurement note").

Status labels: **[derived]** follows from the stated assumptions, **[checked]** was verified numerically in the model of §4, **[data]** compares with a real-model measurement, **[conjecture]** is not derived.

**Sources.**
- The stochastic central flow is taken from `~/auto-lr/docs/sgd-central-flow/main.tex` (coupled flow, loss prediction, stationary covariance).
- A per-mode version in the optimizer's step metric already exists in `results/toy/theory/derivation.md`. This note reuses its stationary floor $F_i = \tfrac14 \ell c_i$ and its optimality condition, and differs in three ways: it works in merged-weight space, it eliminates the effective learning rate in favor of measurable quantities, and it revises that file's estimate of the clock exponent (§6).
- Regis and Chewi (arXiv 2611.08358) derive central flows for heavy ball and Adam in the full-batch setting. Their flow has no minibatch noise term, so here it supplies only the stability edge (§5).

## 1. Setup

One LoRA layer has merged weight $W = W_0 + BA$, and the loss $L$ depends on the factors only through $W$. Write $w$ for the merged weights of all adapted layers.

- $U_t$ is the change of $w$ in step $t$, and $S = \|U_t\|_F$ is its length.
- $\bar u(w) = \mathbb E\,U_t$ is the mean step over minibatches at iterate $w$, and $\zeta_t = U_t - \bar u$ is the step noise with covariance $C_U$.
- $N^2 = \operatorname{tr} C_U$ is the noise energy of a step, and $f^2 = N^2/S^2$ is the noise share.
- $H$ is the Hessian of $L$ in $w$.

**Assumption A1 (fixed-length step).** At a fixed optimizer state, $U_t = S\,h(\text{state}, \text{batch})$ with $h$ independent of $S$. PoLoRA satisfies A1 by construction, since its step is the learning rate times a function of the state.

## 2. Central flow for a general stochastic step [derived]

Let $\bar w_t = \mathbb E\,w_t$ and $\delta_t = w_t - \bar w_t$, with $\Sigma_t = \operatorname{Cov}\delta_t$. Expanding the mean step around $\bar w_t$ with $J = \partial\bar u/\partial w$ gives

$$\delta_{t+1} = (I + J)\,\delta_t + \zeta_t, \qquad \Sigma_{t+1} = (I+J)\,\Sigma_t\,(I+J)^\top + C_U. \tag{1}$$

For plain SGD, $J = -\eta H$ and $C_U = \eta^2 C/B$, which is the covariance equation of the auto-lr draft. When $\|J\| \ll 1$, the stationary covariance solves

$$J\Sigma + \Sigma J^\top = -C_U. \tag{2}$$

The expected loss splits into the loss at the mean iterate and the loss gap,

$$\mathbb E\,L(w_t) = \underbrace{L(\bar w_t)}_{L_{\rm mean}} + \underbrace{\tfrac12\langle H, \Sigma_t\rangle}_{F}. \tag{3}$$

- $L_{\rm mean}$ is what the measurement note calls the drained loss, and $F$ is its noise floor. The EMA floor of that note measures $F$ directly.
- The mean iterate obeys $\bar w_{t+1} = \bar w_t + \bar u(\bar w_t)$ plus a term of order $\Sigma$ (the curvature penalty of the central flow). This note drops that term. The offset in the swap test that never fully relaxes is a candidate signature of it and is not modeled here.

## 3. Consequences of a fixed-length step [derived]

Under A1, $\bar u = S\,d(w)$, $J = -S\,K(w)$ and $C_U = S^2 f^2 \widehat C$ with $\operatorname{tr}\widehat C = 1$, where $d$, $K$, $f$ and $\widehat C$ do not depend on $S$ at a fixed state.

**Progress runs on the distance clock.** The mean iterate obeys $\mathrm d\bar w/\mathrm dt = S\,d(\bar w)$, so changing $S$ only rescales time:

$$L_{\rm mean}(t; S) = \Phi(S\,t), \qquad \beta(\tau) := -\frac{\mathrm d\Phi}{\mathrm d\ln\tau}. \tag{4}$$

**The floor is linear in $S$.** Substituting into (2), $\Sigma = S\,\widehat\Sigma$ with $K\widehat\Sigma + \widehat\Sigma K^\top = f^2\widehat C$, so

$$F = \varphi\,S, \qquad \varphi := \tfrac12\langle H, \widehat\Sigma\rangle. \tag{5}$$

**Optimum at a fixed horizon $T$.** With $L_T(S) = \Phi(ST) + \varphi S$, setting $\partial L_T/\partial\ln S = 0$ gives

$$\beta(S^*T) = F(S^*), \qquad S^* = \frac{\beta}{\varphi}. \tag{6}$$

**General exponents.** If the state dependence that A1 ignores changes the two scalings to $L_{\rm mean} = \Phi(S^\omega t)$ and $F = \varphi S^\nu$, then

$$\omega\,\beta = \nu\,F^*, \qquad \frac{\mathrm d^2 L_T}{\mathrm d(\ln S)^2}\Big|_{S^*} = \nu\,\omega\,\beta \quad (\beta \text{ constant in } \tau). \tag{7}$$

The measurement note's ansatz is the case $\omega = 1$, $\nu = 2$. A1 predicts $\omega = 1$, $\nu = 1$.

## 4. Explicit model: a noise-normalized momentum step [derived, checked]

To get $\varphi$ in measurable terms, take the simplest optimizer that satisfies A1. Work in coordinates where the step is isotropic over the directions the adapter can move in.

- The minibatch gradient is $g(w) + \xi$ with per-step noise covariance $C_g$ and $\sigma_g^2 := \operatorname{tr} C_g$.
- The momentum is $m \leftarrow \beta_1 m + (1-\beta_1)(g + \xi)$, and $s_m = (1-\beta_1)/(1+\beta_1)$ is the variance of the EMA of white noise per unit input variance.
- The step is $u = -S\,m/\|m\|$, so the effective learning rate is $\ell = S/\|m\|$.

**Effective learning rate.** The noise part of $m$ has energy $s_m\sigma_g^2$, which is the share $f^2$ of $\|m\|^2$, so

$$\ell = \frac{f\,S}{\sqrt{s_m}\,\sigma_g}. \tag{8}$$

**Floor.** At rate $\ell$ the iterate is SGD with momentum, whose stationary floor is $F = \tfrac14\ell\,\sigma_g^2$ independent of $\beta_1$ (`results/toy/theory/derivation.md` §2). With (8),

$$F = \frac{f\,\sigma_g}{4\sqrt{s_m}}\,S. \tag{9}$$

The floor does not depend on the curvature. It is the step length times the gradient-noise norm.

**Optimum.** From (6) and (9),

$$\boxed{\,S^* = \frac{4\sqrt{s_m}\,\beta}{f\,\sigma_g}\,} \tag{10}$$

**Signal-to-noise form.** The mean iterate loses $\ell\|g\|^2$ of loss per step. If $\Phi$ is logarithmic, $\beta = T\,\ell\,\|g(T)\|^2$, and (6) with $F = \tfrac14\ell\sigma_g^2$ becomes

$$\frac{\|g(\bar w_T)\|^2}{\sigma_g^2} = \frac{1}{4T}. \tag{11}$$

At the optimal step size, the squared signal-to-noise ratio of the minibatch gradient at the end of the run equals $1/(4T)$. The optimizer's constants do not appear.

**Relation to $c$.** The measurement note defines $c = N^2/(4F\eta)$. From (8) and (9), $F = N^2/(4 s_m \ell)$, so

$$c = \frac{s_m\,\ell}{\eta}. \tag{12}$$

$c$ is the effective learning rate per unit nominal learning rate, times $s_m$.

**Numerical check [checked].** `scripts/toy/normalized_step_cf.py` runs this optimizer on a quadratic with 300 log-spaced curvatures, loss mass uniform per curvature decade, and an ensemble of 128–256 runs per step size, so that $L_{\rm mean}$, $F$, $f$ and $\ell$ are measured directly. $\beta$ is the measured $-\partial L_{\rm mean}/\partial\ln S$ at the optimum.

| configuration | $S^*$ measured | $S^*$ from (10) | $\nu$ | $\beta/(\nu F^*)$ |
|---|---|---|---|---|
| $\beta_1 = 0.9$, isotropic noise, $T = 2000$ | 0.0858 | 0.0838 | 1.12 | 0.93 |
| $\beta_1 = 0$ | 0.374 | 0.374 | 1.12 | 1.27 |
| noise $\propto$ curvature | 0.0821 | 0.0835 | 1.00 | 0.88 |
| noise energy $\times 4$ (quarter batch) | 0.0529 | 0.0473 | 1.17 | 1.06 |
| $T = 8000$ | 0.0617 | 0.0678 | 1.08 | 1.30 |

- Formula (9) against the measured $F$: with noise proportional to curvature the ratio is 0.96–1.08 at every $S$. With isotropic noise the measured $F$ is 0.72–0.91 of (9) at $S^*$, reaches 0.97–1.02 from about $4S^*$ upward, and falls to 0.2–0.5 at the smallest $S$, because the low-curvature modes have not reached stationarity by $T$. That shortfall is why the fitted $\nu$ exceeds 1 in those rows.
- The ratio of $S^*$ between $\beta_1 = 0.9$ and $\beta_1 = 0$ is 0.229, and $\sqrt{s_m} = 0.229$.
- Quadrupling the noise energy moves $S^*$ by 0.62. Formula (10) at fixed $\beta$ gives 0.50, and the difference is that $\beta$ rises from 0.092 to 0.103.
- $\beta/(\nu F^*)$ deviates from 1 by up to 30% because the derivatives are finite differences on a grid with $1.78\times$ spacing.
- Results: `results/toy/normstep_cf/*.json`. In all five configurations $f^2 = 0.99$ at $S^*$, so this check does not test where $f$ enters (10).

**What this model leaves out.** PoLoRA sets every singular value of the factor step to the same size, which is a per-direction normalization and not a global one. For a wide, noise-dominated factor the polar step is close to a normalization by the $r\times r$ Gram of the momentum (`results/toy/theory/derivation.md` §4a), which keeps the form $u = -\ell\,m$ with a noise-set $\ell$ per direction. The structure of (9) and (10) then survives with $\sigma_g$ replaced by a sum of per-direction noise norms, and the numerical constants change.

## 5. Stability edge [from Regis and Chewi]

For heavy ball and Adam in EMA form with preconditioner $P$, the full-batch central flow requires $\Lambda = \tfrac{2(1+\beta_1)}{\eta(1-\beta_1)}P - H \succeq 0$ (their eqs. 96 and 110). In the variables of §4 this is

$$\ell\,\lambda_{\max}(H) \le \frac{2(1+\beta_1)}{1-\beta_1}, \tag{13}$$

which is 38 at $\beta_1 = 0.9$.

- The interior optimum (6) applies only when $\ell^*$ satisfies (13) with room. In the check of §4, $\ell^*\lambda_{\max}$ is 0.12–0.41.
- When (13) binds first, the optimum sits at a fixed fraction of the edge, and $S^*$ inherits the rank dependence of $\lambda_{\max}$ in the factor metric. That is the SGD cross-entropy toy of the measurement note (its relation (2)), which shares $\bar S^*$ only by a coincidence of exponents.
- Their flow is full-batch and covers the Adam family only. Whether (13) is close to binding at $\eta^*$ on the real model has not been measured.

## 6. Checks against the real model [data]

The table and bullets below use the measurement note (Llama-3.2-1B, PoLoRA, r16 / r256). Section 6.1 adds five ranks on Qwen2.5-0.5B.

| prediction | from | r16 | r256 | reading |
|---|---|---|---|---|
| $\omega = 1$: $\beta$ from changing $S$ equals $\beta$ from the slope in $\log t$ | (4) | 0.0114 vs 0.0104 | 0.0130 vs 0.0159 | ratio 1.10 and 0.82 |
| $\nu = 1$: exponent of $F$ in $S$, from floor differences | (5) | 1.1–1.4 | 2.0 | holds at r16, fails at r256 |
| $\nu$ from the fitted $\mathrm d^2L/\mathrm d(\ln S)^2$ divided by $\beta$ | (7) | 1.49 | 2.08 | agrees with the row above |
| $F^* = \omega\beta/\nu$, with the $\nu$ of the row above | (7) | 0.0077 | 0.0063 | measured 0.0053–0.0062 and 0.0062–0.0072 at +250 steps |
| batch-size shift $S^*_{1/4}/S^*_1$ | (10) | 0.50 at fixed $\beta$ | 0.50 | measured 0.59 at both ranks |

- **Clock.** `results/toy/theory/derivation.md` §3 reports $\omega_{\rm eff} \approx 0.05$–0.15. That estimate multiplies $T$ by the mean drift of the 32-sequence probe set over steps 1000–9000. For a loss that is logarithmic in $t$ the window mean of the per-step decrease is $\ln 9 \cdot 9000/8000 = 2.5\times$ its value at $T$, and the probe set's drift at r16 ($7.2\times10^{-6}$ per step, `results/shared_step_size/loss_delta_stationarity.json`) is another $2.5\times$ above the eval-loss slope. Using the eval-loss slope gives $\omega \approx 1$.
- **Floor value.** The measured $F$ at +250 steps is a lower bound, since both drain curves are still rising. The single-timescale fit to the EMA curve gives asymptotes 0.0100–0.0111 and 0.0125–0.0136, which equal $\beta$ (0.0114 and 0.0130) and would correspond to $\nu = 1$ at both ranks. The existing data cannot separate "$\nu = 2$ with the +250 floor" from "$\nu = 1$ with the asymptotic floor" at r256.
- **Meaning of $c$.** By (12), $c \approx 120$ for PoLoRA and $c \approx 1700$ for AdamW correspond to $\ell/\eta \approx 2300$ and $\approx 32000$. A rank-free $c$ is a rank-free effective learning rate per unit nominal learning rate. This has not been checked against the momentum norm.
- **Noise share $f$.** With the checkpointed momentum, the step's noise over signal is 1.03 (r16) and 1.01 (r256), so $f^2 \approx 0.5$ at both ranks (`results/update_noise/polora_full_r{16,256}.json`).
- **(11) fails with the total gradient noise.** The same files hold a momentum-off variant, which is the signal-to-noise ratio of the fresh gradient step. Noise over signal is 9.3 (r16) and 16.5 (r256) at full batch, so the squared signal-to-noise ratio is $1.2\times10^{-2}$ and $3.7\times10^{-3}$, against $1/(4T) = 2.8\times10^{-5}$ from (11). The total gradient noise is therefore 130–400 times larger than the noise that sets the floor. In the per-mode model only directions with curvature $\lambda \gtrsim 1/(2\ell T)$ reach stationarity and pay $\tfrac14\ell c_i$, so $\sigma_g^2$ in (9)–(11) and (14) has to be read as the noise energy in those directions. That quantity depends on the curvature spectrum, and the fresh-gradient ratio is not rank-free.
### 6.1 Five ranks on Qwen2.5-0.5B [data]

All runs are PoLoRA on Qwen2.5-0.5B / OpenMathInstruct-2, 2000 steps followed by a 500-step drain at one tenth of the learning rate, two learning rates per rank a factor 2 apart (`logs/e9*_drained_adapters_qwen05*`). Single seed.

**Floor and progress from the training logs** (`scripts/analysis/tangent_noise_table.py`). $F$ is the eval-loss drop over the drain, $\nu$ its exponent in $S$ between the two learning rates, $\varphi = F/S$ averaged over the two, and $\beta$ the difference of the two drained losses divided by $\ln(S_{\rm hi}/S_{\rm lo})$.

| rank | $\nu$ | $\varphi$ | $\beta$ | $\beta/\varphi$ |
|---|---|---|---|---|
| r16 | 0.92 | 0.325 | 0.0053 | 0.0163 |
| r32 | 1.02 | 0.345 | 0.0058 | 0.0168 |
| r64 | 0.92 | 0.413 | 0.0060 | 0.0144 |
| r128 | 0.85 | 0.480 | 0.0067 | 0.0138 |
| r256 | 1.05 | 0.585 | 0.0075 | 0.0129 |

- The floor is linear in $S$ at all five ranks, as (5) predicts.
- By (6) with $\nu = \omega = 1$, $\bar S^* = \beta/\varphi$. Its ratio between r256 and r16 is 0.79, and the measured $\bar S^*$ (0.0080 against 0.0101) has the same ratio. On this model $\bar S^*$ is therefore not rank-free, and the drift is the drift of $\beta/\varphi$.

**$\beta$ from the loss landscape** (`scripts/analysis/real_river_valley.py --spec`, `results/real_river/river_valley_5rank.json`). $P$ is the displacement in merged weights from the drained adapter at the lower learning rate to the drained adapter at the upper one. The eval loss on 24 batches is read along $P$, giving the first-order change $\langle\nabla L, P\rangle$, the second-order change $\tfrac12 k_P\|P\|_F^2$, and the total change $\Delta L(P)$.

| rank | $\|P\|_F$ | $\langle\nabla L,P\rangle$ | $\tfrac12 k_P\|P\|_F^2$ | $\Delta L(P)$ | $-\Delta L(P)/\ln(S_{\rm hi}/S_{\rm lo})$ | $\beta$ from logs |
|---|---|---|---|---|---|---|
| r16 | 9.97 | $-0.00430$ | $+0.00178$ | $-0.00255$ | 0.0045 | 0.0053 |
| r32 | 8.87 | $-0.00418$ | $+0.00162$ | $-0.00260$ | 0.0049 | 0.0058 |
| r64 | 8.33 | $-0.00437$ | $+0.00172$ | $-0.00276$ | 0.0053 | 0.0060 |
| r128 | 7.72 | $-0.00503$ | $+0.00207$ | $-0.00334$ | 0.0062 | 0.0067 |
| r256 | 5.66 | $-0.00628$ | $+0.00192$ | $-0.00438$ | 0.0072 | 0.0075 |

- The landscape value is 0.84–0.95 of the value from the logs at every rank and has the same trend.
- $\|P\|_F/S_{\rm lo}$ is 1650–2080 with no trend in rank, so the distance moved per unit $\ln S$ is rank-free at matched $S$. The rank dependence of $\beta$ is the slope of the noise-free loss per unit distance along $P$, which grows $1.5\times$ from r16 to r128. Over the same range $\varphi$ grows $1.48\times$.
- The second-order term cancels about 40% of the first-order gain, so $\Phi$ is not linear over one doubling of $S$.

**Gradient noise and curvature in the adapter's tangent space** (`scripts/analysis/tangent_noise_spectrum.py`, `results/tangent_noise/r*_{hi,lo}.json`). At the step-2000 adapter $W = W_0 + BA$ of each run, the gradient and the Hessian are projected on the tangent space of rank-$r$ matrices at $BA$. $\sigma^2$ is the trace of the covariance of the step gradient over 16 steps, $\lambda_{\max}$ the largest Ritz value of a 10-step Lanczos run, $\bar\lambda_C = \xi^\top H\xi/\|\xi\|^2$ for a noise sample $\xi$, and $\ell = S/\sqrt{s_m\sigma^2 + \|g\|^2}$ the effective learning rate of (8). Values are averaged over the two learning rates.

| rank | $\sigma^2$ | $\lambda_{\max}$ | $\bar\lambda_C$ | $\|g\|^2/\sigma^2$ | $\tfrac14\ell\sigma^2 / F$ |
|---|---|---|---|---|---|
| r16 | 0.085 | 29 | 1.8 | 0.034 | 0.76 |
| r32 | 0.165 | 55 | 3.4 | 0.038 | 0.98 |
| r64 | 0.31 | 96 | 4.5 | 0.033 | 1.15 |
| r128 | 0.67 | 158 | 9.3 | 0.027 | 1.50 |
| r256 | 0.91 | 192 | 10.4 | 0.029 | 1.44 |

- $\sigma^2$ grows in proportion to rank up to r128, and $\bar\lambda_C/\lambda_{\max}$ is 0.05–0.06 at every rank.
- The floor of (9) with all tangent noise counted is within $1.5\times$ of the measured floor at every rank. Its rank trend is too steep: it grows as $r^{0.5}$ against $r^{0.2}$ measured.
- $\ell\lambda_{\max}$ is 1.7–5.4, far below the edge value 38 of (13).
- $\beta = T\ell\|g\|^2$ from (11) is 60–180 times too large. The gradient at the iterate is dominated by the pull back towards the mean iterate, so it does not measure the slope of $\Phi$.
- A 10-step Lanczos run leaves about 60% of the noise weight on one Ritz value near zero, so the share of noise in directions with $\lambda > 1/(2\ell T)$ is not resolved by these runs.

**Noise variance against curvature** (`--ch_k`, `results/tangent_noise/ch_r*_hi.json`). A Lanczos run with full reorthogonalization from a random vector gives $k$ Ritz vectors $y_j$ with Ritz values $\theta_j$. For each, the noise variance $y_j^\top C y_j$ is estimated from $n$ step gradients. The fit is $\log(y_j^\top C y_j)$ against $\log\theta_j$ over $\theta_j > 0.5$.

| rank | $k$ | $n$ | slope | correlation | $y^\top C y/\theta$ at $\theta = 5$ | share of $\sigma^2$ on the $k$ vectors |
|---|---|---|---|---|---|---|
| r16 | 64 | 32 | 1.35 | 0.97 | $2.5\times10^{-5}$ | 0.147 |
| r32 | 64 | 32 | 1.34 | 0.97 | $2.2\times10^{-5}$ | 0.124 |
| r64 | 64 | 32 | 1.46 | 0.98 | $1.3\times10^{-5}$ | 0.097 |
| r128 | 48 | 16 | 1.28 | 0.94 | $1.1\times10^{-5}$ | 0.069 |
| r256 | 24 | 8 | 1.21 | 0.92 | $1.6\times10^{-5}$ | 0.042 |

- The noise variance along a direction follows its curvature at every rank, with exponent 1.2–1.5 where $C \propto H$ would give 1.
- The coefficient $y^\top C y/\theta$ at fixed $\theta$ falls about $2\times$ from r16 to r128.
- The $k$ Ritz vectors, out of a tangent space of dimension $9\times10^6$ to $1.4\times10^8$, carry 4–15% of $\sigma^2$.
- **Curvature distribution seen by the noise.** The Lanczos run started from a noise sample $\xi$ gives the Gauss-quadrature weights of $\xi$ over the Ritz values, that is, the share of $\|\xi\|^2$ at each curvature. In units of $\lambda_{\max}$ the shares agree across rank:

  | rank | $\theta > 0.01\lambda_{\max}$ | $> 0.03\lambda_{\max}$ | $> 0.1\lambda_{\max}$ | $> 0.3\lambda_{\max}$ | $\lvert\theta\rvert < 0.01\lambda_{\max}$ | $\theta < -0.01\lambda_{\max}$ |
  |---|---|---|---|---|---|---|
  | r16 | 0.37 | 0.31 | 0.20 | 0.09 | 0.52 | 0.11 |
  | r32 | 0.38 | 0.31 | 0.17 | 0.06 | 0.50 | 0.11 |
  | r64 | 0.36 | 0.30 | 0.18 | 0.06 | 0.52 | 0.12 |
  | r128 | 0.37 | 0.30 | 0.18 | 0.06 | 0.46 | 0.17 |
  | r256 | 0.41 | 0.24 | 0.17 | 0.07 | 0.50 | 0.09 |

  About half of the noise energy sits at curvature below $0.01\lambda_{\max}$ at every rank, also with 64 Lanczos steps. One noise sample per rank.
- A second run started from a noise sample gives slopes 1.1–1.4 once that sample is left out and the others are recentred on their own mean. The saved `noise0` entries of these files predate that correction, which `ritz_projections` now applies.

## 7. Condition for a rank-free $\bar S^*$

By (10), $\bar S^*$ is shared across rank $r$ if and only if

$$\frac{\beta_r}{f_r\,\sigma_{g,r}} \ \text{does not depend on } r, \tag{14}$$

where $\sigma_{g,r}$ is the gradient-noise norm over the directions a rank-$r$ adapter moves in, and $\beta_r$ is the slope of the drained loss in log distance.

- By (11), an equivalent statement is that the gradient signal-to-noise ratio inside the adapter's directions falls to $1/(4T)$ at the same step size for every rank.
- With $f$ rank-free, (14) reads $\beta_r \propto \sigma_{g,r}$. On Llama-3.2-1B, $\beta$ rises $1.14\times$ and $F^*$ rises $1.15$–$1.25\times$ from r16 to r256. Through (9) that is a rise of $\sigma_g$ by the same factor. The agreement is not independent evidence, because $F^* = \beta$ is the optimality condition itself.
- **[conjecture]** Why $\beta_r \propto \sigma_{g,r}$. The mean gradient and its noise are sums of the same per-token outer products, so a rank-$r$ adapter collects signal and noise from the same input directions. The measurement note finds that the progress and floor displacements share an input subspace (overlap 0.55–0.71 against 0.02–0.14 for random subspaces). This makes proportional growth plausible and does not derive it.

**Measurements that would test (14) without the optimality condition.**
1. **$\nu$ per rank.** Drain from three learning rates per rank and fit $F \propto S^\nu$ on the asymptotic floor. A1 predicts $\nu = 1$.
2. **$\ell$ per rank.** Log $S/\|m\|$ in the optimizer's whitened coordinates at the $\eta^*$ checkpoints, and compare $s_m\ell/\eta$ with $c$ (12).
3. **Gradient signal-to-noise ratio against distance.** At checkpoints along the $\eta^*$ runs at r16 and r256, take the mean and the scatter of the fresh factor gradient over 16 microbatch draws with the momentum reset. Prediction (11): the squared ratio at $T$ is about $\nu/(4\omega T)$, and the curves for both ranks coincide as functions of $S\,t$.

## 8. Limits of the derivation

- A1 holds at a fixed state. The state (the factors, the whitening statistics, the landscape) depends on $S$ through the trajectory, and the measured $\nu = 2$ at r256 says this dependence is not small there. `results/toy/theory/derivation.md` §4a–4b lists the candidate channels.
- The curvature-penalty term of the mean flow is dropped, so the slow, partial relaxation in the swap test is outside the model.
- §4 normalizes the step globally and treats the noise as white before the momentum. The polar step, the diagonal whitening and the two-factor structure change the constants and possibly the rank dependence of $\sigma_g$.
- All real-model numbers are single-seed, and the check of §4 is a fixed quadratic.
- Condition (14) is derived. Why it holds on the real model is not.

## 9. Scaling in rank: step response, projection and selectivity

Sections 9.1–9.4 use Qwen2.5-0.5B, the upper learning rate of each rank, at step 2000. Symbols: $\theta = (A, B)$ is the stack of all factors, $g_b$ its gradient on minibatch $b$, $C = \operatorname{Cov}_b(g_b)$, $\sigma_f = \sqrt{\operatorname{tr} C}$, and $J = -\partial u/\partial g$ is the Jacobian of the optimizer step $u$ with respect to the gradient it is given.

### 9.1 Floor from the step response [derived, checked, data]

**Identity.** Near the mean iterate the gradient is $H\delta + \xi$ with $\operatorname{Cov}\xi = C$, and the step is $u = -J(H\delta + \xi)$. The stationary covariance $\Sigma$ of $\delta$ solves $JH\Sigma + \Sigma HJ = JCJ$. Multiplying by $J^{-1}$ and taking the trace gives $\operatorname{tr}(H\Sigma) = \tfrac12\operatorname{tr}(JC)$, so the floor of the directions that have reached stationarity is

$$F = \tfrac12\operatorname{tr}(H\Sigma) = \tfrac14\operatorname{tr}(JC). \tag{15}$$

For $J = \ell I$ this is the $\tfrac14\ell\sigma_g^2$ of §4. With $J \propto S$ at a fixed state, (15) is linear in $S$, which is (5).

**Estimator.** With Nesterov momentum the fresh gradient enters the step with weight $\kappa = (1-\beta_1)(1+\beta_1)$, and the weights over all later steps sum to 1. Over minibatch redraws $b$ at one checkpoint,

$$\operatorname{tr}(JC) = -\frac{1}{\kappa}\operatorname{Cov}_b\bigl(\langle g_b, u_b\rangle\bigr), \qquad \langle g_b, u_b\rangle = \langle G_A, dA\rangle + \langle G_B, dB\rangle,$$

which `lora_playground/update_noise.py` records as `cross_cov` (32 redraws, `results/step_response/resp_r*.json`).

**Toy [checked].** `scripts/toy/step_response_floor.py` (256 modes, ensemble of 512): the true floor divided by $\tfrac14\operatorname{tr}(JC)$ from this estimator is 0.98–1.00 at $\ell\lambda_{\max} = 0.05$ for linear momentum, globally normalized, block-normalized and polar steps, and falls to 0.71–0.82 at $\ell\lambda_{\max} = 1.5$ for all four alike.

**Real model [data].** share is the fraction of one noise sample's energy at curvatures that the 500-step drain releases, from the deep Lanczos runs of §6.1.

| rank | $\operatorname{tr}(JC)$ | share | $\tfrac14\operatorname{tr}(JC)\cdot$share | drain floor $F$ | ratio | averaged-weights floor |
|---|---|---|---|---|---|---|
| r16 | 0.043 | 0.45 | 0.0049 | 0.0027 | 1.81 | 0.0022 |
| r32 | 0.050 | 0.40 | 0.0051 | 0.0028 | 1.77 | 0.0024 |
| r64 | 0.058 | 0.42 | 0.0061 | 0.0034 | 1.77 | 0.0028 |
| r128 | 0.065 | 0.48 | 0.0077 | 0.0037 | 2.08 | 0.0025 |
| r256 | 0.058 | 0.37 | 0.0054 | 0.0032 | 1.70 | 0.0024 |

- The prediction has the rank dependence of the measured $\varphi = F/S$ (1.75× against 1.87× from r16 to r256) and is 1.7–2.1 times too large.
- The averaged-weights floor is $L(w) - L(\bar w)$ with $\bar w$ an exponential average of the iterates (coefficient 0.995, 500 steps past the checkpoint). It lies below the drain floor, so the drain does not underestimate the floor.
- `scripts/analysis/ema_floor_cf_fit.py` fits, per rank, a multiplier on the effective learning rate used in the share and an overall constant to the averaged-weights floor at four averaging coefficients. The fitted multiplier is 0.05–0.13, the fit error 4% (11% at r256), and the drain floor is then reproduced within 12% without being fitted; the remaining constant is 0.73–0.92. The effective learning rate of §6.1 is therefore 8–20 times too large as a relaxation rate, and most of the factor 1.8 is the curvature cutoff inside share.
- $\operatorname{tr}(JC)/S_{\rm all}$, with $S_{\rm all}$ the step length summed over layers, follows $\sigma_f$ within 12% at the five ranks, as $J \approx S_{\rm all}/(\sqrt{s_m}\,\sigma_f)$ predicts. Hence $\varphi \propto \sigma_f\cdot$share.

### 9.2 The condition in exponents [derived]

Let $\sigma_f \propto r^{a}$ and $\|\bar g\| \propto r^{g}$ at fixed $S$ and $T$, with $\bar g$ the mean gradient at the mean iterate. From §9.1, $\varphi \propto \sigma_f \propto r^{a}$ when share does not depend on rank. The mean iterate moves by $-J\bar g$ per step, so with the distance clock (4), $\beta = T\,\bar g^\top J\bar g = T S\|\bar g\|^2/(\sqrt{s_m}\,\sigma_f) \propto r^{2g-a}$. Then

$$\bar S^* = \beta/\varphi \propto r^{\,2g-2a}. \tag{16}$$

The exponent $a$ cancels. $\bar S^*$ is rank-free when the mean gradient and the gradient noise grow with the same power of rank. A clock $S^\omega t$ multiplies $\beta$ by $\omega$, so (16) needs only that $\omega$ does not depend on rank.

| exponent in $r$, r16–r256 | Qwen2.5-0.5B | Llama-3.2-1B |
|---|---|---|
| $\sigma_f$ | 0.30 | 0.15 |
| $\varphi$ | 0.21 | not measured |
| $\beta$ | 0.13 | 0.14 (from the slope in $\log t$) |
| $\bar S^*$ | $-0.08$ | about 0 |

### 9.3 Mean-gradient and noise energy through the factors [data]

For a layer with weight gradient $G_s$ on step minibatch $s$, mean $\bar G$ and covariance $C_W$, the factor gradient is the linear image $\Pi_r G_s = (B_r^\top G_s,\ G_s A_r^\top)$. `scripts/analysis/projected_snr.py` computes $\|\Pi_r\bar G\|^2$ (bias-corrected) and $\operatorname{tr}(\Pi_r C_W\Pi_r^\top)$ for the step-2000 factors of every rank from the same 32 gradients at a common weight point.

| weight point | exponent of $\|\Pi_r\bar G\|^2$ | exponent of $\operatorname{tr}(\Pi_r C_W \Pi_r^\top)$ | difference |
|---|---|---|---|
| base model | 0.50 | 0.63 | $-0.13$ |
| r16, r64, r256 adapters | 0.56–0.58 | 0.62–0.63 | $-0.05$ to $-0.06$ |

By (16) the difference is the exponent of $\bar S^*$, measured as $-0.08$. At the adapter points $\bar G$ is the gradient at the iterate, which includes the restoring part $H\delta$.

### 9.4 Selectivity of the trained factors [data]

**Definition.** For one layer let $P = BB^\top$, $\mathcal S = \bar G\bar G^\top$ and $\mathcal N = \mathbb E[\xi\xi^\top]$ with $\xi = G_s - \bar G$, all $d\times d$, and define the overlap $o(P, X) = d\operatorname{tr}(PX)/(\operatorname{tr}P\,\operatorname{tr}X)$. The input side uses $A^\top A$, $\bar G^\top\bar G$ and $\mathbb E[\xi^\top\xi]$. The selectivity is

$$s(r) = \frac{o(P_r, \mathcal S)}{o(P_r, \mathcal N)}, \qquad \frac{\|\Pi_r\bar G\|^2}{\operatorname{tr}(\Pi_r C_W\Pi_r^\top)} = \frac{\|\bar G\|^2}{\operatorname{tr}C_W}\,s(r).$$

Factors with independent Gaussian entries have $\mathbb E[P] \propto I$, so $o = 1$ for every $X$ and $s = 1$ at every rank. All rank dependence of the ratio is in $s(r)$, and by (16) $\bar S^* \propto s(r)$.

**Trained against random factors** (`--random_twins`, `results/projected_snr/five_rank_rand.json`; random factors have the shapes and per-layer Frobenius norms of the trained ones).

| weight point | factors | ratio at r16, r32, r64, r128, r256 |
|---|---|---|
| base model | random | 1.13, 1.19, 1.18, 1.14, 1.11 |
| base model | trained | 1.76, 1.68, 1.47, 1.34, 1.21 |
| r64 adapter | random | 0.0256, 0.0258, 0.0264, 0.0265, 0.0261 |
| r64 adapter | trained | 0.0295, 0.0273, 0.0258, 0.0251, 0.0254 |

At the base model $s$ falls from 1.56 at r16 to 1.09 at r256.

**Profile along singular directions** (`--profile r256`, 64 gradients, `results/projected_snr/profile_r256.json`). $q_k$ is the mean-gradient energy divided by the noise energy along the $k$-th singular direction of the r256 factors, summed over layers, relative to the same quotient for a random direction.

| $k$ | output side ($B$), base model | input side ($A$), base model |
|---|---|---|
| 1 | 1.52 | 1.27 |
| 2 | 2.06 | 1.15 |
| 3–4 | 1.56 | 1.12 |
| 5–8 | 1.21 | 1.10 |
| 9–64 | 1.14–1.19 | 1.07–1.12 |
| 65–128 | 0.98 | 1.04 |
| 129–256 | 1.18 | 0.87 |

- On the output side the first four directions have $q_k$ of 1.5–2 and the rest 1.0–1.2. On the input side $q_k$ is 1.27 for the first direction and 1.0–1.15 after.
- At the r256 adapter's own weights $q_k$ is 0.9–1.3 for all $k$ except the first input direction (1.6).
- The share of a rank-$r$ adapter's output subspace inside the leading $r$ directions of the r256 adapter is 0.11, 0.18, 0.28, 0.44 for $r$ = 16, 32, 64, 128, and 0.55–0.62 inside all 256. On the input side the two numbers are 0.02–0.13 and 0.26. Adapters of different rank are not nested, and the running average of $q_k$ over the first $r$ directions (1.33 at r16) is below the selectivity of the rank-$r$ adapter itself (about 1.6).

**Each rank's own factors** (`--profile r<rank> --random_twins`, 64 gradients, `results/projected_snr/profile_own_r*.json`).

| rank | $s$ at the base model | $s$ at the rank's own step-2000 weights |
|---|---|---|
| r16 | 1.50 ± 0.03 | 1.07 ± 0.08 |
| r32 | 1.48 ± 0.03 | 1.01 ± 0.12 |
| r64 | 1.27 ± 0.03 | 0.99 ± 0.08 |
| r128 | 1.17 ± 0.02 | 0.97 ± 0.08 |
| r256 | 1.08 ± 0.02 | 0.98 ± 0.08 |

- At the base model $s$ falls with exponent about $-0.13$ in rank.
- The per-rank profiles $q_k$ do not show a common knee: on the output side $q_k$ is 1–2 for most $k$ at both weight points, and on the input side it falls below 1 (0.5–0.9) at the trained weights. The profile of the r256 factors alone suggested "a few aligned directions, then generic ones"; the other ranks do not support that reading.

### 9.5 Which mean gradient the measurements see [derived, data]

The gradient at the iterate is $\bar g + H\delta$. The restoring part $H\delta$ is produced by the noise, and its energy is $\operatorname{tr}(H^2\Sigma)$. The mean-gradient energy measured at trained weights is 2–3% of the noise variance at every rank (§6.1, §9.3), while (11) puts $\|\bar g\|^2/\sigma_f^2$ at about $1/(4T) \approx 10^{-4}$. More than 99% of the mean gradient measured at trained weights is therefore $H\delta$, and $s \approx 1$ there is a statement about $H\delta$, not about $\bar g$. The base-model values are a mean gradient without $H\delta$, at the start of training.

$\bar g$ on the averaged path is not accessible by averaging gradients: its energy is about 100 times below the sampling error of 64 step gradients, and at averaged or drained weights the residual $H\delta$ still exceeds it. The one component that is measured without averaging is the slope of the loss along the path, $\beta/\|P\|_F$ (§6.1):

| rank | $\beta/\|P\|_F$ | $\sigma_f$ | ratio |
|---|---|---|---|
| r16 | $5.3\times10^{-4}$ | 0.152 | $3.5\times10^{-3}$ |
| r32 | $6.5\times10^{-4}$ | 0.165 | $3.9\times10^{-3}$ |
| r64 | $7.2\times10^{-4}$ | 0.190 | $3.8\times10^{-3}$ |
| r128 | $8.7\times10^{-4}$ | 0.236 | $3.7\times10^{-3}$ |
| r256 | $1.33\times10^{-3}$ | 0.348 | $3.8\times10^{-3}$ |

The slope along the path and $\sigma_f$ grow together (exponents 0.33 and 0.30). The five runs are each near their own optimum, where (11) makes this ratio nearly rank-free by construction, so the table supports $g \approx a$ without being an independent test of it.

### 9.6 The share [data]

share is the fraction of the noise variance in directions whose jitter relaxes within the run. For a direction with curvature $\lambda$ the relaxation number is $\ell\lambda T$, so share is rank-free when the distribution of $\ell\lambda$ under the noise does not depend on rank. That splits into two measured facts:

1. **Shape.** The noise is spread over $\lambda/\lambda_{\max}$ in the same proportions at every rank (§6.1, curvature distribution seen by the noise).
2. **Scale.** The mean curvature along the noise, $\bar\lambda_C = \operatorname{tr}(HC)/\operatorname{tr}C$, times the effective learning rate $\ell = S/\sqrt{s_m\sigma^2 + \|g\|^2}$ of §6.1 does not depend on rank (second-pass runs, `results/tangent_noise/p2_r*_hi.json`):

| rank | $\ell$ | $\bar\lambda_C$ | $\ell\,\bar\lambda_C$ |
|---|---|---|---|
| r16 | 0.103 | 1.80 | 0.185 |
| r32 | 0.068 | 2.56 | 0.174 |
| r64 | 0.053 | 3.86 | 0.206 |
| r128 | 0.036 | 7.69 | 0.274 |
| r256 | 0.020 | 8.79 | 0.173 |

$\ell \propto r^{-0.57}$ and $\bar\lambda_C \propto r^{0.62}$; the product has exponent 0.05. The absolute value of $\ell$ is 8–20 times too large as a relaxation rate (§9.1), which rescales the last column by a constant.

- The same fact appears as the rank-free ratio of restoring-gradient energy to noise variance (2.7–3.8% at every rank, §6.1): $\operatorname{tr}(H^2\Sigma)/\operatorname{tr}C = \tfrac12\ell\,\operatorname{tr}(HC)/\operatorname{tr}C = \tfrac12\ell\bar\lambda_C$ for the directions at stationarity.
- $C \propto H$ does not give it: with $\operatorname{tr}(H^2)/\operatorname{tr}H$ from random start vectors in place of $\bar\lambda_C$ the product has exponent 0.23.
- $\varphi$ grows as $r^{0.21}$ and $\sigma_f$ as $r^{0.30}$, so share itself has exponent about $-0.07$ (0.45 at r16, 0.37 at r256), and (16) reads $\bar S^* \propto r^{2g-2a-h}$ with $h$ the exponent of share.

### 9.7 Open

- Why $\ell\bar\lambda_C$ does not depend on rank, that is, why the curvature along the noise grows like the noise amplitude $\sqrt{\operatorname{tr}C}$ and not like its variance.
- Why the noise has the same distribution over $\lambda/\lambda_{\max}$ at every rank.
- $g \approx a$ for $\bar g$ on the averaged path, beyond the slope along the path (§9.5).
- §9.1–9.6 on Llama-3.2-1B, where $\bar S^*$ does not drift.

## 10. Why the ratio through the factors is rank-free

§9.2 reduces a rank-free $\bar S^*$ to two statements: the mean-gradient and noise energies seen through the factors grow with the same power of rank, and the share does not depend on rank. This section collects what is derived and measured about why. Qwen2.5-0.5B throughout.

### 10.1 Activity cancels [derived]

One linear layer $y = Wx$. At token $\tau$ the input is $x_\tau$ and the backpropagated signal $\delta_\tau$, so the weight gradient of sequence $s$ is $G_s = \sum_{\tau\in s}\delta_\tau x_\tau^\top$. For a unit input direction $v$ let $\lambda_v = v^\top\Sigma_x v$ with $\Sigma_x = \mathbb E[xx^\top]$, $\tilde a_\tau = x_\tau^\top v/\sqrt{\lambda_v}$, and $Z_s = \sum_{\tau\in s}\delta_\tau\tilde a_\tau$, so that $G_s v = \sqrt{\lambda_v}\,Z_s$. With $N$ independent sequences per step,

$$\|\bar G v\|^2 = \lambda_v\|\mathbb E Z\|^2,\qquad \mathbb E\|\xi v\|^2 = \frac{\lambda_v}{N}\bigl(\mathbb E\|Z\|^2 - \|\mathbb E Z\|^2\bigr),$$

$$q_v = \frac{\|\bar G v\|^2}{\mathbb E\|\xi v\|^2} = \frac{N\rho_v^2}{1-\rho_v^2},\qquad \rho_v^2 = \frac{\|\mathbb E Z\|^2}{\mathbb E\|Z\|^2}. \tag{17}$$

The input second moment $\lambda_v$ multiplies both energies and cancels. The ratio depends only on $\rho_v^2$, the share of the per-sequence gradient along $v$ that is common to all sequences. No independence between tokens is assumed; their correlation within a sequence is inside $\rho_v^2$. The output side is the same with $u$, $\delta$ and $\Sigma_\delta$ in place of $v$, $x$ and $\Sigma_x$. Through a factor $A$ with rows $a_k$ the ratio is $N$ times the average of $\rho_k^2/(1-\rho_k^2)$ over rows weighted by $\|a_k\|^2\lambda_k\,\mathbb E\|Z_k\|^2(1-\rho_k^2)$.

**[data]** Along the singular directions of the trained factors at the base model (70 bins of $k$ over five ranks and both sides), noise energy and mean-gradient energy relative to a random direction have log-log correlation 0.94 over a range of 0.28–6.2 in noise energy, with slope 1.24 and a median quotient of 1.21 (notebook Figure 10a). From the measured ratios and $N = 16$, $\rho^2$ is about 0.07 for a random direction and 0.10 through the r16 factors at the base model, and 0.001–0.002 at trained weights.

### 10.2 Units [data]

A unit is one normalised column of $B$ or row of $A$. `scripts/analysis/projected_snr.py --profile_units` gives, for every unit of every layer of each rank's step-2000 adapter, its noise energy and mean-gradient energy at the base model (64 step gradients), each divided by the value for a random direction of the same layer.

| rank | units per side | noise energy, quartiles (output) | median $q$ (output) | median $q$ (input) |
|---|---|---|---|---|
| r16 | 2,688 | 0.44 / 0.91 / 1.23 | 1.48 | 1.10 |
| r32 | 5,376 | 0.43 / 0.91 / 1.24 | 1.24 | 1.02 |
| r64 | 10,752 | 0.41 / 0.91 / 1.23 | 1.13 | 0.93 |
| r128 | 21,504 | 0.38 / 0.88 / 1.22 | 1.03 | 0.89 |
| r256 | 43,008 | 0.36 / 0.85 / 1.20 | 1.00 | 0.87 |

- The distribution of noise energy over units does not depend on rank.
- The median quotient is $0.98 + 8.1/r$ on the output side and $0.87 + 4.0/r$ on the input side (straight-line fits in $1/r$; notebook Figure 11c). It converges to a rank-free value with a correction proportional to $1/r$.

### 10.3 Generic frame with a fixed number of aligned directions [derived under stated assumptions]

Let $X, Y \succeq 0$ be $d\times d$ (for the input side, $X = \bar G^\top\bar G$ and $Y = \mathbb E[\xi^\top\xi]$), and let $V\in\mathbb R^{d\times r}$ have orthonormal columns.

**(i) Generic frame.** If $V$ is Haar-distributed, $\mathbb E\operatorname{tr}(V^\top XV) = (r/d)\operatorname{tr}X$, with relative fluctuation of order $(r\,n_X)^{-1/2}$, $n_X = (\operatorname{tr}X)^2/\|X\|_F^2$. Hence $\operatorname{tr}(V^\top XV)/\operatorname{tr}(V^\top YV) \to \operatorname{tr}X/\operatorname{tr}Y$, which contains no $r$. This is the random-factor baseline of §9.4.

**(ii) Aligned directions.** Let $V = [V_s, V_g]$ with $m$ fixed columns $V_s$ and $r-m$ Haar columns in their complement, and write $x_s = \operatorname{tr}(V_s^\top XV_s)$, $y_s = \operatorname{tr}(V_s^\top YV_s)$. For $m \ll r \ll d$,

$$\frac{\operatorname{tr}(V^\top XV)}{\operatorname{tr}(V^\top YV)} = \frac{\operatorname{tr}X}{\operatorname{tr}Y}\Bigl[1 + \frac{d}{r}\Bigl(\frac{x_s}{\operatorname{tr}X} - \frac{y_s}{\operatorname{tr}Y}\Bigr) + O(r^{-2})\Bigr]. \tag{18}$$

The correction is proportional to $1/r$, with a coefficient set by how much more of the mean gradient than of the noise the $m$ aligned directions hold. This is the form measured in §10.2.

**(iii) When the frame has this form.** If the noise distribution and the initialisation are invariant under the orthogonal transformations that fix an $m$-dimensional subspace containing the row space of $\bar G$, and the optimizer commutes with those transformations, then the law of the factor is invariant under them at every step, and conditionally on its components in that subspace the rest of $V$ is Haar in the complement. Real noise is not isotropic; by (17) the anisotropy that comes from $\Sigma_x$ does not enter the ratio, and what is assumed is that $\rho_v^2$ outside the subspace does not depend on $v$.

Not derived: that $m$ does not grow with rank, and the dependence between layers.

### 10.4 The polar step [data, from logs]

The polar step gives every singular value of the factor step the same size, so the units receive mutually orthogonal updates. The stable rank of the merged step is not logged: `finite_step_stable_rank` is the stable rank of the second-order product $dB\,dA$ (10.4, 18.0, 28.6, 42.8, 59.4 for r = 16…256 on the Llama-3.2-1B grid at $\eta = 10^{-2}$), not of $B\,dA + dB\,A$. Qiu et al. (arXiv 2512.05620) report for Muon, Shampoo and SOAP an update whose stable rank grows with width, against Adam, whose update keeps a stable rank of order one, and find that the optimal learning rate then drifts with width unless the update is normalised in spectral norm. The AdamW runs of this repository do not log the stable rank of the step, so the comparison with PoLoRA at fixed rank has not been made.

Related: Chen, Villar and Hayou (arXiv 2602.06204) derive rank scalings of the learning rate for LoRA from the requirement that the per-step change of the adapter's output stays of order one in the joint limit of large width and rank; Su (kexue.fm/archives/11285) derives $\mathbb E[\operatorname{msign}(\tilde G_B)] \approx \operatorname{msign}(G)\,(1 + \mathcal B/B)^{-1/2}$ with $\mathcal B = mn\sigma^2/\|G\|_F^2$ by a mean-field approximation, the same noise-normalised step as (8).

### 10.5 The adapter as a sketch [derived under stated assumptions]

Let the weight space have dimension $D$ and let $\Pi\in\mathbb R^{k\times D}$ have orthonormal rows spanning the directions the adapter can move in ($k$ proportional to rank). The adapter sees the curvature $\Pi H\Pi^\top$, the noise $\Pi C\Pi^\top$ and the mean gradient $\Pi\bar g$. Assume $\Pi$ is Haar-distributed.

**(i) Ratios of traces.** For any fixed $X\succeq 0$, $\operatorname{tr}(\Pi X\Pi^\top) = (k/D)\operatorname{tr}X\,(1+\varepsilon_X)$ with $\varepsilon_X = O\bigl((k\,n_X)^{-1/2}\bigr)$, $n_X = (\operatorname{tr}X)^2/\|X\|_F^2$. The ratio of two such traces is therefore that of the full space, whatever $k$. With $X = \bar g\bar g^\top$ and $X = C$ this is §10.3(i).

**(ii) Large eigenvalues and the noise on them.** Let $H = \sum_{i\le m}\lambda_i v_iv_i^\top + E$ with $m \ll k \ll D$ and $\|\Pi E\Pi^\top\|_2 \ll (k/D)\lambda_m$. The vectors $\Pi v_i$ have Gram matrix $(k/D)\bigl(I + O(\sqrt{m/k})\bigr)$, so $\Pi H\Pi^\top$ has $m$ eigenvalues $\mu_i = (k/D)\lambda_i\bigl(1+O(\sqrt{m/k})\bigr)$ with eigenvectors $w_i \approx \Pi v_i/\|\Pi v_i\|$, and the noise along them is $w_i^\top\Pi C\Pi^\top w_i = (k/D)\,v_i^\top Cv_i\,\bigl(1+O(\sqrt{m/k})\bigr)$ up to cross terms of the same order. Both the eigenvalue and the noise on it carry the factor $k/D$. The share of the noise at curvature above $u\,\mu_{\max}$ is then, for the levels $u$ that fall among these $m$ eigenvalues, the same function of $u$ as in the full space, and does not depend on $k$.

This covers what the share needs (§9.6): the same spread of noise over the large curvatures at every rank, and the same in a random subspace as in the trained one (notebook Figure 10b). It does not cover the levels of $u$ that fall in the bulk $E$, which the measurements do not resolve either. It also does not make the curvature itself proportional to rank beyond $k \ll D$: in random subspaces $\lambda_{\max}/r$ relative to r16 is 0.98, 0.88, 0.78, 0.46 at r32…r256.

**(iii) Correction.** A sketch that contains $m_s$ fixed directions in addition to generic ones changes (i) by the relative amount $c/r$ of (18). For the ratio of mean-gradient to noise energy the measured form is $1 + c/r$ (§10.2), and by (16) $\bar S^* \propto 1 + c/r$ at fixed share.

### 10.6 Where the gradients must be taken [data]

The quantity that sets $\bar S^*$ is the mean gradient on the averaged path during the part of training that $\bar S$ averages over (the last half). Measurements at the base model describe the start of training and do not predict the rank dependence of $\bar S^*$:

- Llama-3.2-1B (PoLoRA, $\eta = 10^{-2}$, 2000 steps; `results/llama_units/units_polora_r*.json`): the selectivity of the step-2000 factors with base-model gradients is 1.55, 1.72, 2.17, 1.77, 1.32 for r16…r256, neither small nor monotone, on the model whose $\bar S^*$ is rank-free. AdamW at $\eta = 2\times10^{-4}$ gives 2.86, 2.43, 2.07, 1.38, 1.09.
- Qwen2.5-0.5B: with gradients at the drained weights (500 steps at one tenth of the learning rate after step 2000; `results/projected_snr/drained_center_r*.json`) the ratio of mean-gradient to noise energy through the step-2000 factors is 0.0051, 0.0050, 0.0052 at r16, r64, r256, against 0.028, 0.023, 0.020 at the step-2000 weights, and the selectivity is 0.89, 0.91, 0.99 (relative error about 0.2).

The base-model results of §9.3, §9.4, §10.1 and §10.2 are therefore statements about where training starts. The weight point for all later measurements is an average of the iterates: `train.py --weight_ema_betas ... --save_ema_adapter` saves the exponential average of $A$ and $B$ (coefficients 0.99 and 0.998, bias-corrected for the zero start), and `projected_snr.py --center_only` takes it as the weight point while projecting through the final factors. Two properties of this average: it lags the iterate along the path by about $1/(1-\beta)$ steps (Block and Zhang, arXiv 2508.00180, give a correction $\alpha_t(\theta_t - \theta_0)$ that removes the lag), and $\bar B\bar A$ differs from the average of $BA$ by the covariance of the factor fluctuations, which is second order in the jitter.

**At the averaged weights, Llama-3.2-1B** (`results/llama_units/ema_center_{polora,adamw}_r*.json`; 2000 steps, PoLoRA at $\eta = 10^{-2}$ and AdamW at $\eta = 2\times10^{-4}$, 64 gradient steps per measurement, final factors, average coefficient 0.99). Ratio $=$ mean-gradient energy over noise energy through the factors; $s$ is the ratio through the trained factors over the ratio through Gaussian factors of the same shapes and norms.

| rank | PoLoRA ratio, last iterate | PoLoRA ratio, averaged | PoLoRA $s$ | AdamW ratio, averaged | AdamW $s$ |
|---|---|---|---|---|---|
| r16 | 0.044 | 0.0076 | 1.05 | 0.0052 | 0.53 |
| r32 | 0.032 | 0.0064 | 1.05 | 0.0043 | 0.53 |
| r64 | 0.061 | 0.0065 | 0.82 | 0.0054 | 0.52 |
| r128 | 0.037 | 0.0091 | 1.06 | 0.0066 | 0.54 |
| r256 | 0.045 | 0.0126 | 0.99 | 0.0104 | 0.52 |

- The selectivity at the averaged weights does not depend on rank for either optimizer. The relative standard error of each PoLoRA mean-gradient energy is 0.2–0.4, and of each AdamW one 0.07–0.21.
- The ratio at the averaged weights is 4 to 9 times smaller than at the last iterate, as on Qwen2.5-0.5B.
- The runs share a learning rate, not a step size: $\bar S$ over the last half is 0.017, 0.021, 0.024, 0.027, 0.030 for PoLoRA at r16…r256. The rise of the averaged ratio with rank is therefore not a measurement at matched $\bar S$.
- With coefficient 0.998 the average lags by about 500 of the 2000 steps, and its loss is higher than with 0.99 at every rank; those values are not used.

Qwen2.5-0.5B at the averaged weights (coefficient 0.99; `results/projected_snr/ema_center_r*.json`), each rank at its best learning rate: ratio 0.0024, 0.0030, 0.0023, 0.0032, 0.0028 for r16…r256, $s$ within 0.3 of 1.

## 11. Current framing: three factors

With units $k = 1,\dots,r$ of a layer (column $b_k$ of $B$, row $a_k$ of $A$), the energies through the factors are sums over units, so by (16) and §10.1

$$\bar S^* \;\propto\; \underbrace{\frac{\|\bar G\|^2}{\operatorname{tr}C_W}}_{\text{full-space ratio}}\;\times\;\underbrace{s(r)}_{\text{selectivity}}\;\Big/\;\underbrace{h(r)}_{\text{share}},$$

all evaluated on the averaged path at distance $x = \bar S\,T$. The number of units cancels; no value of the exponents $a$, $g$ of §9.2 is implied, only $g = a$ when the product is rank-free.

| factor | what it is | measured | explained |
|---|---|---|---|
| full-space ratio | mean-to-noise ratio of the merged-weight gradient at the point the run has reached; no reference to the factors | at matched distance, rank-free within about 10% on Llama-3.2-1B; r256 at about half of r16 on Qwen2.5-0.5B (raw values corrected by the measured $1/x$ decay, and §9.2's collapse) | no; a property of the loss landscape along the path |
| selectivity | how the units sit relative to that gradient | Llama, averaged weights (§10.6): PoLoRA 1.05, 1.05, 0.82, 1.06, 0.99; AdamW 0.53, 0.53, 0.52, 0.54, 0.52 for r16…r256; median unit quotient flat within 5% from r64 up for both | structure (§10.1, units add up); the rank-free distribution over units is derived only when the adapter is a generic frame (§10.3, §10.5) |
| share | fraction of noise at curvatures that contribute to the floor | 0.37–0.48 on Qwen2.5-0.5B, same in random subspaces | §10.5(ii) for the large curvatures |

A generic adapter ($s = 1$) is sufficient and not necessary: AdamW's selectivity is below 1 and flat in rank, and its $\bar S^*$ is rank-free within 16% on the existing grids (`docs/notes/shared_step_size.md` §1.1). The model-to-model difference (flat on Llama-3.2-1B, drifting on Qwen2.5-0.5B) sits in the first factor.

## 12. Direct tests

### 12.1 The merged step held constant [data]

PoLoRA on Llama-3.2-1B / OpenMathInstruct-2, 2000 steps, with one global multiplier per step that sets the median over layers of $\|B\,dA + dB\,A\|_F$ to a target $S$ (`--cw_step_schedule`, `{"stat": "median"}`; `results/frob_step/r{rank}_S{S}.log`). Five ranks, $S \in \{0.018, 0.0255, 0.036, 0.051, 0.072\}$, one seed. $S^*$ is the vertex of a quadratic fit of the final eval loss in $\log S$.

| rank | eval loss at the five $S$ | $S^*$ | loss at $S^*$ |
|---|---|---|---|
| r16 | 0.4616, 0.4583, 0.4569, 0.4576, 0.4605 | 0.0379 | 0.4569 |
| r32 | 0.4515, 0.4478, 0.4462, 0.4476, 0.4519 | 0.0358 | 0.4463 |
| r64 | 0.4424, 0.4381, 0.4367, 0.4380, 0.4433 | 0.0353 | 0.4366 |
| r128 | 0.4358, 0.4320, 0.4310, 0.4333, 0.4384 | 0.0334 | 0.4310 |
| r256 | 0.4293, 0.4253, 0.4240, 0.4268, 0.4333 | 0.0328 | 0.4240 |

- The lowest measured loss is at $S = 0.036$ at every rank; the fitted $S^*$ falls by 14% from r16 to r256 (exponent $-0.05$).
- Against the runs at a fixed learning rate $\eta = 10^{-2}$ with otherwise identical configuration (`results/llama_units/train_ema_polora_r*.log`), the loss at $S = 0.036$ minus the fixed-$\eta$ loss is $-0.0049, -0.0015, +0.0016, +0.0036, +0.0050$ at step 1000 and $-0.0044, -0.0020, +0.0010, +0.0036, +0.0050$ at step 2000 for r16…r256. The difference is made before step 1000 and does not change afterwards: from step 1000 to 2000 the two arms improve by the same amount (0.0269 and 0.0269 at r256).
- The multiplier that the constant-$S$ runs apply at step 100 is 1.91, 1.46, 1.09, 0.84, 0.70 for r16…r256. Under a fixed $\eta$ the early steps are larger at high rank (§12.2); holding $S$ constant removes that.

### 12.2 The step size along a fixed-$\eta$ run [data]

In the 9000-step runs at $\eta = 10^{-2}$ with per-layer logs (`sstar_collapse.load_perlayer()`), $S$ at step 500 over $S$ at step 9000 is 1.05, 1.13, 1.26, 1.43, 1.59 for r16…r256 (median over layers; the root-mean-square over layers gives 1.07, 1.13, 1.24, 1.39, 1.61, and each of the seven module types shows the same excess). The factor step's spectral norm `cw_rho` halves over the same interval at every rank, and the product $\rho\,(\sigma_{\max}(A) + \sigma_{\max}(B))$, which the magnitude rule holds at $\eta$, is constant. With $q = S / \bigl(\rho\,(\sigma_{\max}(A)+\sigma_{\max}(B))\bigr)$ (median over layers, in the units of the log):

| rank | $q$ at step 500 | $q$ at step 9000 | $\eta^*_r \times q(9000)$ |
|---|---|---|---|
| r16 | 177 | 168 | 2.99 |
| r32 | 224 | 198 | 2.75 |
| r64 | 271 | 216 | 2.72 |
| r128 | 321 | 224 | 2.73 |
| r256 | 362 | 228 | 2.85 |

$\eta^*_r$ is the fitted best learning rate of `docs/notes/lr_transfer_policy.md`. The decline of $S$ along a run is a decline of $q$ (the merged step spreads over fewer directions), and $\eta^*_r$ differs between ranks by the late value of $q$. Whether the merged step's spectral norm sits at its bound is not logged.

### 12.3 Toy landscape [simulation]

`scripts/toy/rank_landscape_toy.py`: one $d\times d$ weight $W = BA$; loss $\tfrac12\operatorname{tr}\bigl((W-W^*)\Sigma_x(W-W^*)^\top\Sigma_o\bigr)$ with eigenvalues $i^{-1}$ on both sides; $W^*$ of rank 8; gradient noise with covariance proportional to the curvature; momentum on the factor gradients, a polar step on each factor, and one rescaling of the merged step to Frobenius norm $S$. 2000 steps, eight replicas, $S^*$ from a quadratic fit in $\log S$.

| rank | $d = 128$, start ratio 1.5 | $d = 512$, start ratio 1.5 | $d = 128$, start ratio 0.05 |
|---|---|---|---|
| 4 | 0.0071 | 0.0080 | 0.0105 |
| 8 | 0.0088 | 0.0109 | 0.0138 |
| 16 | 0.0090 | 0.0116 | 0.0139 |
| 32 | 0.0094 | 0.0129 | 0.0140 |
| 64 | 0.0104 | 0.0143 | 0.0138 |
| 128 | 0.0097 | 0.0161 | 0.0115 |

("Start ratio" is $\|\bar G\|^2/\operatorname{tr}C$ at $W = 0$; files `results/toy/rank_landscape/d128_fine.json`, `d512_fine.json`, `d128_noisy.json`.)

- With the step dominated by noise (start ratio 0.05, as on the real model late in training), $S^*$ agrees within 1.5% from rank 8 to rank 64, is 24% lower at rank 4 (below the rank of $W^*$) and 17% lower at rank $= d$. The loss as a function of $S$ is nearly the same curve at every rank from 8 up. The full-space ratio at the end of the run at $S^*$ is 0.0036–0.0055.
- With the step dominated by the mean gradient (start ratio 1.5), $S^*$ rises with rank: by 1.1–1.2 at $d = 128$ and by 1.47 at $d = 512$ from rank 8 to 128.
- The toy does not reproduce how the high-$S$ side of the real loss curve grows with rank: the loss at the largest $S$ rises by 15% from rank 8 to 128 in the toy, against a factor 2.6 between r16 and r256 in §12.1 (loss at $S = 0.072$ minus the minimum).

**Other spectra and horizons** (noise-dominated, $d = 128$; curvature eigenvalues $i^{-\alpha}$; files `d128_noisy_alpha0.5.json`, `d128_noisy_alpha1.5.json`, `d128_noisy_T8000.json`). The floor coefficient $c$ is from a fit of the final loss to $cS + aS^{-p}$; at large $S$ the loss is $cS$.

| $\alpha$, steps | $S^*$ at rank 8, 16, 32, 64 | $c$ at rank 8, 16, 32, 64 |
|---|---|---|
| 0.5, 2000 | 0.0094, 0.0096, 0.0100, 0.0104 | 0.173, 0.187, 0.210, 0.241 |
| 1, 2000 | 0.0138, 0.0139, 0.0140, 0.0138 | 0.030, 0.032, 0.033, 0.035 |
| 1, 8000 | 0.0057, — , 0.0062, 0.0062 | 0.034, — , 0.038, 0.040 |
| 1.5, 2000 | 0.0061, 0.0063, 0.0065, 0.0059 | 0.0111, 0.0106, 0.0099, 0.0090 |

- $S^*$ is rank-free within 10% for all three spectra, so the result does not rest on the $1/i$ tail. The floor coefficient changes with rank as $r^{0.16}$, $r^{0.07}$, $r^{-0.10}$ for $\alpha = 0.5, 1, 1.5$.
- $S^*$ depends on the horizon (a factor 2.2 lower at four times the steps), so it is set where the floor $cS$ meets the loss still unconverged at small $S$, not by the floor alone. The small-$S$ side is not stationary at 2000 steps and is not a single power of $S$ (the fitted $a$ and $p$ trade off and drift with rank).
- Exact budget of the quadratic loss per step, with $U$ the merged step: $\Delta L = -S\,\mathrm{gain} + \tfrac12 S^2\,\mathrm{curv}$, $\mathrm{gain} = -\langle\bar G, U\rangle/S$, $\mathrm{curv} = \langle U, HU\rangle/S^2$. On the floor side $\mathrm{gain}$ is proportional to the full-space ratio $R$ at every $S$, and $\mathrm{gain}/R$ and $\mathrm{curv}$ both fall with rank (at $\alpha = 1$, $S = 0.0146$, rank 8 to 64: $\mathrm{gain}/R$ 0.0199 to 0.0125, $\mathrm{curv}$ 0.0108 to 0.0053), which is why $c$ moves little.
- Curvature along the first steps ($B = 0$): a polar step of pure noise has orthonormal columns spanning $r$ Gaussian vectors with covariance $\Sigma_o$. Treating the $r$ columns alike gives $\mathrm{curv} \approx \frac{\operatorname{tr}\Sigma_x}{d}\cdot\frac1r\sum_i \frac{\lambda_i^2}{\lambda_i+\kappa_r}$ with $\sum_i \lambda_i/(\lambda_i+\kappa_r) = r$. Measured over predicted is 1.05–1.07 at $\alpha = 0.5$, 1.18–1.74 at $\alpha = 1$ and 1.6–4.4 at $\alpha = 1.5$ (rank 8 to 64): the formula holds for a flat spectrum and undershoots for a steep one, where the columns are not alike. [formula checked at $\alpha = 0.5$ only]

### 12.4 A scaling argument that failed [checked, rejected]

With $P[G] = BB^\top G + G A^\top A$ and $\kappa = \operatorname{tr}(PC)/\sqrt{\operatorname{tr}C\,\operatorname{tr}(P^2C)}$, treating the merged step as $S\,P[M]/\|P[M]\|$ gives a floor proportional to $\kappa S$ and, if the loss along the path were one function of $\kappa S t$, $\bar S^* \propto 1/\kappa$. Measured (`projected_snr.py --kappa`, `results/llama_units/kappa_*.json`, averaged weights): $\kappa$ is 0.119, 0.154, 0.207, 0.278, 0.353 for PoLoRA and 0.108, 0.125, 0.150, 0.183, 0.224 for AdamW at r16…r256 (random factors: exponent 0.48). $\bar S^*$ does not fall by that factor (§12.1), and in the toy $\kappa$ grows from 0.33 to 0.70 between rank 8 and 128 while the high-$S$ loss grows by 1.2 (`d128_noisy_kappa.json`). The step model is wrong for a polar step on each factor; $\kappa$ is not used elsewhere in this note.

### 12.5 Selectivity by factor [data]

`results/llama_units/split_*.json`, averaged weights. Selectivity of the gradient with respect to $A$ (through $B$) and with respect to $B$ (through $A$), and the fraction of the noise energy in the second:

| rank | PoLoRA w.r.t. $A$ | PoLoRA w.r.t. $B$ | noise fraction | AdamW w.r.t. $A$ | AdamW w.r.t. $B$ | noise fraction |
|---|---|---|---|---|---|---|
| r16 | 2.32 | 0.77 | 0.72 | 0.94 | 0.43 | 0.81 |
| r32 | 1.85 | 0.54 | 0.54 | 1.57 | 0.34 | 0.76 |
| r64 | 1.10 | 0.54 | 0.38 | 1.06 | 0.33 | 0.71 |
| r128 | 1.16 | 0.55 | 0.26 | 1.33 | 0.32 | 0.69 |
| r256 | 1.05 | 0.66 | 0.21 | 1.20 | 0.27 | 0.68 |

For both optimizers the mean gradient with respect to $B$ is below the random-factor value, and the mean gradient with respect to $A$ is at or above it. AdamW's total of about 0.5 follows from the weight of the term with respect to $B$ in its noise energy. The relative standard error is 0.1–0.5 for the entries with respect to $A$ and 0.05–0.18 for those with respect to $B$.

### 12.6 Subsets of layers [data]

Llama-3.2-1B, 2000 steps, five learning rates per setting (`results/layer_subsets/`, `--lora_layers`). $L$ is the number of adapted weight matrices. The row for all 16 layers is from §12.1.

| layers | $\bar S^*$ r16 | $\bar S^*$ r64 | $\bar S^*\sqrt L$ |
|---|---|---|---|
| all 16 | 0.038 | 0.035 | 0.37–0.40 |
| top 8 | 0.048 | 0.051 | 0.36–0.38 |
| alternate 8 | 0.046 | 0.050 | 0.35–0.37 |
| bottom 8 | 0.043 | 0.046 | 0.32–0.34 |
| top 4 | 0.099 | 0.093 | 0.49–0.52 |

$\bar S^*$ at r16 and r64 agree within 8% in every subset. $\bar S^*\sqrt L$ is constant within about 15% between 16 and 8 layers and not between 8 and 4.

### 12.7 Open

No derivation of why the full-space ratio at the end of the run depends on $S$ in the same way at every rank. The toy of §12.3 has the property, so a derivation should exist there with the polar step treated exactly. The share (§9.6) is measured on Qwen2.5-0.5B only.
