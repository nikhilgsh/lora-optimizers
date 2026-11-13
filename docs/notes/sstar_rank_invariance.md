# Rank dependence of the best merged step size

## 1. Question and summary

With PoLoRA on OpenMathInstruct-2, the merged step size $S^*$ that minimises the eval loss after a fixed number of steps falls by only 13% from r16 to r256 on Llama-3.2-1B and by 21% on Qwen2.5-0.5B, rank exponents of −0.051 and −0.085. The question is why these exponents are small.

**Argument.** The loss splits into a mean-path part and a floor, each a power law in $S$ and $r$ (§2). The optimum then gives
$$S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)},$$
where $\beta-\alpha$ is the rank exponent of a gradient–step ratio $m/N$ at fixed $S$ (§3–§5) and $\kappa+\nu \approx 2$ to $3$. The ratio factors as $m/N = \mathrm{SNR}_W \cdot (\mathrm{SNR}_f/\mathrm{SNR}_W)\cdot\omega$, a gradient signal-to-noise ratio, a factor-uptake ratio and an optimizer selectivity (§6). The explanation is mechanistic if the rank exponents of these three factors, measured from gradients, add up to $\beta-\alpha$ measured from the loss.

**Status.**

| | Qwen, each rank at its own learning rate | Llama, one $S$ shared by all ranks |
|---|---|---|
| rank exponent of $\mathrm{SNR}_W$ | $+0.02$ | $+0.15$ |
| rank exponent of $\mathrm{SNR}_f/\mathrm{SNR}_W$ | $-0.03$ | $\approx 0$ |
| rank exponent of $\omega$ | $-0.11$ | $-0.31$ |
| rank exponent of $m/N$ at fixed $S$ | $-0.19$ | $-0.15$ |
| $\beta-\alpha$ from the measured $S^*$ | $-0.18$ | $-0.15$ |

On both models the gradient side gives the exponent of $S^*$ within 0.01: $-0.09$ against $-0.085$ on Qwen, $-0.052$ against $-0.051$ on Llama. On Llama $\omega$ falls about twice as fast as $\mathrm{SNR}_W$ rises. (14) predicts the rank exponent of $\omega$ on both models from measured unit counts (§11).

**Why the exponents are small.** $\mathrm{SNR}_W$ rises with rank because the gradient noise equals the Gauss–Newton curvature trace (§9), which training at higher rank lowers. $\omega$ falls because the noise spreads over more of the $r$ units the factors provide, and the two effects enter the exponent of $m/N$ with opposite signs (§11). How fast the noise can spread is limited by its participation ratio $D$ and by the signal-to-noise ratio $q$ of the units carrying the mean, both measurable at one rank. With the floor exponent $\nu = 1$, they bound the exponent of $S^*$ by about 0.09 when $\kappa = 2$. What sets the size of the curvature term is open.

# Part I. Derivation

## 2. Setup

**Symbols.**
- Each adapted matrix is $W_0 + BA$ with $B \in \mathbb R^{d_{\rm out}\times r}$, $A \in \mathbb R^{r\times d_{\rm in}}$, and $r$ the LoRA rank.
- $\Delta w$ is the change of the merged weights in one step, $B\,dA + dB\,A$ per matrix to first order. The step size $S$ is the median over matrices of $\|\Delta w\|_F$, and $u = -\Delta w/S$ with mean $\bar u = \mathbb E u$.
- $g$ is the minibatch gradient with respect to the merged weights, with mean $\bar g$, noise $\xi = g - \bar g$ and covariance $C = \mathbb E[\xi\xi^\top]$. $\mathbb E$ is over minibatches at fixed weights and optimizer state.
- The factor gradient is the gradient with respect to $(A, B)$,
$$x = \bigl(B^\top g,\ g A^\top\bigr), \qquad \bar x = \bigl(B^\top \bar g,\ \bar g A^\top\bigr), \qquad \zeta = x - \bar x.$$
  Norms are summed over both factors and all matrices.
- $T$ is the number of steps, $\mathcal L(S, r)$ the eval loss after $T$ steps at constant $S$, and $S^*(r) = \arg\min_S\mathcal L$.
- "$X \propto r^{e}$" means $e = \partial\ln X/\partial\ln r$ at fixed $S$, the **rank exponent** of $X$.

**Two cross terms** carry the argument:
$$m = \langle \bar g,\ \bar u\rangle, \qquad N = \mathbb E\langle \xi,\ u - \bar u\rangle, \qquad \mathbb E\langle g, u\rangle = m + N. \tag{0}$$
$m$ is the first-order loss decrease per unit $S$ of the mean step on the mean gradient. $N$ is the extra decrease the step appears to make on its own minibatch, because $u$ follows part of that minibatch's noise. Both can be taken in merged weights or in factor space, since $\langle g,\ B\,dA + dB\,A\rangle = \langle B^\top g, dA\rangle + \langle g A^\top, dB\rangle$.

**Mean path and weight sets.** Noisy steps make the weights $w_t$ (the **iterate**) fluctuate by $\delta_t$ around a smooth **mean path** $\bar w_t$. In Part I every gradient statistic is taken on the mean path. At the iterate the mean gradient is $\bar g(\bar w_t) + H\delta_t$ to first order, with $H$ the Hessian, and the **pull back** $H\delta_t$ can exceed $\bar g(\bar w_t)$. The noise covariance changes only at first order in $\delta_t$. Part II measures at the iterate and at two stand-ins for the mean path:
- the **averaged weights**, an exponential average of the iterate with coefficient 0.99;
- the **drained weights**, the iterate after continuing at one tenth of the learning rate.

**Two parts of the loss.** Let $\bar{\mathcal L}$ be the eval loss on the mean path and $F = \mathcal L - \bar{\mathcal L}$ the **floor**. We model
$$\bar{\mathcal L} - \mathcal L_0(r) \propto r^{\beta} S^{-\kappa}, \qquad F \propto r^{\alpha} S^{\nu}, \tag{1}$$
with $\mathcal L_0(r)$ independent of $S$ and $\kappa, \nu > 0$ the same at every rank. Setting $\partial\mathcal L/\partial S = 0$ gives
$$S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}. \tag{2}$$

## 3. The floor: $N \propto r^{\alpha}$

Under linear response, a quadratic loss and small steps without momentum (Appendix A),
$$F = \frac S4\, N. \tag{3}$$
The curvature cancels, so $N \propto r^{\alpha}$. Momentum changes (3) by a factor that is the same at every rank.

## 4. The mean path: $m \propto r^{\beta}$

If the mean step at given weights does not depend on $S$ and the steps are small (Appendix B), the mean path depends on $S$ and $T$ only through $S\,T$, and
$$-\frac{\partial\bar{\mathcal L}}{\partial \ln S} = S\,T\,m, \tag{4}$$
with $m$ at the end of the mean path. By (1) the left side is proportional to $r^\beta S^{-\kappa}$, so $m \propto r^{\beta}$.

## 5. Rank exponent of $S^*$

By (2), (3) and (4),
$$\frac mN \propto r^{\beta-\alpha}\,S^{-(\kappa+\nu)}, \qquad S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}. \tag{5}$$
$S^*$ is rank-free exactly when $m/N$ is rank-free at fixed $S$. Two consequences fix how $m/N$ must be measured.
- At each rank's own $S^*$ the optimum condition, with (3) and (4), fixes $m/N$ to the same value at every rank. The rank exponent therefore needs $m/N$ at one $S$ shared by all ranks, or a correction by $S^{-(\kappa+\nu)}$ from (5) for measurements at different $S$.
- $m$ is taken on the mean path. At the iterate the pull back enters $\bar g$, so $\langle \bar g, \bar u\rangle$ measured there is not the $m$ of (4).

## 6. What $m/N$ depends on

**Factor signal-to-noise ratio and selectivity.**
$$\mathrm{SNR}_f = \frac{\|\bar x\|^2}{\mathbb E\|\zeta\|^2}, \qquad \frac mN = \mathrm{SNR}_f \cdot \omega. \tag{6}$$
$\mathrm{SNR}_f$ depends only on the gradient and the factors. The **selectivity** $\omega$ is the step's response to the mean factor gradient per unit of its energy, divided by its response to the noise per unit of noise energy, so it depends on the optimizer.

**From factor space to weight space.** For matrix $i$ let $b_{ik}$ and $a_{ik}$ be the $k$-th column of $B_i$ and row of $A_i$.
- *Exact.* Each factor direction contributes one term to each energy,
$$\|\bar x_i\|^2 = \sum_{k=1}^{r} \bigl(b_{ik}^\top \bar g_i\bar g_i^\top b_{ik} + a_{ik}^\top \bar g_i^\top\bar g_i\, a_{ik}\bigr), \qquad \mathbb E\|\zeta_i\|^2 = \sum_{k=1}^{r} \bigl(b_{ik}^\top \mathbb E[\xi_i\xi_i^\top]\, b_{ik} + a_{ik}^\top \mathbb E[\xi_i^\top\xi_i]\, a_{ik}\bigr). \tag{7}$$
- *Definitions.* The factor weight, the weight-space signal-to-noise ratio and the noise share of matrix $i$, and the pooled weight-space ratio:
$$\lambda_i = \sum_{k=1}^{r}\Bigl(\frac{\|b_{ik}\|^2}{d_{\rm out}} + \frac{\|a_{ik}\|^2}{d_{\rm in}}\Bigr), \qquad \mathrm{SNR}_i = \frac{\|\bar g_i\|^2}{\mathbb E\|\xi_i\|^2}, \qquad \pi_i = \frac{\mathbb E\|\xi_i\|^2}{\sum_j \mathbb E\|\xi_j\|^2}, \qquad \mathrm{SNR}_W = \frac{\sum_i\|\bar g_i\|^2}{\sum_i\mathbb E\|\xi_i\|^2}. \tag{8}$$
- *Assumption (F1), random uptake.* The factors take up mean and noise as random directions with the same norms would, on average over each matrix. Then $\mathrm{SNR}_f = \widehat{\mathrm{SNR}}_f$ with
$$\widehat{\mathrm{SNR}}_f = \frac{\sum_i \lambda_i \|\bar g_i\|^2}{\sum_i \lambda_i\, \mathbb E\|\xi_i\|^2}. \tag{9}$$
  - *Sufficient:* the directions of $b_{ik}$ and $a_{ik}$ are uniformly random and independent of $\bar g_i$ and $\xi_i$, since each term of (7) then has expectation $\|b_{ik}\|^2/d_{\rm out}$ or $\|a_{ik}\|^2/d_{\rm in}$ times the trace of its matrix.
  - *Scatter.* For one realisation of the factors each term of (7) has relative spread about $\sqrt{2/d_{\rm eff}}$, where $d_{\rm eff}$ is the effective dimension of the matrix it samples. Averaging $r$ directions per matrix over the matrices gives a relative scatter of $\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f$ of about
$$\sqrt{\frac{2}{r\, d_{\rm eff}\, n_{\rm eff}}}, \qquad n_{\rm eff} = \frac{\bigl(\sum_i \lambda_i\|\bar g_i\|^2\bigr)^2}{\sum_i \bigl(\lambda_i\|\bar g_i\|^2\bigr)^2}, \tag{9b}$$
    where $n_{\rm eff}$ is the effective number of matrices carrying the mean. A deviation of $\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f$ from 1 fails (F1) only if it trends with $r$ or exceeds several times (9b).
- *Exact.* $\widehat{\mathrm{SNR}}_f$ re-weights the average $\mathrm{SNR}_W = \sum_i\pi_i\,\mathrm{SNR}_i$ by the factor weights,
$$\widehat{\mathrm{SNR}}_f = \mathrm{SNR}_W\,(1 + \rho), \qquad \rho = \frac{1}{\mathrm{SNR}_W}\sum_i \pi_i\Bigl(\frac{\lambda_i}{\bar\lambda} - 1\Bigr)\bigl(\mathrm{SNR}_i - \mathrm{SNR}_W\bigr), \qquad \bar\lambda = \sum_i \pi_i \lambda_i. \tag{9a}$$
- *Assumption (F2), factor weights unrelated to signal-to-noise ratio.* $\rho \approx 0$. The factor sizes are set by initialisation, matrix shape and the shared step size, none of which refers to $\mathrm{SNR}_i$.
- *Assumption (F3), mean-field convergence.* At the ranks used, $\|\bar g_i\|^2$ and $\mathbb E\|\xi_i\|^2$, and with them $\mathrm{SNR}_W$, are close to their limit as $r \to \infty$ at fixed $S$.
  - *Motivation.* With the matrix widths taken to infinity first, the adapter's output $BAa = \sum_{k=1}^r b_k(a_k^\top a)$ for an activation $a$ is a sum over $r$ components. Under a step rule that changes it by a rank-free amount per step, the Master Theorem of Tensor Programs (Yang, arXiv 2009.10685, Theorem 2.10) suggests that such sums and the trajectory they drive approach deterministic limits as $r$ grows. Whether PoLoRA's step fits a tensor program is not shown, so (F3) is an empirical assumption.
  - *Test.* The rank exponent of $\mathrm{SNR}_W$, and the correction at r16 in a fit of each statistic to
$$X(r) = X_\infty\,\bigl(1 + c\,r^{-a}\bigr). \tag{9c}$$
- *Result.* Under (F1)–(F3), $\mathrm{SNR}_f \approx \mathrm{SNR}_W$ near its large-rank limit, and the factor norms drop out.

**The test of the mechanism.** By (6) and (9a), exactly,
$$\frac mN = \mathrm{SNR}_W\cdot\frac{\mathrm{SNR}_f}{\mathrm{SNR}_W}\cdot\omega, \qquad \frac{\mathrm{SNR}_f}{\mathrm{SNR}_W} = \frac{\mathrm{SNR}_f}{\widehat{\mathrm{SNR}}_f}\,(1+\rho). \tag{6a}$$
By (5), $\beta-\alpha$ is the sum of the rank exponents of the three factors. (6a) is an identity, so it explains the rank dependence of $S^*$ only when the three exponents come from gradients and $\beta-\alpha$ independently from the loss (§11). (F1)–(F3) make the first two factors rank-free, which puts all of $\beta-\alpha$ into $\omega$.

**What sets $\omega$.**
- *Normalised SGD on the factors* (Appendix C). With one norm over all matrices, $\omega = 1$ (C3). With one norm per matrix, $\omega < 1$ when the mean occupies fewer matrices than the noise (C4).
- *Steps that normalise their input* (Appendix D). For a step map that is odd at fixed optimizer state, $\omega$ is $1/c$ times the gain along $\bar x$ divided by the noise-weighted average gain (12). For a step that divides each unit of its input (coordinates for Adam, singular directions for a polar step) by its root-mean-square size, that gain ratio is below 1 when the mean occupies fewer units than the noise, and depends on $r$ only through the ratio of those numbers of units (14).
- *Momentum.* PoLoRA steps on the Nesterov input $z = \beta_1^2 h + (1-\beta_1)(1+\beta_1)\,x$ built from the buffer $h$ (Appendix D.1). (0), (4) and (6) hold with this step, and (3) up to a rank-free factor.
- *Noise distribution.* Equations (0)–(6) assume nothing about it beyond (A5). Appendix D uses Stein's identity, which Gaussian noise implies but does not require. Minibatch gradient noise need not be Gaussian at 16 sequences per batch (Panigrahi et al., arXiv 1910.09626).

# Part II. Measurements

**Runs.** PoLoRA on OpenMathInstruct-2, one training seed per rank.
- *Qwen2.5-0.5B.* 16 sequences of 2048 tokens per batch, 2000 steps at a constant learning rate per rank, then a 500-step drain at one tenth of it. The learning rate is fixed, so $S$ drifts across ranks. Exponents are over r16–r128 unless stated, because the key and value projections are 128 wide.
- *Llama-3.2-1B.* Same batch, 2000 steps with $S$ held at a value shared by all ranks.

**How exponents are quoted.**
- The estimate is the Theil–Sen slope, the median of the slopes between pairs of ranks.
- It is **admissible** when it moves by at most 0.05 with one rank left out, with the most influential matrix removed at every rank, with least squares instead, or with the two end ranks only. Divided by $\kappa+\nu$, 0.05 is 0.02 in the exponent of $S^*$, below what the $S^*$ grid resolves. An exponent that is not admissible is quoted as the interval these variants span.
- Standard errors from the jackknife over minibatch draws contain draw noise only. The reduced $\chi^2$ of a rank fit measures the extra scatter from training runs differing between ranks.

## 7. The power law, the floor and the mean path

**Fit of (1)** to measured $F$ and $\bar{\mathcal L}$, with $\kappa$ and $\nu$ shared across ranks:

| model, ranks | $\alpha$ | $\beta$ | $\kappa$ | $\nu$ | $(\beta-\alpha)/(\kappa+\nu)$ | measured exponent of $S^*$ |
|---|---|---|---|---|---|---|
| Llama, r16–r256 | 0.12 | 0.07 | 2.06 | 0.86 | −0.016 | −0.051 |
| Qwen, r16–r128 | 0.18 | 0.12 | 1.17 | 0.98 | −0.032 | −0.085 (r16–r256) |

- The fit predicts $S^*$ within 7% at every Llama rank and within 3% at Qwen r16. Root-mean-square errors on Llama are 4.6% in $\ln F$ and $2\times10^{-4}$ in $\bar{\mathcal L}$.
- Its exponent of $S^*$ is smaller in magnitude than the measured one. The difference over r16–r256 is 13% of $S^*$, comparable to the per-rank error, so the fit does not resolve exponents of $S^*$ below about 0.03.
- $\beta$ trades off against the free offset $\mathcal L_0(r)$, and its uncertainty is comparable to $\beta - \alpha$. Fitted per rank, $\kappa$ ranges over 1.3–2.6 (Llama) and 1.0–1.6 (Qwen), and $\nu$ over 0.76–0.95 and 0.89–1.09.

**Floor, test of (3)** (Qwen, floor at the drained weights, $N$ at the iterate). The floor divided by $\tfrac S4 N$ is 1.32, 1.17, 1.23, 1.21 and 1.16 from r16 to r256. $N \propto r^{0.23}$, against the fitted $\alpha = 0.18$.

**Mean path without the fit** (Qwen, drained weights). The change of the drained loss between two learning rates a factor 2 apart, per distance moved, has rank exponent 0.19 at first order and 0.25 at second order. This estimate of $\beta$ is close to the exponent of $N$, so $\beta \approx \alpha$.

## 8. Tests of (F1)–(F3)

| assumption | Qwen, iterate | Qwen, averaged weights | Llama, averaged weights, shared $S$ |
|---|---|---|---|
| (F1) $\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f$ | 0.89–1.03 | within 10% of 1 | 0.70–1.01, within 7% of 1 without one matrix |
| (F2) $\rho$ | −0.06 to 0.00 | | −0.07 to −0.02 |
| (F3) exponent of $\mathrm{SNR}_W$ | 0.00 (r16–r128) | +0.03, admissible | +0.15, admissible, interval [+0.12, +0.19] |
| verdict | all hold | all hold | (F1), (F2) hold, (F3) fails |

**Qwen, iterate** (step 2500, 256 draws, standard errors from four groups):

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| $\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f$ | 1.03 ± 0.04 | 0.96 ± 0.02 | 0.95 ± 0.01 | 0.89 ± 0.003 | 1.00 ± 0.003 |
| $\mathrm{SNR}_W$ | 0.0340 | 0.0391 | 0.0371 | 0.0346 | 0.0338 |
| $\rho$ | −0.056 | −0.038 | −0.001 | −0.023 | −0.028 |
| spread of the log mean uptake across matrices | 0.84 | 0.67 | 0.49 | 0.38 | 0.21 |
| $\sqrt{2/r}$ | 0.35 | 0.25 | 0.18 | 0.13 | 0.09 |

- The uptake of matrix $i$ is $\|\bar x_i\|^2/(\lambda_i\|\bar g_i\|^2)$. Its spread falls as $r^{-0.48}$ (noise uptake $r^{-0.60}$), as (9b) predicts.
- The trained factors take up less mean and less noise than random directions (median uptakes 0.56–0.87 and 0.65–0.90), by matching factors that cancel in (9).
- Per module type, $\|\bar g_i\|^2$ and $\mathbb E\|\xi_i\|^2$ have rank exponents between −0.05 and +0.02.
- Selectivity against random factors of the same norms, $\mathrm{SNR}_f$ (trained) over $\mathrm{SNR}_f$ (random), is 0.97–1.07 at step 2000.

**Qwen, averaged weights** (2048 draws):

| rank | 16 | 32 | 64 | 128 | 256 | correction at r16 in (9c) |
|---|---|---|---|---|---|---|
| $\sum_i\|\bar g_i\|^2$ | 6.07e-3 | 6.28e-3 | 6.27e-3 | 6.03e-3 | 6.40e-3 | −3% |
| $\sum_i\mathbb E\|\xi_i\|^2$ | 1.838 | 1.819 | 1.775 | 1.741 | 1.735 | +6% |
| $\mathrm{SNR}_W$ | 0.00331 | 0.00345 | 0.00353 | 0.00347 | 0.00369 | −9% |
| $\mathrm{SNR}_f$ | 0.00307 | 0.00335 | 0.00324 | 0.00310 | 0.00356 | |

Standard errors are about 0.0001 on $\mathrm{SNR}_f$. The exponent of $\mathrm{SNR}_f$ is not admissible, with interval $[-0.06, +0.04]$.

**Llama, one $S = 0.036$ shared by all ranks** (averaged weights after 2000 steps, 1024 draws per rank in 8 groups, standard errors 3–6% of each entry):

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| train loss | 0.456 | 0.442 | 0.432 | 0.424 | 0.417 |
| $\mathrm{SNR}_W$ ($\times 10^{-2}$) | 1.06 | 1.30 | 1.22 | 1.42 | 1.66 |
| $\mathrm{SNR}_f$ ($\times 10^{-2}$) | 0.90 | 0.84 | 0.92 | 1.36 | 1.65 |
| $\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f$ | 0.91 | 0.70 | 0.79 | 0.99 | 1.01 |
| the same without layer-1 `down_proj` | 0.93 | 0.96 | 1.00 | 0.99 | 1.04 |
| $1+\rho$ | 0.93 | 0.93 | 0.95 | 0.97 | 0.98 |
| $\sum_i\mathbb E\|\xi_i\|^2$ | 2.34 | 2.13 | 1.98 | 1.86 | 1.76 |

- *One matrix carries the mean.* $n_{\rm eff}$ in (9b) is 2.8–3.4 of 112 matrices, against 37–49 of 168 on Qwen. Layer 1's `down_proj` carries 54–59% of $\sum_i\lambda_i\|\bar g_i\|^2$, and its uptake is 1.24, 0.62, 0.70, 1.04 and 1.00 from r16 to r256. Its low uptake at r32 and r64 produces the dip of $\mathrm{SNR}_f$ there.
- *(F1) holds.* With $n_{\rm eff} = 3$ and $d_{\rm eff} = 1$, (9b) is 0.20, 0.14 and 0.10 at r16, r32 and r64, so the deviations are at most about twice the expected scatter. They change sign between ranks and vanish at r128 and r256.
- *(F3) fails.* The mean energy is flat, $\sum_i\|\bar g_i\|^2 \propto r^{+0.04\pm0.03}$. The noise energy falls monotonically, by $r^{-0.06}$ to $r^{-0.11}$ in every module type, and scales as the train loss to the power 3.2 across ranks. (9c) gives a correction at r16 of 33% ($a = 1$) to 61% (free $a = 0.38$).
- *The mean energy is flat because the mean has small stable rank.* Split-half estimates of the singular spectrum of $\bar g_i$ put 87–90% of $\sum_i\|\bar g_i\|^2$ in the top singular direction of each matrix and 93–95% in the top four, at every rank. The energy in the top directions has rank exponent $-0.01$. Their input-side singular vectors are the same at r16 and r256 (overlap 0.99–1.00), the output-side ones only partly (0.57–0.68).
- The rank exponent of $\mathrm{SNR}_f/\mathrm{SNR}_W$ is $+0.06$ from the end ranks and $+0.04$ without layer-1 `down_proj`. The Theil–Sen estimate over all matrices, $+0.13$, is not admissible.
- The reduced $\chi^2$ of the rank fits is 7 for $\mathrm{SNR}_W$ and 13 for $\mathrm{SNR}_f$, so most scatter between ranks comes from training runs, not draws.

## 9. The rank dependence of the noise energy (Llama, $S = 0.036$)

The noise energy falls as $r^{-0.06}$ to $r^{-0.11}$ in every module type (§8) while the mean energy stays flat, so the noise sets the rank exponent of $\mathrm{SNR}_W$. Here we locate the fall.

**Not through the loss alone.** At matched loss the noise still differs. r128 at step 1000 has 14% less noise and 1.46 times the $\mathrm{SNR}_W$ of r16 at step 2000 (loss 0.452 against 0.456), and r256 at step 1000 has 11% less noise than r32 at step 2000 (0.445 against 0.442). Within one run the noise scales as the loss to the power 1.2–1.3, against 3.2 across ranks, so of the noise exponent $-0.10$ about $-0.04$ follows from the lower loss at higher rank and about $-0.06$ is a direct effect of rank.

**Factorisation.** For matrix $i$ the batch gradient is $g_i = \frac1n\sum_t \delta_t a_t^\top$ over the $n$ target tokens, where $a_t$ is the input of the matrix, $\delta_t = J_t^\top(p_t - y_t)$ is the error at its output, $p_t - y_t$ is the logit error and $J_t$ is the Jacobian from the output of the matrix to the logits. Since the mean is negligible and sequences are independent,
$$N_i = \mathbb E\|\xi_i\|^2 \approx \frac{c_{\rm tok}}{n}\,\mathbb E_t\bigl[\|\delta_t\|^2\|a_t\|^2\bigr], \qquad c_{\rm tok} = \frac{\mathbb E\|\sum_t\delta_t a_t^\top\|_F^2}{\mathbb E\sum_t\|\delta_t\|^2\|a_t\|^2}, \tag{8a}$$
where $c_{\rm tok}$ measures the correlation between the token gradients of one sequence. Rank exponents over r16–r256 from forward and backward hooks on 64 sequences per rank for eight matrices, including layer-1 `down_proj`:

| factor of (8a) | rank exponent |
|---|---|
| $c_{\rm tok}$ | $-0.012$ to $+0.009$ |
| $\|a_t\|^2$ | $-0.005$ to $+0.003$ |
| $\|\delta_t\|^2$ | $-0.06$ to $-0.13$ |
| predicted $N_i$ | $-0.06$ to $-0.13$, against $-0.06$ to $-0.11$ measured per module type |

The activations and the token correlation are rank-free, so the noise falls with $\mathbb E\|\delta_t\|^2$. Per matrix, $\mathbb E\|\delta_t\|^2 = \bar G\,\mathbb E\|p_t - y_t\|^2$ defines the back-propagation gain $\bar G$.

**The logit error follows the loss in aggregate.** The wrong-class probabilities sum to $1-p_t(y_t)$, with $p_t(y_t)$ the probability of the target token, so
$$\bigl(1-p_t(y_t)\bigr)^2 \le \|p_t - y_t\|^2 \le 2\bigl(1-p_t(y_t)\bigr)^2,$$
and $(1-p_t(y_t))^2$ changes with the token loss $-\ln p_t(y_t)$ at rate at most $\tfrac12$. From forward passes on 374,632 tokens:

| quantity | r16 | r256 | rank exponent |
|---|---|---|---|
| mean token loss | 0.445 | 0.405 | $-0.034$ |
| $\mathbb E\|p_t - y_t\|^2$ | 0.193 | 0.179 | $-0.028$ |
| $\mathbb E\|p_t - y_t\|^2 \,/\, \mathbb E(1-p_t(y_t))^2$ | 1.49 | 1.50 | $+0.003$ |

The ratio in the last row is rank-free, so the logit error tracks the loss with exponent 0.8 of it. The bound holds only in aggregate. Token by token it is four times looser, because the mean absolute change of the token loss from r16 to r256 is 3.8 times the change of its mean.

**The gain, split by swapping errors and networks.** A per-token split of $\bar G$ fails in the attention layers, since in layers 1–12, 17–35% of $\|\delta_t\|^2$ sits at positions whose own logit error is below $10^{-3}$, because $\delta_t$ also carries the error of later positions. Back-propagation is linear in the logit error at fixed weights, so the split is done in aggregate instead. Let $\bar G(r_1, r_2)$ be the gain when the logit error of the rank-$r_1$ adapter is propagated through the network of the rank-$r_2$ adapter, over the same tokens. The rank exponent of $\bar G(r, r)$ is then the sum of a **network part**, the rank exponent in $r_2$ at fixed $r_1$, and an **error part**, the rank exponent in $r_1$ at fixed $r_2$, each averaged over the other rank. On 16 sequences at the five adapters, the two parts add to the total within 0.004:

| matrix | rank exponent of $\bar G$ | network part | error part |
|---|---|---|---|
| layer-1 `down_proj` | $-0.099$ | $-0.050$ | $-0.047$ |
| layer-4 `gate_proj` | $-0.070$ | $-0.019$ | $-0.051$ |
| layer-6 `o_proj` | $-0.084$ | $-0.045$ | $-0.037$ |
| layer-7 `v_proj` | $-0.113$ | $-0.056$ | $-0.059$ |
| layer-8 `down_proj` | $-0.081$ | $-0.049$ | $-0.030$ |
| layer-9 `v_proj` | $-0.115$ | $-0.078$ | $-0.033$ |
| layer-12 `q_proj` | $-0.042$ | $-0.030$ | $-0.012$ |
| layer-14 `up_proj` | $-0.034$ | $-0.033$ | $-0.001$ |

- *Network part.* A higher-rank adapter makes the network pass less of a fixed logit error back to each matrix, by $r^{-0.02}$ to $r^{-0.08}$. It depends only on the weights.
- *Error part.* At higher rank the remaining logit error lies in directions and positions that back-propagate less, beyond its smaller size. It is comparable to the network part below layer 12 and vanishes at layer 14.

**The noise is the curvature.** If the targets follow the model's own prediction $p_t$, the per-sequence gradient second moment is the Fisher information, which for softmax cross-entropy equals the Gauss–Newton curvature $H$ of the loss in the merged weights, with block $H_i$ for matrix $i$. Then $N_i = \operatorname{tr}H_i/n$ for a batch of $n$ sequences, and the rank exponent of $N_i$ is that of $\operatorname{tr}H_i$ at the end of training. The test compares, on 64 sequences per adapter, the noise energy with the true targets against the same quantity with targets drawn from $p_t$:
- the model is calibrated per token: $\mathbb E\|p_t-y_t\|^2$ is within 1.5% of $\mathbb E(1-\|p_t\|^2)$ at every rank;
- per matrix the ratio of the two energies is 1.04–1.40 and constant across ranks to 0.03 (except layer-4 `gate_proj`), so the rank exponents agree, $-0.098$ to $-0.131$ with the true targets against $-0.101$ to $-0.108$ with sampled ones on layers 1–9, and $-0.06$ to $-0.08$ on both at layers 12 and 14.

The noise energy therefore falls with rank because the curvature trace at the end of training falls, by $r^{-0.07}$ to $r^{-0.11}$, against $r^{-0.024}$ for the model's predictive uncertainty $\mathbb E(1-\|p_t\|^2)$.

**How far training moves the curvature.** With $\Delta_r$ the merged adapter of rank $r$ and $W_0$ the base weights, the change of the curvature trace from fine-tuning is
$$E(r) = \ln\operatorname{tr}H_i(W_0+\Delta_r) - \ln\operatorname{tr}H_i(W_0),$$
measured with the same 64 sequences:

| matrix | $E$, r16 | $E$, r64 | $E$, r256 |
|---|---|---|---|
| layer-1 `down_proj` | $-0.15$ | $-0.31$ | $-0.45$ |
| layer-4 `gate_proj` | $-0.33$ | $-0.47$ | $-0.64$ |
| layer-6 `o_proj` | $-0.31$ | $-0.49$ | $-0.59$ |
| layer-7 `v_proj` | $-0.17$ | $-0.35$ | $-0.47$ |
| layer-14 `up_proj` | $-0.20$ | $-0.30$ | $-0.38$ |

- Fine-tuning lowers the curvature trace by a factor $e^{-0.15}$ to $e^{-0.64}$, and r16 reaches only 34–55% of the r256 change, so rank controls most of it. Since $E(16)$ and $E(256)$ share a sign, the rank exponent of $\operatorname{tr}H_i$ over r16–r256 is at most $|E(256)|/\ln 16 = 0.14$–$0.23$ in magnitude, against 0.07–0.11 measured.
- The adapters move the network by the same amount at every rank: $\|\Delta_r\|_F$ summed over matrices is 59.2 at r16 and 56.5 at r256, and grows as $t^{0.47}$–$t^{0.52}$ during training at every rank, as a random walk does. Their directions are nearly unrelated across ranks, with cosines of 0.04–0.10 between $\Delta_r$ and $\Delta_{16}$.
- The adapter's stable rank $\|\Delta_r\|_F^2/\|\Delta_r\|_2^2$ equals the number of units the noise fills, $d_\sigma$ of (14), with a median ratio of 0.92 at r16 and 0.93 at r256 over the 112 matrices.
- Spread alone does not set $E$. Rank-$k$ truncations of the r256 adapter rescaled to its Frobenius norm give $E = +0.12, -0.14, -0.42$ at $k$ = 16, 64, 256 on layer-1 `down_proj` (against $-0.15, -0.31, -0.45$ for the trained adapters), and their loss rises to 0.575 at $k = 16$ against 0.455 for the trained r16 adapter. The curvature change follows what the adapter learned, not only how its norm is spread.

## 10. Tests of $\omega$ and of Appendix D (Qwen)

**At step 2500**, each rank continued from step 2000 at its own learning rate, with the optimizer state and either the iterate or the averaged weights:

| test | what it checks | result |
|---|---|---|
| T1 singular spectrum of $\bar x$ per matrix | rank-free $\omega$ in Appendix D | fails at both weight sets: stable rank of $B^\top\bar g$ about 1, of $\bar g A^\top$ 2.2 falling to 1.4, top-direction signal-to-noise ratio $\propto r^{1.0}$ to $r^{1.3}$ |
| T2 $\omega$ from directional derivatives | $\omega$ directly | averaged weights, 2048 draws: 0.56 to 0.41, exponent −0.10 ± 0.01 (r16–r256); iterate: exponent −0.21 |
| T2 also: $\mathbb E\langle\zeta, (\partial u/\partial x)\,\zeta\rangle / N$ | Stein's identity (D2) | 1.00 to 1.06 at every rank |
| T3 Shapiro–Wilk on one-dimensional noise projections | Gaussian projections | 81–100% of 16 random directions pass at $p > 0.05$ |
| T4 spread of $\lVert\Delta w\rVert$ over draws | step-norm concentration | 0.1% in total, 1.1–1.5% per matrix |
| T6 $\omega$ for normalised SGD (iterate) | Appendix C | one norm: 0.996 to 0.998; one norm per matrix: 0.92 to 0.80, $\propto r^{-0.08}$ |
| T7 energy share in the top $d_\mu$, $d_\sigma$ units | (D5) | mean 0.86 to 0.78, noise 0.89 to 0.76 (iterate) |
| T5 $S\,T\,m$ over the measured mean-path gain | rank dependence of (4) | flat in rank to r128 (averaged weights) |

**$\omega$ with the momentum buffer resampled** (256 draws per rank; at each draw the buffer is replaced by a synthetic one with its mean and noise along the trajectory, Appendix D.1; standard errors about 0.01):

| rank | 16 | 32 | 64 | 128 | 256 | exponent r16–r128 |
|---|---|---|---|---|---|---|
| $\omega$, averaged weights | 2.63 | 2.23 | 2.15 | 2.06 | 1.79 | −0.11 |
| $\omega$ from (12), averaged weights | 3.31 | 2.86 | 2.76 | 2.63 | 2.27 | −0.11 |
| $\omega$, iterate | 1.74 | 1.43 | 1.17 | 1.13 | 0.93 | −0.22 |
| $\omega$ from (12), iterate | 1.55 | 1.26 | 1.07 | 1.05 | 0.85 | −0.19 |

- (12) reproduces the rank exponent of $\omega$ at both weight sets. The levels differ by 10–25%, which is not explained.
- About 90% of $\bar x$ at the iterate is the pull back ($\mathrm{SNR}_f$ is 0.026–0.032 at the iterate against 0.0021–0.0031 at the averaged weights), so the iterate rows describe the pull back more than the mean path.

## 11. The rank exponent of $m/N$ from gradients and from the loss

**Qwen** (averaged weights, buffer resampled, r16–r128):

| quantity | rank exponent |
|---|---|
| $\mathrm{SNR}_W$ | $+0.02$ |
| $\mathrm{SNR}_f/\mathrm{SNR}_W$ | $-0.03$ |
| $\omega$ | $-0.11$ |
| sum, equal to $m/N$ measured directly | $-0.11$ |
| median step $S$, which drifts across ranks | $-0.04$ |
| $m/N$ at fixed $S$, adding $(\kappa+\nu)$ times the exponent of $S$ | $-0.19$ |
| $\beta-\alpha$ from the fit of (1) | $-0.06$ |
| $\beta-\alpha$ from $(\kappa+\nu)$ times the measured exponent of $S^*$ | $-0.18$ |

- The correction to fixed $S$ uses $m/N \propto S^{-(\kappa+\nu)}$ from (5) with $\kappa+\nu = 2.15$, not yet measured from gradients.
- With it the gradient side predicts $S^* \propto r^{-0.09}$, against the measured $r^{-0.085}$.

**Llama** ($S = 0.036$, averaged weights, buffer resampled, 1024 + 256 draws per rank):

| rank | 16 | 32 | 64 | 128 | 256 | exponent |
|---|---|---|---|---|---|---|
| $\omega$ | 1.52 | 1.46 | 1.23 | 0.87 | 0.69 | $-0.31$ |
| $\omega$ from (12) | 1.78 | 1.79 | 1.48 | 1.01 | 0.83 | $-0.28$ |
| $m/N$ | 0.0164 | 0.0153 | 0.0131 | 0.0121 | 0.0108 | $-0.152$ |
| $\mathrm{SNR}_f$, same draws | 0.0108 | 0.0105 | 0.0107 | 0.0138 | 0.0157 | $+0.16$ |

- $m/N \propto r^{-0.152}$ against $\beta-\alpha = -0.051\times 2.92 = -0.149$ from $S^*$, so the gradient side predicts $S^* \propto r^{-0.052}$ against the measured $r^{-0.051}$. The fit of (1) gives $\beta-\alpha = -0.05$, within its uncertainty.
- The exponent of $\mathrm{SNR}_f$ agrees with the separate measurement of §8 ($+0.15$). Its level differs by 2–20%, from different draws and the retrained weights.

**Why $\omega$ falls: the unit counts of (14).** Per factor block $b$, from the eigenvalues of the mean's and the noise's Gram matrices. Every average over blocks in this section, written $\langle\cdot\rangle$, weights block $b$ by its mean energy $\|\bar x_b\|^2$, since (14) is applied per block and pooled with these weights. The rank exponent of such an average is not the exponent of a ratio of averages: $q = (d_\sigma/d_\mu)\,\mathrm{SNR}_z$ holds exactly per block, but the exponent of $\langle q\rangle$ below ($+0.66$) is smaller than that of $\langle d_\sigma\rangle/\langle d_\mu\rangle$ ($+0.83$), and the exponent of $\langle\ln q\rangle$ ($+0.81$) is the one that enters (15).

| | rank | $d_\mu$ | $d_\sigma$ | $q$ | $\omega$ from (14) | $\omega$ measured |
|---|---|---|---|---|---|---|
| Llama | 16 → 256 | 2.3 → 1.8 | 13 → 94 | 4.1 → 25 | 2.40 → 1.07 | 1.52 → 0.69 |
| Llama | exponent | $-0.13$ | $+0.70$ | $+0.66$ | $-0.30$ | $-0.31$ |
| Qwen | 16 → 128 | 3.1 → 4.0 | 10 → 32 | 0.4 → 1.0 | 4.14 → 3.42 | 2.63 → 2.06 |
| Qwen | exponent | $+0.13$ | $+0.56$ | $+0.28$ | $-0.08$ | $-0.09$ |

- *Exact under (D4).* A step that divides each unit of its input by its root-mean-square size has gain $(\mu_j^2+\sigma_j^2)^{-1/2}$ in a unit with mean $\mu_j$ and noise $\sigma_j$, and $\sigma_j^{-1}$ in a unit with noise only. The ratio is $(1+q)^{-1/2}$ with $q = \mu_j^2/\sigma_j^2$, so for $d_\mu \ll d_\sigma$
$$\frac{\partial\ln\omega}{\partial\ln r} = -\frac12\,\frac{q}{1+q}\,\frac{\partial\ln q}{\partial\ln r}, \tag{15}$$
  whatever rank-free constant sets the level of $\omega$.
- (15) holds for the exact polar map without (D4): on synthetic inputs $z = \bar x + \eta$ ($r \times 256$, Gaussian noise, a mean in $d_\mu = 1$ or 2 directions), the slope of $\ln G$ against $\ln(1+q)$ for $q > 1$ is $-0.487$ to $-0.497$ at $r$ = 16 and 64, and $G\,(1+q)^{1/2}$ stays within 0.94–1.15 except near the separation of the mean from the noise. The mechanism is that the polar step sets every singular value to 1, a mean strong enough to form its own singular direction gets gain $(\mu^2+\sigma^2)^{-1/2}$ there, and the noise directions keep gain $\sigma^{-1}$, which is unit-by-unit normalisation in the singular basis.
- (15) matches the measured exponent in three settings: Llama at a shared $S$ ($-0.30$ against $-0.31$), Qwen averaged weights ($-0.08$ against $-0.09$), Qwen iterate ($-0.17$ against $-0.21$, Appendix D.3). The level of (14) is 1.5–1.6 times the measured $\omega$ at every rank, which cancels in the exponent.
- On the $B^\top g$ blocks, which carry 80–90% of the mean on Llama, $d_\mu$ stays at 1.2–1.3 at every rank while $d_\sigma$ grows from 14 to 101, so the noise fills 86% of the units at r16 and 40% at r256.
- *Why $d_\sigma$ grows.* If the factor columns sample the output-side noise like random directions, $d_\sigma \approx rD/(r+D)$, where $D = (\operatorname{tr}C_i)^2/\operatorname{tr}(C_i^2)$ is the participation ratio of the output-side noise covariance $C_i = \mathbb E[\xi_i\xi_i^\top]$. Measured from 256 sketched draws per rank:

| matrix | $D$, r16 / r256 | $d_\sigma$, r16 / r256 | $rD/(r+D)$, r16 / r256 |
|---|---|---|---|
| layer-1 `down_proj` (66% of the mean) | 187 / 257 | 14.1 / 103 | 14.7 / 128 |
| `v_proj`, layers 3, 7, 9 | 180–275 | 12–13 / 94–107 | 15 / 121–133 |
| layer-6 `o_proj`, layer-8 `down_proj` | 560–650 | 15 / 140–150 | 16 / 177–183 |
| layer-4 `gate_proj` | 121 / 100 | 15 / 193 | 14 / 72 |
| layer-12 `q_proj` | 12 / 12 | 14 / 67 | 7 / 11 |

  For the matrices that carry the mean, $D$ is 190–650 and nearly the same at both ranks, and the prediction holds within 20–25%, so the rank exponent of $d_\sigma$ is about $D/(r+D)$, set by the noise, not by the rank. For small $D$ the factors amplify the weak noise directions and $d_\sigma$ exceeds $D$, but those matrices carry little of the mean.

**The rank exponent of $m/N$ in terms of task quantities.** The exponent of $m/N = \mathrm{SNR}_f\,\omega$ follows from (15) and two measured facts:
- *Measured.* $\mathrm{SNR}_f/\mathrm{SNR}_W$ is rank-free (§8), so the exponent of $\mathrm{SNR}_f$ is that of the pooled $\mathrm{SNR}_W \propto 1/\sum_i\operatorname{tr}H_i$ (§9), not the curvature exponent of any one matrix.
- *Measured.* The per-unit signal-to-noise ratio $\mathrm{SNR}_z$ of the blocks carrying the mean is rank-free ($\langle\ln\mathrm{SNR}_z\rangle$ has exponent $+0.00$), so $q \propto d_\sigma/d_\mu$ in (15).

With the factor $q/(1+q)$ of (15) kept, since $\langle q/(1+q)\rangle$ is 0.63 at r16 and 0.89 at r256,
$$\frac{\partial\ln(m/N)}{\partial\ln r} \approx \frac{\partial\ln\mathrm{SNR}_W}{\partial\ln r} - \frac12\Bigl\langle\frac{q}{1+q}\Bigr\rangle\frac{\partial\langle\ln(d_\sigma/d_\mu)\rangle}{\partial\ln r}. \tag{17}$$
The $\approx$ holds $\langle q/(1+q)\rangle$ at its mean over the ranks and drops the condition $d_\mu \ll d_\sigma$ of (15). The first term is positive because the curvature flattens, and the second, the spread term, is negative because the noise spreads over more units. On Llama:

| term of (17) | value |
|---|---|
| $\partial\ln\mathrm{SNR}_W/\partial\ln r$ | $+0.15$ |
| $\langle q/(1+q)\rangle$, mean over r16–r256 | 0.78 |
| $\partial\langle\ln(d_\sigma/d_\mu)\rangle/\partial\ln r$ | $+0.81$ |
| spread term | $-0.32$, against $-0.31$ for $\omega$ measured |
| sum | $-0.17$, against $-0.152$ for $m/N$ measured |

*Bound.* A priori the first term lies between 0 and $|E(256)|/\ln 16$ (§9), and the spread term between $-\tfrac12\langle q/(1+q)\rangle\langle D/(r+D)\rangle$ and 0, where the second factor bounds the exponent of $d_\sigma$. With $\nu = 1$ from (3) and $\kappa$ a property of the task, the exponent of $S^*$ is at most $\tfrac12\langle q/(1+q)\rangle\langle D/(r+D)\rangle/(1+\kappa) \approx 0.09$ in magnitude at $\kappa = 2$, against 0.05 measured. Both factors are task quantities measured from gradients at one rank, $D$ from the noise covariance and $q$ from the units carrying the mean.

## 12. Choice of norm for $S$, and the critical batch

(1)–(5) hold for $S$ measured in any norm, so the exponent of $S^*$ in another norm differs from the Frobenius one by a change of units. For a Schatten-$p$ norm and a step with $r_{\rm eff}$ equal singular values, $\|\Delta w\|_p = r_{\rm eff}^{1/p-1/2}\,\|\Delta w\|_F$, so
$$\frac{\partial\ln S^*_p}{\partial\ln r} = \frac{\partial\ln S^*_F}{\partial\ln r} + \Bigl(\frac1p-\frac12\Bigr)\frac{\partial\ln r_{\rm eff}}{\partial\ln r}. \tag{16}$$
- *Measured $r_{\rm eff}$*, the median over matrices of the merged step's stable rank $\|\Delta w\|_F^2/\|\Delta w\|_2^2$ (trainer diagnostic `--merged_step_spectrum`, Llama, steps 300–1300):

| optimizer | r16 | r64 | r256 | rank exponent |
|---|---|---|---|---|
| PoLoRA, $S = 0.036$ | 17.3 | 46.4 | 130 | $0.73$ |
| DiMuon, lr $3\times10^{-3}$ (500 steps) | 12.2 | 46.3 | 138 | $0.88$ |
| DiMuon with whitening, same $S$ (500 steps) | 15.0 | 53.6 | 148 | $0.82$ |

  With PoLoRA's exponent, (16) gives $S^*$ exponents of $+0.31$ in the nuclear norm and $-0.42$ in the spectral norm, against $-0.05$ in the Frobenius norm, and zero near $p \approx 1.75$. Within the precision of the $S^*$ grid the data do not single out $p = 2$.
- *Why $r_{\rm eff} < r$.* The merged step $B\,dA + dB\,A$ inherits the spectra of $B$ and $A$. The columns of $B$ are nearly orthogonal in pairs (root-mean-square cosine 0.04–0.07, against 0.022 for random directions), but many small same-signed cosines add up, so the largest eigenvalue of the column-cosine matrix grows as about $1 + 0.008\,r$ (1.5, 1.9, 3.1 at r16, r64, r256) and the stable rank of $B$ is $r$ divided by it. In addition, with $w$ the share of $\|\Delta w\|_F^2$ in the $dB\,A$ term and $s_1, s_2$ the stable ranks of the two terms, $r_{\rm eff} \approx 1/\max\bigl((1-w)/s_1,\ w/s_2\bigr)$ when the terms occupy different directions. PoLoRA's $w$ grows from 0.63 at r16 to 0.96 at r256, which removes about 0.15 from the exponent, while DiMuon's stays at 0.77–0.84.
- If $r_{\rm eff} \propto r$, as for an optimizer that spreads the merged step evenly over the LoRA tangent space (Iso-LoRA, Zhu et al., arXiv 2609.12123), (16) makes the Frobenius norm the only Schatten norm in which a rank-free $S^*$ stays rank-free, and a rank-free Frobenius step means a per-direction step falling as $r^{-1/2}$.

**Critical batch size** (DiMuon, branched training from step 1000 at batch $16k$ sequences for 6400 sequences, the learning rate tuned in every branch over base $\times\,k^{p}$, $p \in \{-0.5,\dots,1\}$, with $\Delta$ the best eval loss minus that at $k = 1$):

| batch (sequences) | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| r16 $\Delta$ | 0 | +0.0043* | +0.0007* | +0.0021 | +0.0074 |
| r256 $\Delta$ | 0 | $-0.0000$* | +0.0002 | +0.0016 | +0.0059 |
| r256 $\Delta$, DiMuon with whitening | 0 | +0.0002 | +0.0006 | +0.0012 | +0.0034 |

(* best learning rate at the edge of the grid.)

DiMuon with whitening multiplies each factor's DiMuon direction by the inverse square root of the other factor's Gram matrix, computed by a two-step Newton–Schulz iteration, and scales the two terms of the merged step to equal norm. With the learning rate bracketed it reaches a best eval loss of 0.4317 at $k = 1$ against 0.4383 for DiMuon, and it loses less at large batches, so its critical batch is above 256 sequences, although its $r_{\rm eff}$ is only 7% above that of DiMuon at r256. These are short runs (1000 steps plus a 400-step branch) at a constant learning rate.

The critical batch of plain DiMuon is about 128 sequences at both ranks, within 0.005 up to 128 and above it at 256, although the stable rank $r_{\rm eff}$ of the merged step differs tenfold (14 against 139). The best learning rate grows as about $k^{0.5}$ at r16 and $k^{0.25}$ at r256, one grid step apart at $k = 16$. An earlier run at one untuned learning rate for both ranks showed a smaller critical batch at r256, an artefact of r256's learning rate sitting above its optimum.

# Part III. Open gaps

In the order they would change the conclusion:
1. **Why the curvature trace falls with rank.** The noise energy is the Gauss–Newton curvature trace (§9), which falls as $r^{-0.07}$ to $r^{-0.11}$ at the end of training. Fine-tuning lowers it by $e^{-0.15}$ to $e^{-0.64}$, rank controls most of that change, and spreading a fixed-size adapter over more directions does not reproduce it. How the curvature term changes with training length is tested by runs to 1000 and 4000 steps. $S^*$ is rank-invariant on Llama at 9000 steps, so the balance in (17) cannot drift much between 2000 and 9000 steps.
2. **The spread of the noise over units** follows $d_\sigma \approx rD/(r+D)$ within 20–25% on the matrices that carry the mean, with $D$ = 190–650 measured (§11). Why $D$ takes these values is not derived.
3. **The level of (14)** is 1.5 times the measured $\omega$, while (15), which needs only the exponent, holds for the exact polar map (§11).
4. **$S$-dependence of $m/N$ from gradients.** The Qwen correction to fixed $S$ assumes $m/N \propto S^{-(\kappa+\nu)}$. The Llama run at $S = 0.051$ is paused with its gradient groups saved.
5. **Scope.** Qwen at a shared $S$ enters only through the drift correction, and AdamW not at all.

## Appendix A. The floor, equation (3)

Symbols used only here: $J = \partial u/\partial g$, the response of the step to the current minibatch gradient with optimizer state fixed, and $\Sigma$, the stationary covariance of $\delta_t$. Then $u - \mathbb E u = J\xi$ and $N = \operatorname{tr}(JC)$.

Assumptions:
- (A1) linear response, $u_t = \bar u(\bar w_t) + J\,(g_t - \bar g(\bar w_t))$ with $J$ fixed over the window;
- (A2) quadratic loss around the mean path, with the same Hessian for the eval and the training loss;
- (A3) small step, $S\|JH\| \ll 1$;
- (A4) $J$ symmetric;
- (A5) $\xi_t$ independent of $\delta_t$ and of earlier noise, which momentum violates;
- (A6) every direction has reached its stationary fluctuation.

$$
\begin{aligned}
\delta_{t+1} &= \delta_t - S J\,(H\delta_t + \xi_t) && \text{A1, A2}\\
\Sigma &= (I - SJH)\,\Sigma\,(I - SJH)^\top + S^2 J C J && \text{A5, A6}\\
JH\Sigma + \Sigma HJ &= S\,JCJ && \text{drop } S^2 JH\Sigma HJ \text{ (A3), } J^\top = J \text{ (A4)}\\
2\operatorname{tr}(H\Sigma) &= S\operatorname{tr}(JC) && \text{multiply by } J^{+} \text{ on the left, take the trace}\\
F = \tfrac12\operatorname{tr}(H\Sigma) &= \tfrac S4\operatorname{tr}(JC) = \tfrac S4\,N && \text{A2, } \delta \text{ of mean zero}
\end{aligned}
$$

A polar step does not change when its input is rescaled, so its Jacobian is singular and $J^{+}$ is the pseudo-inverse. The step is valid because $\Sigma$ lies in the range of $J$.

On Qwen, A1 is strained because the step's noise is about as large as its mean, A3 holds only marginally ($S$ times the largest curvature seen by the step is 0.1–0.6), and A6 may fail for the half of the noise energy at curvatures below one hundredth of the largest.

## Appendix B. The mean path, equation (4)

Assumptions:
- (B1) the mean step $\bar u(w)$ at given weights does not depend on $S$;
- (B2) small steps, so the mean path follows the flow $d\bar w/d\tau = -\bar u(\bar w)$ in $\tau = S\,t$;
- (B3) the gradient of the eval loss on the mean path equals $\bar g$;
- (B4) $S$ is constant over the run.

By (B1), (B2) and (B4), $\bar{\mathcal L}(S, T) = \ell(S\,T)$ for some function $\ell$. Along the flow $\ell'(\tau) = -\langle \bar g, \bar u\rangle = -m$ by (B3), so
$$-\frac{\partial\bar{\mathcal L}}{\partial\ln S} = -S\,T\,\ell'(S\,T) = S\,T\,m.$$

B1 holds for a normalised step once the optimizer state has adapted to the weights. The state lags by about $1/(1-\beta_1)$ steps, which makes $\bar u$ depend on $S$ at first order. B4 fails in the Qwen runs, which hold the learning rate fixed.

## Appendix C. Normalised SGD on the factors

For matrix $i$, plain SGD on the factors moves the merged weight along
$$\Phi_i(g) = B_iB_i^\top g_i + g_i A_i^\top A_i, \qquad \langle g_i, \Phi_i(g)\rangle = \|x_i\|^2. \tag{C1}$$
Normalised SGD divides by one norm over all matrices, $Z = \bigl(\sum_i \|\Phi_i(g)\|^2\bigr)^{1/2}$, or by one per matrix, $Z_i = \|\Phi_i(g)\|$.

- *Assumption (C2), concentrated norm.* $Z$ is the same value $Z_0$ for every minibatch. *Test:* T6, spread 5–7%.
- *Consequence of (C1), (C2).* $u = \Phi(g)/Z_0$ is linear in $g$, so with (0)
$$m = \frac{\|\bar x\|^2}{Z_0}, \qquad N = \frac{\mathbb E\|\zeta\|^2}{Z_0}, \qquad \omega = 1. \tag{C3}$$
  *Test:* T6, $\omega = 0.996$ to $0.998$.
- *Assumption (C2′).* Each $Z_i$ is the same for every minibatch. *Test:* T6, spread 6–8% per matrix.
- *Consequence of (C1), (C2′).* The step is linear with gain $1/Z_i$ on matrix $i$, so
$$\omega = \frac{\sum_i \|\bar x_i\|^2/Z_i \,\big/ \sum_i \|\bar x_i\|^2}{\sum_i \mathbb E\|\zeta_i\|^2/Z_i \,\big/ \sum_i \mathbb E\|\zeta_i\|^2}. \tag{C4}$$
  Since $Z_i^2 = \|\Phi_i(\bar g)\|^2 + \mathbb E\|\Phi_i(\xi)\|^2$, matrices carrying more of the mean have larger $Z_i$, and $\omega < 1$ when the mean occupies fewer matrices than the noise. *Test:* T6, $\omega$ from 0.92 to 0.80.

## Appendix D. Selectivity for step maps that are odd at fixed state

Symbols used only here: $Q = \mathbb E[\zeta\zeta^\top]$; $K$, the Jacobian of the step map averaged over the noise (D.1); and the gain along a direction $v$,
$$\gamma(v) = \frac{\langle v, K v\rangle}{\|v\|^2}.$$

**D.1 $\omega$ as a ratio of gains.** PoLoRA applies its step map $F$ to the Nesterov input
$$z = \beta_1^2 h + c\, x, \qquad c = (1-\beta_1)(1+\beta_1),$$
so $u = F(z)$. Unrolling the buffer, $z$ weights the gradient $k \ge 1$ steps back by $\beta_1^2(1-\beta_1)\beta_1^{k-1}$ and the current one by $c$. The weights sum to 1, so along the trajectory $z = \bar x + \eta$ with noise covariance $s\,Q$, where
$$s = c^2 + \frac{\beta_1^4(1-\beta_1)}{1+\beta_1} \approx 0.071 \quad (\beta_1 = 0.9), \qquad \mathrm{SNR}_z = \frac{\|\bar x\|^2}{\mathbb E\|\eta\|^2} = \frac{\mathrm{SNR}_f}{s}.$$
Let $K = \mathbb E[\partial F/\partial z]$ over $\eta$.

- *Assumption (D1), odd step map.* $F(-z) = -F(z)$ at fixed preconditioner state. True by construction for normalised SGD, sign steps, polar steps, and Adam with its second moment fixed.
- *Exact under (D1).* $\mathbb E F(\eta) = 0$, so
$$\mathbb E F(\bar x + \eta) = \widetilde K \bar x, \qquad \widetilde K = \int_0^1 \mathbb E\bigl[\partial F(t\bar x + \eta)\bigr]\,dt. \tag{10}$$
- *Assumption (D2), Stein's identity for the current noise.* $\zeta$ enters $z$ with weight $c$, so
$$N = \mathbb E\langle \zeta, F(z)\rangle = c\,\operatorname{tr}(QK). \tag{11}$$
  Gaussian $\zeta$ is sufficient. *Test:* T2, passes at every rank. T3 is weak evidence for Gaussianity, since most one-dimensional projections of a high-dimensional distribution whose norm concentrates are close to Gaussian (Diaconis–Freedman).
- *Assumption (D3), weak mean in the step input.* $\mathrm{SNR}_z \ll 1$, so $\widetilde K \approx K$. *Test:* $\mathrm{SNR}_z$ is about 0.04 at the averaged weights and 0.4 at the iterate.
- *Consequence of (D1)–(D3).* From (6), (10) and (11),
$$\omega = \frac{1}{c}\,\frac{\gamma(\bar x)}{\operatorname{tr}(QK)/\operatorname{tr}Q}. \tag{12}$$
- *Test of (12).* $m$ must average over the past minibatches in the buffer as well as the current one. A probe that holds $h$ fixed averages only the current one, so each probe draw replaces the buffer by $h_d = \bar x + \sqrt{(1-\beta_1)/(1+\beta_1)}\,\zeta_e$ with an independent draw $\zeta_e$. Result in §10.

**D.2 Gains for a step that normalises unit by unit.** Fix an orthonormal basis $\{e_j\}_{j=1}^n$ of the input space, the **units** of the step (coordinates for Adam, singular directions for a polar step), with $n \propto r$. In unit $j$ let
$$\mu_j = \langle e_j, \bar x\rangle, \qquad \sigma_j^2 = \mathbb E\langle e_j, \eta\rangle^2.$$
- *Assumption (D4), diagonal normalisation.* $K$ is diagonal in the units with $K_{jj} = (\mu_j^2 + \sigma_j^2)^{-1/2}$. Exact for Adam when its second moment equals $\mathbb E z_j^2$. For a polar step it drops the coupling between singular directions. *Test:* untested.
- *Exact under (D4).*
$$\gamma(\bar x) = \frac{\sum_j K_{jj}\,\mu_j^2}{\sum_j \mu_j^2}, \qquad \frac{\operatorname{tr}(QK)}{\operatorname{tr}Q} = \frac{\sum_j \sigma_j^2\,K_{jj}}{\sum_j \sigma_j^2}. \tag{13}$$
- *Definitions.* The numbers of units occupied by the mean and by the noise,
$$d_\mu = \frac{\bigl(\sum_j \mu_j^2\bigr)^2}{\sum_j \mu_j^4}, \qquad d_\sigma = \frac{\bigl(\sum_j \sigma_j^2\bigr)^2}{\sum_j \sigma_j^4}.$$
- *Assumption (D5), shape invariance.* The sorted profiles $\mu_j^2/\sum\mu^2$ against $j/d_\mu$ and $\sigma_j^2/\sum\sigma^2$ against $j/d_\sigma$ are the same at every rank, and the mean's units lie among the noise's. *Test:* T7, holds to about 10%.
- *Consequence of (D4), (D5).* For the two-level profile, with $q = (d_\sigma/d_\mu)\,\mathrm{SNR}_z$ the per-unit ratio of the mean's units,
$$G = \frac{\gamma(\bar x)}{\operatorname{tr}(QK)/\operatorname{tr}Q} = \frac{(1+q)^{-1/2}}{\frac{d_\mu}{d_\sigma}(1+q)^{-1/2} + 1 - \frac{d_\mu}{d_\sigma}}, \qquad \omega = G/c, \tag{14}$$
  applied per factor block and pooled with the weights of (13). Since $\mathrm{SNR}_z$ is rank-free, $G$ depends on $r$ only through $d_\mu/d_\sigma$, and $G \approx q^{-1/2}$ when $d_\mu \ll d_\sigma$ and $q \gg 1$.

**D.3 Test of (14)** (iterate, $d_\mu$, $d_\sigma$ and $\mathrm{SNR}_z$ per block from the T1 spectra):

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| $G$ from (14) | 0.51 | 0.39 | 0.35 | 0.36 | 0.39 |
| $G$ measured, T2 | 0.43 | 0.33 | 0.29 | 0.28 | 0.21 |

The rank exponents over r16–r128 are −0.17 from (14) and −0.21 measured. At r256, where the key and value projections are narrower than $r$, (14) fails. $d_\mu$ stays near 1 on the $B^\top g$ side while $d_\sigma$ grows.

## Sources

| item | data | how to reproduce |
|---|---|---|
| Fit of (1), $S^*$ exponents (§7) | Llama: `results/frob_ema/`, `results/frob_ema_l40s/`, grid `sstar_collapse.load_grid()`. Qwen: `results/real_river/central_flow_arms.json` | `python scripts/analysis/sstar_powerlaw_fit.py` |
| Qwen measured $S^*$ | `logs/e9*_drained_adapters_qwen05*` | `docs/notes/shared_step_size_central_flow.md` §6.1 |
| Floor and $N$ (§7) | `results/step_response/resp_r*.json`, `results/tangent_noise/r*_hi.json` | `python scripts/analysis/step_response_exponents.py` |
| Mean path without the fit (§7) | `results/real_river/river_valley_5rank.json` | `scripts/analysis/real_river_valley.py --spec` |
| Selectivity against random factors (§8) | `results/projected_snr/profile_own_r*.json` | `scripts/analysis/projected_snr.py --profile r<rank> --random_twins` |
| Qwen (F1)–(F3), T1–T7 (§8, §10), notebook Figures 6, 8 | `results/assumption_tests/r{r}_{iterate256,ema2048}.json`, `per_matrix` | `lora_playground/assumption_probe.py`, `lora_playground/assumption_ema.py`; `python scripts/analysis/assumption_summary.py results/assumption_tests` |
| $\omega$ with the buffer resampled (§10, §11), notebook Figure 7 | `results/assumption_tests/r{r}_{ema2048,iterate}_synbuf.json` | `assumption_ema.py` mode `synbuf` |
| Llama $\omega$, $m/N$ (§11) | `results/assumption_tests/llama_S0.036/r{r}_ema_synbuf.json` | `scripts/diag/llama_omega_worker.sh <r> post` |
| Llama matched-loss pairs (§9) | `results/assumption_tests/llama_S0.036/r{128,256}_step1000_ema1024.json` | `scripts/diag/llama_matched_loss_worker.sh <r>` |
| Spectrum of $\bar g_i$ (§8) | `results/assumption_tests/llama_S0.036/gbar_spectrum_r{r}.json` | `scripts/analysis/gbar_spectrum.py` |
| Noise dimension $D$ (§11) | `results/assumption_tests/llama_S0.036/noise_dim_r{16,256}.json` | `scripts/analysis/noise_dim.py` |
| Merged-step $r_{\rm eff}$ (§12) | PoLoRA `results/assumption_tests/llama_S0.036/step_srank_r{16,64,256}.log`; DiMuon `results/assumption_tests/dimuon_srank/r{16,64,256}.log` (events `merged_spectrum`, `merged_step`) | `train_lora.py --merged_step_spectrum` |
| Noise factors (8a) (§9) | `results/assumption_tests/llama_S0.036/noise_factors.json` | `scripts/analysis/noise_factors.py` |
| (15) on the exact polar map (§11) | `results/assumption_tests/polar_gain.log` | `scripts/analysis/polar_gain.py` |
| Critical batch size (§12) | `results/cbs2_dimuon/br_r{16,256}_lr*_k*_m*.log`, bases `base_r{16,256}_lr*.log` | `~/.tmp_scripts/cbs2_worker.sh` (branched training) |
| Per-token logit error (§9) | `results/assumption_tests/llama_S0.036/token_error.json` | `scripts/analysis/token_error.py` |
| Per-token gain split and loss churn (§9) | `results/assumption_tests/llama_S0.036/gain_split.json` (from `noise_tokens.npz`) | `scripts/analysis/noise_factors.py --per_token_out`, `scripts/analysis/gain_split.py` |
| Swap of logit errors and networks (§9) | `results/assumption_tests/llama_S0.036/gain_swap.json`, `gain_swap_base.json` | `scripts/analysis/gain_swap.py [--with_base]` |
| Noise as Fisher, curvature change $E(r)$, truncations (§9) | `results/assumption_tests/llama_S0.036/fisher_check{,_base,_trunc}.json` | `scripts/analysis/fisher_check.py`, `scripts/analysis/truncate_adapter.py` |
| Whitened DiMuon $r_{\rm eff}$ and critical batch (§12) | `results/assumption_tests/dimuon_white_srank/r{16,64,256}.log`, `results/cbsw_dimuon_white/br_r256_*.log` | `lora_playground/dimuon_white.py`, `~/.tmp_scripts/cbsw_worker.sh` |
| Unit counts and (14) (§11) | Llama `results/assumption_tests/llama_S0.036/unit_counts_r{r}.json`; Qwen from `r{r}_ema2048.json` (`per_matrix` `A`, `B`) | `scripts/analysis/unit_counts.py` |
| Llama at shared $S$ (§8, §11) | `results/assumption_tests/llama_S0.036/r{r}_ema1024.json` | `scripts/analysis/mean_path_snr.py`; checks and admissible exponents `scripts/analysis/snr_consistency.py` |

Limits: one seed per rank, three step sizes per rank in the fits of (1), and a Llama split into $F$ and $\bar{\mathcal L}$ that moves with the averaging coefficient (floors 3–19% larger at 0.995).
