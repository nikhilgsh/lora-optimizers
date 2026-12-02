# Rank dependence of the best merged step size

## 1. Question and summary

With PoLoRA on OpenMathInstruct-2, the merged step size $S^*$ that minimises the eval loss after a fixed number of steps falls only a little from r16 to r256:

| model | fall of $S^*$ | rank exponent of $S^*$ |
|---|---|---|
| Llama-3.2-1B | 13% | −0.051 |
| Qwen2.5-0.5B | 21% | −0.085 |

The question is why these exponents are small.

**Argument.** The loss splits into a mean-path part and a floor, each a power law in $S$ and $r$ (§2). The optimum then gives
$$S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)},$$
where $\beta-\alpha$ is the rank exponent of a gradient–step ratio $m/N$ at fixed $S$ (§3–§5) and $\kappa+\nu \approx 2$ to $3$. The ratio factors as $m/N = \mathrm{SNR}_W \cdot (\mathrm{SNR}_f/\mathrm{SNR}_W)\cdot\omega$, a gradient signal-to-noise ratio, a factor-uptake ratio and an optimizer selectivity (§6).

The explanation is mechanistic if the rank exponents of these three factors, measured from gradients, add up to $\beta-\alpha$ measured from the loss.

**Status.**

| | Qwen, each rank at its own learning rate | Llama, one $S$ shared by all ranks |
|---|---|---|
| rank exponent of $\mathrm{SNR}_W$ | $+0.02$ | $+0.15$ |
| rank exponent of $\mathrm{SNR}_f/\mathrm{SNR}_W$ | $-0.03$ | $\approx 0$ |
| rank exponent of $\omega$ | $-0.11$ | $-0.31$ |
| rank exponent of $m/N$ at fixed $S$ | $-0.19$ | $-0.15$ |
| $\beta-\alpha$ from the measured $S^*$ | $-0.18$ | $-0.15$ |

The gradient side gives the exponent of $S^*$:

| exponent of $S^*$ | Qwen | Llama |
|---|---|---|
| from the gradient side, (5), $m/N$ at a shared $S$ | $-0.02$ (§11) | $-0.052$ |
| from the gradient side, with the measured rank dependence of the constant of (3), of $\nu$ and (Qwen) of $\lambda$ | $-0.09$ to $-0.12$ (§11) | $-0.042$ |
| measured | $-0.07$ to $-0.12$ (§11) | $-0.051$ |

On Llama (5) matches the measurement only because two of its assumptions fail in opposite directions (§7):
- the drained floor divided by $\tfrac S4 N$, the constant of (3), falls as $r^{-0.12}$.
- the power $\nu$ of the floor in $S$ rises as $r^{+0.08}$, while (1) takes it rank-free.

The optimum condition depends on the floor only through $\nu F$, so the two errors nearly cancel. With both measured and $\lambda$ of (4) rank-free, the gradient side gives the exponent in the second row, which differs from the measured one by less than the 0.02 the $S^*$ grid resolves (§6).

On Qwen (5) fails for a different reason: $m/N$, the constant of (3) and $\nu$ are nearly rank-free at a shared $S$, but $\lambda$ of (4) falls as $r^{-0.2}$ (§11). The loss-only form of the optimum condition states both cases without gradients. With $G(S) := -\partial\bar{\mathcal L}/\partial\ln S$, the optimum is where $G = \nu F$, so
$$r[S^*] \approx \frac{r\big[G/(\nu F)\big]_{\text{shared } S}}{\kappa+\nu}.$$
- Qwen: $G$ is rank-free ($r^{+0.02}$) while $F$ grows as $r^{+0.22}$, so $r[G/(\nu F)] = -0.24$ and $r[S^*] \approx -0.12$.
- Llama: $G$ grows as $r^{+0.09}$ (§7, $-\partial\bar{\mathcal L}/\partial\ln S$ 0.0084 and 0.0107) and $F$ as $r^{+0.13}$, so the two nearly cancel.
- $S^*$ is shared when the mean-path gain per e-fold of $S$ and the floor grow with rank at the same rate. The gradient chain $G/(\nu F) = 4\lambda\,(m/N)/(\nu c S)$ is one factorization of it.

On Llama $\omega$ falls about twice as fast as $\mathrm{SNR}_W$ rises. (14) predicts the rank exponent of $\omega$ on both models from measured unit counts (§11).

**Why the exponents are small.** Measured in the merged weights, rank barely changes the gradient the optimizer sees, and the one place rank enters is damped twice.
- *The exponent of $S^*$ is that of $m/N$ divided by $\kappa+\nu \approx 3$* (5). The loss rises steeply in $S$ on both sides of the optimum, so a change in $m/N$ moves $S^*$ by about a third of it.
- *The gradient in the merged weights is nearly rank-free* (§8, §9), so $\mathrm{SNR}_W$ rises with rank only as $r^{+0.1}$ to $r^{+0.15}$.
  - The mean gradient has its energy in a few directions that are the same at every rank.
  - The noise equals the Gauss–Newton curvature trace, which falls with rank only as $r^{-0.07}$ to $r^{-0.11}$. The fall is one factor for all matrices, set at the output of the network by the predictive uncertainty and the energy of the residual stream entering the final RMSNorm (§9).
- *Rank enters through the units the factors provide* (§11). The mean fills a few of the $r$ units and the noise fills about $rD/(r+D)$, with $D$ the participation ratio of the noise. A step that normalizes each unit therefore gives the mean a smaller share of the step at higher rank, and $\omega$ falls.
- *The normalization damps that effect.* A unit's gain is $(1+q)^{-1/2}$, so the step's progress along a strong mean grows as the square root of its energy, and only part of any change in signal-to-noise reaches $m/N$.

The spread term, bounded by quantities measured at one rank, and the signal-to-noise term at its measured value confine the exponent of $S^*$ to a narrow range (§11):

| exponent of $S^*$ | value |
|---|---|
| lower bound, spread term at its measured maximum | $-0.09$ |
| upper end: signal-to-noise term at its measured $+0.15$, spread term at 0, divided by $\kappa+\nu = 2.92$ | $+0.05$ |
| measured | $-0.05$ |

The exponent drifts toward zero with training length, because the mean grows faster at high rank and the normalized step passes only about a fifth of that growth to $m/N$ (§9).

# Part I. Derivation

## 2. Setup

**Symbols.**
- Each adapted matrix is $W_0 + BA$ with $B \in \mathbb R^{d_{\rm out}\times r}$, $A \in \mathbb R^{r\times d_{\rm in}}$, and $r$ the LoRA rank.
- $\Delta w$ is the change of the merged weights in one step, $B\,dA + dB\,A$ per matrix to first order. The step size $S$ is the median over matrices of $\|\Delta w\|_F$, and $d = -\Delta w/S$ with mean $\bar d = \mathbb E d$.
- $g$ is the minibatch gradient with respect to the merged weights, with mean $\bar g$, noise $\xi = g - \bar g$ and covariance $C = \mathbb E[\xi\xi^\top]$. $\mathbb E$ is over minibatches at fixed weights and optimizer state.
- The factor gradient is the gradient with respect to $(A, B)$,
$$x = \bigl(B^\top g,\ g A^\top\bigr), \qquad \bar x = \bigl(B^\top \bar g,\ \bar g A^\top\bigr), \qquad \zeta = x - \bar x.$$
  Norms are summed over both factors and all matrices.
- $T$ is the number of steps, $\mathcal L(S, r)$ the eval loss after $T$ steps at constant $S$, and $S^*(r) = \arg\min_S\mathcal L$.
- "$X \propto r^{e}$" means $e = \partial\ln X/\partial\ln r$ at fixed $S$, the **rank exponent** of $X$.

**Two cross terms** carry the argument:
$$m = \langle \bar g,\ \bar d\rangle, \qquad N = \mathbb E\langle \xi,\ d - \bar d\rangle, \qquad \mathbb E\langle g, d\rangle = m + N. \tag{0}$$
$m$ is the first-order loss decrease per unit $S$ of the mean step on the mean gradient. $N$ is the extra decrease the step appears to make on its own minibatch, because $d$ follows part of that minibatch's noise. Both can be taken in merged weights or in factor space, since $\langle g,\ B\,dA + dB\,A\rangle = \langle B^\top g, dA\rangle + \langle g A^\top, dB\rangle$.

**Mean path and weight sets.** Noisy steps make the weights $w_t$ (the **iterate**) fluctuate by $\delta_t$ around a smooth **mean path** $\bar w_t$. In Part I every gradient statistic is taken on the mean path.

At the iterate the mean gradient is $\bar g(\bar w_t) + H\delta_t$ to first order, with $H$ the Hessian, and the **pull back** $H\delta_t$ can exceed $\bar g(\bar w_t)$. The noise covariance changes only at first order in $\delta_t$.

Part II measures at the iterate and at two stand-ins for the mean path:
- the **averaged weights**, an exponential average of the iterate with coefficient 0.99;
- the **drained weights**, the iterate after continuing at one tenth of the learning rate.

**Two parts of the loss.** Let $\bar{\mathcal L}$ be the eval loss on the mean path and $F = \mathcal L - \bar{\mathcal L}$ the **floor**. We model
$$\bar{\mathcal L} - \mathcal L_0(r) \propto r^{\beta} S^{-\kappa}, \qquad F \propto r^{\alpha} S^{\nu}, \tag{1}$$
with $\mathcal L_0(r)$ independent of $S$ and $\kappa, \nu > 0$ the same at every rank. Setting $\partial\mathcal L/\partial S = 0$ gives
$$S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}. \tag{2}$$

## 3. The floor: $N \propto r^{\alpha}$

Under linear response, a quadratic loss and small steps without momentum (Appendix A),
$$F = \frac S4\, N. \tag{3}$$
The curvature cancels, so $N \propto r^{\alpha}$. Momentum changes (3) by a factor that is the same at every rank. On Qwen the measured factor is rank-free, while on Llama it falls with rank (§7).

## 4. The mean path: $m \propto r^{\beta}$

If every rank follows the same mean-path loss curve at a speed that depends on rank (B1′, Appendix B),
$$-\frac{\partial\bar{\mathcal L}}{\partial \ln S} = \lambda(S, T)\; m, \tag{4}$$
with $m$ at the end of the mean path and $\lambda$ the same at every rank. By (1) the left side is proportional to $r^\beta S^{-\kappa}$, so $m \propto r^{\beta}$.

## 5. Rank exponent of $S^*$

By (2), (3) and (4),
$$\frac mN \propto r^{\beta-\alpha}\,\frac{S^{1-\kappa-\nu}}{\lambda(S, T)}, \qquad S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}. \tag{5}$$
$S^*$ is rank-free exactly when $m/N$ is rank-free at fixed $S$. Two consequences fix how $m/N$ must be measured.
- At each rank's own $S^*$ the optimum condition, with (3) and (4), fixes $m/N$ to the same value at every rank. The rank exponent therefore needs $m/N$ at one $S$ shared by all ranks, or a correction by the $S$-dependence in (5) for measurements at different $S$. That correction is $S^{-(\kappa+\nu)}$ when $\lambda \propto S$, which fails on Llama: there $m/N$ is nearly flat in $S$ (§11).
- $m$ is taken on the mean path. At the iterate the pull back enters $\bar g$, so $\langle \bar g, \bar d\rangle$ measured there is not the $m$ of (4).

## 6. What $m/N$ depends on

**Factor signal-to-noise ratio and selectivity.**
$$\mathrm{SNR}_f = \frac{\|\bar x\|^2}{\mathbb E\|\zeta\|^2}, \qquad \frac mN = \mathrm{SNR}_f \cdot \omega. \tag{6}$$
$\mathrm{SNR}_f$ depends only on the gradient and the factors. The **selectivity** $\omega$ is the step's response to the mean factor gradient per unit of its energy, divided by its response to the noise per unit of noise energy, so it depends on the optimizer.

**From factor space to weight space.** For matrix $i$ let $b_{ik}$ and $a_{ik}$ be the $k$-th column of $B_i$ and row of $A_i$.
- *Exact.* Each factor direction contributes one term to each energy,
$$\|\bar x_i\|^2 = \sum_{k=1}^{r} \bigl(b_{ik}^\top \bar g_i\bar g_i^\top b_{ik} + a_{ik}^\top \bar g_i^\top\bar g_i\, a_{ik}\bigr), \qquad \mathbb E\|\zeta_i\|^2 = \sum_{k=1}^{r} \bigl(b_{ik}^\top \mathbb E[\xi_i\xi_i^\top]\, b_{ik} + a_{ik}^\top \mathbb E[\xi_i^\top\xi_i]\, a_{ik}\bigr). \tag{7}$$
- *Definitions.* The factor weight, the weight-space signal-to-noise ratio and the noise share of matrix $i$, and the pooled weight-space ratio:
$$\chi_i = \sum_{k=1}^{r}\Bigl(\frac{\|b_{ik}\|^2}{d_{\rm out}} + \frac{\|a_{ik}\|^2}{d_{\rm in}}\Bigr), \qquad \mathrm{SNR}_i = \frac{\|\bar g_i\|^2}{\mathbb E\|\xi_i\|^2}, \qquad \pi_i = \frac{\mathbb E\|\xi_i\|^2}{\sum_j \mathbb E\|\xi_j\|^2}, \qquad \mathrm{SNR}_W = \frac{\sum_i\|\bar g_i\|^2}{\sum_i\mathbb E\|\xi_i\|^2}. \tag{8}$$
- *Assumption (F1), random uptake.* The factors take up mean and noise as random directions with the same norms would, on average over each matrix. Then $\mathrm{SNR}_f = \widehat{\mathrm{SNR}}_f$ with
$$\widehat{\mathrm{SNR}}_f = \frac{\sum_i \chi_i \|\bar g_i\|^2}{\sum_i \chi_i\, \mathbb E\|\xi_i\|^2}. \tag{9}$$
  - *Sufficient:* the directions of $b_{ik}$ and $a_{ik}$ are uniformly random and independent of $\bar g_i$ and $\xi_i$, since each term of (7) then has expectation $\|b_{ik}\|^2/d_{\rm out}$ or $\|a_{ik}\|^2/d_{\rm in}$ times the trace of its matrix.
  - *Scatter.* For one realisation of the factors each term of (7) has relative spread about $\sqrt{2/d_{\rm eff}}$, where $d_{\rm eff}$ is the effective dimension of the matrix it samples. Averaging $r$ directions per matrix over the matrices gives a relative scatter of $\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f$ of about
$$\sqrt{\frac{2}{r\, d_{\rm eff}\, n_{\rm eff}}}, \qquad n_{\rm eff} = \frac{\bigl(\sum_i \chi_i\|\bar g_i\|^2\bigr)^2}{\sum_i \bigl(\chi_i\|\bar g_i\|^2\bigr)^2}, \tag{9b}$$
    where $n_{\rm eff}$ is the effective number of matrices carrying the mean. A deviation of $\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f$ from 1 fails (F1) only if it trends with $r$ or exceeds several times (9b).
- *Exact.* $\widehat{\mathrm{SNR}}_f$ re-weights the average $\mathrm{SNR}_W = \sum_i\pi_i\,\mathrm{SNR}_i$ by the factor weights,
$$\widehat{\mathrm{SNR}}_f = \mathrm{SNR}_W\,(1 + \rho), \qquad \rho = \frac{1}{\mathrm{SNR}_W}\sum_i \pi_i\Bigl(\frac{\chi_i}{\bar\chi} - 1\Bigr)\bigl(\mathrm{SNR}_i - \mathrm{SNR}_W\bigr), \qquad \bar\chi = \sum_i \pi_i \chi_i. \tag{9a}$$
- *Assumption (F2), factor weights unrelated to signal-to-noise ratio.* $\rho \approx 0$. The factor sizes are set by initialisation, matrix shape and the shared step size, none of which refers to $\mathrm{SNR}_i$.
- *Assumption (F3), mean-field convergence.* At the ranks used, $\|\bar g_i\|^2$ and $\mathbb E\|\xi_i\|^2$, and with them $\mathrm{SNR}_W$, are close to their limit as $r \to \infty$ at fixed $S$.
  - *Motivation.* With the matrix widths taken to infinity first, the adapter's output $BAa = \sum_{k=1}^r b_k(a_k^\top a)$ for an activation $a$ is a sum over $r$ components.

    Under a step rule that changes it by a rank-free amount per step, the Master Theorem of Tensor Programs (Yang, arXiv 2009.10685, Theorem 2.10) suggests that such sums and the trajectory they drive approach deterministic limits as $r$ grows. Whether PoLoRA's step fits a tensor program is not shown, so (F3) is an empirical assumption.
  - *Test.* The rank exponent of $\mathrm{SNR}_W$, and the correction at r16 in a fit of each statistic to
$$X(r) = X_\infty\,\bigl(1 + c\,r^{-a}\bigr). \tag{9c}$$
- *Result.* Under (F1)–(F3), $\mathrm{SNR}_f \approx \mathrm{SNR}_W$ near its large-rank limit, and the factor norms drop out.

**The test of the mechanism.** By (6) and (9a), exactly,
$$\frac mN = \mathrm{SNR}_W\cdot\frac{\mathrm{SNR}_f}{\mathrm{SNR}_W}\cdot\omega, \qquad \frac{\mathrm{SNR}_f}{\mathrm{SNR}_W} = \frac{\mathrm{SNR}_f}{\widehat{\mathrm{SNR}}_f}\,(1+\rho). \tag{6a}$$
By (5), $\beta-\alpha$ is the sum of the rank exponents of the three factors. (6a) is an identity, so it explains the rank dependence of $S^*$ only when the three exponents come from gradients and $\beta-\alpha$ independently from the loss (§11). (F1)–(F3) make the first two factors rank-free, which puts all of $\beta-\alpha$ into $\omega$.

**What sets $\omega$.**
- *Normalised SGD on the factors* (Appendix C). With one norm over all matrices, $\omega = 1$ (C3). With one norm per matrix, $\omega < 1$ when the mean occupies fewer matrices than the noise (C4).
- *Steps that normalise their input* (Appendix D). For a step map that is odd at fixed optimizer state, $\omega$ is $1/c$ times the gain along $\bar x$ divided by the noise-weighted average gain (12).

  For a step that divides each unit of its input (coordinates for Adam, singular directions for a polar step) by its root-mean-square size, that gain ratio is below 1 when the mean occupies fewer units than the noise, and depends on $r$ only through the ratio of those numbers of units (14).
- *Momentum.* PoLoRA steps on the Nesterov input $z = \beta_1^2 h + (1-\beta_1)(1+\beta_1)\,x$ built from the buffer $h$ (Appendix D.1). (0), (4) and (6) hold with this step, and (3) up to a rank-free factor.
- *Noise distribution.* Equations (0)–(6) assume nothing about it beyond (A5). Appendix D uses Stein's identity, which Gaussian noise implies but does not require. Minibatch gradient noise need not be Gaussian at 16 sequences per batch (Panigrahi et al., arXiv 1910.09626).

# Part II. Measurements

**Runs.** PoLoRA on OpenMathInstruct-2, one training seed per rank.
- *Qwen2.5-0.5B.*
  - 16 sequences of 2048 tokens per batch.
  - 2000 steps at a constant learning rate per rank, then a 500-step drain at one tenth of it.
  - The learning rate is fixed, so $S$ drifts across ranks.
  - Exponents are over r16–r128 unless stated, because the key and value projections are 128 wide.
- *Llama-3.2-1B.* Same batch, 2000 steps with $S$ held at a value shared by all ranks.

**How exponents are quoted.**
- The estimate is the Theil–Sen slope, the median of the slopes between pairs of ranks.
- It is **admissible** when it moves by at most 0.05 with one rank left out, with the most influential matrix removed at every rank, with least squares instead, or with the two end ranks only.
- An exponent that is not admissible is quoted as the interval these variants span.
- Divided by $\kappa+\nu$, 0.05 is 0.02 in the exponent of $S^*$, below what the $S^*$ grid resolves.
- Standard errors from the jackknife over minibatch draws contain draw noise only. The reduced $\chi^2$ of a rank fit measures the extra scatter from training runs differing between ranks.

## 7. The power law, the floor and the mean path

**Fit of (1)** to measured $F$ and $\bar{\mathcal L}$, with $\kappa$ and $\nu$ shared across ranks:

| model, ranks | $\alpha$ | $\beta$ | $\kappa$ | $\nu$ | $(\beta-\alpha)/(\kappa+\nu)$ | measured exponent of $S^*$ |
|---|---|---|---|---|---|---|
| Llama, r16–r256 | 0.12 | 0.07 | 2.06 | 0.86 | −0.016 | −0.051 |
| Qwen, r16–r128 | 0.18 | 0.12 | 1.17 | 0.98 | −0.032 | −0.085 (r16–r256) |

- The fit predicts $S^*$ within 7% at every Llama rank and within 3% at Qwen r16.
- Root-mean-square errors on Llama are 4.6% in $\ln F$ and $2\times10^{-4}$ in $\bar{\mathcal L}$.
- Its exponent of $S^*$ is smaller in magnitude than the measured one. The difference over r16–r256 is 13% of $S^*$, comparable to the per-rank error, so the fit does not resolve exponents of $S^*$ below about 0.03.
- $\beta$ trades off against the free offset $\mathcal L_0(r)$, and its uncertainty is comparable to $\beta - \alpha$.

Fitted per rank, $\kappa$ and $\nu$ range over:

| fitted per rank | Llama | Qwen |
|---|---|---|
| $\kappa$ | 1.3–2.6 | 1.0–1.6 |
| $\nu$ | 0.76–0.95 | 0.89–1.09 |

**Floor, test of (3)** (Qwen, floor at the drained weights, $N$ at the iterate). The floor divided by $\tfrac S4 N$ at each rank:

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| floor over $\tfrac S4 N$ | 1.32 | 1.17 | 1.23 | 1.21 | 1.16 |

$N \propto r^{0.23}$, against the fitted $\alpha = 0.18$.

**Floor, test of (3), Llama.** At the $S$ shared by all ranks, $F$ is the drop of the eval loss over a 500-step drain at $S/10$ that follows training, and $N$ is taken at the averaged weights:

| rank | 16 | 256 |
|---|---|---|
| drained floor $F$ | 0.0118 | 0.0168 |
| floor over $\tfrac S4 N$ | 2.04 | 1.48 |
| loss drop over drain steps 250–500, divided by the drop over steps 0–250 | 0.29 | 0.33 |
| averaged-weight floor over drained floor | 0.745 | 0.736 |

- The floor over $\tfrac S4 N$ falls as $r^{-0.12}$.
- It falls because $F \propto r^{+0.13}$ grows more slowly than $N \propto r^{+0.24}$.
- The drain has slowed about equally at both ranks, so an incomplete drain at high rank does not explain the fall. Extrapolating each drain geometrically to completion leaves the ratio of the two floors over $\tfrac S4 N$ at 0.75.
- At $S = 0.036$ the averaged-weight floor is a rank-free fraction of the drained floor. The power $\nu$ in $F \propto S^\nu$ is taken from the averaged-weight floors at the three grid step sizes:

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| $\nu$ | 0.76 | 0.78 | 0.87 | 0.95 | 0.95 |

These averaged-weight values rise as $r^{+0.09}$, against the rank-free $\nu$ of (1).

The fraction is not the same at every $S$. Drains at a second step size give:

| | r16 | r256 |
|---|---|---|
| drained floor at $S = 0.051$ | 0.0148 | 0.0222 |
| averaged-weight floor over drained floor at $S = 0.051$ | 0.785 | 0.765 |
| $\nu$ from the drained floors at $S = 0.036$ and $0.051$ | 0.64 | 0.80 |

- The averaged-weight floors overstate $\nu$ by 0.12 at r16 and 0.15 at r256.
- The drained $\nu$ rises as $r^{+0.08}$, close to the averaged-weight exponent.

**Mean path, test of (4), Llama.** At $S = 0.036$ the slope of the mean-path loss follows from the total loss $\mathcal L = \bar{\mathcal L} + F$ without averaged weights,
$$-\frac{\partial\bar{\mathcal L}}{\partial\ln S} = \nu F - \frac{\partial\mathcal L}{\partial\ln S},$$
with $\partial\mathcal L/\partial\ln S$ from the parabola in $\ln S$ fitted to each rank's total loss, and $F$ and the drained $\nu$ from the tables above. Dividing by $m$ gives $\lambda$ of (4):

| rank | 16 | 256 |
|---|---|---|
| $-\partial\bar{\mathcal L}/\partial\ln S$ | 0.0084 | 0.0107 |
| $\lambda$ | 0.80 | 0.78 |

$\lambda \propto r^{-0.01}$, so (4) holds on Llama.

**Mean path without the fit** (Qwen, drained weights). The change of the drained loss between two learning rates a factor 2 apart, per distance moved, gives an estimate of $\beta$:
- its rank exponent is 0.19 at first order and 0.25 at second order,
- it is close to the exponent of $N$, so $\beta \approx \alpha$.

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

- The uptake of matrix $i$ is $\|\bar x_i\|^2/(\chi_i\|\bar g_i\|^2)$. Its spread falls as $r^{-0.48}$ (noise uptake $r^{-0.60}$), as (9b) predicts.
- The trained factors take up less mean and less noise than random directions, by matching factors that cancel in (9).
  - The median uptake of the mean is 0.56–0.87.
  - The median uptake of the noise is 0.65–0.90.
- Per module type, $\|\bar g_i\|^2$ and $\mathbb E\|\xi_i\|^2$ have rank exponents between −0.05 and +0.02.
- Selectivity against random factors of the same norms, $\mathrm{SNR}_f$ (trained) over $\mathrm{SNR}_f$ (random), is measured at step 2000.
  - Its value is 0.97–1.07.

**Qwen, averaged weights** (2048 draws):

| rank | 16 | 32 | 64 | 128 | 256 | correction at r16 in (9c) |
|---|---|---|---|---|---|---|
| $\sum_i\|\bar g_i\|^2$ | 6.07e-3 | 6.28e-3 | 6.27e-3 | 6.03e-3 | 6.40e-3 | −3% |
| $\sum_i\mathbb E\|\xi_i\|^2$ | 1.838 | 1.819 | 1.775 | 1.741 | 1.735 | +6% |
| $\mathrm{SNR}_W$ | 0.00331 | 0.00345 | 0.00353 | 0.00347 | 0.00369 | −9% |
| $\mathrm{SNR}_f$ | 0.00307 | 0.00335 | 0.00324 | 0.00310 | 0.00356 | |

- Standard errors are about 0.0001 on $\mathrm{SNR}_f$.
- The exponent of $\mathrm{SNR}_f$ is not admissible, with interval $[-0.06, +0.04]$.

**Llama, one $S = 0.036$ shared by all ranks** (averaged weights after 2000 steps):
- 1024 draws per rank in 8 groups,
- standard errors 3–6% of each entry.

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| train loss | 0.456 | 0.442 | 0.432 | 0.424 | 0.417 |
| $\mathrm{SNR}_W$ ($\times 10^{-2}$) | 1.06 | 1.30 | 1.22 | 1.42 | 1.66 |
| $\mathrm{SNR}_f$ ($\times 10^{-2}$) | 0.90 | 0.84 | 0.92 | 1.36 | 1.65 |
| $\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f$ | 0.91 | 0.70 | 0.79 | 0.99 | 1.01 |
| the same without layer-1 `down_proj` | 0.93 | 0.96 | 1.00 | 0.99 | 1.04 |
| $1+\rho$ | 0.93 | 0.93 | 0.95 | 0.97 | 0.98 |
| $\sum_i\mathbb E\|\xi_i\|^2$ | 2.34 | 2.13 | 1.98 | 1.86 | 1.76 |

- *One matrix carries the mean.* $n_{\rm eff}$ in (9b), the effective number of matrices carrying the mean, against the number of matrices:

| | Llama | Qwen |
|---|---|---|
| $n_{\rm eff}$ in (9b) | 2.8–3.4 | 37–49 |
| matrices | 112 | 168 |

On Llama that matrix is layer 1's `down_proj`.
- It carries 54–59% of $\sum_i\chi_i\|\bar g_i\|^2$.
- Its uptake from r16 to r256 is in the table below, and its low uptake at r32 and r64 produces the dip of $\mathrm{SNR}_f$ there.

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| uptake of layer-1 `down_proj` | 1.24 | 0.62 | 0.70 | 1.04 | 1.00 |

- *(F1) holds.* With $n_{\rm eff} = 3$ and $d_{\rm eff} = 1$, the deviations are at most about twice the expected scatter (9b), tabulated below for r16, r32 and r64. They change sign between ranks and vanish at r128 and r256.

| rank | 16 | 32 | 64 |
|---|---|---|---|
| expected relative scatter (9b) | 0.20 | 0.14 | 0.10 |

- *(F3) fails.*
  - The mean energy is flat, $\sum_i\|\bar g_i\|^2 \propto r^{+0.04\pm0.03}$.
  - The noise energy falls monotonically, by $r^{-0.06}$ to $r^{-0.11}$ in every module type.
  - It scales as the train loss to the power 3.2 across ranks.
  - (9c) gives a correction at r16 that ranges between two fits:
    - 33% with $a = 1$,
    - 61% with $a$ free ($a = 0.38$).
- *The mean energy is flat because the mean has small stable rank.* Split-half estimates of the singular spectrum of $\bar g_i$ give the following at every rank.
  - They put 87–90% of $\sum_i\|\bar g_i\|^2$ in the top singular direction of each matrix.
  - They put 93–95% in the top four.
  - The energy in the top directions has rank exponent $-0.01$.
  - The input-side singular vectors of the top directions are the same at r16 and r256, with overlap 0.99–1.00.
  - The output-side ones are the same only partly, with overlap 0.57–0.68.
- The rank exponent of $\mathrm{SNR}_f/\mathrm{SNR}_W$ is $+0.06$ from the end ranks.
  - Without layer-1 `down_proj` it is $+0.04$.
  - The Theil–Sen estimate over all matrices, $+0.13$, is not admissible.
- The reduced $\chi^2$ of the rank fits is 7 for $\mathrm{SNR}_W$ and 13 for $\mathrm{SNR}_f$, so most scatter between ranks comes from training runs, not draws.

## 9. The rank dependence of the noise energy (Llama, $S = 0.036$)

The noise energy falls as $r^{-0.06}$ to $r^{-0.11}$ in every module type (§8) while the mean energy stays flat, so the noise sets the rank exponent of $\mathrm{SNR}_W$. Here we locate the fall.

**Not through the loss alone.** At matched loss the noise still differs:

| matched pair, first against second | loss, first against second | noise of the first | $\mathrm{SNR}_W$ of the first |
|---|---|---|---|
| r128 at step 1000 against r16 at step 2000 | 0.452 against 0.456 | 14% less | 1.46 times |
| r256 at step 1000 against r32 at step 2000 | 0.445 against 0.442 | 11% less | |

- Within one run the noise scales as the loss to the power 1.2–1.3.
- Across ranks it scales as the loss to the power 3.2.

So the noise exponent splits into a part that follows from the lower loss at higher rank and a direct effect of rank:

| | rank exponent |
|---|---|
| noise | $-0.10$ |
| part that follows from the lower loss at higher rank | about $-0.04$ |
| direct effect of rank | about $-0.06$ |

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

**The logit error and the gain.** The logit error follows the loss in aggregate:
- $\mathbb E\|p_t-y_t\|^2 \propto r^{-0.028}$ against $r^{-0.034}$ for the mean token loss,
- per-token losses, however, change 3.8 times more than their mean, so no token-by-token bound holds.

Most of the noise exponent is therefore in $\bar G$, which cannot be split token by token because a share of $\|\delta_t\|^2$ sits at positions whose own logit error is below $10^{-3}$:

| layers | share of $\|\delta_t\|^2$ at those positions |
|---|---|
| 1–12 | 17–35% |

Propagating the logit error of one adapter through the network of another splits the rank exponent of $\bar G$ into a part from the changed network and a part from the changed error, which add to the total within 0.004:

| part of the rank exponent of $\bar G$ | range |
|---|---|
| total | $-0.03$ to $-0.12$ |
| from the changed network | $-0.02$ to $-0.08$ |
| from the changed error | $0$ to $-0.06$ |

**The noise is the curvature.** If the targets follow the model's own prediction $p_t$, the per-sequence gradient second moment is the Fisher information, which for softmax cross-entropy equals the Gauss–Newton curvature $H$ of the loss in the merged weights, with block $H_i$ for matrix $i$.

Then $N_i = \operatorname{tr}H_i/n$ for a batch of $n$ sequences, and the rank exponent of $N_i$ is that of $\operatorname{tr}H_i$ at the end of training. The test compares, on 64 sequences per adapter, the noise energy with the true targets against the same quantity with targets drawn from $p_t$:
- the model is calibrated per token, with $\mathbb E\|p_t-y_t\|^2$ within 1.5% of $\mathbb E(1-\|p_t\|^2)$ at every rank;
- per matrix the ratio of the two energies is 1.04–1.40,
- and it is constant across ranks to 0.03 (except layer-4 `gate_proj`), so the rank exponents agree:

| rank exponent of the noise energy | layers 1–9 | layers 12 and 14 |
|---|---|---|
| true targets | $-0.098$ to $-0.131$ | $-0.06$ to $-0.08$ |
| targets sampled from $p_t$ | $-0.101$ to $-0.108$ | $-0.06$ to $-0.08$ |

The noise energy therefore falls with rank because the curvature trace at the end of training falls:
- the curvature trace falls by $r^{-0.07}$ to $r^{-0.11}$,
- against $r^{-0.024}$ for the model's predictive uncertainty $\mathbb E(1-\|p_t\|^2)$.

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

- Fine-tuning lowers the curvature trace by a factor $e^{-0.15}$ to $e^{-0.64}$.
- r16 reaches only 34–55% of the r256 change, so rank controls most of it.
- Since $E(16)$ and $E(256)$ share a sign, the rank exponent of $\operatorname{tr}H_i$ over r16–r256 is at most $|E(256)|/\ln 16$ in magnitude.
  - Evaluated, this upper bound is 0.14–0.23.
  - The measured magnitude is 0.07–0.11.
- The adapters move the network by the same amount at every rank.
  - $\|\Delta_r\|_F$ summed over matrices is 59.2 at r16 and 56.5 at r256.
  - It grows as $t^{0.47}$–$t^{0.52}$ during training at every rank, as a random walk does.
  - Their directions are nearly unrelated across ranks, with cosines of 0.04–0.10 between $\Delta_r$ and $\Delta_{16}$.
- The adapter's stable rank $\|\Delta_r\|_F^2/\|\Delta_r\|_2^2$ equals the number of units the noise fills, $d_\sigma$ of (14), with a median ratio over the 112 matrices of
  - 0.92 at r16,
  - 0.93 at r256.

**The fall follows the learned directions.** Two variants of each saved adapter keep its size but change its directions. A *twin* keeps every matrix's singular values and draws random singular vectors. A *strip* removes the four largest singular directions and keeps the rest as trained. Raw weights, range over the eight probed matrices:

| adapter at step 4000 | $E$, r16 | $E$, r256 | loss, r16 | loss, r256 |
|---|---|---|---|---|
| trained | $-0.06$ to $-0.31$ | $-0.40$ to $-0.72$ | 0.444 | 0.396 |
| twin | $+0.21$ to $+0.77$ | $+0.20$ to $+1.15$ | 0.977 | 1.250 |
| strip | within 0.1 of trained | $-0.42$ to $-0.73$ | 0.478 | 0.399 |

- A displacement of the same size and spread in random directions raises the curvature and the loss.
- The four largest directions carry neither the loss gain nor the curvature fall. Both sit in the bulk of the adapter, the part whose 500-step increments are nearly independent (below).

**Training length.** Runs at the same $S$ and ranks, stopped at the three lengths below, separate what grows with training from what saturates.

| quantity | $T = 1000$ | $T = 2000$ | $T = 4000$ |
|---|---|---|---|
| $\|\Delta\|_F$ summed over matrices, r256 | 39.5 | 56.6 | 79.1 |
| rank exponent of $\operatorname{tr}H_i$, layers 1–9 | $-0.06$ to $-0.09$ | $-0.10$ to $-0.11$ | $-0.12$ to $-0.14$ |
| rank exponent of the adapter stable rank (proxy for $d_\sigma$) | $+0.75$ | $+0.73$ | $+0.71$ |

- The adapter is a slow drift along a few learned directions plus a random walk in the rest. The learned directions are taken as the top singular directions of an independent run's adapter (the r256 run), since run-to-run noise is independent. The r16 adapter, saved every 500 steps, splits as:

| part of the r16 adapter | norm at 2000 steps | cosine between successive 500-step increments |
|---|---|---|
| top-1 shared direction per matrix | 1.1 | $+0.93$ to $+0.96$ |
| top-4 shared directions | 1.7 | $+0.69$ to $+0.77$ |
| top-16 shared directions | 3.1 | $+0.37$ to $+0.51$ |
| the rest | 61.2 | $+0.02$ to $+0.08$ |

  - Along the shared directions the increments point the same way and shrink, so this part drifts and slows.
  - The rest takes increments of constant size that are nearly independent. Its accumulated content is nonetheless learned, since randomizing it (the twin) destroys the fit.

**The fall is shared by all matrices.** Let $c_i \propto \operatorname{tr}H_i/(d_{\rm out}d_{\rm in})$ be the curvature of matrix $i$ per entry. From r16 to r256 every $c_i$ falls by a factor between 0.71 and 0.84, the first and last decile over matrices. A factor common to every matrix acts downstream of all of them, at the output of the network.

**Where the shared factor sits.** Every gradient reaches the logits through the residual stream $h$ entering the final RMSNorm, whose Jacobian is $(g/\|h\|)(I - \hat h\hat h^\top)$. With $u = \mathbb E(1-\|p_t\|^2)$ the predictive uncertainty and $m_{\rm res}$ the mean square of $h$ per entry,
$$\operatorname{tr}H_i \approx c_i'\,\frac{u}{m_{\rm res}}, \qquad E_i(r,T) \approx \ln\frac{u}{u_0} - \ln\frac{m_{\rm res}}{m_{{\rm res},0}}, \tag{9d}$$
where $c_i'$ depends only on the matrix and $u_0, m_{{\rm res},0}$ are the base model's values. The Fisher trace at $h$ divided by the Fisher trace after the norm equals $1/m_{\rm res}$ to within 1%, and the Fisher trace after the norm follows $u$. Rank exponents over r16–r256, on the same sequences and raw weights:

| rank exponent of | step 500 | step 1000 | step 2000 | step 4000 |
|---|---|---|---|---|
| Fisher trace at $h$ | $-0.033$ | $-0.050$ | $-0.082$ | $-0.111$ |
| $u$ | $-0.023$ | $-0.021$ | $-0.023$ | $-0.030$ |
| (9d), no fitted parameter | $-0.038$ | $-0.058$ | $-0.080$ | $-0.115$ |
| $\operatorname{tr}H_i$, eight matrices | $-0.025$ to $-0.059$ | $-0.052$ to $-0.083$ | $-0.065$ to $-0.118$ | $-0.089$ to $-0.149$ |

- (9d) predicts the median per-matrix $E_i$ to within 0.03 at both ranks and at every length.
- The per-matrix remainder has a rank exponent of magnitude at most 0.04.
- The uncertainty $u$ supplies about a quarter of the rank exponent. The rest comes from $m_{\rm res}$, which rank raises.

**What sets $m_{\rm res}$.** The loss is invariant to the scale of $h$, so $\nabla_h\ell \perp h$. For the change $\delta h$ of $h$ between steps $k$ and $k+\Delta$,
$$m_{{\rm res},k+\Delta} - m_{{\rm res},k} = \overline{\|\delta h\|^2} + 2\,\overline{\langle h, \delta h\rangle}, \tag{9e}$$
with bars the mean per entry over target tokens. Once training is past its first phase, 95% of $\|\delta h\|^2$ is orthogonal to $h$. Per 500-step interval:

| | r16 | r256 |
|---|---|---|
| $\overline{\|\delta h\|^2}$, injection | 0.0117 | 0.0172 |
| $2\overline{\langle h,\delta h\rangle}$, pull | $-0.0110$ | $-0.0090$ |
| growth of $m_{\rm res}$ | $+0.0012$ | $+0.0076$ |
| $m_{\rm res}$ at step 1000 | 0.244 | 0.271 |
| $m_{\rm res}$ at step 4000 | 0.250 | 0.316 |

- Fine-tuning first lowers $m_{\rm res}$ at both ranks, from the base model's 0.318, by step 500.
- After that the injection rises with rank only as $r^{0.14}$ while the pull is nearly rank-free. r16 therefore sits close to balance and r256 keeps growing.
- The rank exponent of $\operatorname{tr}H_i$ is mild because its rank-dependent part is the small difference of two nearly cancelling terms.
- The pull scatters by about 45% between 500-step intervals. A second set of probe sequences reproduces each interval's value, so the scatter belongs to the trajectory and not to sampling.

A linear restoring law $\mathrm dm_{\rm res}/\mathrm dk = a - \gamma\,m_{\rm res}$ fits both ranks. Over steps 1000–4000, and refitted over steps 4000–20000 on 20000-step runs at the same $S$ (same probe sequences, adapters every 2000 steps):

| | fit window | $a$ per step | $\gamma$ per step | $m_{{\rm res},\infty} = a/\gamma$ |
|---|---|---|---|---|
| r16 | 1000–4000 | $2.4\times10^{-5}$ | $9.0\times10^{-5}$ | 0.27 |
| r256 | 1000–4000 | $3.5\times10^{-5}$ | $6.8\times10^{-5}$ | 0.51 |
| r16 | 4000–20000 | $0.9\times10^{-5}$ | $3.3\times10^{-5}$ | 0.28 |
| r256 | 4000–20000 | $1.9\times10^{-5}$ | $3.4\times10^{-5}$ | 0.57 |

- Started from the measured $m_{\rm res}$ at step 4000, the 1000–4000 law predicts $m_{\rm res}$ at step 20000 to within 0.005 at r16. At r256, $m_{\rm res}$ rises to 0.418, 79% of the predicted rise.
- Over the longer window $\gamma$ is the same at both ranks, so the rank dependence sits in the injection $a$.
- The ratio of $m_{\rm res}$ at r256 to $m_{\rm res}$ at r16 grows from 1.26 at step 4000 to 1.61 at step 20000. Through (9d) the rank exponent of $\operatorname{tr}H_i$ keeps growing until both ranks reach $m_{{\rm res},\infty}$.

Through (9d), the fall of $\operatorname{tr}H_i$ with rank raises $\mathrm{SNR}_W$ and partly offsets the fall of $\omega$ in $m/N$ (§11).

The probes of §10 at the shorter and longer runs give the factors of $m/N = \mathrm{SNR}_f\,\omega$ at each length (rank exponents over r16–r256, averaged weights):

| rank exponent of | $T = 1000$ | $T = 2000$ | $T = 4000$ |
|---|---|---|---|
| $\mathrm{SNR}_f$ | $+0.18$ | $+0.13$ | $+0.34$ |
| $\omega$ | $-0.34$ | $-0.28$ | $-0.46$ |
| $m/N$ | $-0.16$ | $-0.15$ | $-0.11$ |
| $m/N$ from (14) block by block | $-0.165$ | $-0.159$ | $-0.103$ |
| $S^*$ implied by (5) with $\kappa+\nu = 2.92$ | $-0.056$ | $-0.051$ | $-0.039$ |

The exponent of $m/N$ drifts toward zero. Evaluating (14) per block with each of its four inputs taken in turn from the longer run, and averaging over the orders of the swaps so that the parts add to the total, splits the drift from $T = 2000$ to $T = 4000$:

| input of (14) changed to its $T = 4000$ value | contribution | without layer-1 `down_proj`, $A$ side |
|---|---|---|
| mean energy $\|\bar x_b\|^2$ | $+0.064$ | $+0.049$ |
| noise energy $\mathbb E\|\zeta_b\|^2$ | $+0.002$ | $+0.003$ |
| units of the mean $d_\mu$ | $-0.005$ | $-0.005$ |
| units of the noise $d_\sigma$ | $-0.005$ | $-0.005$ |

- The drift comes from the mean energy, whose rank exponent rises from $+0.42$ to $+0.67$ as the mean factor gradient grows faster at r256.
- That rise reaches $\mathrm{SNR}_f$ in full and $\omega$ through $q$ with the opposite sign, so about a fifth of it survives in $m/N$.
- The constant-learning-rate runs agree in direction. Their $\bar S^*$ is as nearly rank-free at 9000 steps as at 2000 (`shared_step_size.md` §1.1):

| horizon | $\bar S^*$, r16 | $\bar S^*$, r256 |
|---|---|---|
| 2000 steps | 0.0363 | 0.0371 |
| 9000 steps | 0.0296 | 0.0300 |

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
- About 90% of $\bar x$ at the iterate is the pull back, so the iterate rows describe the pull back more than the mean path.
  - $\mathrm{SNR}_f$ is 0.026–0.032 at the iterate,
  - against 0.0021–0.0031 at the averaged weights.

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

- The correction to fixed $S$ uses $m/N \propto S^{-(\kappa+\nu)}$ from (5), which assumes $\lambda \propto S$, with $\kappa+\nu = 2.15$. With it the gradient side predicts $S^* \propto r^{-0.09}$, against the measured $r^{-0.085}$.
- Llama gradients at two step sizes contradict that correction (below). With the Llama slopes of $\ln(m/N)$ in $\ln S$, between $-0.09$ and $+0.21$, the fixed-$S$ exponent of $m/N$ stays at $-0.10$ to $-0.11$, and the gradient side predicts $S^* \propto r^{-0.05}$. Qwen's dense grid tests this at a shared $S$.

**Qwen, dense $S$ grid** (r16 and r256, nine learning rates each at $\sqrt2$ spacing, 2000 steps then 500 at $\eta/10$, one seed and data order; $m$, $N$ from 128 draws at the 0.99 weight average and the step-2000 optimizer state; `results/e15/sstar_readout.json`, `results/e15/chain.json`, `results/assumption_tests/e15/`; `python scripts/analysis/e15_sstar_readout.py`, `python scripts/analysis/e15_chain.py`). $S^*$ is the vertex of a quadratic in $\ln\bar S$ through the five runs around the minimum; seven runs move it by up to 0.02 in the exponent:

| end loss | $S^*$ r16 | $S^*$ r256 | exponent of $S^*$, 5 / 7 runs |
|---|---|---|---|
| eval at step 2000 | 0.0102 | 0.0078 | $-0.095$ / $-0.102$ |
| 0.99 weight average at step 2000 | 0.0170 | 0.0130 | $-0.095$ / $-0.117$ |
| drained, step 2500 | 0.0175 | 0.0143 | $-0.073$ / $-0.089$ |

- The losses scatter about $5\times10^{-5}$ around a smooth curve at each rank (same seed and data order), so the fit window, not loss noise, sets the uncertainty. A second data order has not been run.
- Averaging out the floor moves $S^*$ up $1.7\times$ at both ranks and leaves the exponent.

Rank exponents at a shared $S$ (log-log interpolation along each ladder; $F = L(2000) - L(2500)$, $c = F/(\tfrac S4 N)$, $\nu = \mathrm d\ln F/\mathrm d\ln S$, $G = \nu F - \partial\mathcal L/\partial\ln S$, $\lambda = G/m$):

| shared $S$ | $r[m/N]$ | $r[\lambda]$ | $r[c]$ | $r[\nu]$ | $r[S^*]$ from $m/N$ alone | from the full chain |
|---|---|---|---|---|---|---|
| 0.006 | $-0.059$ | $-0.22$ | $-0.04$ | $+0.04$ | $-0.029$ | $-0.14$ |
| 0.008 | $-0.043$ | $-0.21$ | $-0.04$ | $+0.03$ | $-0.021$ | $-0.12$ |
| 0.010 | $-0.042$ | $-0.17$ | $-0.04$ | $+0.02$ | $-0.021$ | $-0.09$ |

- $m/N$ is flat in $S$ at both ranks: 0.0071–0.0088 at r16 and 0.0056–0.0071 at r256 over a $10\times$ range of $S$.
- $c$ is 1.25 (r16) and 1.12 (r256) at $S = 0.008$, close to the earlier calibration.
- $r[\lambda] \approx -0.2$ by three routes: the decomposition above ($-0.21$), the slope of the drained loss ($-0.20$) and the slope of the weight-averaged loss ($-0.25$).
- At $S = 0.008$, $G$ is 0.0044 (r16) and 0.0046 (r256) while $m$ is $1.8\times$ larger at r256, so the larger one-step signal does not speed the mean path. This is the realised fraction $\psi$ falling with rank.
- Near each rank's own $S^*$ the full chain reproduces the measured exponent partly by construction, since $G$ uses the slope of the loss. The informative result is where the rank dependence sits: in $\lambda$, not in $m/N$, $c$ or $\nu$.

**Qwen, two phases in $(S, T)$** (`python scripts/analysis/e15_two_phase.py` → `results/e15/two_phase.json`). Write $a_r(S) := -\partial\bar{\mathcal L}/\partial\ln T$ at fixed $S$ (late progress per e-fold of steps) and $G_r(S, T) := -\partial\bar{\mathcal L}/\partial\ln S$ at fixed $T$, both from the 0.99 weight-averaged loss on the dense grid, or from the raw eval loss on the e8 ladders (constant $\eta$, 4000 steps, `results/e8_sstar_mechanism.json`).

| quantity | r16 | r256 |
|---|---|---|
| $a_r$ over steps 1000–2000, $S$ from 0.003 to 0.013 | 0.0094–0.0098 | 0.0119–0.0123 |
| $a_r$ over steps 1000–2000, $S$ from 0.016 to 0.029 | 0.0090 → 0.0077 | 0.0127 → 0.0136 |
| $G_r$ at $S = 0.008$, step 500 / 1000 / 2000 | 0.0050 / 0.0046 / 0.0043 | 0.0041 / 0.0038 / 0.0040 |
| e8: loss drop from step 1000 to 4000, lowest / highest $\eta$ | 0.0133 / 0.0135 ($\eta$ 3e-3 to 1.7e-2) | 0.0169 / 0.0203 ($\eta$ 1.5e-3 to 4.2e-3) |
| e8: $S^*$ at step 1000 / 2000 / 3000 / 4000 | 0.0113 / 0.0100 / 0.0107 / 0.0105 | 0.0074 / 0.0078 / 0.0092 / 0.0100 |

- Up to step 2000 and $S \lesssim 0.013$, the mean path is close to separable, $\bar{\mathcal L} \approx A_r - a_r\ln T - h_r(S)$: the late rate $a_r$ does not depend on $S$, and the step-size benefit $G_r = S h_r'(S)$ is set by about step 500 and then holds. The optimum is then $S h_r'(S^*) = \nu F(S^*)$, and $\lambda$, $\psi$ and $m$ drop out.
- In that regime $\psi = a_r/(STm) \propto 1/S$ is bookkeeping: its small size and its fall with $S$ come from dividing an $S$-independent rate by $Sm$. Lemma 3's single progress variable $p(S, T)$ would force $\partial_{\ln T}\bar{\mathcal L}$ and $\partial_{\ln S}\bar{\mathcal L}$ to move together; at r16, $S = 0.008$ they are 0.0096 and 0.0044.
- The separable form predicts $S^*$ constant in $T$ past step 1000. It holds at r16 to step 4000 and fails at r256: there $a_r$ grows with $S$ after step 2000 (the drop to step 4000 is 20% larger at $2.8\times$ the learning rate), so $S^*$ rises 35% and the rank exponent of $S^*$ drifts from about $-0.09$ at step 2000 to about $-0.02$ at step 4000.
- The cause of the drift is unknown. Two partial measurements (steps 1000–2000, e15 grid):
  - The floor is not stationary at r256. $a$ from the raw loss minus $a$ from the weight-averaged loss, the decay rate of $F_{\text{raw}} - F_{\text{EMA}}$ per $\ln T$, is $-0.0005$ to $+0.0013$ for $S$ from 0.003 to 0.013 at r256, against $-0.0001$ to $+0.0004$ at r16. It accounts for most of the raw $a_r$'s rise with $S$ at r256 (+0.0018 of +0.0021).
  - The weight-averaged $S^*$ is not horizon-stable either: at steps 500 / 1000 / 1500 / 2000 it is 0.0274 / 0.0214 / 0.0191 / 0.0170 at r16 (raw: 0.0106 / 0.0102 / 0.0104 / 0.0102) and 0.0115 / 0.0118 / 0.0122 / 0.0130 at r256 (raw: 0.0063 / 0.0068 / 0.0073 / 0.0078). The weight average keeps an $S$- and $T$-dependent residual floor, so it cannot separate floor from mean path.
- Ruled out as carriers of the late $S$-dependence (e8 ladders): the stable rank of the merged step (95–101 at r256 at every $\eta$ and step) and the growth of the adapter norm ($\propto T^{0.34\text{–}0.43}$ at both ranks, falling with $\eta$ at r256).
- No single progress variable $p = \bar S T$, even early: at fixed $\bar ST$ the train loss spreads 0.024–0.030 (r16) and 0.034–0.054 (r256) across the nine learning rates, against 0.016 → 0.006 and 0.025 → 0.007 at fixed $T$ from step 50 to 2000. The loss depends mainly on the step count, weakly on $S$.
- Caveats: one seed; the e8 r256 ladder has four learning rates over $2.8\times$ and its $S^*$ at steps 3000–4000 sits next to its top point; $\bar S$ at fixed $\eta$ falls about 15% from step 1000 to 4000.

**Llama** ($S = 0.036$, averaged weights, buffer resampled):
- 1024 + 256 draws per rank.

| rank | 16 | 32 | 64 | 128 | 256 | exponent |
|---|---|---|---|---|---|---|
| $\omega$ | 1.52 | 1.46 | 1.23 | 0.87 | 0.69 | $-0.31$ |
| $\omega$ from (12) | 1.78 | 1.79 | 1.48 | 1.01 | 0.83 | $-0.28$ |
| $m/N$ | 0.0164 | 0.0153 | 0.0131 | 0.0121 | 0.0108 | $-0.152$ |
| $\mathrm{SNR}_f$, same draws | 0.0108 | 0.0105 | 0.0107 | 0.0138 | 0.0157 | $+0.16$ |

- $m/N \propto r^{-0.152}$ against $\beta-\alpha$ from $S^*$,
  $$\beta-\alpha = -0.051\times 2.92 = -0.149,$$
  so the gradient side predicts $S^* \propto r^{-0.052}$ against the measured $r^{-0.051}$.
- That prediction takes the floor as $\tfrac S4 N$ with a rank-free constant, which fails on Llama (§7). With the measured constant and drained $\nu$ it becomes $r^{-0.042}$ (§1).

**Llama, $S$-dependence of $m/N$** (averaged weights, buffer resampled, 256 draws; `results/assumption_tests/llama_S{0.036,0.051}/r{16,256}_ema_synbuf.json`, field `syn_m_split_over_N`; mean-path slopes from `results/assumption_tests/long_run/train_r{r}_S{S}.log` via the loaders of `scripts/analysis/measure_b.py`):

| quantity | r16 | r256 |
|---|---|---|
| $m/N$ at $S = 0.036$ | 0.01636 | 0.01083 |
| $m/N$ at $S = 0.051$ | 0.01588 | 0.01166 |
| slope of $\ln(m/N)$ in $\ln S$ | $-0.09$ | $+0.21$ |
| slope of $\ln m$ | $-0.46$ | $-0.08$ |
| slope of $\ln N$ | $-0.38$ | $-0.29$ |
| $\nu = 1 +$ slope of $\ln N$, by (3) | 0.62 | 0.71 |
| $\nu$ from drained floors (§7) | 0.64 | 0.80 |
| $-\partial\bar{\mathcal L}/\partial\ln S$ (EMA), $S$ from 0.0255 to 0.036 | 0.0102 | 0.0130 |
| $-\partial\bar{\mathcal L}/\partial\ln S$ (EMA), $S$ from 0.036 to 0.051 | 0.0055 | 0.0059 |
| $\psi := (-T\,\partial\bar{\mathcal L}/\partial T)/(STm)$ at $S = 0.036$ | 0.037 | 0.036 |
| $\psi$ at $S = 0.051$ | 0.029 | 0.024 |

- (5) with $\lambda \propto S$ predicts a slope of $-(\kappa+\nu) = -2.92$ for $\ln(m/N)$. The measured slopes are near zero.
- The noise side behaves as (3) predicts: $\nu$ from the slope of $N$ matches the drained $\nu$.
- The mean-path slope falls with $S$ (local exponent about $-1.3$ with the EMA's residual floor added back, $-1.8$ without), as (1) needs, but $m$ falls much less. So $\lambda = -\partial\bar{\mathcal L}/\partial\ln S\,/\,m$ falls with $S$ instead of rising as $S$.
- The mean path realises only $\psi \approx 4\%$ of the first-order descent $S m$ per step, and that fraction falls with $S$. At $S = 0.036$ it is rank-free to 5%, which is why $\lambda$ is rank-free there (§7). Why so little of $Sm$ is realised is not derived.
- Consequence: $m/N$ at each rank's own $S^*$ is not the same at every rank, because $S/\lambda(S)$ changes with $S$. Comparisons need $m/N$ at a shared $S$.
- The fit of (1) gives $\beta-\alpha = -0.05$, within its uncertainty.
- The exponent of $\mathrm{SNR}_f$ agrees with the separate measurement of §8 ($+0.15$).
- Its level differs by 2–20%, from different draws and the retrained weights.

**Why $\omega$ falls: the unit counts of (14).** The unit counts are computed per factor block $b$ from the eigenvalues of the Gram matrices of the mean and of the noise. Every average over blocks in this section, written $\langle\cdot\rangle$, weights block $b$ by its mean energy $\|\bar x_b\|^2$, since (14) is applied per block and pooled with the same weights.

The rank exponent of an average over blocks is not the exponent of a ratio of averages. Although $q = (d_\sigma/d_\mu)\,\mathrm{SNR}_z$ holds exactly per block, the rank exponents of the averages differ:
- $\langle q\rangle$ below has exponent $+0.66$,
- $\langle d_\sigma\rangle/\langle d_\mu\rangle$ has a larger exponent, $+0.83$,
- $\langle\ln q\rangle$ has exponent $+0.81$, and it is the one that enters (15).

| | rank | $d_\mu$ | $d_\sigma$ | $q$ | $\omega$ from (14) | $\omega$ measured |
|---|---|---|---|---|---|---|
| Llama | 16 → 256 | 2.3 → 1.8 | 13 → 94 | 4.1 → 25 | 2.40 → 1.07 | 1.52 → 0.69 |
| Llama | exponent | $-0.13$ | $+0.70$ | $+0.66$ | $-0.30$ | $-0.31$ |
| Qwen | 16 → 128 | 3.1 → 4.0 | 10 → 32 | 0.4 → 1.0 | 4.14 → 3.42 | 2.63 → 2.06 |
| Qwen | exponent | $+0.14$ | $+0.56$ | $+0.42$ | $-0.09$ | $-0.11$ |

The Qwen exponents are least-squares slopes of the logarithm over r16, r32, r64 and r128, as in §10 and the Qwen table above, recomputed from `results/assumption_tests/r{r}_ema2048.json` (`per_matrix`) with the formulas of `scripts/analysis/unit_counts.py`; $q$ is the mean-energy-weighted $\langle q\rangle$ ($\langle\ln q\rangle$ has slope $+0.30$), and the endpoint slope of $\omega$ measured is $-0.12$.

- *Exact under (D4).* A step that divides each unit of its input by its root-mean-square size has gain $(\mu_j^2+\sigma_j^2)^{-1/2}$ in a unit with mean $\mu_j$ and noise $\sigma_j$, and $\sigma_j^{-1}$ in a unit with noise only.

  The ratio is $(1+q)^{-1/2}$ with $q = \mu_j^2/\sigma_j^2$, so for $d_\mu \ll d_\sigma$
$$\frac{\partial\ln\omega}{\partial\ln r} = -\frac12\,\frac{q}{1+q}\,\frac{\partial\ln q}{\partial\ln r}, \tag{15}$$
  whatever rank-free constant sets the level of $\omega$.
- (15) holds for the exact polar map without (D4), on synthetic inputs $z = \bar x + \eta$:

| synthetic inputs | value |
|---|---|
| shape | $r \times 256$ |
| noise | Gaussian |
| number of directions of the mean, $d_\mu$ | 1 or 2 |
| slope of $\ln G$ against $\ln(1+q)$ for $q > 1$, at $r$ = 16 and 64 | $-0.487$ to $-0.497$ |
| range of $G\,(1+q)^{1/2}$, except near the separation of the mean from the noise | 0.94–1.15 |

- The mechanism is unit-by-unit normalisation in the singular basis:
  - the polar step sets every singular value to 1,
  - a mean strong enough to form its own singular direction gets gain $(\mu^2+\sigma^2)^{-1/2}$ there,
  - and the noise directions keep gain $\sigma^{-1}$.
- (15) matches the measured exponent on Llama; on Qwen it falls short by 0.03–0.04 (table below).
- The level of (14) is 1.5–1.6 times the measured $\omega$ at every rank, which cancels in the exponent.

| setting | exponent from (15) | measured exponent |
|---|---|---|
| Llama at a shared $S$ | $-0.30$ | $-0.31$ |
| Qwen, averaged weights | $-0.08$ | $-0.11$ |
| Qwen, iterate (Appendix D.3) | $-0.17$ | $-0.21$ |

- On the $B^\top g$ blocks, which carry 80–90% of the mean on Llama:
  - $d_\mu$ stays at 1.2–1.3 at every rank,
  - $d_\sigma$ grows from 14 to 101,
  - so the noise fills 86% of the units at r16 and 40% at r256.
- *Why $d_\sigma$ grows.* If the factor columns sample the output-side noise like random directions, $d_\sigma \approx rD/(r+D)$, where $D = (\operatorname{tr}C_i)^2/\operatorname{tr}(C_i^2)$ is the participation ratio of the output-side noise covariance $C_i = \mathbb E[\xi_i\xi_i^\top]$. Measured from 256 sketched draws per rank:

| matrix | $D$, r16 / r256 | $d_\sigma$, r16 / r256 | $rD/(r+D)$, r16 / r256 |
|---|---|---|---|
| layer-1 `down_proj` (66% of the mean) | 187 / 257 | 14.1 / 103 | 14.7 / 128 |
| `v_proj`, layers 3, 7, 9 | 180–275 | 12–13 / 94–107 | 15 / 121–133 |
| layer-6 `o_proj`, layer-8 `down_proj` | 560–650 | 15 / 140–150 | 16 / 177–183 |
| layer-4 `gate_proj` | 121 / 100 | 15 / 193 | 14 / 72 |
| layer-12 `q_proj` | 12 / 12 | 14 / 67 | 7 / 11 |

  - For the matrices that carry the mean, $D$ is 190–650 and nearly the same at both ranks.
  - The prediction holds within 20–25%, so the rank exponent of $d_\sigma$ is about $D/(r+D)$, set by the noise, not by the rank.
  - For small $D$ the factors amplify the weak noise directions and $d_\sigma$ exceeds $D$, but those matrices carry little of the mean.
  - The noise covariance has the shape of the Fisher, not only its trace. With targets drawn from the model, the same estimator gives a $D$ at most 17% above the noise $D$ in all but one (matrix, rank) pair, and nearly the same $d_\sigma$.
  - So $D$ is the participation ratio of the output-side Gauss–Newton curvature, a property of the network and the data.

**The rank exponent of $m/N$ in terms of task quantities.** The exponent of $m/N = \mathrm{SNR}_f\,\omega$ follows from (15) and two measured facts:
- *Measured.* $\mathrm{SNR}_f/\mathrm{SNR}_W$ is rank-free (§8), so the exponent of $\mathrm{SNR}_f$ is that of the pooled $\mathrm{SNR}_W \propto 1/\sum_i\operatorname{tr}H_i$ (§9), not the curvature exponent of any one matrix.
- *Measured.* The per-unit signal-to-noise ratio $\mathrm{SNR}_z$ of the blocks carrying the mean is rank-free ($\langle\ln\mathrm{SNR}_z\rangle$ has exponent $+0.00$), so $q \propto d_\sigma/d_\mu$ in (15).

With the factor $q/(1+q)$ of (15) kept, since $\langle q/(1+q)\rangle$ takes the values at r16 and r256 given in the table below,
$$\frac{\partial\ln(m/N)}{\partial\ln r} \approx \frac{\partial\ln\mathrm{SNR}_W}{\partial\ln r} - \frac12\Bigl\langle\frac{q}{1+q}\Bigr\rangle\frac{\partial\langle\ln(d_\sigma/d_\mu)\rangle}{\partial\ln r}. \tag{17}$$
The $\approx$ holds $\langle q/(1+q)\rangle$ at its mean over the ranks and drops the condition $d_\mu \ll d_\sigma$ of (15). The first term is positive because the curvature flattens, and the second, the spread term, is negative because the noise spreads over more units. On Llama:

| term of (17) | value |
|---|---|
| $\partial\ln\mathrm{SNR}_W/\partial\ln r$ | $+0.15$ |
| $\langle q/(1+q)\rangle$ at r16 | 0.63 |
| $\langle q/(1+q)\rangle$ at r256 | 0.89 |
| $\langle q/(1+q)\rangle$, mean over r16–r256 | 0.78 |
| $\partial\langle\ln(d_\sigma/d_\mu)\rangle/\partial\ln r$ | $+0.81$ |
| spread term | $-0.32$, against $-0.31$ for $\omega$ measured |
| sum | $-0.17$, against $-0.152$ for $m/N$ measured |

*Bound.* A priori:
- the first term lies between 0 and $|E(256)|/\ln 16$ (§9). This cap is about twice the measured value, because r16 already makes a third to a half of the curvature change of r256, so the upper end of the range uses the measured value instead, an input whose cause is open (§9),
- the spread term lies between $-\tfrac12\langle q/(1+q)\rangle\langle D/(r+D)\rangle$ and 0, where the second factor bounds the exponent of $d_\sigma$.

With $\nu = 1$ from (3) and $\kappa$ a property of the task, the magnitude of the exponent of $S^*$ is at most
$$\tfrac12\langle q/(1+q)\rangle\langle D/(r+D)\rangle/(1+\kappa).$$
- At $\kappa = 2$ the bound is about 0.09.
- The measured magnitude is 0.05.

Both factors are task quantities measured from gradients at one rank, $D$ from the noise covariance and $q$ from the units carrying the mean.

## 12. Choice of norm for $S$

(1)–(5) hold for $S$ measured in any norm, so the exponent of $S^*$ in another norm differs from the Frobenius one by a change of units. For a Schatten-$p$ norm and a step with $r_{\rm eff}$ equal singular values, $\|\Delta w\|_p = r_{\rm eff}^{1/p-1/2}\,\|\Delta w\|_F$, so
$$\frac{\partial\ln S^*_p}{\partial\ln r} = \frac{\partial\ln S^*_F}{\partial\ln r} + \Bigl(\frac1p-\frac12\Bigr)\frac{\partial\ln r_{\rm eff}}{\partial\ln r}. \tag{16}$$
- *Measured $r_{\rm eff}$*, the median over matrices of the merged step's stable rank $\|\Delta w\|_F^2/\|\Delta w\|_2^2$ (trainer diagnostic `--merged_step_spectrum`, Llama, steps 300–1300):

| optimizer | r16 | r64 | r256 | rank exponent |
|---|---|---|---|---|
| PoLoRA, $S = 0.036$ | 17.3 | 46.4 | 130 | $0.73$ |
| DiMuon, lr $3\times10^{-3}$ (500 steps) | 12.2 | 46.3 | 138 | $0.88$ |

  With PoLoRA's exponent, (16) gives the $S^*$ exponent in each norm below, and an exponent of zero near $p \approx 1.75$. Within the precision of the $S^*$ grid the data do not single out $p = 2$.

| norm | exponent of $S^*$ |
|---|---|
| nuclear | $+0.31$ |
| spectral | $-0.42$ |
| Frobenius | $-0.05$ |

- *Why $r_{\rm eff} < r$.* The merged step $B\,dA + dB\,A$ inherits the spectra of $B$ and $A$.
  - The columns of $B$ are nearly orthogonal in pairs, with root-mean-square cosine 0.04–0.07.
  - For random directions the root-mean-square cosine is 0.022.
  - Many small same-signed cosines nonetheless add up, so the largest eigenvalue of the column-cosine matrix grows as about $1 + 0.008\,r$, and the stable rank of $B$ is $r$ divided by it. The eigenvalue is
    - 1.5 at r16,
    - 1.9 at r64,
    - 3.1 at r256.
  - In addition, with $w$ the share of $\|\Delta w\|_F^2$ in the $dB\,A$ term and $s_1, s_2$ the stable ranks of the two terms, $r_{\rm eff} \approx 1/\max\bigl((1-w)/s_1,\ w/s_2\bigr)$ when the terms occupy different directions.
  - PoLoRA's $w$ grows from 0.63 at r16 to 0.96 at r256.
  - That growth removes about 0.15 from the exponent.
  - DiMuon's $w$ stays at 0.77–0.84.
- If $r_{\rm eff} \propto r$, as for an optimizer that spreads the merged step evenly over the LoRA tangent space (Iso-LoRA, Zhu et al., arXiv 2609.12123), (16) makes the Frobenius norm the only Schatten norm in which a rank-free $S^*$ stays rank-free, and a rank-free Frobenius step means a per-direction step falling as $r^{-1/2}$.

- *Input-weighted norm.* The root-mean-square change of a layer's output, $S_x^2 = \operatorname{tr}(\Delta w\,\Sigma_x\,\Delta w^\top)$ with $\Sigma_x$ the covariance of the layer's inputs, is the feature change that µP holds fixed. Its ratio to an isotropic input of the same energy,
$$\rho = \frac{S_x^2}{\|\Delta w\|_F^2\,\operatorname{tr}\Sigma_x/d_{\rm in}},$$
  falls with rank (averaged adapters at $S = 0.036$ after 2000 steps, $\Sigma_x$ of the base model):

| statistic of $\rho$ over 112 matrices | r16 | r64 | r256 | rank exponent |
|---|---|---|---|---|
| median | 1.28 | 1.02 | 0.67 | $-0.24$ |
| pooled | 2.26 | 1.35 | 0.71 | $-0.42$ |
| pooled, largest matrix dropped | 2.18 | 1.33 | 0.71 | $-0.41$ |

  - The inputs are far from isotropic. The participation ratio of $\Sigma_x$ is below 1% of $d_{\rm in}$.
  - The units added at high rank sit on low-variance input directions, and the increments over 500 steps show the same fall.
  - A rank-free Frobenius $S^*$ therefore means an input-weighted $S^*$ falling as $r^{-0.1}$ to $r^{-0.2}$, so the feature change is not the rank-free quantity.

**Critical batch.** With $\mathrm{SNR}_W = n/B_{\rm simple}$ for a batch of $n$ sequences, a weakly rank-dependent $\mathrm{SNR}_W$ predicts a rank-free critical batch. Branched training with the learning rate tuned per branch gives about 128 sequences for DiMuon at both r16 and r256 (`critical_batch_dimuon.md`).

# Part III. Open gaps

In the order they would change the conclusion:
1. **Why the constant of (3) and $\nu$ depend on rank on Llama** (§7) is not derived.
   - In the toy models (`toy_models.md`) the nonlinearity of the polar step breaks (3), and normalised SGD restores it. Whether that is the cause on Llama is untested.
   - The drained $\nu$ is measured at the end ranks only, from two step sizes each (§7).
2. **What sets the energy balance of the final residual stream** (§9, (9e)).
   - (9d) reduces the fall of the curvature trace with rank to the mean square $m_{\rm res}$ of the residual stream entering the final RMSNorm, and (9e) splits its growth into an injection and a pull.
   - Why the injection grows as $r^{0.14}$ and why the pull is nearly rank-free are not derived.
   - The linear restoring law is fitted on the 4000-step runs only, and the 20000-step runs test it.
   - With training length the mean energy grows faster at high rank (§9), which drives the drift of the exponent of $S^*$ toward zero. Why it grows faster is not known.
3. **The spread of the noise over units** follows $d_\sigma \approx rD/(r+D)$ on the matrices that carry the mean (§11).
   - The agreement is within 20–25%.
   - The measured $D$ is 190–650.
   - Why $D$ takes these values is not derived.
4. **The level of (14)** is 1.5 times the measured $\omega$, while (15), which needs only the exponent, holds for the exact polar map (§11).
5. **The late rate $a_r(S)$.** On Qwen the mean path is close to separable in $\ln S$ and $\ln T$ to step 2000, which makes $\psi$ and $\lambda$ bookkeeping, but at r256 the late rate grows with $S$ after step 2000 and moves $S^*$ (§11). The cause of the horizon drift of $S^*$ at r256 is unknown (§11). Next model to test, derived from the refuted $p = \bar ST$: a progress variable $p = T S^{\alpha_r}$ with $\alpha_r < 1$. It predicts $G_r = \alpha_r a_r$, so $\alpha_r = G_r/a_r$ (0.45 at r16 and 0.33 at r256 from the step-2000 values), and that the nine train-loss curves per rank collapse in $T S^{\alpha_r}$ with that $\alpha_r$ at every step past 500; kill condition: no collapse, or a collapse exponent that differs from $G_r/a_r$. If it holds, the rank dependence of $S^*$ reduces to that of $\alpha_r a_r$ against the floor. One seed per model.
6. **$S^*$ at 4000 steps** has not been measured. The drift of its exponent there is predicted from gradients only.
7. **Scope.** Qwen's exponent of $S^*$ rests on one data order, and AdamW has no gradients at all.

## Appendix A. The floor, equation (3)

Symbols used only here: $J = \partial d/\partial g$, the response of the step to the current minibatch gradient with optimizer state fixed, and $\Sigma$, the stationary covariance of $\delta_t$. Then $d - \mathbb E d = J\xi$ and $N = \operatorname{tr}(JC)$.

Assumptions:
- (A1) linear response, $d_t = \bar d(\bar w_t) + J\,(g_t - \bar g(\bar w_t))$ with $J$ fixed over the window;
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
- (B1′) the mean-path loss is $\bar{\mathcal L}(S, T, r) = \ell\bigl(c(r)\,\phi(S, T)\bigr)$: every rank traverses the same loss curve $\ell$, rank sets only its speed $c(r)$, and $\phi$ is the same at every rank;
- (B3) the gradient of the eval loss on the mean path equals $\bar g$, so the loss falls at $-d\bar{\mathcal L}/dt = S\,m$ per step;
- (B4) $S$ is constant over the run.

Differentiating (B1′) in $\ln S$ and in $t$ and dividing,
$$-\frac{\partial\bar{\mathcal L}}{\partial\ln S} = \frac{\partial_{\ln S}\phi}{\partial_t\phi}\;S\,m = \lambda(S, T)\,m,$$
with $\lambda$ free of rank because $c(r)$ cancels.

- The earlier assumption that the mean step does not depend on $S$ gives the special case $\phi = S\,T$ and $\lambda = S\,T$. It predicts equal slopes of $\bar{\mathcal L}$ in $\ln S$ and in $\ln T$.
- B1′ predicts only that the ratio of the two slopes does not depend on rank. The table gives the ratio on the Llama step-size grid, with $\bar{\mathcal L}$ the loss at the averaged weights:

| $T$ | r16 | r32 | r64 | r128 | r256 | rank exponent |
|---|---|---|---|---|---|---|
| 1000 | 3.32 | 2.96 | 3.04 | 2.93 | 3.08 | $-0.02$ |
| 2000 | 3.89 | 3.88 | 3.66 | 3.73 | 3.96 | $-0.00$ |

  The ratio is well above 1, so $\phi \neq S\,T$, and it has no rank trend, as B1′ requires. It also grows with $T$, so $\phi$ is not a product of powers of $S$ and $T$.
- B4 fails in the Qwen runs, which hold the learning rate fixed.

## Appendix C. Normalised SGD on the factors

For matrix $i$, plain SGD on the factors moves the merged weight along
$$\Phi_i(g) = B_iB_i^\top g_i + g_i A_i^\top A_i, \qquad \langle g_i, \Phi_i(g)\rangle = \|x_i\|^2. \tag{C1}$$
Normalised SGD divides by one norm over all matrices, $Z = \bigl(\sum_i \|\Phi_i(g)\|^2\bigr)^{1/2}$, or by one per matrix, $Z_i = \|\Phi_i(g)\|$.

- *Assumption (C2), concentrated norm.* $Z$ is the same value $Z_0$ for every minibatch. *Test:* T6, spread 5–7%.
- *Consequence of (C1), (C2).* $d = \Phi(g)/Z_0$ is linear in $g$, so with (0)
$$m = \frac{\|\bar x\|^2}{Z_0}, \qquad N = \frac{\mathbb E\|\zeta\|^2}{Z_0}, \qquad \omega = 1. \tag{C3}$$
  *Test:* T6, $\omega = 0.996$ to $0.998$.
- *Assumption (C2′).* Each $Z_i$ is the same for every minibatch. *Test:* T6, spread 6–8% per matrix.
- *Consequence of (C1), (C2′).* The step is linear with gain $1/Z_i$ on matrix $i$, so
$$\omega = \frac{\sum_i \|\bar x_i\|^2/Z_i \,\big/ \sum_i \|\bar x_i\|^2}{\sum_i \mathbb E\|\zeta_i\|^2/Z_i \,\big/ \sum_i \mathbb E\|\zeta_i\|^2}. \tag{C4}$$
  Since $Z_i^2 = \|\Phi_i(\bar g)\|^2 + \mathbb E\|\Phi_i(\xi)\|^2$, matrices carrying more of the mean have larger $Z_i$, and $\omega < 1$ when the mean occupies fewer matrices than the noise.

  *Test:* T6, $\omega$ from 0.92 to 0.80.

## Appendix D. Selectivity for step maps that are odd at fixed state

Symbols used only here: $Q = \mathbb E[\zeta\zeta^\top]$; $K$, the Jacobian of the step map averaged over the noise (D.1); and the gain along a direction $v$,
$$\gamma(v) = \frac{\langle v, K v\rangle}{\|v\|^2}.$$

**D.1 $\omega$ as a ratio of gains.** PoLoRA applies its step map $F$ to the Nesterov input
$$z = \beta_1^2 h + c\, x, \qquad c = (1-\beta_1)(1+\beta_1),$$
so $d = F(z)$. Unrolling the buffer, $z$ weights the current gradient by $c$ and the gradient $k \ge 1$ steps back by
$$\beta_1^2(1-\beta_1)\beta_1^{k-1}.$$
The weights sum to 1, so along the trajectory $z = \bar x + \eta$ with noise covariance $s\,Q$, where
$$s = c^2 + \frac{\beta_1^4(1-\beta_1)}{1+\beta_1} \approx 0.071 \quad (\beta_1 = 0.9), \qquad \mathrm{SNR}_z = \frac{\|\bar x\|^2}{\mathbb E\|\eta\|^2} = \frac{\mathrm{SNR}_f}{s}.$$
Let $K = \mathbb E[\partial F/\partial z]$ over $\eta$.

- *Assumption (D1), odd step map.* $F(-z) = -F(z)$ at fixed preconditioner state. True by construction for normalised SGD, sign steps, polar steps, and Adam with its second moment fixed.
- *Exact under (D1).* $\mathbb E F(\eta) = 0$, so
$$\mathbb E F(\bar x + \eta) = \widetilde K \bar x, \qquad \widetilde K = \int_0^1 \mathbb E\bigl[\partial F(t\bar x + \eta)\bigr]\,dt. \tag{10}$$
- *Assumption (D2), Stein's identity for the current noise.* $\zeta$ enters $z$ with weight $c$, so
$$N = \mathbb E\langle \zeta, F(z)\rangle = c\,\operatorname{tr}(QK). \tag{11}$$
  Gaussian $\zeta$ is sufficient. *Test:* T2, passes at every rank. T3 is weak evidence for Gaussianity, since most one-dimensional projections of a high-dimensional distribution whose norm concentrates are close to Gaussian (Diaconis–Freedman).
- *Assumption (D3), weak mean in the step input.* $\mathrm{SNR}_z \ll 1$, so $\widetilde K \approx K$.

  *Test:* $\mathrm{SNR}_z$ is about 0.04 at the averaged weights and 0.4 at the iterate.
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

- The rank exponents over r16–r128 are −0.17 from (14) and −0.21 measured.
- At r256, where the key and value projections are narrower than $r$, (14) fails. $d_\mu$ stays near 1 on the $B^\top g$ side while $d_\sigma$ grows.

## Sources

| item | data | how to reproduce |
|---|---|---|
| Fit of (1), $S^*$ exponents (§7) | Llama: `results/frob_ema/`, `results/frob_ema_l40s/`, grid `sstar_collapse.load_grid()`. Qwen: `results/real_river/central_flow_arms.json` | `python scripts/analysis/sstar_powerlaw_fit.py` |
| Input-weighted norm $\rho$ (§12) | `results/assumption_tests/llama_S0.036/input_weighted_norm.json` | `python scripts/analysis/input_weighted_norm.py --adapters r<r>:<averaged adapter>,... --runs r<r>:<dir of step*/>` |
| Slope ratio for B1′ (Appendix B) | Llama grid `results/frob_ema{,_l40s}/` (`ema_eval` events) | `python scripts/analysis/b1prime_slopes.py` |
| Qwen measured $S^*$ | `logs/e9*_drained_adapters_qwen05*` | `docs/notes/shared_step_size_central_flow.md` §6.1 |
| Floor and $N$ (§7) | `results/step_response/resp_r*.json`, `results/tangent_noise/r*_hi.json` | `python scripts/analysis/step_response_exponents.py` |
| Mean path without the fit (§7) | `results/real_river/river_valley_5rank.json` | `scripts/analysis/real_river_valley.py --spec` |
| Selectivity against random factors (§8) | `results/projected_snr/profile_own_r*.json` | `scripts/analysis/projected_snr.py --profile r<rank> --random_twins` |
| Qwen (F1)–(F3), T1–T7 (§8, §10), notebook Figures 6, 8 | `results/assumption_tests/r{r}_{iterate256,ema2048}.json`, `per_matrix` | `lora_playground/assumption_probe.py`, `lora_playground/assumption_ema.py`; `python scripts/analysis/assumption_summary.py results/assumption_tests` |
| $\omega$ with the buffer resampled (§10, §11), notebook Figure 7 | `results/assumption_tests/r{r}_{ema2048,iterate}_synbuf.json` | `assumption_ema.py` mode `synbuf` |
| Llama drained floor, $\nu$ per rank, $\lambda$ from the optimum identity (§1, §7) | `results/frob_drain/r{16,256}.log`; grid `results/frob_ema{,_l40s}/`; $N$, $m$ from `results/assumption_tests/llama_S0.036/r{r}_ema_synbuf.json` | `.tmp_launch/llama_drain.sh <r> [S]`, then `python scripts/analysis/llama_floor_chain.py` |
| Llama $\omega$, $m/N$ (§11) | `results/assumption_tests/llama_S0.036/r{r}_ema_synbuf.json` | `scripts/diag/llama_omega_worker.sh <r> post` |
| Llama matched-loss pairs (§9) | `results/assumption_tests/llama_S0.036/r{128,256}_step1000_ema1024.json` | `scripts/diag/llama_matched_loss_worker.sh <r>` |
| Spectrum of $\bar g_i$ (§8) | `results/assumption_tests/llama_S0.036/gbar_spectrum_r{r}.json` | `scripts/analysis/gbar_spectrum.py` |
| Noise dimension $D$, and its Fisher counterpart (§11) | `results/assumption_tests/llama_S0.036/{noise,fisher}_dim_r{16,256}.json` | `scripts/analysis/noise_dim.py [--sample_labels]` |
| Merged-step $r_{\rm eff}$ (§12) | PoLoRA `results/assumption_tests/llama_S0.036/step_srank_r{16,64,256}.log`; DiMuon `results/assumption_tests/dimuon_srank/r{16,64,256}.log` (events `merged_spectrum`, `merged_step`) | `train_lora.py --merged_step_spectrum` |
| Noise factors (8a) (§9) | `results/assumption_tests/llama_S0.036/noise_factors.json` | `scripts/analysis/noise_factors.py` |
| (15) on the exact polar map (§11) | `results/assumption_tests/polar_gain.log` | `scripts/analysis/polar_gain.py` |
| Per-token logit error (§9) | `results/assumption_tests/llama_S0.036/token_error.json` | `scripts/analysis/token_error.py` |
| Per-token gain split and loss churn (§9) | `results/assumption_tests/llama_S0.036/gain_split.json` (from `noise_tokens.npz`) | `scripts/analysis/noise_factors.py --per_token_out`, `scripts/analysis/gain_split.py` |
| Swap of logit errors and networks (§9) | `results/assumption_tests/llama_S0.036/gain_swap.json`, `gain_swap_base.json` | `scripts/analysis/gain_swap.py [--with_base]` |
| Noise as Fisher, curvature change $E(r)$, truncations (§9) | `results/assumption_tests/llama_S0.036/fisher_check{,_base,_trunc}.json` | `scripts/analysis/fisher_check.py`, `scripts/analysis/truncate_adapter.py` |
| Training length: curvature, curvature along the adapter (§9) | `results/assumption_tests/llama_S0.036/tscan/{fisher_T1000,fisher_T4000,curvature_along}.json`, `fisher_T4000_r256only.log` | `~/.tmp_scripts/tscan_worker.sh`, `scripts/analysis/curvature_along.py` |
| Twin, keep and strip adapters (§9) | `/mnt/ceph/users/nghosh/lora_ckpt/e16_increments/twins/`, scored in `results/assumption_tests/llama_S0.036/tscan/{twin_curv,hybrid_curv}.json` | `python scripts/analysis/make_twins.py <factors_dir> <out_dir> <tags>`, then `scripts/analysis/fisher_check.py` |
| Fisher trace at the final residual stream, (9d) (§9) | `results/assumption_tests/llama_S0.036/tscan/top_curv.json` | `scripts/analysis/top_curv.py --adapters r16_s500:<file>,...,base:none` |
| Energy balance of the final residual stream, (9e) (§9) | `results/assumption_tests/llama_S0.036/tscan/residual_increments_r{16,256}{,_ds1}.json` | `scripts/analysis/residual_increments.py --chain <tag:file,...> [--data_seed 1]` |
| $m_{\rm res}$ over steps 4000–20000, OU refit (§9) | `results/assumption_tests/long_run/ou_m/m_r{16,256}.json` | `scripts/analysis/peft_to_factors.py` on `lora_ckpt/e17_long/r{16,256}_S0.036/adapters/step*`, then `.tmp_launch/ou_m_long.sh` |
| Drift and random walk of the adapter (§9) | adapters every 500 steps in `/mnt/ceph/users/nghosh/lora_ckpt/e16_increments/r{16,256}` | `scripts/analysis/increment_correlation.py --ref <independent adapter>` |
| Unit counts and (14) (§11) | Llama `results/assumption_tests/llama_S0.036/unit_counts_r{r}.json`; Qwen from `r{r}_ema2048.json` (`per_matrix` `A`, `B`) | `scripts/analysis/unit_counts.py` |
| Llama at shared $S$ (§8, §11) | `results/assumption_tests/llama_S0.036/r{r}_ema1024.json` | `scripts/analysis/mean_path_snr.py`; checks and admissible exponents `scripts/analysis/snr_consistency.py` |

Limits:
- one seed per rank,
- three step sizes per rank in the fits of (1),
- and a Llama split into $F$ and $\bar{\mathcal L}$ that moves with the averaging coefficient:

| averaging coefficient | floors |
|---|---|
| 0.995 | 3–19% larger |
