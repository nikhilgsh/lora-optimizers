# Rank dependence of the best merged step size

## 1. Question and summary

With the PoLoRA optimizer, the step size $S^*$ that minimises the eval loss after a fixed number of steps depends only weakly on the LoRA rank $r$. From r16 to r256 it falls by 13% on Llama-3.2-1B and by 21% on Qwen2.5-0.5B, rank exponents of −0.051 and −0.085. This note asks why the rank dependence is this weak.

Part I derives, under stated assumptions, that the rank exponent of $S^*$ is the rank exponent of a ratio $m/N$ of two gradient–step cross terms, divided by a sum of loss exponents $\kappa + \nu \approx 2$ to $3$. Part II collects the measurements that test each link. Part III lists what is open.

- **Derived (Part I).**
  - The floor equals $\tfrac S4 N$, where $N$ is the gradient noise passed into the step (§3).
  - The mean-path gain per unit $\ln S$ equals $S\,T\,m$, where $m$ is the mean gradient passed into the mean step (§4).
  - Hence $N \propto r^{\alpha}$, $m \propto r^{\beta}$, and $S^*$ is rank-free exactly when $m/N$ is (§5).
  - $m/N$ is the gradient's signal-to-noise ratio through the factors times an optimizer selectivity $\omega$ (§6).
- **Measured (Part II).**
  - The floor follows the rank dependence of $N$ (§7).
  - The mechanism is tested by measuring the rank exponent of $m/N$ at fixed $S$ from gradients, as the sum of the exponents of its three factors in (6a), and comparing it with $\beta-\alpha$ measured from the loss (§10).
  - On Qwen, on the mean path, the gradient side gives $-0.19$ after correcting for the drift of $S$ across ranks, against $-0.18$ from the measured exponent of $S^*$, so it predicts $S^* \propto r^{-0.09}$ against the measured $r^{-0.085}$ (§10).
  - On Llama at one shared $S$, the gradient's signal-to-noise ratio in weight space rises as $r^{+0.15}$ because the gradient noise falls with the loss. The two sides then agree only if the exponent of $\omega$ is between $-0.26$ and $-0.36$, which a running measurement will decide (§10).
  - Stein's identity, near-Gaussian noise and concentration of the step's normaliser hold.
- **Not yet established (Part III).** The exponent of $\omega$ on Llama at a shared $S$, the derivative of $m/N$ in $S$ measured from gradients, and the spread of every statistic between training seeds.

# Part I. Derivation

## 2. Setup and notation

- $r$: the LoRA rank. Each adapted weight matrix is $W_0 + BA$ with $B \in \mathbb R^{d_{\rm out}\times r}$, $A \in \mathbb R^{r\times d_{\rm in}}$.
- $\Delta w$: the change of all merged weights in one optimizer step, to first order $B\,dA + dB\,A$ per matrix.
- $S$: the step size, the Frobenius norm of $\Delta w$ per matrix, median over matrices. $u = -\Delta w/S$ is the step per unit $S$, and $\bar u = \mathbb E u$ its mean.
- $g$: the minibatch gradient with respect to the merged weights. $\bar g = \mathbb E g$ is its mean, $\xi = g - \bar g$ its noise and $C = \mathbb E[\xi\xi^\top]$ the noise covariance, with $\mathbb E$ over minibatches at fixed weights and fixed optimizer state.
- $x$: the factor gradient, the minibatch gradient with respect to the factors $A$ and $B$. By the chain rule through $W_0 + BA$, for each matrix
$$x = \Bigl(\frac{\partial \mathcal L_{\rm batch}}{\partial A},\ \frac{\partial \mathcal L_{\rm batch}}{\partial B}\Bigr) = \bigl(B^\top g,\ g A^\top\bigr), \qquad \bar x = \mathbb E x = \bigl(B^\top \bar g,\ \bar g A^\top\bigr), \qquad \zeta = x - \bar x = \bigl(B^\top \xi,\ \xi A^\top\bigr).$$
  $\bar x$ is the mean factor gradient and $\zeta$ its noise. Norms of $x$, $\bar x$, $\zeta$ are summed over both factors and all adapted matrices, for example $\|\bar x\|^2 = \sum \bigl(\|B^\top\bar g\|^2 + \|\bar g A^\top\|^2\bigr)$.
- $T$: the number of training steps. $\mathcal L(S, r)$: the eval loss after $T$ steps at constant step size $S$. $S^*(r) = \arg\min_S \mathcal L$.
- Rank exponents are taken at fixed $S$: "$X \propto r^{e}$" means $e = \partial \ln X/\partial \ln r$ with $S$ held fixed.
- **Where quantities are evaluated.**
  - The weights $w_t$ (the **iterate**) fluctuate around the mean path $\bar w_t$, with $\delta_t = w_t - \bar w_t$.
  - In Part I, $\bar g$, $\bar x$, $m$, $\mathrm{SNR}_f$ and $\omega$ are evaluated on the mean path, with the factors $A$, $B$ of the mean path.
  - At the iterate the mean gradient is instead
$$\bar g(w_t) = \bar g(\bar w_t) + H\delta_t,$$
  to first order, where $H$ is the Hessian and $H\delta_t$ the **pull back** towards the mean path. The pull back can be larger than $\bar g(\bar w_t)$.
  - The noise covariance changes only at first order in $\delta_t$, so $N$ is the same at the iterate and on the mean path to leading order.
  - Part II measures at three weight sets:
    - the iterate;
    - the **averaged weights**, an exponential average of the iterate with coefficient 0.99, a stand-in for the mean path;
    - the **drained weights**, the iterate after continuing at one tenth of the learning rate, another stand-in for the mean path.

Two cross terms between gradient and step carry the argument:

$$m = \langle \bar g,\ \bar u\rangle, \qquad N = \mathbb E\langle \xi,\ u - \bar u\rangle, \qquad \mathbb E\langle g, u\rangle = m + N. \tag{0}$$

- $m$ is the first-order loss decrease per unit $S$ that the mean step makes on the mean gradient.
- $N$ is the extra decrease the step appears to make on its own minibatch, because $u$ partly follows that minibatch's noise.
- The inner products can be taken in merged weights or in factor space, since $\langle g,\ B\,dA + dB\,A\rangle = \langle B^\top g, dA\rangle + \langle g A^\top, dB\rangle$ for every matrix.

**Two parts of the loss.** Noisy gradients make the weights fluctuate around a smoother trajectory, the **mean path** $\bar w_t$. Let $\bar{\mathcal L}$ be the eval loss on the mean path and $F = \mathcal L - \bar{\mathcal L}$ the **floor**, the loss the fluctuation costs. We model both as power laws in $S$ and $r$:

$$\bar{\mathcal L} - \mathcal L_0(r) \propto r^{\beta} S^{-\kappa}, \qquad F \propto r^{\alpha} S^{\nu}, \tag{1}$$

with $\mathcal L_0(r)$ independent of $S$, and $\kappa, \nu > 0$ the same at every rank.

- $\kappa$: how fast the mean-path excess falls with $S$, since a larger step travels further along the mean path.
- $\nu$: how fast the floor grows with $S$, since a larger step fluctuates more.
- $\alpha$, $\beta$: how the floor and the mean-path excess grow with rank.

Setting $\partial\mathcal L/\partial S = 0$ gives

$$S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}. \tag{2}$$

## 3. The floor: $N \propto r^{\alpha}$

Under a linear-response, quadratic-loss, small-step model without momentum (Appendix A),

$$F = \frac S4\, N. \tag{3}$$

The curvature of the loss cancels, so $F$ and $N$ have the same rank exponent: $N \propto r^{\alpha}$. Momentum correlates the noise across steps, which changes (3) by a factor that is the same at every rank and so leaves $N \propto r^{\alpha}$ unchanged.

## 4. The mean path: $m \propto r^{\beta}$

If the step direction at given weights does not depend on $S$ and the step is small (Appendix B), the mean path depends on $S$ and $T$ only through the product $S\,T$, and

$$-\frac{\partial\bar{\mathcal L}}{\partial \ln S} = S\,T\,m, \tag{4}$$

with $m$ evaluated at the end of the mean path, $\bar w_T$. The left side is proportional to $r^\beta S^{-\kappa}$ by (1), so at fixed $S$, $m \propto r^{\beta}$.

## 5. Rank exponent of $S^*$

By (2), (3) and (4),

$$\frac mN \propto r^{\beta-\alpha}, \qquad S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}. \tag{5}$$

$S^*$ is rank-free exactly when $m/N$ is rank-free at fixed $S$. Since $\mathbb E\langle g, u\rangle = m + N$ by (0), this is the same as $\langle \bar g, \bar u\rangle$ and $\mathbb E\langle g, u\rangle$ having the same rank exponent. A rank exponent of $m/N$ is divided by $\kappa + \nu$ in $S^*$.

Two consequences constrain how $m/N$ must be measured.

- At $S = S^*$ the optimum condition $-\partial\bar{\mathcal L}/\partial\ln S = \nu F$, with (3) and (4), fixes $m/N$ to the same value at every rank, so a measurement at each rank's own $S^*$ cannot show a rank dependence. The rank test needs $m/N$ at one $S$ shared by all ranks.
- $m$ in (4) is taken on the mean path. At the iterate the mean gradient contains the pull back $H\delta_t$ (§2), so $\langle \bar g, \bar u\rangle$ measured there is not the $m$ of (4).

## 6. What $m/N$ depends on

**Factors and optimizer.** Define the signal-to-noise ratio of the gradient through the factors, and the **optimizer selectivity** $\omega$, by

$$\mathrm{SNR}_f = \frac{\|\bar x\|^2}{\mathbb E\|\zeta\|^2}, \qquad \frac mN = \mathrm{SNR}_f \cdot \omega, \tag{6}$$

with norms summed over the adapted matrices. $\mathrm{SNR}_f$ depends only on the gradient and the factors. $\omega$ is the step's response to the mean factor gradient per unit of its energy, divided by its response to the noise per unit of noise energy, so it depends on how the optimizer turns the factor gradient into a step.

**Why $\mathrm{SNR}_f$ is rank-free.** For matrix $i$ write $b_{ik}$ and $a_{ik}$ for the $k$-th column of $B_i$ and row of $A_i$.

- *Exact.* Each factor direction contributes one term to the mean and one to the noise energy,
$$\|\bar x_i\|^2 = \sum_{k=1}^{r} \bigl(b_{ik}^\top \bar g_i\bar g_i^\top b_{ik} + a_{ik}^\top \bar g_i^\top\bar g_i\, a_{ik}\bigr), \qquad \mathbb E\|\zeta_i\|^2 = \sum_{k=1}^{r} \bigl(b_{ik}^\top \mathbb E[\xi_i\xi_i^\top]\, b_{ik} + a_{ik}^\top \mathbb E[\xi_i^\top\xi_i]\, a_{ik}\bigr). \tag{7}$$
- *Definitions.* The factor weight of matrix $i$, its signal-to-noise ratio in weight space, and its share of the weight-space noise:
$$\lambda_i = \sum_{k=1}^{r}\Bigl(\frac{\|b_{ik}\|^2}{d_{\rm out}} + \frac{\|a_{ik}\|^2}{d_{\rm in}}\Bigr), \qquad \mathrm{SNR}_i = \frac{\|\bar g_i\|^2}{\mathbb E\|\xi_i\|^2}, \qquad \pi_i = \frac{\mathbb E\|\xi_i\|^2}{\sum_j \mathbb E\|\xi_j\|^2}. \tag{8}$$
- *Assumption (F1).* The factors take up mean and noise as random directions with the same norms would, on average over each matrix, so that $\mathrm{SNR}_f = \widehat{\mathrm{SNR}}_f$ with
$$\widehat{\mathrm{SNR}}_f = \frac{\sum_i \lambda_i \|\bar g_i\|^2}{\sum_i \lambda_i\, \mathbb E\|\xi_i\|^2} = \frac{\sum_i \pi_i\, \lambda_i\, \mathrm{SNR}_i}{\sum_i \pi_i\, \lambda_i}, \tag{9}$$
  an average of the per-matrix ratios $\mathrm{SNR}_i$ in which matrix $i$ counts in proportion to its noise share $\pi_i$ times its factor weight $\lambda_i$.
  - *Sufficient:* the directions of the $b_{ik}$ and $a_{ik}$ are uniformly random and independent of $\bar g_i$, $\xi_i$ and the norms, since then each term of (7) has expectation $\|b_{ik}\|^2/d_{\rm out}$ or $\|a_{ik}\|^2/d_{\rm in}$ times the trace of its matrix.
  - *Test:* $\widehat{\mathrm{SNR}}_f$ against the measured $\mathrm{SNR}_f$ (§8). Holds within 11% at the iterate and within 3.5% at the averaged weights, with no rank trend.
  - *Why small $r$ suffices (concentration).* Each term of (7) is a quadratic form of the gradient along one factor direction. For random directions its relative spread is about $\sqrt{2/d_{\rm eff}}$, with $d_{\rm eff}$ the effective dimension of the matrix it samples ($\bar g_i\bar g_i^\top$, or the noise covariance). Averaging the $r$ directions of a matrix and then the $L$ adapted matrices gives a relative error in $\widehat{\mathrm{SNR}}_f$ of order
$$\sqrt{\frac{2}{r\, d_{\rm eff}\, L}}, \tag{9b}$$
    so the number of samples is $r\,d_{\rm eff}\,L$, in the thousands already at $r = 16$ with $L = 168$. *Test:* the spread of the per-matrix uptake ratios falls as $r^{-1/2}$ (§8).
- *Exact.* Let $\mathrm{SNR}_W = \sum_i \|\bar g_i\|^2 / \sum_i \mathbb E\|\xi_i\|^2$ be the gradient's signal-to-noise ratio pooled over the adapted matrices in weight space. Then
$$\widehat{\mathrm{SNR}}_f = \mathrm{SNR}_W\,(1 + \rho), \qquad \rho = \frac{\sum_i \pi_i\,\bigl(\tfrac{\lambda_i}{\bar\lambda} - 1\bigr)\bigl(\mathrm{SNR}_i - \mathrm{SNR}_W\bigr)}{\mathrm{SNR}_W}, \qquad \bar\lambda = \sum_i \pi_i \lambda_i. \tag{9a}$$
  Since $\mathrm{SNR}_W = \sum_i \pi_i\,\mathrm{SNR}_i$, $\widehat{\mathrm{SNR}}_f$ re-weights the same average by the factor weights, and $\rho$ is the relative change this causes: the $\pi$-weighted covariance between $\lambda_i$ and $\mathrm{SNR}_i$.
- *Assumption (F2), factor weights unrelated to signal-to-noise ratio.* $\rho \approx 0$.
  - *Meaning:* the matrices whose factors are large are not systematically the ones whose gradient has more signal per unit noise, so weighting by $\lambda_i$ leaves the average unchanged.
  - *Motivation:* the factor sizes are set by initialisation, matrix shape and the shared step size, none of which refers to $\mathrm{SNR}_i$. If $\lambda_i$ and $\mathrm{SNR}_i$ are unrelated across the adapted matrices, $\rho$ is a sample covariance of order (spread of $\lambda_i$)·(spread of $\mathrm{SNR}_i$) divided by the square root of the number of matrices, about 0.01 here.
  - *Test:* §8. Holds: $\rho$ between $-0.06$ and $0$ at every rank.
- *Assumption (F3), mean-field convergence of the gradient statistics.* At the ranks used, the weight-space statistics $\|\bar g_i\|^2$ and $\mathbb E\|\xi_i\|^2$, and with them $\mathrm{SNR}_W$, are close to their limit as $r \to \infty$. They depend on $r$ only through a correction small compared with the rank dependence of $\omega$. We treat this as an empirical property.
  - *Heuristic (mean field):* take the matrix widths $d_{\rm in}, d_{\rm out} \to \infty$ first, so that the adapter never fills the rank of its matrix, and then $r \to \infty$.
  - Everything the base model receives from the adapter, $B A a = \sum_{k=1}^r b_k\,(a_k^\top a)$ for an activation $a$, is then a sum over $r$ components.
  - Under a step rule that changes it by a rank-free amount per step, the Master Theorem of Tensor Programs (Yang, arXiv 2009.10685, Theorem 2.10) suggests that such quantities, and the training trajectory they drive, approach deterministic limits as $r$ grows, with corrections that shrink with $r$.
  - *Size of the correction.* If the corrections are set by a small effective dimension, as in (9b), each statistic $X$ follows
$$X(r) = X_\infty\,\bigl(1 + c\,r^{-a}\bigr) \tag{9c}$$
    with $|c|$ of order 1 and $a$ between $1/2$ and 1, so the correction is at most a few percent at $r = 16$.
  - *Not a proof:* whether PoLoRA's step fits a tensor program is not shown.
  - *Test:* §8. Holds on Qwen at the iterate (rank exponent of $\mathrm{SNR}_W$ $0.000$ over r16–r128; $\|\bar g_i\|^2$ and $\mathbb E\|\xi_i\|^2$ within $\pm 0.05$ per module type) and at the averaged weights, where fits of (9c) give corrections of 3% to 9% at r16 and below 1% at r256.
  - *Test on Llama at one shared $S$* (§10). Fails. $\mathrm{SNR}_W \propto r^{+0.15}$, because the noise energy falls with the loss reached, and (9c) gives a correction of 33–61% at r16.
- *Result.* Under (F1)–(F3), $\mathrm{SNR}_f \approx \mathrm{SNR}_W$, close to its large-rank limit, and the factor norms drop out.

**What the conclusion needs.** By (6), exactly,
$$\frac mN = \mathrm{SNR}_W\cdot\frac{\mathrm{SNR}_f}{\mathrm{SNR}_W}\cdot\omega, \tag{6a}$$
where $\mathrm{SNR}_f/\mathrm{SNR}_W = (\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f)\,(1+\rho)$ by (9a). By (5) the rank exponent of $m/N$ at fixed $S$ is $\beta-\alpha$, so $\beta-\alpha$ is the sum of the rank exponents of the three factors of (6a).
- (6a) is an identity, so it explains the rank dependence of $S^*$ only when the three exponents are measured from gradients and $\beta-\alpha$ independently from the loss, by the fit of (1) or by $(\kappa+\nu)$ times the measured exponent of $S^*$. We compare the two in §10.
- (F1)–(F3) are sufficient conditions for the first two factors to be rank-free, which puts all of $\beta-\alpha$ into the exponent of $\omega$. The comparison needs only exponents, so the tests below are of trends in $r$, not of equalities at each rank.

**Robust form of the tests.**
- *Scatter of (F1).* The effective number of matrices that carry the mean is
$$n_{\rm eff} = \frac{\bigl(\sum_i \lambda_i\|\bar g_i\|^2\bigr)^2}{\sum_i \bigl(\lambda_i\|\bar g_i\|^2\bigr)^2}.$$
  For one realisation of the factors, the argument of (9b) with $d_{\rm eff}\approx 1$ gives a relative scatter of $\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f$ around 1 of about $\sqrt{2/(r\,n_{\rm eff})}$. (F1) fails only if $\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f$ trends in $r$ or departs from 1 by several times this scatter.
- *Admissible exponents.* The quoted estimate of a rank exponent is the Theil–Sen slope, the median of the slopes between pairs of ranks. It is admissible when it moves by at most 0.05 under each of four perturbations:
  - one rank left out;
  - the most influential matrix removed at every rank;
  - least squares instead of Theil–Sen;
  - the two end ranks only.

  Divided by $\kappa+\nu$, a change of 0.05 is 0.02 in the exponent of $S^*$, below what the $S^*$ grid resolves. An exponent that is not admissible is quoted only as the interval the perturbations span.
- *Error bars.* The jackknife over minibatch draws measures draw noise only. The scatter between ranks also contains the difference between training runs, which the reduced $\chi^2$ of the rank fit measures.

**A generic step (Appendix C).** For normalised SGD on the factors with one norm over all matrices, $\omega = 1$ (C3). With one norm per matrix, $\omega < 1$ when the mean is concentrated in fewer matrices than the noise (C4).

**Step rules that normalise their input (Appendix D).**
- *Consequence of (D1)–(D3).* $\omega$ is $1/c$ times the step's gain along $\bar x$ divided by its noise-weighted average gain.
- *Consequence of (D4) and (D5).* For a step that divides each unit of its input (coordinates for Adam, singular directions for a polar step) by that unit's root-mean-square size, the gain ratio $G$ is below 1 when the mean is concentrated in fewer units than the noise.
- *Consequence of (D4) and (D5).* $\omega$ depends on $r$ only through $d_\mu/d_\sigma$, the ratio of the numbers of units occupied by the mean and by the noise (14). At the iterate, in factor space, $d_\mu$ stays near 1 while $d_\sigma$ grows as $r^{0.42}$ on one side, which predicts the measured $\omega \propto r^{-0.21}$ (Appendix D.3).

**Momentum.** With momentum the step is an odd function of PoLoRA's Nesterov input $z = \beta_1^2 h + (1-\beta_1)(1+\beta_1)\,x$, built from the momentum buffer $h$ and the current factor gradient (Appendix D.1). Equations (0), (4) and (6) hold with this step, and (3) holds up to a factor that is the same at every rank (§3).

**Noise distribution.**
- Equations (0) to (6) assume nothing about the distribution of the noise beyond the independence assumption of Appendix A.
- Appendix D uses Stein's identity, which Gaussian noise implies but does not require.
- Minibatch gradient noise need not be Gaussian at a batch of 16 sequences: Panigrahi et al. (arXiv 1910.09626) find Gaussian one-dimensional projections at batch 256 and above early in training, not at batch 32.

# Part II. Measurements

- All measurements use PoLoRA on OpenMathInstruct-2, one seed per rank.
- The Qwen runs use Qwen2.5-0.5B, a batch of 16 sequences of 2048 tokens, and 2000 steps at a constant learning rate per rank, followed by a 500-step drain at one tenth of it.
- The runs hold the learning rate fixed, not $S$, so $S$ drifts as the factor norms grow.
- Exponents on Qwen are fitted over r16–r128 unless stated, because the key and value projections of Qwen2.5-0.5B are 128 wide.

## 7. The power law, the floor and the mean path

**Fit of (1)** to measured $F$ and $\bar{\mathcal L}$, with $\kappa$ and $\nu$ shared across ranks:

| model, ranks | $\alpha$ | $\beta$ | $\kappa$ | $\nu$ | $(\beta-\alpha)/(\kappa+\nu)$ | measured exponent of $S^*$ |
|---|---|---|---|---|---|---|
| Llama-3.2-1B, r16–r256 | 0.12 | 0.07 | 2.06 | 0.86 | −0.016 | −0.051 |
| Qwen2.5-0.5B, r16–r128 | 0.18 | 0.12 | 1.17 | 0.98 | −0.032 | −0.085 (r16–r256) |

- The fit reproduces the loss closely (root-mean-square error 4.6% in $\ln F$ and $2\times10^{-4}$ in $\bar{\mathcal L}$ on Llama) and predicts $S^*$ within 7% at every Llama rank (ratio of predicted to observed 0.93 to 1.03), and within 3% at Qwen r16.
- Its rank exponent of $S^*$ is smaller than the observed one (−0.016 against −0.051 on Llama). Over r16–r256 that difference is 13% of $S^*$, comparable to the per-rank error, so the fit cannot resolve rank exponents of $S^*$ below about 0.03 in magnitude.
- Fitted separately at each rank, $\kappa$ ranges from 1.3 to 2.6 on Llama and from 1.0 to 1.6 on Qwen, and $\nu$ from 0.76 to 0.95 and from 0.89 to 1.09. Exponents that change with rank add rank dependence to $S^*$ beyond (2).
- $\beta$ trades off against the free offset $\mathcal L_0(r)$ in the fit, and its uncertainty is comparable to $\beta - \alpha$.

**Floor, test of (3)** (floor from the drained weights, $N$ at the iterate). On Qwen the measured floor divided by $\tfrac S4 N$ is 1.32, 1.17, 1.23, 1.21 and 1.16 at r16 to r256, close to constant in rank. So the floor grows with rank as $N$ does: $N \propto r^{0.23}$, against the fitted $\alpha = 0.18$.

**Mean path, without the fit** (drained weights).
- The change of the drained loss between two learning rates a factor 2 apart, divided by the distance moved, has rank exponent 0.19 at first order and 0.25 including the second-order term.
- This estimates $\beta$ without the fit of (1). It is close to the exponent 0.23 of $N$, so $\beta \approx \alpha$, and larger than the fitted $\beta = 0.12$.

## 8. Signal-to-noise ratio through the factors

This tests (9) at fixed factor norms, against random directions (§6). The selectivity of the trained factors is the ratio of $\mathrm{SNR}_f$ for the trained factors to its value for random factors with the same norms, so random factors give 1. At each rank's step-2000 iterate on Qwen:

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| selectivity | 1.07 ± 0.08 | 1.01 ± 0.12 | 0.99 ± 0.08 | 0.97 ± 0.08 | 0.98 ± 0.08 |

From the step-response probe's 64 minibatch draws at the step-2000 iterate, with the mean-gradient energy corrected for its bias of one $n$-th of the noise energy, $\mathrm{SNR}_f$ is 0.0224, 0.0289, 0.0227 and 0.0235 at r16, r32, r64 and r256, a rank exponent of −0.01.

**Test of (F1)** (iterate, step 2500, 256 minibatch draws, standard errors from four groups of draws). Per matrix, the uptake ratios $\|\bar x_i\|^2/(\lambda_i\|\bar g_i\|^2)$ and $\mathbb E\|\zeta_i\|^2/(\lambda_i\,\mathbb E\|\xi_i\|^2)$, noise-weighted medians, and the measured $\mathrm{SNR}_f$ divided by its prediction $\widehat{\mathrm{SNR}}_f$ from (9):

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| uptake, mean | 0.77 | 0.65 | 0.56 | 0.57 | 0.87 |
| uptake, noise | 0.72 | 0.70 | 0.66 | 0.65 | 0.90 |
| $\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f$ | 1.03 ± 0.04 | 0.96 ± 0.02 | 0.95 ± 0.01 | 0.89 ± 0.003 | 1.00 ± 0.003 |

- (F1) holds, with $\widehat{\mathrm{SNR}}_f$ within 11% of $\mathrm{SNR}_f$ at every rank.
- The per-matrix uptake ratios scatter around their mean, and the scatter shrinks as (9b) predicts. Standard deviation of the log uptake ratio across matrices:

| rank | 16 | 32 | 64 | 128 | 256 | exponent |
|---|---|---|---|---|---|---|
| mean | 0.84 | 0.67 | 0.49 | 0.38 | 0.21 | −0.48 |
| noise | 0.62 | 0.48 | 0.33 | 0.22 | 0.12 | −0.60 |
| $\sqrt{2/r}$ | 0.35 | 0.25 | 0.18 | 0.13 | 0.09 | −0.50 |

  Pooled over the 168 matrices, the mean row gives an error in $\widehat{\mathrm{SNR}}_f$ of about 6% at r16 and 1.6% at r256, matching the last row of the table above.
- The uptake rows show why the random-direction picture is only sufficient: the trained factors take up less of both the mean and the noise than random directions with the same norms, by matching factors that cancel in (9).

**Tests of (F2) and (F3)** (same probe, weight-space gradient of every matrix recorded):

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| $\mathrm{SNR}_W$ | 0.0340 | 0.0391 | 0.0371 | 0.0346 | 0.0338 |
| $\rho$ | −0.056 | −0.038 | −0.001 | −0.023 | −0.028 |

- (F2) holds, though the factor weights are not independent of the gradient statistics: across matrices $\lambda_i$ is anti-correlated with the noise energy $\mathbb E\|\xi_i\|^2$ (Spearman −0.52 at r16, −0.05 at r256) and with $\|\bar g_i\|^2$, in a way that largely cancels in the ratio $\mathrm{SNR}_i$.
- (F3) holds, and so does its stronger per-matrix form: $\|\bar g_i\|^2$ and $\mathbb E\|\xi_i\|^2$ each have rank exponents between −0.05 and +0.02 for every module type (r16–r128).

**Test of (9c)** (averaged weights, 2048 minibatch draws per rank):

| rank | 16 | 32 | 64 | 128 | 256 | correction at r16 from (9c) |
|---|---|---|---|---|---|---|
| $\sum_i\|\bar g_i\|^2$ | 6.07e-3 | 6.28e-3 | 6.27e-3 | 6.03e-3 | 6.40e-3 | −3% |
| $\sum_i\mathbb E\|\xi_i\|^2$ | 1.838 | 1.819 | 1.775 | 1.741 | 1.735 | +6% |
| $\mathrm{SNR}_W$ | 0.00331 | 0.00345 | 0.00353 | 0.00347 | 0.00369 | −9% |

- Fits of (9c) with $a = 1$ give $|c|$ between 0.4 and 1.4. Five ranks do not separate $a = 1/2$ from $a = 1$.
- The small effective dimension is not the rank of the learned update: the participation ratio of the singular values of $B_iA_i$ is 0.6 to 0.9 times $r$ at every rank, at the averaged weights. It matches instead the near rank-one mean factor gradient of T1 (§9).

- The trained factors take up mean gradient and noise in the same proportion as random factors at every rank, as a total, so by (6) the rank dependence of $m/N$ is that of $\omega$.
- At the averaged weights, with 2048 minibatch draws, $\mathrm{SNR}_f$ is 0.00307, 0.00335, 0.00324, 0.00310 and 0.00356 (standard errors about 0.0001) at r16 to r256, a rank exponent of $+0.03$, and $\widehat{\mathrm{SNR}}_f$ is within 10% of it.

## 9. Tests of $\omega$ and of the assumptions

**First estimates, at the iterate.**
- The step-response probe at each rank's step-2000 checkpoint gives $\omega$ between 0.1 and 0.46, so $\omega < 1$, as Appendix D expects for a polar step.
- These estimates cannot give the rank exponent of $\omega$, for the two reasons of §5: each rank was probed at its own learning rate, near its own $S^*$, and $m$ was taken at the iterate.

**Tests at step 2500.** Each rank was continued from step 2000 to step 2500 at its own learning rate, keeping an average of the weights (coefficient 0.99). At step 2500 the probe used the optimizer state with either the iterate weights or the averaged weights, 64 minibatch draws, and 16 draws for the directional derivatives.

| test | what it checks | result |
|---|---|---|
| T1 singular spectrum of $\bar x$ per matrix | the condition of Appendix D for a rank-free $\omega$ | iterate: fails; the stable rank of $B^\top\bar g$ is 1.0 at every rank, that of $\bar g A^\top$ falls from 1.9 to 1.3, and the top direction's signal-to-noise ratio grows $\propto r^{1.0}$ to $r^{1.2}$. Averaged weights (2048 draws): fails the same way, stable ranks 1.2 and 2.2 to 1.4, top-direction ratio $\propto r^{1.0}$ to $r^{1.3}$ (notebook Figure 6) |
| T2 $\omega$ from directional derivatives of the step | $\omega$ directly | iterate: 0.43 to 0.21, rank exponent −0.21; averaged weights: 0.72 to 0.38, −0.16 (r16–r128, standard error about 0.08); with 2048 draws 0.56 to 0.41, −0.08 (r16–r128) and −0.10 (r16–r256), standard error 0.01 |
| T2 also: $\mathbb E\langle\zeta, (\partial u/\partial x)\,\zeta\rangle / N$ | Stein's identity, (D2) of Appendix D | 1.00 to 1.06 at every rank, at the iterate and the averaged weights |
| T3 Shapiro–Wilk on one-dimensional projections of the noise | Gaussian projections along random directions and along $\bar x$ (weak evidence, Appendix D) | 81–100% of 16 random directions pass at $p > 0.05$, both weight sets |
| T4 spread of PoLoRA's $\lVert\Delta w\rVert$ over minibatch draws | concentration of PoLoRA's step norm | relative spread 0.1% in total, 1.1–1.5% per matrix, both weight sets |
| T7 share of the mean's and of the noise's energy in its top $d_\mu$, $d_\sigma$ units, from the T1 spectra | (D5) of Appendix D, shape invariance | mean 0.86 to 0.78, noise 0.89 to 0.76 from r16 to r256, iterate |
| T6 $\omega$ for normalised SGD on the factors, computed from the same draws (iterate, 256 draws) | Appendix C | one normaliser over all matrices: 0.996 to 0.998 at every rank; one normaliser per matrix: 0.92 falling to 0.80–0.82, $\propto r^{-0.08}$ (r16–r128); spread of the normaliser 5–7% |
| T5 $S\,T\,m$ divided by the measured mean-path gain | the rank dependence of (4) | flat in rank to r128 at the averaged weights |

- $\omega$ in T2 removes the estimation noise of $\bar x$ from its 63 other draws, which is half of $\bar x$'s energy at the iterate.
- At the averaged weights the rank exponent of the gain ratio from T2 agrees with that of $(m/N)/\mathrm{SNR}_f$ from the same draws: $r^{-0.16}$ for both (r16–r128). Both use the momentum buffer as checkpointed.
**$\omega$ with the momentum buffer resampled** (step 2500, 256 draws per rank; the buffer at each draw is replaced by a synthetic one with the buffer's mean and noise along the trajectory, Appendix D.1):

| rank | 16 | 32 | 64 | 128 | 256 | exponent r16–r128 |
|---|---|---|---|---|---|---|
| $\omega$, averaged weights | 2.63 | 2.23 | 2.15 | 2.06 | 1.79 | −0.11 |
| $\omega$ from (12), averaged weights | 3.31 | 2.86 | 2.76 | 2.63 | 2.27 | −0.11 |
| $\omega$, iterate | 1.74 | 1.43 | 1.17 | 1.13 | 0.93 | −0.22 |
| $\omega$ from (12), iterate | 1.55 | 1.26 | 1.07 | 1.05 | 0.85 | −0.19 |

- Standard errors are about 0.01 at every entry.
- $\omega$ from (12) and the direct $\omega = (m/N)/\mathrm{SNR}_f$ agree in rank exponent at both weight sets and differ in level by 10–25%.
- At the averaged weights the checkpointed buffer already has the statistics of the synthetic one, and freezing it changes $m/N$ by about 10%. At the iterate it has almost no component along $\bar x$, because most of $\bar x$ there is the pull back, which enters the step only through the current gradient.

- By (5), $\omega \propto r^{-0.12}$ on the mean path gives $S^* \propto r^{-0.12/2.15} = r^{-0.06}$ on Qwen, against the measured $r^{-0.085}$.
- At the iterate the mean gradient includes the pull back towards the mean path. $\mathrm{SNR}_f$ is 0.026–0.032 at the iterate and 0.0021–0.0031 at the averaged weights, so about 90% of $\bar x$ at the iterate is the pull back. T1 and T2 at the iterate therefore describe the pull back more than the mean-path gradient.
- At the averaged weights $\mathrm{SNR}_f$ is below the bias correction $1/64$, so with 64 draws T1 and T2 there are dominated by estimation noise. The 2048-draw rows above resolve them.

## 10. The rank exponent of $m/N$ from gradients and from the loss

**Qwen, own learning rate per rank** (averaged weights, step 2500, buffer resampled, 2048 + 256 draws, r16–r128):

| quantity | rank exponent |
|---|---|
| $\mathrm{SNR}_W$ | $+0.02$ |
| $\mathrm{SNR}_f/\mathrm{SNR}_W$ | $-0.03$ |
| $\omega$ | $-0.11$ |
| sum of the three | $-0.11$ |
| $m/N$, measured directly | $-0.11$ |
| the median step $S$, which drifts across ranks | $-0.04$ |
| $m/N$ at fixed $S$: its exponent plus $(\kappa+\nu)$ times that of $S$ | $-0.19$ |
| $\beta-\alpha$ from the fit of (1) | $-0.06$ |
| $\beta-\alpha$ from $(\kappa+\nu)$ times the measured exponent of $S^*$ (r16–r256) | $-0.18$ |

- The runs hold the learning rate fixed, so $S$ falls slightly with rank. The correction to fixed $S$ uses $m/N \propto S^{-(\kappa+\nu)}$ from (1) with $\kappa+\nu = 2.15$, an assumption not yet tested from gradients.
- With it the gradient side predicts $S^* \propto r^{-0.09}$, against the measured $r^{-0.085}$. The fit of (1) gives a smaller $\beta-\alpha$, within its uncertainty (§7).
- The exponent of $\mathrm{SNR}_W$ is admissible at $+0.03$. That of $\mathrm{SNR}_f$ is not admissible, but its interval $[-0.06, +0.04]$ stays near 0.

**Llama, one $S = 0.036$ shared by all ranks** (averaged weights with coefficient 0.99 after 2000 steps, 1024 draws per rank in 8 groups):

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| train loss | 0.456 | 0.442 | 0.432 | 0.424 | 0.417 |
| $\mathrm{SNR}_W$ ($\times 10^{-2}$) | 1.06 | 1.30 | 1.22 | 1.42 | 1.66 |
| $\mathrm{SNR}_f$ ($\times 10^{-2}$) | 0.90 | 0.84 | 0.92 | 1.36 | 1.65 |
| $\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f$ | 0.91 | 0.70 | 0.79 | 0.99 | 1.01 |
| $1+\rho$ | 0.93 | 0.93 | 0.95 | 0.97 | 0.98 |
| $\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f$ without layer-1 `down_proj` | 0.93 | 0.96 | 1.00 | 0.99 | 1.04 |

- Jackknife standard errors are 3–6% of each entry. The reduced $\chi^2$ of the rank fits is 7 for $\mathrm{SNR}_W$ and 13 for $\mathrm{SNR}_f$, so most of the scatter between ranks is the difference between training runs, not draw noise.
- *Concentration of the mean.* $n_{\rm eff}$ is 2.8–3.4 of 112 matrices, against 37–49 of 168 on Qwen. Layer 1's `down_proj` carries 54–59% of $\sum_i\lambda_i\|\bar g_i\|^2$ at every rank, and its uptake $\|\bar x_i\|^2/(\lambda_i\|\bar g_i\|^2)$ is 1.24, 0.62, 0.70, 1.04 and 1.00 from r16 to r256. The low uptake of this one matrix at r32 and r64 produces the dip of $\mathrm{SNR}_f$ there.
- *(F1)* holds in the robust sense.
  - With $n_{\rm eff} = 3$ the expected scatter $\sqrt{2/(r\,n_{\rm eff})}$ is 0.20, 0.14 and 0.10 at r16, r32 and r64, so the deviations at r32 and r64 are about twice the expected scatter.
  - The deviations change sign between ranks and vanish at r128 and r256, so they show no trend in $r$.
  - Without layer-1 `down_proj`, $\mathrm{SNR}_f/\widehat{\mathrm{SNR}}_f$ is within 7% of 1 at every rank.
- *(F2)* holds, with $\rho$ between $-0.07$ and $-0.02$.
- *(F3)* fails at this $S$. The exponent of $\mathrm{SNR}_W$, $+0.15$, is admissible, with interval $[+0.12, +0.19]$, and is $+0.18$ without layer-1 `down_proj`.
  - The mean energy is flat, $\sum_i\|\bar g_i\|^2 \propto r^{+0.04\pm0.03}$.
  - The noise energy $\sum_i\mathbb E\|\xi_i\|^2$ falls monotonically, 2.34, 2.13, 1.98, 1.86, 1.76, by $r^{-0.06}$ to $r^{-0.11}$ in every module type. Across ranks it scales as $\mathcal L_{\rm train}^{3.2}$, where $\mathcal L_{\rm train}$ is the train loss in the table.
  - (9c) fits the noise energy with a correction at r16 of 33% ($a = 1$) to 61% (free $a = 0.38$), against 3–9% on Qwen. The statistics still approach a large-rank limit, but at these ranks they are not close to it.
- The exponent of $\mathrm{SNR}_f/\mathrm{SNR}_W$ is $+0.06$ from the end ranks and $+0.04$ without layer-1 `down_proj`. Over all matrices the Theil–Sen estimate, $+0.13$, is not admissible.
- *Consequence for (6a).* The exponents of the first two factors add to about $+0.21$, while $\beta-\alpha$ is $-0.05$ from the fit and $-0.051\times 2.92 = -0.15$ from $S^*$. (6a) then requires the exponent of $\omega$ to be between $-0.26$ and $-0.36$ on Llama, against $-0.11$ on Qwen.

**Running on Llama.**
- $\omega$ and $m/N$ at $S = 0.036$ with the buffer resampled, whose rank exponents decide (6a) for Llama.
- The same at $S = 0.051$, which gives $\partial\ln(m/N)/\partial\ln S$ from gradients, predicted to be $-(\kappa+\nu) = -2.9$, and a second estimate of every exponent.
- A second training seed at r32 and r128 at $S = 0.036$, which measures the spread between runs directly.

# Part III. Open gaps

Gaps, in the order they would change the conclusion:

1. **$\omega$ on Llama at a shared $S$** (running, §10). (6a) holds on Llama only if $\omega \propto r^{-0.3}$ roughly.
2. **$S$-dependence of $m/N$ from gradients** (running on Llama). The Qwen correction to fixed $S$ and the comparison through $\kappa+\nu$ both assume $m/N \propto S^{-(\kappa+\nu)}$.
3. **Seeds.** Each rank has one training run, so the spread between runs is estimated only from the scatter between ranks. A second seed at two Llama ranks is running.
4. **Scope.** Qwen at a shared $S$ is measured only through the drift correction, and AdamW not at all.

## Appendix A. The floor, equation (3)

Symbols used only here: $J = \partial u/\partial g$, the response of the step to the current minibatch gradient with optimizer state fixed; $H$, the Hessian of the expected loss; $\delta_t = w_t - \bar w_t$ with stationary covariance $\Sigma$. Then $u - \mathbb E u = J\xi$ and $N = \operatorname{tr}(JC)$.

Assumptions:
- (A1) linear response, $u_t = \bar u(\bar w_t) + J\,(g_t - \bar g(\bar w_t))$ with $J$ fixed over the window;
- (A2) quadratic loss around the mean path, with the same Hessian for the eval and the training loss;
- (A3) small step, $S\|JH\| \ll 1$;
- (A4) $J$ symmetric;
- (A5) $\xi_t$ independent of $\delta_t$ and of earlier noise, which momentum violates (§3);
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

The Jacobian of a polar step is singular, since a step that normalises its input does not change when the input is rescaled, so $J^{+}$ is its pseudo-inverse. The step is valid because $\Sigma$ lies in the range of $J$.

How far the assumptions hold on Qwen:
- A1: the step's noise is about as large as its mean, which strains linear response for a polar step.
- A3: $S$ times the largest curvature seen by the step is between about 0.1 and 0.6, so it holds only marginally.
- A6: about half of the noise energy lies at curvatures below one hundredth of the largest, where stationarity may not be reached within the run.

## Appendix B. The mean path, equation (4)

Assumptions:
- (B1) the mean step $\bar u(w)$ at given weights does not depend on $S$;
- (B2) small steps, so the mean path $\bar w_{t+1} = \bar w_t - S\,\bar u(\bar w_t)$ follows the flow $d\bar w/d\tau = -\bar u(\bar w)$ in $\tau = S\,t$;
- (B3) the gradient of the eval loss on the mean path equals $\bar g$, the expected training gradient;
- (B4) $S$ is constant over the run.

By (B1), (B2) and (B4) the eval loss at the end of the mean path is a function of $\tau = S\,T$ alone, $\bar{\mathcal L}(S, T) = \ell(S\,T)$. Along the flow, $\ell'(\tau) = \langle \bar g, d\bar w/d\tau\rangle = -\langle \bar g, \bar u\rangle = -m$ by (B3), so

$$-\frac{\partial\bar{\mathcal L}}{\partial\ln S} = -S\,T\,\ell'(S\,T) = S\,T\,m.$$

B1 holds for a normalised step once the optimizer state has adapted to the current weights. The state lags the weights by a number of steps, about $1/(1-\beta_1)$ for momentum, which makes $\bar u$ depend on $S$ at first order in $S$. B4 fails in the Qwen runs, which hold the learning rate fixed (Part II).

## Appendix C. Normalised SGD on the factors

*Definitions.* For matrix $i$, plain SGD on the factors moves the merged weight along
$$\Phi_i(g) = B_iB_i^\top g_i + g_i A_i^\top A_i, \qquad \langle g_i, \Phi_i(g)\rangle = \|B_i^\top g_i\|^2 + \|g_i A_i^\top\|^2 = \|x_i\|^2, \tag{C1}$$
where the identity is exact. Normalised SGD divides by a norm $Z$ of the step, either one norm over all matrices, $Z = \bigl(\sum_i \|\Phi_i(g)\|^2\bigr)^{1/2}$, or one per matrix, $Z_i = \|\Phi_i(g)\|$.

**One norm over all matrices.**
- *Assumption (C2), concentrated norm.* $Z$ takes the same value $Z_0$ for every minibatch. *Motivation:* $Z^2$ is a sum over many noise directions, whose relative spread is $\sqrt{2/d}$ for $d$ independent directions of equal variance. *Test:* T6 (§9), spread of $Z$ over minibatches 5–7%. Holds.
- *Consequence of (C1) and (C2).* $u = \Phi(g)/Z_0$ is linear in $g$, so with (0)
$$m = \frac{\|\bar x\|^2}{Z_0}, \qquad N = \frac{\mathbb E\|\zeta\|^2}{Z_0}, \qquad \frac mN = \mathrm{SNR}_f, \qquad \omega = 1. \tag{C3}$$
  *Test:* T6 (§9), $\omega = 0.996$ to $0.998$ at every rank. Holds.

**One norm per matrix.**
- *Assumption (C2′).* Each $Z_i$ takes the same value for every minibatch. *Test:* T6, spread 6–8% per matrix. Holds.
- *Consequence of (C1) and (C2′).* The step is linear with gain $1/Z_i$ on matrix $i$, so $\omega$ is a ratio of gains as in (13), with the matrices as units:
$$\omega = \frac{\sum_i \|\bar x_i\|^2/Z_i \,\big/ \sum_i \|\bar x_i\|^2}{\sum_i \mathbb E\|\zeta_i\|^2/Z_i \,\big/ \sum_i \mathbb E\|\zeta_i\|^2}. \tag{C4}$$
  Since $Z_i^2 = \|\Phi_i(\bar g)\|^2 + \mathbb E\|\Phi_i(\xi)\|^2$, matrices that carry more of the mean have larger $Z_i$, and $\omega < 1$ whenever the mean is concentrated in fewer matrices than the noise. *Test:* T6, $\omega$ from 0.92 at r16 to 0.80–0.82, $\propto r^{-0.08}$ (r16–r128).

## Appendix D. Optimizer selectivity $\omega$ for step rules that are odd at fixed state

Symbols used only here:

- $Q = \mathbb E[\zeta\zeta^\top]$: the covariance of the factor-gradient noise $\zeta$.
- $K$: the Jacobian of the step map, averaged over the noise (defined in D.1).
- $\gamma(v)$: the gain of the step along a direction $v$, how much of a small change of the gradient along $v$ the step passes on along $v$,
$$\gamma(v) = \frac{\langle v, K v\rangle}{\|v\|^2}.$$
  $\gamma(\bar x)$ is the gain along the mean factor gradient.

**D.1 $\omega$ as a ratio of gains.** This part explains $\omega$; the rank question uses only its definition (6), $\omega = (m/N)/\mathrm{SNR}_f$.

PoLoRA does not normalise the current factor gradient $x$ itself. It applies its step map $F$ to the Nesterov input, a momentum-weighted average of the current and past factor gradients,
$$z = \beta_1^2 h + c\, x, \qquad c = (1-\beta_1)(1+\beta_1),$$
where $h$ is the momentum buffer before the current step and $x$ the current factor gradient, so $u = F(z)$.
- Unrolling the buffer, $z$ is a weighted sum of the current gradient (weight $c$) and of the gradient $k \ge 1$ steps back (weight $\beta_1^2(1-\beta_1)\beta_1^{k-1}$).
- The weights sum to 1, so over the trajectory $z = \bar x + \eta$, where the noise $\eta$ has covariance $s\,Q$ with $s$ the sum of the squared weights,
$$s = c^2 + \frac{\beta_1^4(1-\beta_1)}{1+\beta_1} \approx 0.071 \quad (\beta_1 = 0.9).$$

So $z$ has the same mean $\bar x$ as one minibatch factor gradient but about 14 times less noise, and its signal-to-noise ratio is
$$\mathrm{SNR}_z = \frac{\|\bar x\|^2}{\mathbb E\|\eta\|^2} = \frac{\mathrm{SNR}_f}{s}.$$

Let $K = \mathbb E[\partial F/\partial z]$, with $\mathbb E$ over $\eta$.

- *Assumption (D1), odd step map.* $F(-z) = -F(z)$ at fixed preconditioner state. Holds by construction for normalised SGD, sign steps, polar steps, and Adam with its second moment held fixed. It concerns $F$ as a function of $z$; with the buffer $h$ held fixed, the step is not odd in $x$.
- *Exact under (D1).* $\mathbb E F(\eta) = 0$, so
$$\mathbb E F(\bar x + \eta) = \widetilde K \bar x, \qquad \widetilde K = \int_0^1 \mathbb E\bigl[\partial F(t\bar x + \eta)\bigr]\,dt, \tag{10}$$
  the secant slope of the mean step as the mean gradient is switched on from zero to full strength. The expectation includes the noise carried in the buffer.
- *Assumption (D2), Stein's identity for the current gradient's noise.* Only the current noise $\zeta$ enters $z$ with weight $c$, so
$$N = \mathbb E\langle \zeta, F(z)\rangle = c\,\operatorname{tr}(QK). \tag{11}$$
  - Gaussian $\zeta$ is sufficient (Stein's lemma) but not needed.
  - *Test:* T2 (§9) measured $\mathbb E\langle\zeta, (\partial u/\partial x)\,\zeta\rangle$ against $N$, with $\partial u/\partial x = c\,K$ obtained by perturbing the current gradient. Passes at every rank.
  - $c$ sits inside the measured response, so the test holds whatever its value. $c$ enters only the conversion to $K$.
  - (D2) concerns only the current noise, so a fixed buffer is a valid setting for this test.
  - T3 (Shapiro–Wilk on one-dimensional projections) is weak evidence for Gaussianity: in high dimension most one-dimensional projections of a distribution whose norm concentrates are close to Gaussian whatever the distribution (Diaconis–Freedman). Its informative direction is $\bar x$, which also passes.
- *Assumption (D3), weak mean in the step input.* The mean is a small part of the step input,
$$\mathrm{SNR}_z \ll 1,$$
  so the slope of $F$ barely changes as the mean is switched on and the secant $\widetilde K$ equals the slope $K$ at full mean, which T2 measures. *Test:* $\mathrm{SNR}_z$ from §8 and §9. About 0.04 at the averaged weights, where (D3) holds, and about 0.4 at the iterate, where it holds only marginally.
- *Consequence of (D1)–(D3).* From (6), (10) and (11), with $\widetilde K \approx K$,
$$\omega = \frac{1}{c}\,\frac{\gamma(\bar x)}{\operatorname{tr}(QK)/\operatorname{tr}Q}, \tag{12}$$
  the gain along the mean factor gradient divided by the noise-weighted average gain, times the rank-free factor $1/c$.
- *Test of the consequence:* needs $m$ with the expectation taken over the past minibatches stored in the buffer as well as the current one,
$$m = \bigl\langle \bar g,\ \mathbb E_{\text{current, past}}\, F(\beta_1^2 h + c\,x)\bigr\rangle.$$
  - A probe at one checkpoint that holds $h$ fixed averages only over the current minibatch, and gives one random sample of this quantity.
  - The fix replaces the buffer at each probe draw by a synthetic one, $h_d = \bar x + \sqrt{(1-\beta_1)/(1+\beta_1)}\,\zeta_e$ with an independent noise draw $\zeta_e$, which has the buffer's mean and noise covariance along the trajectory.
  - *Result* (§9): $(m/N)/\mathrm{SNR}_f$ and the right side of (12) have the same rank exponent at both weight sets ($-0.11$ on the mean path) and differ in level by 10–25%, a difference not yet explained.

**D.2 Gains for a step that normalises unit by unit.**

*Definitions.* Fix an orthonormal basis $\{e_j\}_{j=1}^{n}$ of the space of the step input $z$ (D.1), the **units** of the step: the coordinates for Adam, the singular directions of the input for a polar step. For a matrix of rank $r$, $n \propto r$ in both cases. In unit $j$:
$$\mu_j = \langle e_j, \bar x\rangle, \qquad \sigma_j^2 = \mathbb E\langle e_j, \eta\rangle^2, \qquad q_j = \mu_j^2/\sigma_j^2,$$
the mean of $z$, the variance of the noise of $z$, and their ratio. The noise of $z$ has covariance $s\,Q$ (D.1), so $\mathbb E\langle e_j, \zeta\rangle^2 = \sigma_j^2/s$.

- *Assumption (D4), diagonal normalisation.* $K$ is diagonal in the units, with entries
$$K_{jj} = (\mu_j^2 + \sigma_j^2)^{-1/2},$$
  one over the root-mean-square size of the input in unit $j$. For Adam at fixed second moment this is exact when the second moment equals $\mathbb E z_j^2$; for a polar step it drops the coupling between singular directions in the exact Jacobian. *Test:* untested.
- *Exact under (D4).* Expanding in the units, with $\bar x = \sum_j \mu_j e_j$ and $Q_{jj} = \langle e_j, Q e_j\rangle = \mathbb E\langle e_j,\zeta\rangle^2 = \sigma_j^2/s$, and using that a diagonal $K$ picks out only the diagonal of $Q$:
$$
\begin{aligned}
\gamma(\bar x) &= \frac{\langle \bar x, K\bar x\rangle}{\|\bar x\|^2} = \frac{\sum_j K_{jj}\,\mu_j^2}{\sum_j \mu_j^2}, \\
\frac{\operatorname{tr}(QK)}{\operatorname{tr}Q} &= \frac{\sum_j Q_{jj}K_{jj}}{\sum_j Q_{jj}} = \frac{\sum_j \sigma_j^2\,K_{jj}}{\sum_j \sigma_j^2} && \text{the factor } 1/s \text{ cancels.}
\end{aligned} \tag{13}
$$
Write the effective numbers of units occupied by the mean and by the noise as the participation ratios of their energies,
$$d_\mu = \frac{\bigl(\sum_j \mu_j^2\bigr)^2}{\sum_j \mu_j^4}, \qquad d_\sigma = \frac{\bigl(\sum_j \sigma_j^2\bigr)^2}{\sum_j \sigma_j^4}.$$

- *Assumption (D5), shape invariance.* Sorted by size and plotted against $j/d_\mu$ and $j/d_\sigma$, the profiles $\mu_j^2/\sum\mu^2$ and $\sigma_j^2/\sum\sigma^2$ are the same at every rank, and the mean's units lie among the noise's. *Test:* the share of each energy in its top $d$ units (§9). Holds to about 10% at the iterate.
- *Consequence of (D4) and (D5).* With $\mathrm{SNR}_z = \sum_j\mu_j^2/\sum_j\sigma_j^2$, (13) depends on $r$ only through $\mathrm{SNR}_z$ and $d_\mu/d_\sigma$. For the two-level profile, in which each energy is spread evenly over its $d$ units, the per-unit signal-to-noise ratio of the mean's units is
$$q = \frac{d_\sigma}{d_\mu}\,\mathrm{SNR}_z,$$
  and
$$G := \frac{\gamma(\bar x)}{\operatorname{tr}(QK)/\operatorname{tr}Q} = \frac{(1+q)^{-1/2}}{\frac{d_\mu}{d_\sigma}(1+q)^{-1/2} + 1 - \frac{d_\mu}{d_\sigma}}, \qquad \omega = G/c. \tag{14}$$
  Each factor block (the gradient with respect to $A$, and with respect to $B$, of each matrix) has its own units, so (14) is applied per block and the blocks are pooled with the weights of (13).

**D.3 Rank dependence of $G$.**

- *Consequence of (14).* $\mathrm{SNR}_z$ is rank-free (§8), so $G$ depends on $r$ only through $d_\mu/d_\sigma$:
  - $d_\mu/d_\sigma$ rank-free: $q$ and $G$ are rank-free;
  - $d_\mu \ll d_\sigma$ and $q \gg 1$: $G \approx q^{-1/2} \propto (d_\sigma/d_\mu)^{-1/2}$.
- *What sets $d_\mu$, for a polar step.* The units are singular directions, and $\bar x = (B^\top\bar g, \bar g A^\top)$ has rank at most that of $\bar g$. So $d_\mu$ grows in proportion to $r$ if $\bar g$ has effective rank well above $r$, and stays fixed if $\bar g$ has a fixed low rank. What sets $d_\sigma$ is not derived.
- *Test of (14):* T1 and T2 (§9). With $d_\mu$, $d_\sigma$ and $\mathrm{SNR}_z$ per block from the factor-space spectra of T1 at the iterate (the polar step's units without the preconditioner), pooled (14) gives

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| $G$ from (14) | 0.51 | 0.39 | 0.35 | 0.36 | 0.39 |
| $G$ measured, T2 | 0.43 | 0.33 | 0.29 | 0.28 | 0.21 |

  - The rank exponents are $-0.17$ from (14) and $-0.21$ measured over r16–r128, with levels within 20%.
  - At r256, where the key and value projections are narrower than $r$, (14) fails.
  - $d_\mu$ stays near 1 on the $B^\top g$ side at every rank while $d_\sigma$ grows.
  - The units of each optimizer itself, and the averaged weights, are unmeasured.

## Sources

| item | data | how to reproduce |
|---|---|---|
| Fit table and $S^*$ exponents (§7) | Llama: averaged weights, coefficient 0.99 (`results/frob_ema/`, `results/frob_ema_l40s/`), $S^*$ grid `sstar_collapse.load_grid()`. Qwen: drained runs (`results/real_river/central_flow_arms.json`) | `python scripts/analysis/sstar_powerlaw_fit.py` → `results/real_river/sstar_powerlaw_fit.json` |
| Qwen measured $S^*$ (§1, §7) | `logs/e9*_drained_adapters_qwen05*` | `docs/notes/shared_step_size_central_flow.md` §6.1 |
| Floor test and the rank exponent of $N$ (§7) | step-response probe at step-2000 checkpoints, `results/step_response/resp_r*.json`; tangent noise `results/tangent_noise/r*_hi.json`; drained floors `docs/notes/shared_step_size_central_flow.md` §6.1 | `python scripts/analysis/step_response_exponents.py` |
| Mean path without the fit (§7) | `results/real_river/river_valley_5rank.json` | `scripts/analysis/real_river_valley.py --spec`; table in `docs/notes/shared_step_size_central_flow.md` §6.1 |
| Selectivity (§8) | `results/projected_snr/profile_own_r*.json` | `scripts/analysis/projected_snr.py --profile r<rank> --random_twins`; `docs/notes/shared_step_size_central_flow.md` §9.4 |
| $\mathrm{SNR}_f$ and first $\omega$ estimates (§8, §9) | `results/step_response/mean_r*.json` | $\mathrm{SNR}_f$ = `(grad_mean2 - grad_noise2/n_draws) / grad_noise2`; $\omega$ = `(cross_mean / cross_cov) / SNR_f`; probe `lora_playground/update_noise.py` via `scripts/diag/update_noise_run.py <train_log> <ckpt> <out> 64 4` |
| Tests of (F1), (F2), (F3) (§8) | `results/assumption_tests/r{r}_iterate256.json`, field `per_matrix` (`w`, `gbar2`, `Exi2`, `xbar2`, `Ezeta2`) | probe `lora_playground/assumption_probe.py`, 256 draws in four groups |
| T1–T5 (§9), notebook Figure 6 | `results/assumption_tests/r{r}_{iterate,ema}.json`; 256- and 2048-draw reruns `r{r}_{iterate256,ema2048}.json` | probe `lora_playground/assumption_probe.py` via `scripts/diag/assumption_worker.sh <r>` (commit a28e290); table `python scripts/analysis/assumption_summary.py results/assumption_tests`; figure `notebooks/sstar_collapse.ipynb` Figure 6 |
| $\omega$ with the buffer resampled (§9), notebook Figure 7 | `results/assumption_tests/r{r}_{ema2048,iterate}_synbuf.json`, keys `syn_omega_split`, `omega_gain` | figure `notebooks/sstar_collapse.ipynb` Figure 7 |
| Llama at shared $S$ (§10) | `results/assumption_tests/llama_S0.036/r{r}_ema1024.json` (fields `summary`, `per_matrix`); adapters `e12_frob_ema/r{r}_S0.036_b0.99.safetensors` | `scripts/analysis/mean_path_snr.py --adapter <adapter> --n_draws 1024`; checks and admissible exponents `python scripts/analysis/snr_consistency.py` (`lora_playground/snr_checks.py`) |
| Qwen gradient-side sum (§10) | `results/assumption_tests/r{r}_ema2048_synbuf.json` (`syn_m_split_over_N`, `syn_S`, `syn_omega_split`, `snr_f`), `r{r}_ema2048.json` (`snr_weight`) | exponents by least squares over r16–r128 |
| (9b), (9c) tests (§8), notebook Figure 8 | `r{r}_iterate256.json` and `r{r}_ema2048.json`, `per_matrix` keys `uptake_mean`, `uptake_noise`, `gbar2`, `Exi2` | figure `notebooks/sstar_collapse.ipynb` Figure 8 |

Limits of the measurements:

- One seed per rank, and three step sizes per rank in the fits of (1).
- The Llama split into $F$ and $\bar{\mathcal L}$ depends on the averaging coefficient (floors 3% to 19% larger at 0.995).
- The step-response and tangent-noise probes use different checkpoints and batch sizes, so only rank exponents are compared across them.
