# Rank dependence of the best merged step size

## 1. Question and summary

With the PoLoRA optimizer, the step size $S^*$ that minimises the eval loss after a fixed number of steps depends only weakly on the LoRA rank $r$. From r16 to r256 it falls by 13% on Llama-3.2-1B and by 21% on Qwen2.5-0.5B, rank exponents of −0.051 and −0.085. This note asks why the rank dependence is this weak.

Part I derives, under stated assumptions, that the rank exponent of $S^*$ is the rank exponent of a ratio $m/N$ of two gradient–step cross terms, divided by a sum of loss exponents $\kappa + \nu \approx 2$ to $3$. Part II collects the measurements that test each link. Part III lists what is open.

- **Derived (Part I).** The floor equals $\tfrac S4 N$, where $N$ is the gradient noise passed into the step (§3). The mean-path gain per unit $\ln S$ equals $S\,T\,m$, where $m$ is the mean gradient passed into the mean step (§4). Hence $m \propto r^{\beta}$ and $N \propto r^{\alpha}$, and $S^*$ is rank-free exactly when $m/N$ is (§5). The ratio $m/N$ is the gradient's signal-to-noise ratio through the factors times an optimizer selectivity $\omega$ (§6).
- **Measured (Part II).** The floor follows the rank dependence of $N$ (§7). The signal-to-noise ratio through the factors is rank-free (§8). So the rank dependence of $S^*$ is that of $\omega$, divided by $\kappa + \nu$. At the iterate weights $\omega \propto r^{-0.21}$, which predicts $S^* \propto r^{-0.10}$ against the measured $r^{-0.085}$. Stein's lemma, near-Gaussian noise and concentration of the step's normaliser hold. The mean-path identity (4) misses the level of the mean-path gain by 8 to 20 times (§9).
- **Not yet established (Part III).** The measurements of $\mathrm{SNR}_f$ and $\omega$ are at the iterate, where the mean gradient is mostly the pull back towards the mean path rather than the mean-path gradient that (4) needs, and no measurement is at a step size shared by all ranks.

# Part I. Derivation

## 2. Setup and notation

- $r$: the LoRA rank. Each adapted weight matrix is $W_0 + BA$ with $B \in \mathbb R^{d_{\rm out}\times r}$, $A \in \mathbb R^{r\times d_{\rm in}}$.
- $\Delta w$: the change of all merged weights in one optimizer step, to first order $B\,dA + dB\,A$ per matrix.
- $S$: the step size, the Frobenius norm of $\Delta w$ per matrix, median over matrices. $u = -\Delta w/S$ is the step per unit $S$.
- $g$: the minibatch gradient with respect to the merged weights. $\bar g = \mathbb E g$ is its mean and $\xi = g - \bar g$ its noise, with $\mathbb E$ over minibatches at fixed weights and fixed optimizer state.
- $x = (B^\top g,\ g A^\top)$: the factor gradient of each matrix, the gradient with respect to $A$ and $B$. $\bar x = (B^\top \bar g,\ \bar g A^\top)$ is its mean and $\zeta = x - \bar x$ its noise.
- $T$: the number of training steps. $\mathcal L(S, r)$: the eval loss after $T$ steps at constant step size $S$. $S^*(r) = \arg\min_S \mathcal L$.
- Rank exponents are taken at fixed $S$: "$X \propto r^{e}$" means $e = \partial \ln X/\partial \ln r$ with $S$ held fixed.

Two cross terms between gradient and step carry the argument:

$$m = \langle \mathbb E g,\ \mathbb E u\rangle, \qquad N = \mathbb E\langle g, u\rangle - \langle \mathbb E g,\ \mathbb E u\rangle = \mathbb E\langle \xi,\ u - \mathbb E u\rangle. \tag{0}$$

$m$ is the first-order loss decrease per unit $S$ that the mean step makes on the mean gradient. $N$ is the extra decrease the step appears to make on its own minibatch, because $u$ partly follows that minibatch's noise. The inner products can be taken in merged weights or in factor space, since $\langle g,\ B\,dA + dB\,A\rangle = \langle B^\top g, dA\rangle + \langle g A^\top, dB\rangle$ for every matrix.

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

The curvature of the loss cancels, so $F$ and $N$ have the same rank exponent: $N \propto r^{\alpha}$. With momentum, the noise entering the step is correlated across steps and the independence assumption of Appendix A fails. To leading order in $S$ the floor is then $F = \tfrac S4 N / c$, where $c = (1-\beta_1)(1+\beta_1)$ is the weight of the current gradient in PoLoRA's Nesterov step, $c = 0.19$ at $\beta_1 = 0.9$. The factor $c$ is independent of rank and leaves $N \propto r^{\alpha}$ unchanged.

## 4. The mean path: $m \propto r^{\beta}$

If the step direction at given weights does not depend on $S$ and the step is small (Appendix B), the mean path depends on $S$ and $T$ only through the product $S\,T$, and

$$-\frac{\partial\bar{\mathcal L}}{\partial \ln S} = S\,T\,m, \tag{4}$$

with $m$ evaluated at the end of the mean path. The left side is proportional to $r^\beta S^{-\kappa}$ by (1), so at fixed $S$, $m \propto r^{\beta}$.

## 5. Rank exponent of $S^*$

By (2), (3) and (4),

$$\frac mN \propto r^{\beta-\alpha}, \qquad S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}. \tag{5}$$

$S^*$ is rank-free exactly when $m/N$ is rank-free at fixed $S$. Since $\mathbb E\langle g, u\rangle = m + N$ by (0), this is the same as $\langle \mathbb E g, \mathbb E u\rangle$ and $\mathbb E\langle g, u\rangle$ having the same rank exponent. Because $\kappa + \nu \approx 2$ to $3$, a rank exponent of $m/N$ is reduced two- to threefold in $S^*$.

Two consequences constrain how $m/N$ must be measured.

- At $S = S^*$, the optimum $-\partial\bar{\mathcal L}/\partial\ln S = \nu F$ with (3) and (4) gives $4\,T\,m = \nu\,N$ (times $c$ with momentum), so $m/N$ at each rank's own $S^*$ equals $\nu/(4T)$ at every rank. A measurement there tests the level of (3) and (4), not the rank dependence. The rank test needs $m/N$ at one $S$ shared by all ranks.
- $m$ in (4) is taken on the mean path. At the iterate, the gradient also contains the pull back towards the mean path, which enlarges $\langle \mathbb E g, \mathbb E u\rangle$.

## 6. What $m/N$ depends on

**Factors and optimizer.** Define the signal-to-noise ratio of the gradient through the factors, and the **optimizer selectivity** $\omega$, by

$$\mathrm{SNR}_f = \frac{\|\bar x\|^2}{\mathbb E\|\zeta\|^2}, \qquad \frac mN = \mathrm{SNR}_f \cdot \omega, \tag{6}$$

with norms summed over the adapted matrices. $\mathrm{SNR}_f$ depends only on the gradient and the factors. $\omega$ is the step's response to the mean factor gradient per unit of its energy, divided by its response to the noise per unit of noise energy, so it depends on how the optimizer turns the factor gradient into a step.

**A generic case (Appendix C).** For normalised SGD on the factors, $\omega = 1$, and with factors of random direction $\mathrm{SNR}_f = \|\bar g\|^2/\mathbb E\|\xi\|^2$, independent of $r$.

**Polar steps (Appendix D).** For a step rule that is odd at fixed optimizer state, $\omega$ is a ratio of gains of the step's Jacobian. The Jacobian of a polar step is zero on part of the space spanned by the step itself, which the mean gradient occupies more than the noise does, so $\omega < 1$ for PoLoRA. Appendix D gives a condition under which $\omega$ is nevertheless rank-free: the number of directions carrying the mean factor gradient grows in proportion to $r$, equivalently the stable rank $\|\bar x\|_F^2/\|\bar x\|_2^2$ of each matrix's $\bar x$ grows in proportion to $r$.

**Momentum.** With momentum the step is an odd function of PoLoRA's Nesterov combination $\beta_1 h + (1-\beta_1) x$ of the momentum buffer $h$ and the current factor gradient. Equations (0), (4) and (6) hold with this step, and (3) holds up to the rank-free factor $c$ of §3.

**Noise distribution.** Equations (0) to (6) assume nothing about the distribution of the noise beyond the independence assumption of Appendix A. Only the Stein step of Appendix D uses Gaussian noise. Minibatch gradient noise need not be Gaussian at a batch of 16 sequences (Panigrahi et al., arXiv 1910.09626, find Gaussian one-dimensional projections at batch 256 and above early in training, not at batch 32).

# Part II. Measurements

All measurements use PoLoRA on OpenMathInstruct-2, one seed per rank. The Qwen runs use Qwen2.5-0.5B, a batch of 16 sequences of 2048 tokens, and 2000 steps at a constant learning rate per rank, followed by a 500-step drain at one tenth of it. The runs hold the learning rate fixed, not $S$, so $S$ drifts as the factor norms grow. Exponents on Qwen are fitted over r16–r128 unless stated, because the key and value projections of Qwen2.5-0.5B are 128 wide.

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

**Floor, test of (3).** On Qwen the measured floor divided by $\tfrac S4 N$, with $N$ as defined in (0), is 1.32, 1.17, 1.23, 1.21 and 1.16 at r16 to r256. Divided by the momentum form $\tfrac S4 N/c$ it is 0.22 to 0.25. The level of the floor is therefore matched within 30% by (3), or missed by a factor of about 4 by its momentum form. Either way the ratio is close to constant in rank, so the rank dependence of the floor is that of $N$: $N \propto r^{0.23}$, against the fitted $\alpha = 0.18$.

**Mean path, without the fit.** The change of the drained loss between two learning rates a factor 2 apart, divided by the distance moved, has rank exponent 0.19 at first order and 0.25 including the second-order term. This estimates $\beta$ without the fit of (1), and it is close to the exponent 0.23 of $N$, so $\beta \approx \alpha$. It is larger than the fitted $\beta = 0.12$.

## 8. Signal-to-noise ratio through the factors

Relative to factors with random directions and the same norms, $\mathrm{SNR}_f = \tfrac{\|\bar g\|^2}{\mathbb E\|\xi\|^2}\, s(r)$, where $s(r)$, the selectivity of the trained factors, is the ratio of $\mathrm{SNR}_f$ for the trained factors to its value for random factors. At each rank's own step-2000 weights on Qwen:

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| $s(r)$ | 1.07 ± 0.08 | 1.01 ± 0.12 | 0.99 ± 0.08 | 0.97 ± 0.08 | 0.98 ± 0.08 |

From the step-response probe's 64 minibatch draws at the step-2000 checkpoints, with the mean-gradient energy corrected for its bias of one $n$-th of the noise energy, $\mathrm{SNR}_f$ is 0.0224, 0.0289, 0.0227 and 0.0235 at r16, r32, r64 and r256, a rank exponent of −0.01.

The trained factors take up mean gradient and noise in the same proportion as random factors at every rank. By (6) the rank dependence of $m/N$ is that of $\omega$. Both measurements are at the iterate weights, where most of $\bar g$ is the pull back towards the mean path (§9). At the averaged weights $\mathrm{SNR}_f$ is 0.0021–0.0031 with rank exponent +0.06 (r16–r128), from too few draws to resolve.

## 9. Tests of $\omega$ and of the assumptions

**First estimates, at the iterate.** The step-response probe at each rank's step-2000 checkpoint gives $\omega$ between 0.1 and 0.46, so $\omega < 1$, as Appendix D expects for a polar step. These estimates cannot give the rank exponent of $\omega$, for the two reasons of §5: each rank was probed at its own learning rate, near its own $S^*$, and $m$ was taken at the iterate. At r16 the probed $S\,T\,m$ is 0.10 against a measured mean-path gain of 0.0053.

**Tests at step 2500.** Each rank was continued from step 2000 to step 2500 at its own learning rate, keeping an average of the weights (coefficient 0.99). At step 2500 the probe used the optimizer state with either the iterate weights or the averaged weights, 64 minibatch draws, and 16 draws for the directional derivatives.

| test | what it checks | result |
|---|---|---|
| T1 singular spectrum of $\bar x$ per matrix | the condition of Appendix D for a rank-free $\omega$ | fails at the iterate: the stable rank of $B^\top\bar g$ is 1.0 at every rank, that of $\bar g A^\top$ falls from 1.9 to 1.3, and the top direction's signal-to-noise ratio grows $\propto r^{1.0}$ to $r^{1.2}$ (notebook Figure 5) |
| T2 $\omega$ from directional derivatives of the step | $\omega$ directly | at the iterate $\omega$ falls from 0.43 to 0.21, rank exponent −0.21 (r16–r128) |
| T2 also: $\mathbb E\langle\zeta, K\zeta\rangle / N$ | Stein's lemma, Appendix D | 1.00 to 1.06 at every rank and both weight sets |
| T3 Shapiro–Wilk on one-dimensional projections of the noise | Gaussianity | 81–100% of 16 random directions pass at $p > 0.05$ |
| T4 spread of $\|\Delta w\|$ over minibatch draws | concentration of the normaliser, Appendix C | relative spread 0.1% in total, 1.1–1.5% per matrix |
| T5 $S\,T\,m$ against the measured mean-path gain | the level of (4) | 8 to 20 times too large at either weight set |

- $\omega$ in T2 removes the estimation noise of $\bar x$ from its 63 other draws, which is half of $\bar x$'s energy at the iterate.
- By (5), $\omega \propto r^{-0.21}$ gives $S^* \propto r^{-0.21/2.15} = r^{-0.10}$ on Qwen, against the measured $r^{-0.085}$.
- At the iterate the mean gradient includes the pull back towards the mean path. $\mathrm{SNR}_f$ is 0.026–0.032 at the iterate and 0.0021–0.0031 at the averaged weights, so about 90% of $\bar x$ at the iterate is the pull back. T1 and T2 at the iterate therefore describe the pull back more than the mean-path gradient.
- At the averaged weights $\mathrm{SNR}_f$ is below the bias correction $1/64$, so T1 and T2 there are dominated by estimation noise. Resolving them needs a few thousand minibatch draws per rank.
- T5 says (4) does not give the level of the mean-path gain. Its rank dependence at the averaged weights is flat up to r128.

# Part III. Status of each link and open gaps

| link | derivation | measurement | status |
|---|---|---|---|
| power law (1), $S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}$ (2) | model | fits the loss closely and predicts $S^*$ within 7% at every Llama rank; cannot resolve rank exponents of $S^*$ below about 0.03; per-rank $\kappa$, $\nu$ vary | strong for $S^*$, too coarse for its exponent |
| floor $F = \tfrac S4 N$ (3), $N \propto r^{\alpha}$ | Appendix A, assumptions strained on Qwen | ratio of floor to $\tfrac S4 N$ constant in rank (level 1.2, or 0.23 with the momentum factor $c$) | supported |
| mean path (4), $m \propto r^{\beta}$ | Appendix B, B4 violated by the runs | ratio of $S\,T\,m$ to the measured gain flat in rank to r128 at the averaged weights (level 8 to 20); fit-free estimate of $\beta$ close to the exponent of $N$ | exponent supported to r128 |
| $S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}$ with $m/N \propto r^{\beta-\alpha}$ (5) | algebra from (2)–(4) | — | as strong as (1)–(4) |
| $\mathrm{SNR}_f$ rank-free | definition (6) | flat at the iterate; unresolved at the averaged weights | gap 1 |
| rank exponent of $\omega$ | Appendix D, with Stein's lemma confirmed | $-0.21$ at the iterate, each rank at its own $S$ | gaps 1 and 2 |
| mechanism: stable rank of $\bar x \propto r$ | Appendix D, heuristic | fails at the iterate; untested at the averaged weights | gap 1 |

Only rank exponents enter the question, so the levels of (3) and (4) are checks on the model, not gaps. Each is off by a rank-free factor: 1.2 or 0.23 for (3), depending on the momentum factor $c$, and 8 to 20 for (4), whose cause (the optimizer state lagging the weights, $S$ drifting under a fixed learning rate, or $m$ varying along the path) is not known.

Gaps, in the order they would change the conclusion:

1. **Mean-path gradient.** $\mathrm{SNR}_f$, $\omega$ and the spectrum of $\bar x$ at the averaged weights, with a few thousand minibatch draws per rank. This decides whether the fall of $\omega$ belongs to the mean-path gradient or to the pull back.
2. **Shared step size.** $m/N$, or $\omega$, at one $S$ shared by all ranks, which §5 requires. Every measurement so far takes each rank at its own learning rate.
3. **Scope.** The mechanism is measured on Qwen2.5-0.5B only, with one seed per rank. Llama-3.2-1B enters only through the fit of (1), and AdamW not at all.

## Appendix A. The floor, equation (3)

Symbols used only here: $J = \partial u/\partial g$, the response of the step to the current minibatch gradient with optimizer state fixed; $C$, the covariance of $\xi$; $H$, the Hessian of the expected loss; $\delta_t = w_t - \bar w_t$ with stationary covariance $\Sigma$. Then $u - \mathbb E u = J\xi$ and $N = \operatorname{tr}(JC)$.

Assumptions: (A1) linear response, $u_t = \bar u(\bar w_t) + J\,(g_t - \bar g(\bar w_t))$ with $J$ fixed over the window; (A2) quadratic loss around the mean path, with the same Hessian for the eval and the training loss; (A3) small step, $S\|JH\| \ll 1$; (A4) $J$ symmetric; (A5) $\xi_t$ independent of $\delta_t$ and of earlier noise, which momentum violates (§3); (A6) every direction has reached its stationary fluctuation.

$$
\begin{aligned}
\delta_{t+1} &= \delta_t - S J\,(H\delta_t + \xi_t) && \text{A1, A2}\\
\Sigma &= (I - SJH)\,\Sigma\,(I - SJH)^\top + S^2 J C J && \text{A5, A6}\\
JH\Sigma + \Sigma HJ &= S\,JCJ && \text{drop } S^2 JH\Sigma HJ \text{ (A3), } J^\top = J \text{ (A4)}\\
2\operatorname{tr}(H\Sigma) &= S\operatorname{tr}(JC) && \text{multiply by } J^{+} \text{ on the left, take the trace}\\
F = \tfrac12\operatorname{tr}(H\Sigma) &= \tfrac S4\operatorname{tr}(JC) = \tfrac S4\,N && \text{A2, } \delta \text{ of mean zero}
\end{aligned}
$$

The Jacobian of a polar step is singular (Appendix D), so $J^{+}$ is its pseudo-inverse. The step is valid because $\Sigma$ lies in the range of $J$.

How far the assumptions hold on Qwen: the step's noise is about as large as its mean, which strains A1 for a polar step; $S$ times the largest curvature seen by the step is between about 0.1 and 0.6, so A3 holds only marginally; and about half of the noise energy lies at curvatures below one hundredth of the largest, where A6 may fail within the run.

## Appendix B. The mean path, equation (4)

Assumptions: (B1) the mean step $\bar u(w)$ at given weights does not depend on $S$; (B2) small steps, so the mean path $\bar w_{t+1} = \bar w_t - S\,\bar u(\bar w_t)$ follows the flow $d\bar w/d\tau = -\bar u(\bar w)$ in $\tau = S\,t$; (B3) the gradient of the eval loss on the mean path equals $\bar g$, the expected training gradient; (B4) $S$ is constant over the run.

By (B1), (B2) and (B4) the eval loss at the end of the mean path is a function of $\tau = S\,T$ alone, $\bar{\mathcal L}(S, T) = \ell(S\,T)$. Along the flow, $\ell'(\tau) = \langle \bar g, d\bar w/d\tau\rangle = -\langle \bar g, \bar u\rangle = -m$ by (B3), so

$$-\frac{\partial\bar{\mathcal L}}{\partial\ln S} = -S\,T\,\ell'(S\,T) = S\,T\,m.$$

B1 holds for a normalised step once the optimizer state has adapted to the current weights. The state lags the weights by a number of steps, about $1/(1-\beta_1)$ for momentum, which makes $\bar u$ depend on $S$ at first order in $S$. B4 fails in the Qwen runs, which hold the learning rate fixed (Part II).

## Appendix C. Normalised SGD with factors of random direction

For one matrix, SGD on the factors moves the merged weight by $-\eta\,\mathcal J(g)$ with $\mathcal J(g) = BB^\top g + g A^\top A$, and normalised SGD takes $u = \mathcal J(g)/\|\mathcal J(g)\|$. Write $q(X) = \langle X, \mathcal J(X)\rangle = \|B^\top X\|^2 + \|X A^\top\|^2$. If $\|\mathcal J(g)\|$ varies little between minibatches, at a value $Z$, then $u \approx \mathcal J(g)/Z$ is linear in $g$, and

$$m \approx \frac{q(\bar g)}{Z}, \qquad N \approx \frac{\mathbb E\,q(\xi)}{Z}, \qquad \frac mN \approx \frac{\|\bar x\|^2}{\mathbb E\|\zeta\|^2} = \mathrm{SNR}_f,$$

so $\omega = 1$. Both $\|\bar x\|^2 = \operatorname{tr}(B^\top \bar g\bar g^\top B) + \operatorname{tr}(A\bar g^\top\bar g A^\top)$ and $\mathbb E\|\zeta\|^2 = \operatorname{tr}(B^\top C_{\rm out} B) + \operatorname{tr}(A C_{\rm in} A^\top)$, with $C_{\rm out} = \mathbb E[\xi\xi^\top]$ and $C_{\rm in} = \mathbb E[\xi^\top\xi]$, are sums over the $r$ columns $b_k$ of $B$ and rows $a_k$ of $A$. If each $b_k$ and $a_k$ has a uniformly random direction independent of $\bar g$ and $\xi$, then $\mathbb E[b^\top M b] = \|b\|^2 \operatorname{tr}M/d_{\rm out}$ and similarly for $a$, and since $\operatorname{tr}C_{\rm out} = \operatorname{tr}C_{\rm in} = \mathbb E\|\xi\|^2$, the ratio of expectations is

$$\frac{\mathbb E\|\bar x\|^2}{\mathbb E\|\zeta\|^2} = \frac{\|\bar g\|^2}{\mathbb E\|\xi\|^2},$$

the signal-to-noise ratio of the full weight gradient, independent of $r$ and of the factor norms.

**When $\|\mathcal J(g)\|$ concentrates.** Write $\|\mathcal J(\xi)\|^2 = \sum_i \lambda_i z_i^2$, where $\lambda_i$ are the eigenvalues of the covariance of $\mathcal J(\xi)$ and the $z_i$ have unit variance. For independent $z_i$ its relative standard deviation is $\sqrt{2/d_{\rm eff}}$ with $d_{\rm eff} = (\sum_i\lambda_i)^2/\sum_i\lambda_i^2$, the effective number of noise directions. With noise spread over many directions, $d_{\rm eff}$ is large and the normaliser $Z$ barely varies between minibatches.

## Appendix D. Step rules that are odd at fixed state

Let the step be $u = f(x)$ with $f(-x) = -f(x)$ at fixed optimizer state. Normalised SGD, sign steps, polar steps, and Adam with its second moment held fixed are odd. Let $C$ be the covariance of $\zeta$, $K = \mathbb E[\partial f/\partial x]$ the Jacobian of the step averaged over the noise, and $\gamma(v) = \langle v, K v\rangle/\|v\|^2$ the gain of the step along a direction $v$.

**Derived, for Gaussian noise.** Stein's lemma gives, exactly,

$$N = \mathbb E\langle \zeta, f(\bar x + \zeta)\rangle = \operatorname{tr}(C K).$$

Since $f$ is odd and $\zeta$ symmetric, $\mathbb E f(\zeta) = 0$, so $\mathbb E f(\bar x + \zeta) = \widetilde K \bar x$ with $\widetilde K = \int_0^1 \mathbb E[\partial f(t\bar x + \zeta)]\,dt$, exactly. When $\|\bar x\|^2 \ll \mathbb E\|\zeta\|^2$, $\widetilde K \approx K$, and by (6)

$$\omega \approx \frac{\gamma(\bar x)}{\operatorname{tr}(CK)/\operatorname{tr}C},$$

the gain along the mean factor gradient divided by the noise-weighted average gain. For non-Gaussian noise, Stein's lemma holds up to terms in the higher cumulants of $\zeta$.

**The concentration heuristic, and why it fails for polar steps.** If the direction of $\bar x$ were drawn with the shape of the noise, $\theta = C^{1/2}z/\|C^{1/2}z\|$ with $z$ isotropic, then $\langle \theta, K\theta\rangle$ would concentrate at $\operatorname{tr}(CK)/\operatorname{tr}C$ (Hanson–Wright, the concentration of measure behind Dvoretzky's theorem), and $\omega \approx 1$. For a polar step $\bar x$ is not such a direction. Take one factor's step input $M = U\Sigma V^\top$ ($r\times d$, singular values $\sigma_1, \dots, \sigma_r$) and split a perturbation $E$ into $\widetilde E = U^\top E V$ and the part $E_\perp$ outside the row space of $M$. The Jacobian of $M \mapsto UV^\top$ passes

- row $i$ of $E_\perp$ with gain $1/\sigma_i$,
- the skew part of $\widetilde E$ with gain $2/(\sigma_i + \sigma_j)$,
- the symmetric part of $\widetilde E$, which contains $M$ itself, with gain 0.

The noise spreads over all directions and is passed at the gain of the bulk of the singular values, about $1/\sigma_{\rm bulk}$. The mean gradient is part of $M$, so it lies more in the leading singular directions, with gain about $1/\sigma_{\rm spike}$, and partly in the null space. Hence $\omega < 1$, and

$$\omega \approx \frac{\sigma_{\rm bulk}}{\sigma_{\rm spike}} \times (\text{share of } \bar x \text{ outside the null space}).$$

**Condition for a rank-free $\omega$ (heuristic).** Both factors depend on the strength of each signal direction of $\bar x$ against the noise in that direction. The total signal and noise energies both grow with $r$ (§8). If the number of signal directions grows in proportion to $r$, each keeps its strength, and $\omega$ is rank-free. This holds when the stable rank of $\bar x$ grows in proportion to $r$, which the rows $b_k^\top \bar g$ of $B^\top\bar g$ achieve when $\bar g$ has effective rank well above $r$. If instead $\bar g$ has a fixed rank $k$, its singular values in $\bar x$ grow as $\sqrt{r/k}$ against a rank-free noise level, and $\omega \propto r^{-1/2}$. PoLoRA applies a diagonal preconditioner before the polar map, so the argument holds in the preconditioned coordinates.

## Sources

| item | data | how to reproduce |
|---|---|---|
| Fit table and $S^*$ exponents (§7) | Llama: averaged weights, coefficient 0.99 (`results/frob_ema/`, `results/frob_ema_l40s/`), $S^*$ grid `sstar_collapse.load_grid()`. Qwen: drained runs (`results/real_river/central_flow_arms.json`) | `python scripts/analysis/sstar_powerlaw_fit.py` → `results/real_river/sstar_powerlaw_fit.json` |
| Qwen measured $S^*$ (§1, §7) | `logs/e9*_drained_adapters_qwen05*` | `docs/notes/shared_step_size_central_flow.md` §6.1 |
| Floor test and the rank exponent of $N$ (§7) | step-response probe at step-2000 checkpoints, `results/step_response/resp_r*.json`; tangent noise `results/tangent_noise/r*_hi.json`; drained floors `docs/notes/shared_step_size_central_flow.md` §6.1 | `python scripts/analysis/step_response_exponents.py` |
| Mean path without the fit (§7) | `results/real_river/river_valley_5rank.json` | `scripts/analysis/real_river_valley.py --spec`; table in `docs/notes/shared_step_size_central_flow.md` §6.1 |
| $s(r)$ (§8) | `results/projected_snr/profile_own_r*.json` | `scripts/analysis/projected_snr.py --profile r<rank> --random_twins`; `docs/notes/shared_step_size_central_flow.md` §9.4 |
| $\mathrm{SNR}_f$ and first $\omega$ estimates (§8, §9) | `results/step_response/mean_r*.json` | $\mathrm{SNR}_f$ = `(grad_mean2 - grad_noise2/n_draws) / grad_noise2`; $\omega$ = `(cross_mean / cross_cov) / SNR_f`; probe `lora_playground/update_noise.py` via `scripts/diag/update_noise_run.py <train_log> <ckpt> <out> 64 4` |
| T1–T5 (§9), Figure 5 | `results/assumption_tests/r{r}_{iterate,ema}.json` | probe `lora_playground/assumption_probe.py` via `scripts/diag/assumption_worker.sh <r>` (commit a28e290); table `python scripts/analysis/assumption_summary.py results/assumption_tests`; figure `notebooks/sstar_collapse.ipynb` Figure 5 |

Limits of the measurements:

- One seed per rank, and three step sizes per rank in the fits of (1).
- The Llama split into $F$ and $\bar{\mathcal L}$ depends on the averaging coefficient (floors 3% to 19% larger at 0.995).
- The step-response and tangent-noise probes use different checkpoints and batch sizes, so only rank exponents are compared across them.
