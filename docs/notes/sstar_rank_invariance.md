# Rank dependence of the best merged step size

## 1. Question and summary

With the PoLoRA optimizer, the step size $S^*$ that minimises the eval loss after a fixed number of steps changes by at most about 15% between LoRA rank 16 and rank 256. This note asks why.

Part I derives, under stated assumptions, that $S^*$ is rank-free exactly when the ratio $m/N$ of two gradient–step cross terms is rank-free. Part II collects the measurements that test each link. Part III lists what is open.

- **Derived (Part I).** The floor equals $\tfrac S4 N$, where $N$ is the gradient noise passed into the step (§3). The mean-path gain per unit $\ln S$ equals $S\,T\,m$, where $m$ is the mean gradient passed into the mean step (§4). Hence $S^*$ is rank-free exactly when $m/N$ is rank-free (§5).
- **Measured (Part II).** The floor follows the rank dependence of $N$ (§7). The gradient's signal-to-noise ratio through the trained factors is rank-free (§8). Single-checkpoint estimates of $m/N$ fall slowly with rank, but are too noisy to conclude from, and a rerun with error bars is under way (§9).

# Part I. Derivation

## 2. Setup and notation

- $r$: the LoRA rank. Each adapted weight matrix is $W_0 + BA$ with $B \in \mathbb R^{d_{\rm out}\times r}$, $A \in \mathbb R^{r\times d_{\rm in}}$.
- $\Delta w$: the change of all merged weights in one optimizer step, to first order $B\,dA + dB\,A$ per matrix.
- $S$: the step size, the Frobenius norm of $\Delta w$ per matrix, median over matrices. $u = -\Delta w/S$ is the step per unit $S$.
- $g$: the minibatch gradient with respect to the merged weights. $\bar g = \mathbb E g$ is its mean and $\xi = g - \bar g$ its noise, with $\mathbb E$ over minibatches at fixed weights and fixed optimizer state.
- $T$: the number of training steps. $\mathcal L(S, r)$: the eval loss after $T$ steps at constant step size $S$. $S^*(r) = \arg\min_S \mathcal L$.
- For a quantity $X$, $a_X$ denotes its rank exponent, $X \propto r^{a_X}$ at fixed $S$.

Two cross terms between gradient and step carry the argument:

$$m = \langle \mathbb E g,\ \mathbb E u\rangle, \qquad N = \mathbb E\langle g, u\rangle - \langle \mathbb E g,\ \mathbb E u\rangle = \mathbb E\langle \xi,\ u - \mathbb E u\rangle. \tag{0}$$

$m$ is the first-order loss decrease per unit $S$ that the mean step makes on the mean gradient. $N$ is the extra decrease the step appears to make on its own minibatch, because $u$ partly follows that minibatch's noise. The inner products can be taken in merged weights or in factor space, since $\langle g,\ B\,dA + dB\,A\rangle = \langle B^\top g, dA\rangle + \langle g A^\top, dB\rangle$ for every matrix.

**Two parts of the loss.** Noisy gradients make the weights fluctuate around a smoother trajectory, the **mean path** $\bar w_t$. Let $\bar{\mathcal L}$ be the eval loss on the mean path and $F = \mathcal L - \bar{\mathcal L}$ the **floor**, the loss the fluctuation costs. We model both as power laws in $S$ and $r$:

$$\bar{\mathcal L} - \mathcal L_0(r) \propto r^{\beta} S^{-\kappa}, \qquad F \propto r^{\alpha} S^{\nu}, \tag{1}$$

with $\mathcal L_0(r)$ independent of $S$.

- $\kappa > 0$: how fast the mean-path excess falls with $S$, since a larger step travels further along the mean path.
- $\nu > 0$: how fast the floor grows with $S$, since a larger step fluctuates more.
- $\alpha$, $\beta$: how the floor and the mean-path excess grow with rank.

Setting $\partial\mathcal L/\partial S = 0$ gives

$$S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}, \tag{2}$$

so $S^*$ is rank-free exactly when $\alpha = \beta$.

## 3. The floor: $\alpha = a_N$

Under a linear-response, quadratic-loss, small-step model (Appendix A),

$$F = \frac S4\, N. \tag{3}$$

The curvature of the loss cancels, so $\alpha = a_N$.

## 4. The mean path: $\beta = a_m$

If the step direction at given weights does not depend on $S$ and the step is small (Appendix B), the mean path depends on $S$ and $T$ only through the product $S\,T$, and

$$-\frac{\partial\bar{\mathcal L}}{\partial \ln S} = S\,T\,m, \tag{4}$$

with $m$ evaluated at the end of the mean path. The left side is proportional to $r^\beta S^{-\kappa}$ by (1), so at fixed $S$, $\beta = a_m$.

## 5. Condition for a rank-free $S^*$

The optimum of (1) satisfies $-\partial\bar{\mathcal L}/\partial\ln S = \partial F/\partial \ln S = \nu F$. By (3) and (4),

$$4\,T\,m = \nu\,N \quad\text{at } S = S^*. \tag{5}$$

$S^*$ is therefore rank-free exactly when $m/N$ is rank-free. Since $\mathbb E\langle g, u\rangle = m + N$ by (0), this is the same as $\langle \mathbb E g, \mathbb E u\rangle$ and $\mathbb E\langle g, u\rangle$ having the same rank exponent. By (2), a residual rank exponent $a_{m/N}$ moves $S^*$ by $r^{a_{m/N}/(\kappa+\nu)}$.

## 6. What $m/N$ depends on

**Factors and optimizer.** The signal-to-noise ratio of the gradient through the factors,

$$\mathrm{SNR}_f = \frac{\sum\bigl(\|B^\top \bar g\|^2 + \|\bar g A^\top\|^2\bigr)}{\sum \mathbb E\bigl(\|B^\top \xi\|^2 + \|\xi A^\top\|^2\bigr)},$$

with sums over the adapted matrices, depends only on the gradient and the factors, not on how the optimizer turns the factor gradient into a step. Any rank dependence of $m/N$ that $\mathrm{SNR}_f$ does not carry therefore comes from the optimizer's step rule.

**A generic case (Appendix C).** For normalised SGD on the factors, with factors whose columns and rows point in random directions, $m/N = \|\bar g\|^2/\mathbb E\|\xi\|^2$, the signal-to-noise ratio of the full weight gradient, independent of $r$. The rank enters both $m$ and $N$ as a sum over the $r$ factor components, and each component carries signal and noise in the same proportion.

**General step rules (Appendix D).** For any step rule that is odd at fixed optimizer state, and Gaussian noise, $m/N$ is the response of the step's noise-averaged Jacobian to the mean gradient divided by its noise-weighted trace. If the mean gradient is a typical direction for that Jacobian, concentration of measure gives $m/N \approx \mathrm{SNR}_f$ whatever the step rule. This last step is a heuristic, not a derivation.

**Momentum.** With momentum the step is an odd function of the momentum buffer, an exponential average of past gradients whose mean is $\bar g$ and whose noise covariance is about $\tfrac{1-\beta_1}{1+\beta_1}$ times that of $\xi$. Equations (0) to (5) hold with this step. Momentum changes the weight of the current gradient in the step and the noise level of the buffer, both independent of rank.

**Noise distribution.** Equations (0) to (5) assume nothing about the distribution of $\xi$ beyond the independence assumption of Appendix A. Only the Stein step of Appendix D uses Gaussian noise. Minibatch gradient noise need not be Gaussian at a batch of 16 sequences (Panigrahi et al., arXiv 1910.09626, find Gaussian one-dimensional projections at batch 256 and above early in training, not at batch 32).

# Part II. Measurements

All measurements use PoLoRA on OpenMathInstruct-2, one seed per rank. The Qwen runs use Qwen2.5-0.5B, a batch of 16 sequences of 2048 tokens, and 2000 steps at a constant learning rate per rank, followed by a 500-step drain at one tenth of it. Exponents on Qwen are fitted over r16–r128 unless stated, because the key and value projections of Qwen2.5-0.5B are 128 wide.

## 7. The power law, the floor and the mean path

**Fit of (1)** to measured $F$ and $\bar{\mathcal L}$:

| model, ranks | $\alpha$ | $\beta$ | $\kappa$ | $\nu$ | $(\beta-\alpha)/(\kappa+\nu)$ |
|---|---|---|---|---|---|
| Llama-3.2-1B, r16–r256 | 0.12 | 0.07 | 2.06 | 0.86 | −0.016 |
| Qwen2.5-0.5B, r16–r128 | 0.18 | 0.12 | 1.17 | 0.98 | −0.032 |

The measured $S^*$ has rank exponent −0.051 on Llama (r16–r256). On Qwen it is 0.0101 at r16 and 0.0080 at r256, an exponent of −0.085.

**Floor, test of (3).** The measured floor divided by $\tfrac S4 N$ is 0.22 to 0.25 at every rank on Qwen. Equation (3) misses the level of the floor by a factor of about 4 but gives its rank dependence: $a_N = 0.23$ against the fitted $\alpha = 0.18$.

**Mean path, test of $\beta$ without the fit.** The change of the drained loss between two step sizes a factor 2 apart, divided by the distance moved, has rank exponent 0.19 at first order and 0.25 including the second-order term, against $a_N = 0.23$.

## 8. Signal-to-noise ratio through the factors

Relative to factors with random directions and the same norms, $\mathrm{SNR}_f = \tfrac{\|\bar g\|^2}{\mathbb E\|\xi\|^2}\, s(r)$, where $s(r)$ is the selectivity of the trained factors. Random factors give $s = 1$ at every rank. At each rank's own step-2000 weights on Qwen:

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| $s(r)$ | 1.07 ± 0.08 | 1.01 ± 0.12 | 0.99 ± 0.08 | 0.97 ± 0.08 | 0.98 ± 0.08 |

The trained factors take up mean gradient and noise in the same proportion as random factors, at every rank, so by §6 any rank dependence of $m/N$ comes from the step rule.

## 9. Direct estimates of $m/N$

Step-response probe at the step-2000 checkpoint of each rank, 64 minibatch draws. "Momentum on" uses the optimizer state as checkpointed; "momentum off" sets $\beta_1 = 0$ for the probed step.

| rank | $\mathrm{SNR}_f$ | $m/N$, momentum on | $m/N$, momentum off |
|---|---|---|---|
| 16 | 0.0224 | 0.0064 | 0.0104 |
| 32 | 0.0289 | 0.0026 | 0.0101 |
| 64 | 0.0227 | 0.0054 | 0.0075 |
| 256 | 0.0235 | 0.0036 | 0.0058 |

$\mathrm{SNR}_f$ comes from the same minibatch draws, with the mean-gradient energy corrected for its bias of one $n$-th of the noise energy over $n$ draws. Its rank exponent is −0.01, in agreement with §8.

- $m/N$ is below $\mathrm{SNR}_f$ at every rank, by a factor 0.25 to 0.46 with momentum off. The concentration heuristic of Appendix D, $m/N \approx \mathrm{SNR}_f$, fails in level.

- Rank exponent of $m/N$ over r16–r256: −0.10 with momentum on, −0.23 with momentum off. With $\mathrm{SNR}_f$ flat, the ratio $(m/N)/\mathrm{SNR}_f$ carries the same exponents. By §5 these correspond to rank exponents of $S^*$ of −0.05 and −0.11, against the measured −0.085.
- These values are provisional. At a single checkpoint the momentum buffer carries about $1/(1-\beta_1) = 10$ steps of frozen noise, so $m$ with momentum on is one sample of a random quantity (r32 is half its neighbours), and the probe gives no standard error on $m$. The r128 probe ran out of GPU memory.
- A rerun averages $m$ over 8 checkpoints 20 steps apart at each rank and reports a standard error across them.

# Part III. Open

1. The rank exponent of $m/N$ from the multi-checkpoint rerun (§9).
2. If $m/N$ falls with rank, which property of the PoLoRA step rule causes it, given that the factors do not (§8).
3. The factor of about 4 between (3) and the measured floor (§7).
4. $m$ is measured at the iterate, not at the end of the mean path as (4) requires. The gradient at the iterate includes the pull back towards the mean path.
5. The same measurements on Llama and for AdamW.

## Appendix A. The floor, equation (3)

Symbols used only here: $J = \partial u/\partial g$, the response of the step to the current minibatch gradient with optimizer state fixed; $C$, the covariance of $\xi$; $H$, the Hessian of the expected loss; $\delta_t = w_t - \bar w_t$ with stationary covariance $\Sigma$. Then $u - \mathbb E u = J\xi$ and $N = \operatorname{tr}(JC)$.

Assumptions: (A1) linear response, $u_t = \bar u(\bar w_t) + J\,(g_t - \bar g(\bar w_t))$ with $J$ fixed over the window; (A2) quadratic loss around the mean path; (A3) small step, $S\|JH\| \ll 1$; (A4) $J$ symmetric and invertible, which holds for a diagonal preconditioner and for a polar step; (A5) $\xi_t$ independent of $\delta_t$ and of earlier noise.

$$
\begin{aligned}
\delta_{t+1} &= \delta_t - S J\,(H\delta_t + \xi_t) && \text{A1, A2}\\
\Sigma &= (I - SJH)\,\Sigma\,(I - SJH)^\top + S^2 J C J && \text{A5, stationarity}\\
JH\Sigma + \Sigma HJ &= S\,JCJ && \text{drop the } S^2 \text{ term (A3), } J^\top = J \text{ (A4)}\\
2\operatorname{tr}(H\Sigma) &= S\operatorname{tr}(JC) && \text{multiply by } J^{-1} \text{ on the left, take the trace}\\
F = \tfrac12\operatorname{tr}(H\Sigma) &= \tfrac S4\operatorname{tr}(JC) = \tfrac S4\,N && \text{A2, } \delta \text{ of mean zero}
\end{aligned}
$$

## Appendix B. The mean path, equation (4)

Assumptions: (B1) the mean step $\bar u(w)$ at given weights does not depend on $S$, which holds for a normalised step once the optimizer state has adapted to the current weights; (B2) small steps, so the mean path $\bar w_{t+1} = \bar w_t - S\,\bar u(\bar w_t)$ follows the flow $d\bar w/d\tau = -\bar u(\bar w)$ in $\tau = S\,t$; (B3) the gradient of the eval loss on the mean path equals $\bar g$, the expected training gradient.

By (B1) and (B2) the eval loss at the end of the mean path is a function of $\tau = S\,T$ alone, $\bar{\mathcal L}(S, T) = \ell(S\,T)$. Along the flow, $\ell'(\tau) = \langle \bar g, d\bar w/d\tau\rangle = -\langle \bar g, \bar u\rangle = -m$ by (B3), so

$$-\frac{\partial\bar{\mathcal L}}{\partial\ln S} = -S\,T\,\ell'(S\,T) = S\,T\,m.$$

## Appendix C. Normalised SGD with factors of random direction

For one matrix, SGD on the factors moves the merged weight by $-\eta\,\mathcal J(g)$ with $\mathcal J(g) = BB^\top G + G A^\top A$, and normalised SGD takes $u = \mathcal J(g)/\|\mathcal J(g)\|$. Write $q(X) = \langle X, \mathcal J(X)\rangle = \|B^\top X\|^2 + \|X A^\top\|^2$. If $\|\mathcal J(g)\|$ varies little between minibatches, at a value $Z$, then $u \approx \mathcal J(g)/Z$ is linear in $G$, and

$$m \approx \frac{q(\bar g)}{Z}, \qquad N \approx \frac{\mathbb E\,q(\xi)}{Z}, \qquad \frac mN \approx \frac{\operatorname{tr}(B^\top \bar g\bar g^\top B) + \operatorname{tr}(A\bar g^\top\bar g A^\top)}{\operatorname{tr}(B^\top C_{\rm out} B) + \operatorname{tr}(A C_{\rm in} A^\top)},$$

with $C_{\rm out} = \mathbb E[\xi\xi^\top]$ and $C_{\rm in} = \mathbb E[\xi^\top\xi]$. Both traces are sums over the $r$ columns $b_k$ of $B$ and rows $a_k$ of $A$. If each $b_k$ and $a_k$ has a uniformly random direction independent of $\bar g$ and $\xi$, then $\mathbb E[b^\top M b] = \|b\|^2 \operatorname{tr}M/d_{\rm out}$ and similarly for $a$, and since $\operatorname{tr}C_{\rm out} = \operatorname{tr}C_{\rm in} = \mathbb E\|\xi\|^2$,

$$\frac mN = \frac{\|\bar g\|^2}{\mathbb E\|\xi\|^2},$$

the signal-to-noise ratio of the full weight gradient, independent of $r$ and of the factor norms.

**When $\|\mathcal J(g)\|$ concentrates.** Write $\|\mathcal J(\xi)\|^2 = \sum_i \lambda_i z_i^2$, where $\lambda_i$ are the eigenvalues of the covariance of $\mathcal J(\xi)$ and the $z_i$ have unit variance. For independent $z_i$ its relative standard deviation is $\sqrt{2/d_{\rm eff}}$ with $d_{\rm eff} = (\sum_i\lambda_i)^2/\sum_i\lambda_i^2$, the effective number of noise directions. With noise spread over many directions, $d_{\rm eff}$ is large and the normaliser $Z$ barely varies between minibatches. The spread of $\|\Delta w\|$ over the probe's minibatch draws measures this directly.

## Appendix D. General step rules

This appendix extends Appendix C to any step rule that is odd at fixed optimizer state, $u = f(x)$ with $f(-x) = -f(x)$, where $x = (B^\top g, g A^\top)$ is the factor gradient with mean $\bar x$ and noise $\zeta$. Normalised SGD, sign steps, polar steps, and Adam with its second moment held fixed are all odd. With momentum, $f$ is odd in the momentum buffer (§6). Let $C$ be the covariance of $\zeta$ and $K = \mathbb E[\partial f/\partial x]$ the Jacobian of the step averaged over the noise.

**Derived, for Gaussian noise.** Stein's lemma gives, exactly,

$$N = \mathbb E\langle \zeta, f(\bar x + \zeta)\rangle = \operatorname{tr}(C K).$$

Since $f$ is odd and $\zeta$ symmetric, $\mathbb E f(\zeta) = 0$, so $\mathbb E f(\bar x + \zeta) = \widetilde K \bar x$ with $\widetilde K = \int_0^1 \mathbb E[\partial f(t\bar x + \zeta)]\,dt$, exactly. When $\|\bar x\|^2 \ll \mathbb E\|\zeta\|^2$, $\widetilde K \approx K$ and

$$\frac mN \approx \frac{\langle \bar x, K \bar x\rangle}{\operatorname{tr}(CK)}.$$

For non-Gaussian noise, Stein's lemma holds up to terms in the higher cumulants of $\zeta$.

**Heuristic, by concentration of measure.** Write $\bar x = \|\bar x\|\,\theta$. Suppose $\theta$ were a direction drawn with the shape of the noise, $\theta = C^{1/2}z/\|C^{1/2}z\|$ with $z$ isotropic. Then both $\langle C^{1/2}z, K C^{1/2}z\rangle$ and $\|C^{1/2}z\|^2$ concentrate at their means (Hanson–Wright), with relative deviations of order $1/\sqrt{d_{\rm eff}}$, and

$$\langle\theta, K\theta\rangle \approx \frac{\operatorname{tr}(CK)}{\operatorname{tr}C}, \qquad \frac mN \approx \frac{\|\bar x\|^2}{\operatorname{tr}C} = \mathrm{SNR}_f.$$

This is the concentration phenomenon behind Dvoretzky's theorem: in high dimension almost every direction looks typical to a fixed operator. The step rule $K$ then drops out of $m/N$, and the rank dependence of $m/N$ is that of $\mathrm{SNR}_f$. A rank dependence of $m/N$ beyond $\mathrm{SNR}_f$ requires the mean gradient to be a special direction for $K$, as it would be, for example, if the optimizer's state is built from statistics that single out $\bar x$.

## Sources

| item | data | how to reproduce |
|---|---|---|
| Fit table and $S^*$ exponents (§7) | Llama: averaged weights, coefficient 0.99 (`results/frob_ema/`, `results/frob_ema_l40s/`), $S^*$ grid `sstar_collapse.load_grid()`. Qwen: drained runs (`results/real_river/central_flow_arms.json`) | `python scripts/analysis/sstar_powerlaw_fit.py` → `results/real_river/sstar_powerlaw_fit.json` |
| Qwen measured $S^*$ (§7) | `logs/e9*_drained_adapters_qwen05*` | `docs/notes/shared_step_size_central_flow.md` §6.1 |
| Floor test and $a_N$ (§7) | step-response probe at step-2000 checkpoints, `results/step_response/resp_r*.json`; tangent noise `results/tangent_noise/r*_hi.json` | `python scripts/analysis/step_response_exponents.py` |
| $\beta$ without the fit (§7) | `results/real_river/river_valley_5rank.json` | `scripts/analysis/real_river_valley.py --spec`; table in `docs/notes/shared_step_size_central_flow.md` §6.1 |
| $s(r)$ (§8) | `results/projected_snr/profile_own_r*.json` | `scripts/analysis/projected_snr.py --profile r<rank> --random_twins`; `docs/notes/shared_step_size_central_flow.md` §9.4 |
| $m/N$ (§9) | `results/step_response/mean_r*.json` | `python scripts/diag/update_noise_run.py results/step_response/train_r<r>.log <ckpt_step2000> <out.json> 64 4`; $m/N$ = `cross_mean / cross_cov`; $\mathrm{SNR}_f$ = `(grad_mean2 - grad_noise2/n_draws) / grad_noise2` |
| probe code | `lora_playground/update_noise.py` | fields `cross_cov` $= -S\,N$, `cross_mean` $= -S\,m$ (bias-corrected), `mean_fraction` $= m/(m+N)$ |

Limits of the measurements:

- One seed per rank, and three step sizes per rank in the fits of (1).
- The fitted $\beta$ is close to degenerate with the free offset $\mathcal L_0(r)$.
- The Llama split into $F$ and $\bar{\mathcal L}$ depends on the averaging coefficient (floors 3% to 19% larger at 0.995).
- The step-response and tangent-noise probes use different checkpoints and batch sizes, so only rank exponents are compared across them.
