# Rank dependence of the best merged step size

## 1. Question and summary

With the PoLoRA optimizer, the step size $S^*$ that minimises the eval loss after a fixed number of steps changes by at most about 15% between LoRA rank 16 and rank 256. This note asks why.

Summary of the argument, each step derived or measured below:

1. The loss splits into a mean-path part and a floor. $S^*$ is rank-free exactly when both grow with rank at the same rate (§3).
2. The floor equals $\tfrac S4 N$, where $N$ is the gradient noise passed into the step (§4). The mean-path gain per unit $\ln S$ equals $S\,T\,m$, where $m$ is the mean gradient passed into the mean step (§5).
3. Hence $S^*$ is rank-free exactly when $m/N$ is rank-free (§6).
4. $m/N$ is the product of the gradient's signal-to-noise ratio through the factors, which is measured to be rank-free, and an optimizer selectivity $\omega$ (§7). Whether $\omega$ is rank-free is the open measurement (§8).

## 2. Setup and notation

- $r$: the LoRA rank. Each adapted weight matrix is $W = W_0 + BA$ with $B \in \mathbb R^{d_{\rm out}\times r}$, $A \in \mathbb R^{r\times d_{\rm in}}$.
- $\Delta w$: the change of all merged weights in one optimizer step, to first order $B\,dA + dB\,A$ per matrix.
- $S$: the step size, the Frobenius norm of $\Delta w$ per matrix, median over matrices. $u = -\Delta w/S$ is the step per unit $S$.
- $g$: the minibatch gradient. $\bar g = \mathbb E g$ is its mean and $\xi = g - \bar g$ its noise, with $\mathbb E$ over minibatches at fixed weights and fixed optimizer state.
- $T$: the number of training steps. $\mathcal L(S, r)$: the eval loss after $T$ steps at constant step size $S$. $S^*(r) = \arg\min_S \mathcal L$.

Two cross terms between gradient and step carry the argument:

$$m = \langle \mathbb E g,\ \mathbb E u\rangle, \qquad N = \mathbb E\langle g, u\rangle - \langle \mathbb E g,\ \mathbb E u\rangle = \mathbb E\langle \xi,\ u - \mathbb E u\rangle. \tag{0}$$

$m$ is the first-order loss decrease per unit $S$ that the mean step makes on the mean gradient. $N$ is the extra decrease the step appears to make on its own minibatch, because $u$ partly follows that minibatch's noise. The inner products can be taken in merged weights or in factor space, since $\langle G,\ B\,dA + dB\,A\rangle = \langle B^\top G, dA\rangle + \langle G A^\top, dB\rangle$ for every matrix.

For a quantity $X$, $a_X$ denotes its rank exponent, $X \propto r^{a_X}$ at fixed $S$.

## 3. Two parts of the loss

Noisy gradients make the weights fluctuate around a smoother trajectory, the **mean path** $\bar w_t$. Let $\bar{\mathcal L}$ be the eval loss on the mean path and $F = \mathcal L - \bar{\mathcal L}$ the **floor**, the loss the fluctuation costs. We model both as power laws in $S$ and $r$:

$$\bar{\mathcal L} = \mathcal L_0(r) + c_{\rm m}\, r^{\beta} S^{-\kappa}, \qquad F = c_F\, r^{\alpha} S^{\nu}. \tag{1}$$

- $\kappa > 0$: how fast the mean-path excess falls with $S$, since a larger step travels further along the mean path.
- $\nu > 0$: how fast the floor grows with $S$, since a larger step fluctuates more.
- $\alpha$, $\beta$: how the floor and the mean-path excess grow with rank.

Setting $\partial\mathcal L/\partial S = 0$ gives

$$S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}, \tag{2}$$

so $S^*$ is rank-free exactly when $\alpha = \beta$. Fits of (1) to measured $F$ and $\bar{\mathcal L}$ give exponents of $S^*$ close to zero:

| model, ranks | $\alpha$ | $\beta$ | $\kappa$ | $\nu$ | $(\beta-\alpha)/(\kappa+\nu)$ |
|---|---|---|---|---|---|
| Llama-3.2-1B, r16–r256 | 0.12 | 0.07 | 2.06 | 0.86 | −0.016 |
| Qwen2.5-0.5B, r16–r128 | 0.18 | 0.12 | 1.17 | 0.98 | −0.032 |

The measured $S^*$ has exponent −0.051 on Llama (r16–r256). On Qwen the measured $S^*$ is 0.0101 at r16 and 0.0080 at r256, an exponent of −0.085.

## 4. The floor: $\alpha = a_N$

Under a linear-response, quadratic-loss, small-step model (Appendix A),

$$F = \frac S4\, N. \tag{3}$$

The curvature of the loss cancels, so $\alpha = a_N$. On Qwen the measured floor divided by $\tfrac S4 N$ is 0.22 to 0.25 at every rank. Equation (3) therefore misses the level of the floor by a factor of about 4 but gives its rank dependence: $a_N = 0.23$ against the fitted $\alpha = 0.18$, both over r16–r128.

## 5. The mean path: $\beta = a_m$

If the step direction at given weights does not depend on $S$ and the step is small (Appendix B), the mean path depends on $S$ and $T$ only through $\tau = S\,T$, and

$$-\frac{\partial\bar{\mathcal L}}{\partial \ln S} = S\,T\,m, \tag{4}$$

with $m$ evaluated at the end of the mean path. The left side equals $\kappa\,c_{\rm m}\,r^\beta S^{-\kappa}$ by (1), so at fixed $S$, $\beta = a_m$.

A fit-free check uses the change of the drained loss between two step sizes a factor 2 apart on Qwen, divided by the distance moved: its rank exponent is 0.19 at first order and 0.25 including the second-order term, against $a_N = 0.23$ (r16–r128).

## 6. Condition for a rank-free $S^*$

The optimum of (1) satisfies $-\partial\bar{\mathcal L}/\partial\ln S = \partial F/\partial \ln S = \nu F$. By (3) and (4),

$$4\,T\,m = \nu\,N \quad\text{at } S = S^*. \tag{5}$$

$S^*$ is therefore rank-free exactly when $m/N$ is rank-free. Since $\mathbb E\langle g, u\rangle = m + N$ by (0), this is the same as $\langle \mathbb E g, \mathbb E u\rangle$ and $\mathbb E\langle g, u\rangle$ having the same rank exponent. By (2), a residual rank exponent $a_{m/N}$ moves $S^*$ by $r^{a_{m/N}/(\kappa+\nu)}$.

## 7. Decomposition of $m/N$

Work in factor space. Let $g_f = (B^\top G, G A^\top)$ be the factor gradient, with mean $\bar g_f$ and noise $\xi_f$, so that $m$ and $N$ in (0) are factor-space inner products. Define the factor signal-to-noise ratio and the **optimizer selectivity**

$$\mathrm{SNR}_f = \frac{\|\bar g_f\|^2}{\mathbb E\|\xi_f\|^2}, \qquad \omega = \frac{m/\|\bar g_f\|^2}{N/\mathbb E\|\xi_f\|^2}. \tag{6}$$

$\omega$ is the response of the step to the mean gradient per unit of its energy, divided by the response to the noise per unit of noise energy. By definition,

$$\frac mN = \mathrm{SNR}_f \cdot \omega. \tag{7}$$

**$\mathrm{SNR}_f$ is rank-free (measured).** Relative to factors with random directions and the same norms, $\mathrm{SNR}_f = \tfrac{\|\bar G\|^2}{\mathbb E\|\Xi\|^2}\, s(r)$, where $\bar G$ and $\Xi$ are the mean and noise of the weight gradient and $s(r)$ is the selectivity of the trained factors. Random factors give $s = 1$ at every rank. At each rank's own step-2000 weights on Qwen:

| rank | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| $s(r)$ | 1.07 ± 0.08 | 1.01 ± 0.12 | 0.99 ± 0.08 | 0.97 ± 0.08 | 0.98 ± 0.08 |

So the trained factors take up mean gradient and noise in the same proportion as random factors, at every rank.

**$\omega$ rank-free is the remaining hypothesis.** It says the optimizer responds to the mean gradient as it would to a typical noise direction. Three observations make it the natural generic property:

- For normalised SGD on the factors with factors of random direction, $\omega = 1$ exactly and $m/N = \|\bar G\|^2/\mathbb E\|\Xi\|^2$, independent of $r$ (Appendix C).
- Heuristic, not derived: for an optimizer whose state is built from the second moment $\mathbb E[g g^\top] = C + \bar g\bar g^\top \approx C$, the step responds to a direction according to where that direction sits in the eigenbasis of $C$. By concentration of measure, almost every direction drawn with the shape of the noise sits there like a typical noise sample, so $\omega \ne 1$ requires the mean gradient to be a special direction for the optimizer.
- $s(r) = 1$ is the same property with the identity in place of the optimizer.

**Momentum.** With momentum the step is an odd function of the momentum buffer $h$, an exponential average of past gradients, and $h = \bar g + {}$noise with covariance about $\tfrac{1-\beta_1}{1+\beta_1} C$. Equations (0) to (7) hold with this step. Momentum changes the fresh gradient's weight in the step and the noise level of $h$, both independent of rank.

**Noise distribution.** Equations (6) and (7) assume nothing about the distribution of $\xi$. Minibatch gradient noise need not be Gaussian at our batch of 16 sequences (Panigrahi et al., arXiv 1910.09626, find Gaussian one-dimensional projections at batch 256 and above early in training, not at batch 32).

## 8. Measurements of $m$ and $N$

Step-response probe on Qwen2.5-0.5B, PoLoRA, at the step-2000 checkpoint of each rank, 64 minibatch draws per checkpoint. "Momentum on" uses the optimizer state as checkpointed; "momentum off" sets $\beta_1 = 0$ for the probed step.

| rank | $m/N$, momentum on | $m/N$, momentum off |
|---|---|---|
| 16 | 0.0064 | 0.0104 |
| 32 | 0.0026 | 0.0101 |
| 64 | 0.0054 | 0.0075 |
| 256 | 0.0036 | 0.0058 |

- Rank exponent of $m/N$ over r16–r256: −0.10 with momentum on, −0.23 with momentum off. By §6 these predict exponents of $S^*$ of −0.05 and −0.11, against the measured −0.085.
- These values are provisional. At a single checkpoint the momentum buffer carries about $1/(1-\beta_1) = 10$ steps of frozen noise, so $m$ with momentum on is one sample of a random quantity (r32 is half its neighbours), and the probe gives no standard error on $m$. The r128 probe ran out of GPU memory.
- A rerun averages $m$ over 8 checkpoints 20 steps apart at each rank and reports a standard error across them.

Since $\mathrm{SNR}_f$ is rank-free (§7), the rank exponent of $m/N$ is that of $\omega$.

## 9. Open

1. The rank exponent of $m/N$, and hence of $\omega$, from the multi-checkpoint rerun (§8).
2. If $\omega$ falls with rank, which property of the PoLoRA step makes the mean gradient a special direction for it.
3. The factor of about 4 between (3) and the measured floor.
4. $m$ is measured at the iterate, not at the end of the mean path, as (4) requires. The gradient at the iterate includes the pull back towards the mean path.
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

For one matrix, SGD on the factors moves the merged weight by $-\eta\,\mathcal J(G)$ with $\mathcal J(G) = BB^\top G + G A^\top A$, and normalised SGD takes $u = \mathcal J(G)/\|\mathcal J(G)\|$. Write $q(X) = \langle X, \mathcal J(X)\rangle = \|B^\top X\|^2 + \|X A^\top\|^2$. If $\|\mathcal J(G)\|$ varies little between minibatches, at a value $Z$, then $u \approx \mathcal J(G)/Z$ is linear in $G$, and

$$m \approx \frac{q(\bar G)}{Z}, \qquad N \approx \frac{\mathbb E\,q(\Xi)}{Z}, \qquad \frac mN \approx \frac{\operatorname{tr}(B^\top \bar G\bar G^\top B) + \operatorname{tr}(A\bar G^\top\bar G A^\top)}{\operatorname{tr}(B^\top C_{\rm out} B) + \operatorname{tr}(A C_{\rm in} A^\top)},$$

with $C_{\rm out} = \mathbb E[\Xi\Xi^\top]$ and $C_{\rm in} = \mathbb E[\Xi^\top\Xi]$. Both traces are sums over the $r$ columns $b_k$ of $B$ and rows $a_k$ of $A$. If each $b_k$ and $a_k$ has a uniformly random direction independent of $\bar G$ and $\Xi$, then $\mathbb E[b^\top M b] = \|b\|^2 \operatorname{tr}M/d_{\rm out}$ and similarly for $a$, and since $\operatorname{tr}C_{\rm out} = \operatorname{tr}C_{\rm in} = \mathbb E\|\Xi\|^2$,

$$\frac mN = \frac{\|\bar G\|^2}{\mathbb E\|\Xi\|^2},$$

the signal-to-noise ratio of the full weight gradient, independent of $r$ and of the factor norms.

## Sources

Optimizer PoLoRA, data OpenMathInstruct-2, one seed per rank. Qwen runs: Qwen2.5-0.5B, batch 16 sequences of 2048 tokens, 2000 steps at a constant learning rate per rank, then a 500-step drain at one tenth of it.

| item | data | how to reproduce |
|---|---|---|
| Fit table (§3), exponents of $S^*$ | Llama: averaged weights, coefficient 0.99 (`results/frob_ema/`, `results/frob_ema_l40s/`), $S^*$ grid `sstar_collapse.load_grid()`. Qwen: drained runs (`results/real_river/central_flow_arms.json`) | `python scripts/analysis/sstar_powerlaw_fit.py` → `results/real_river/sstar_powerlaw_fit.json` |
| Qwen measured $S^*$ (§3) | `logs/e9*_drained_adapters_qwen05*` | `docs/notes/shared_step_size_central_flow.md` §6.1 |
| Floor check and $a_N$ (§4) | step-response probe at step-2000 checkpoints, `results/step_response/resp_r*.json`; tangent noise `results/tangent_noise/r*_hi.json` | `python scripts/analysis/step_response_exponents.py` |
| Fit-free check of $\beta$ (§5) | `results/real_river/river_valley_5rank.json` | `scripts/analysis/real_river_valley.py --spec`; table in `docs/notes/shared_step_size_central_flow.md` §6.1 |
| $s(r)$ (§7) | `results/projected_snr/profile_own_r*.json` | `scripts/analysis/projected_snr.py --profile r<rank> --random_twins`; `docs/notes/shared_step_size_central_flow.md` §9.4 |
| $m/N$ (§8) | `results/step_response/mean_r*.json` | `python scripts/diag/update_noise_run.py results/step_response/train_r<r>.log <ckpt_step2000> <out.json> 64 4`; $m/N$ = `cross_mean / cross_cov` |
| probe code | `lora_playground/update_noise.py` | fields `cross_cov` $= -S\,N$, `cross_mean` $= -S\,m$ (bias-corrected), `mean_fraction` $= m/(m+N)$ |

Limits of the measurements:

- One seed per rank, and three step sizes per rank in the fits of (1).
- The fitted $\beta$ is close to degenerate with the free offset $\mathcal L_0(r)$.
- The Llama split into $F$ and $\bar{\mathcal L}$ depends on the averaging coefficient (floors 3% to 19% larger at 0.995).
- Qwen exponents that stop at r128 do so because Qwen2.5-0.5B's key and value projections are 128 wide.
- The step-response and tangent-noise probes use different checkpoints and batch sizes, so only rank exponents are compared across them.
