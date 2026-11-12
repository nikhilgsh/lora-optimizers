# Rank dependence of the best merged step size

## 1. Question

- $r$: the LoRA rank.
- $S$: the size of one training step, the Frobenius norm of the change $B\,dA + dB\,A$ of a merged weight matrix, median over the adapted matrices.
- $\mathcal L(S, r)$: the eval loss after a fixed number of steps $T$ at step size $S$. $S^*(r)$: the step size that minimises it.

With the PoLoRA optimizer, $S^*$ changes by at most about 15% from r16 to r256 (Figure 1). Why does it barely depend on rank?

## 2. Two parts of the loss

Noisy gradients make the weights fluctuate around a smoother trajectory, the **mean path**. Split the loss into the loss $\bar{\mathcal L}$ on the mean path and the **floor** $F = \mathcal L - \bar{\mathcal L}$, the loss that the fluctuation costs. A larger step goes further along the mean path, which lowers $\bar{\mathcal L}$, and fluctuates more, which raises $F$. Model both as power laws:

$$\bar{\mathcal L} = \mathcal L_0(r) + c_{\rm m}\, r^{\beta} S^{-\kappa}, \qquad F = c_F\, r^{\alpha} S^{\nu}. \tag{1}$$

Setting $\partial\mathcal L/\partial S = 0$ gives

$$S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}. \tag{2}$$

So $S^*$ is rank-free when the floor and the mean-path excess grow with rank at the same rate, $\alpha = \beta$. The fits (Figure 2) give:

| | $\alpha$ | $\beta$ | $\kappa$ | $\nu$ | exponent of $S^*$ |
|---|---|---|---|---|---|
| Llama-3.2-1B, r16–r256 | 0.12 | 0.07 | 2.06 | 0.86 | −0.016 |
| Qwen2.5-0.5B, r16–r128 | 0.18 | 0.12 | 1.17 | 0.98 | −0.032 |

The question is why $\alpha \approx \beta$. Sections 3–4 explain $\alpha$; section 5 sets up $\beta$, which is not yet explained.

## 3. The floor is set by the noise that reaches the step

Write the normalised step as $u = -\Delta w / S$, and split it and the minibatch gradient into mean and noise:

- $\xi$: the noise in the minibatch gradient, projected onto the directions the rank-$r$ factors can move.
- $\delta u$: the noise in the step.

The **step noise** $N$ is how much of the gradient noise reaches the step:

$$N = \mathbb E\langle \xi, \delta u\rangle.$$

Under a linear-response, quadratic-loss, small-step model (Appendix A),

$$F = \tfrac{S}{4}\,N. \tag{3}$$

The curvature drops out, so the floor grows with rank exactly as $N$ does. On Qwen the measured $F$ divided by $\tfrac S4 N$ is 0.22–0.25 at every rank: (3) misses the level by about 4× but gets the rank dependence ($N \propto r^{0.23}$, against the fitted $\alpha = 0.18$).

## 4. Why $N$ grows only as $r^{0.23}$

By Cauchy–Schwarz,

$$N \le \sqrt{\mathbb E\|\delta u\|^2 \cdot \mathbb E\|\xi\|^2}, \tag{4}$$

with equality only if the step answers every direction of noise with the same gain. The two factors on the right behave differently:

- **Gradient noise $\mathbb E\|\xi\|^2$ grows as $r$.** The rank-$r$ factors span about $r(d_{\rm in} + d_{\rm out})$ directions of each weight matrix, and random factors take up noise in proportion to that count. Measured on Qwen: $\propto r^{1.00}$.
- **Step noise energy $\mathbb E\|\delta u\|^2$ does not grow.** The step has fixed size $S$, and noise is about half of its energy at every rank. Measured: $\propto r^{-0.07}$.

So (4) caps $N$ at about $r^{1/2}$. A plain normalised gradient step $u \propto g/\|g\|$ answers all noise directions alike and would reach the cap. PoLoRA reaches $r^{0.23}$: its step answers the noise less and less uniformly as rank grows.

| on Qwen, r16–r128 | rank exponent |
|---|---|
| gradient noise $\mathbb E\|\xi\|^2$ | 1.00 |
| step noise energy $\mathbb E\|\delta u\|^2$ | −0.07 |
| cap from (4) | 0.46 |
| $N$ | 0.23 |

## 5. The mean path: speed and amount

Let $\bar g$ be the mean gradient and $\bar u$ the mean step. If $\bar u = v\,\bar g$, the mean path is gradient descent with learning rate $S v$. In general define the **speed**

$$v = \frac{\langle \bar g, \bar u\rangle}{\|\bar g\|^2},$$

the learning rate per unit $S$ of the mean path along the mean gradient. Assume rank changes the mean path only through $v$ and through the **amount** of loss there is to remove, $E(r)$:

$$\bar{\mathcal L} - \mathcal L_0 = E(r)\,(S\,v\,T)^{-\kappa} \quad\Longrightarrow\quad \beta = a_E - \kappa\, a_v, \tag{5}$$

where $a_E$ and $a_v$ are the rank exponents of $E$ and $v$.

The amount $E$ grows with rank because a larger rank opens more directions to descend. For random factors it grows like the number of directions, $a_E = 1$, just as the gradient noise does in section 4. Then the fitted $\beta = 0.12$ requires

$$a_v = \frac{a_E - \beta}{\kappa} \approx \frac{1 - 0.12}{1.17} \approx 0.75 :$$

the mean path must speed up with rank while the step noise per unit gradient noise ($N / \mathbb E\|\xi\|^2 \propto r^{-0.77}$) slows down. Neither $a_v$ nor $a_E$ has been measured.

## 6. Open

1. Measure $v$ at r16–r128. The step-response probe accumulates $\bar g$ and $\bar u$ but does not log $\langle \bar g, \bar u\rangle$.
2. Measure $a_E$ independently of $\beta$. With three step sizes per rank and a free $\mathcal L_0(r)$, the fitted $\beta$ is close to degenerate with $\mathcal L_0(r)$.
3. Why PoLoRA answers noise less uniformly at higher rank.
4. The factor of about 4 between (3) and the measured floor.
5. Momentum. Appendix A treats the step as responding only to the current minibatch. With momentum off in the probe, $N$ is 1.4× larger.
6. The same analysis for AdamW, and for Llama, where gradient noise grows only as $D^{0.78}$.

## Appendix A. Derivation of (3)

Symbols used only here: $w$, the stacked adapted weights; $\bar w_t$, the mean path, $\bar w_{t+1} = \bar w_t - S\,\bar u(\bar w_t)$; $\delta_t = w_t - \bar w_t$ with stationary covariance $\Sigma$; $H$, the Hessian of the expected loss; $J = \partial u/\partial g$, the response of the step to the current minibatch gradient with optimizer state held fixed, so $\delta u = J\xi$; $C$, the covariance of $\xi$.

Assumptions: (A1) linear response, $u_t = \bar u(\bar w_t) + J\,(g_t - \bar g(\bar w_t))$ with $J$ fixed over the window; (A2) quadratic loss around the mean path; (A3) small step, $S\|JH\| \ll 1$; (A4) $J$ symmetric and invertible (true for a diagonal preconditioner and for a polar step); (A5) $\xi_t$ independent of $\delta_t$ and of earlier noise.

$$
\begin{aligned}
\delta_{t+1} &= \delta_t - S J\,(H\delta_t + \xi_t) && \text{A1, A2}\\
\Sigma &= (I - SJH)\,\Sigma\,(I - SJH)^\top + S^2 J C J && \text{A5, stationarity}\\
JH\Sigma + \Sigma HJ &= S\,JCJ && \text{drop the } S^2 \text{ term (A3), } J^\top = J \text{ (A4)}\\
2\operatorname{tr}(H\Sigma) &= S\operatorname{tr}(JC) && \text{multiply by } J^{-1} \text{ on the left, take the trace}\\
F = \tfrac12\operatorname{tr}(H\Sigma) &= \tfrac S4\operatorname{tr}(JC) = \tfrac S4\,N && \text{A2, } \delta \text{ of mean zero, } N = \mathbb E\langle\xi, J\xi\rangle
\end{aligned}
$$

## Sources

Optimizer PoLoRA, data OpenMathInstruct-2, one seed. Figures: `notebooks/sstar_collapse.ipynb`.

| item | runs | analysis |
|---|---|---|
| Figure 1, $S^*$ against rank | Llama fixed learning rate, 9000 steps (`sstar_collapse.load_grid()`); Llama $S$ held constant, 2000 steps (`results/frob_step/`) | parabola in $\ln S$ per rank |
| Figure 2 and the table in §2 | Llama: averaged weights, coefficient 0.99 (`results/frob_ema/`, `results/frob_ema_l40s/`); Qwen: 500-step drain at one tenth of the learning rate (`results/real_river/central_flow_arms.json`) | `scripts/analysis/sstar_powerlaw_fit.py` → `results/real_river/sstar_powerlaw_fit.json` |
| Check of (3) | Qwen step-2000 checkpoints | step-response probe `lora_playground/update_noise.py`, `results/step_response/`; drain fraction from `docs/notes/shared_step_size_central_flow.md` §9.1 |
| Exponents in §4 (Qwen, r16–r128) | `results/step_response/resp_r*.json`, `results/tangent_noise/r*_hi.json` | `python scripts/analysis/step_response_exponents.py [--momentum off]` |
| Llama gradient noise | saved step-2000 adapters | `scripts/analysis/tangent_noise_spectrum.py --noise_only` |

Limits: one seed; three step sizes per rank in the fits; the Llama split into $F$ and $\bar{\mathcal L}$ depends on the averaging coefficient (floors 3–19% larger at 0.995); averaging and draining both enlarge $F$ slightly; Qwen exponents stop at r128 because its key and value projections are 128 wide.
