# Rank dependence of the best merged step size

## 1. Question

- $r$: the LoRA rank.
- $S$: the size of one training step, the Frobenius norm of the change $B\,dA + dB\,A$ of a merged weight matrix, median over the adapted matrices.
- $\mathcal L(S, r)$: the eval loss after a fixed number of steps at step size $S$. $S^*(r)$: the step size that minimises it.

The best step size $S^*$ barely depends on rank: from r16 to r256 it changes by at most about 15% (Figure 1). Why?

## 2. Power-law model

Noisy gradients make the weights fluctuate around a smoother trajectory, the **mean path**. Let $\bar{\mathcal L}(S, r)$ be the eval loss on the mean path, and

$$F(S, r) = \mathcal L(S, r) - \bar{\mathcal L}(S, r)$$

the **floor**, the loss that the fluctuation costs. A larger step travels further along the mean path, which lowers $\bar{\mathcal L}$, and fluctuates more, which raises $F$. Model both as power laws:

$$\bar{\mathcal L}(S, r) = \mathcal L_0(r) + c_{\rm m}\, r^{\beta} S^{-\kappa}, \qquad F(S, r) = c_F\, r^{\alpha} S^{\nu}, \tag{1}$$

with $\kappa, \nu > 0$ and an offset $\mathcal L_0(r)$ independent of $S$. Setting $\partial\mathcal L/\partial S = 0$:

$$\kappa\, c_{\rm m}\, r^{\beta} S^{-\kappa} = \nu\, c_F\, r^{\alpha} S^{\nu} \quad\Longrightarrow\quad S^*(r) = \Bigl(\frac{\kappa\, c_{\rm m}}{\nu\, c_F}\Bigr)^{1/(\kappa+\nu)} r^{(\beta-\alpha)/(\kappa+\nu)}. \tag{2}$$

- $S^*$ is independent of rank exactly when the mean-path excess and the floor grow with rank at the same rate, $\alpha = \beta$.
- The exponents in $S$, $\kappa$ and $\nu$, only set how far a mismatch $\beta - \alpha$ moves $S^*$.

Measured (Figure 2): the two parts are close to power laws, with $\alpha \approx \beta \approx 0.1$ and $\kappa + \nu \approx 2$ to $3$. On Llama the exponents in $S$ also vary somewhat with rank. (2) restates the rank dependence of $S^*$ in terms of the two parts; the question becomes why $\alpha \approx \beta$.

## 3. A central-flow account of $\alpha$ and $\beta$

The argument holds for any optimizer.

### 3.1 Definitions

- $i = 1, \dots, L$ indexes the adapted weight matrices. $w$: all of them stacked into one vector.
- $\mathcal T_r$: the subspace of changes of $w$ that rank-$r$ factors can make, $\{B_i X_i + Y_i A_i\}_i$. Its dimension is $D = \sum_i D_i$ with $D_i = r\,(d_{{\rm in},i} + d_{{\rm out},i} - r)$ for $r \le \min(d_{{\rm in},i}, d_{{\rm out},i})$ (exact count). All vectors and matrices below live in $\mathcal T_r$.
- $u_t = -\Delta w_t / S_t$: the step direction, normalised so that its median per-matrix Frobenius norm is 1.
- $g_t = \bar g(w_t) + \xi_t$: the minibatch gradient, its expectation $\bar g$, and the gradient noise $\xi_t$ with covariance $C$.
- $H$: the Hessian of the expected loss.
- $C_{\rm full}$: the covariance of the gradient noise with respect to all adapted weights, of dimension $D_{\rm full} = \sum_i d_{{\rm in},i}\,d_{{\rm out},i}$. $C$ is its restriction to $\mathcal T_r$.
- $J = \partial u_t/\partial g_t$: how the step direction responds to the fresh gradient, with the optimizer state held fixed.
- $\bar w_t$: the mean path. $\delta_t = w_t - \bar w_t$, with stationary covariance $\Sigma$.
- $N = \operatorname{tr}(JC)$ and $m = \bar g^\top J\bar g$: the gradient noise and the mean gradient as seen through the step response. Their rank exponents $a_N$ and $a_m$ are defined by $N \propto r^{a_N}$ and $m \propto r^{a_m}$ at fixed $S$.

### 3.2 Assumptions

- (A1) Linear response: $u_t = \bar u_t + J\,(g_t - \bar g(\bar w_t))$, with $J$ fixed over the window. A first-order Taylor expansion; it holds when the step's normalisation barely changes between minibatches.
- (A2) Noise dominates: $\|\bar g\|^2 \ll \operatorname{tr}C$, so the average step direction is $J\bar g$ and the mean path is $\bar w_{t+1} = \bar w_t - S\,J\,\bar g(\bar w_t)$.
- (A3) Quadratic loss around the mean path: $\bar g(\bar w + \delta) = \bar g(\bar w) + H\delta$.
- (A4) Small step: $S\,\|JH\| \ll 1$.
- (A5) $J$ symmetric and invertible. True for a diagonal preconditioner and for a polar step, whose Jacobian is a Hessian of the nuclear norm.
- (A6) $\xi_t$ independent of $\delta_t$ and of earlier noise.
- (A7) Rank changes the mean path only through its speed: the mean-path loss after $T$ steps depends on $(S, r)$ only through $S\,m(r)$, with $m = \bar g^\top J\bar g$ compared at equal mean-path loss.

### 3.3 The floor

Subtracting the mean path from the iterate and taking covariances:

$$
\begin{aligned}
\delta_{t+1} &= \delta_t - S J\,(H\delta_t + \xi_t) && \text{A1, A2, A3}\\
\Sigma &= (I - SJH)\,\Sigma\,(I - SJH)^\top + S^2 J C J && \text{A6, stationarity}\\
JH\Sigma + \Sigma HJ &= S\,JCJ && \text{drop the } S^2 \text{ term (A4), } J^\top = J \text{ (A5)}\\
2\operatorname{tr}(H\Sigma) &= S\operatorname{tr}(JC) && \text{multiply by } J^{-1} \text{ on the left, take the trace}
\end{aligned}
$$

The floor is the average excess loss of the iterate over the mean path. To second order (A3), with $\delta$ of mean zero,

$$F = \tfrac12\operatorname{tr}(H\Sigma) = \frac S4\,N, \qquad N = \operatorname{tr}(JC). \tag{3}$$

The curvature cancels: the floor is set by the gradient noise as seen through the step response. Its rank exponent $\alpha$ is that of $N$.

Check: on Qwen the measured floor divided by $\tfrac S4 N$ is 0.22 to 0.25 at every rank, so (3) gives the rank dependence of the floor ($N \propto r^{0.20}$, against $\alpha = 0.18$), though not its level.

### 3.4 How $N$ grows with rank

**Step 1: the noise in $\mathcal T_r$ grows in proportion to its dimension.**

- *Exact (counting).* $D_i = r\,(d_{{\rm in},i} + d_{{\rm out},i})\,\bigl(1 - \tfrac{r}{d_{{\rm in},i} + d_{{\rm out},i}}\bigr)$. So $D \propto r$ only when $r \ll d_{{\rm in},i} + d_{{\rm out},i}$ for every $i$. At r256 the last factor is 0.90 to 0.98 across Llama-3.2-1B's layers. On Qwen2.5-0.5B it is 0.86 for the attention projections, and the key and value projections are 128 wide, so $r = 256$ exceeds $\min(d_{\rm in}, d_{\rm out})$ there and the formula does not apply.
- *Exact (symmetry).* If the column space of $B_i$ and the row space of $A_i$ are uniformly random, the expected projector onto layer $i$'s part of $\mathcal T_r$ commutes with every rotation of the rows and of the columns, so it is a multiple of the identity, $\tfrac{D_i}{d_{{\rm in},i} d_{{\rm out},i}} I$. Hence, with $C_{{\rm full},i}$ the block of $C_{\rm full}$ for layer $i$,
$$\mathbb E_{\text{random factors}}\bigl[\operatorname{tr} C\bigr] = \sum_i \frac{D_i}{d_{{\rm in},i}\,d_{{\rm out},i}}\operatorname{tr} C_{{\rm full},i}.$$
- *Assumed.* The trained factors take up noise like random factors: $\operatorname{tr}C$ equals the expectation above.
- *Consequence.* Under the assumption and for $r \ll d$, every term is proportional to $r$, so $\operatorname{tr}C \propto r$.

Check (Figure 4): $\operatorname{tr}C \propto D^{1.00}$ on Qwen over r16–r128, so the assumption holds there. On Llama $\operatorname{tr}C \propto D^{0.78}$: the trained directions added at higher rank are quieter than random ones, so the assumption fails.

**Step 2: a normalised gradient step passes on the square root of the noise.** Take the step form $u = c\,g/\|g\|$, with $c$ fixed by the normalisation.

- *Exact.* $J = \dfrac{c}{\|g\|}\bigl(I - \hat g\hat g^\top\bigr)$ with $\hat g = g/\|g\|$, so
$$N = \operatorname{tr}(JC) = \frac{c}{\|g\|}\bigl(\operatorname{tr}C - \hat g^\top C\,\hat g\bigr).$$
- *Approximation.* $\hat g^\top C\hat g \le \lambda_{\max}(C)$, which is negligible against $\operatorname{tr}C$ when the noise is spread over many directions.
- *Assumed.* $\|g\| \approx \sqrt{\operatorname{tr}C}$: the noise dominates the gradient (A2) and its norm varies little between minibatches.
- *Consequence.* $N \approx c\sqrt{\operatorname{tr}C}$, and with Step 1, $N \propto r^{1/2}$, so $a_N = 1/2$ and $\alpha = 1/2$ by (3).

This holds for the step form $c\,g/\|g\|$ only. No optimizer in our runs has this form, and the consequence has not been measured.

Check: PoLoRA, whose polar step is not of this form, gives $N \propto r^{0.20}$ on Qwen, where $\operatorname{tr}C \propto r^{1.00}$. The polar step passes on less of the added noise than $c\,g/\|g\|$ would.

### 3.5 The mean-path excess

By A2 one step lowers the mean-path loss by $S\,m$ to first order. By A7 and (1), $\bar{\mathcal L} - \mathcal L_0 \propto (S\,m)^{-\kappa}$, so

$$\beta = -\kappa\,a_m. \tag{4}$$

### 3.6 Linking $N$ and $m$ to the noise and the signal

- *Assumed (A8).* The step response acts the same way on every direction of $\mathcal T_r$: $J = j(r)\,I$, with $j \propto r^{a_j}$.
- *Definitions.* $G = \|\bar g\|^2$, the mean-gradient (signal) energy in $\mathcal T_r$, with $G \propto r^{a_G}$; $\operatorname{tr}C \propto r^{a_C}$.
- *Exact, given A8.* $N = j\operatorname{tr}C$ and $m = j\,G$, so

$$a_N = a_j + a_C, \qquad a_m = a_j + a_G .$$

- *Exact (symmetry, as in Step 1).* For random factors, $\mathbb E[G] = \sum_i \frac{D_i}{d_{{\rm in},i}d_{{\rm out},i}}\|\bar g_{{\rm full},i}\|^2$, so $a_G = a_C = 1$ when $r \ll d$. For trained factors, $a_G = a_C$ holds when they take up signal and noise in the same proportion at every rank.

### 3.7 Result

(3), (4) and 3.6 give

$$\alpha = a_j + a_C, \qquad \beta = -\kappa\,(a_j + a_G).$$

If $a_G = a_C$, then $\beta = -\kappa\,\alpha$: the floor and the mean-path excess scale with rank in opposite directions, and $\alpha = \beta$ requires $\alpha = \beta = 0$, that is, $j \propto 1/\operatorname{tr}C$.

Check: on Qwen the ratio $G/\operatorname{tr}C$ through the trained factors at the drained weights is 0.0051, 0.0050 and 0.0052 at r16, r64 and r256, so $a_G = a_C$. A7 and A8 then predict $\beta = -\kappa\alpha \approx -0.2$; the measured $\beta$ is $+0.12$, with the same sign as $\alpha = +0.18$. At least one of A7 (rank changes only the speed of the mean path) and A8 (isotropic step response) fails on Qwen.

## 4. Open

1. Which of A7 and A8 fails. Measuring $m$ directly with the step-response probe at the mean path tests (4), and so A7, without A8.
2. Why PoLoRA's step response passes on only $r^{0.20}$ of a noise that grows as $r^{1.00}$.
3. The factor of about 4 between the predicted and the measured floor.
4. $a_N$ for AdamW, whose diagonal preconditioner is closer to the form $c\,g/\|g\|$ than the polar step is.

## Sources

Optimizer PoLoRA, data OpenMathInstruct-2, one seed. Figures: `notebooks/sstar_collapse.ipynb`.

| item | runs | analysis |
|---|---|---|
| Figure 1, $S^*$ against rank | Llama fixed learning rate, 9000 steps (`sstar_collapse.load_grid()`); Llama $S$ held constant, 2000 steps (`results/frob_step/`) | parabola in $\ln S$ per rank |
| Figure 2, fit of (1) | Llama: averaged weights, coefficient 0.99 (`results/frob_ema/`, `results/frob_ema_l40s/`); Qwen: 500-step drain at one tenth of the learning rate (`results/real_river/central_flow_arms.json`) | `scripts/analysis/sstar_powerlaw_fit.py`, `lora_playground/sstar_powerlaw.py` |
| Check of (3) | Qwen step-2000 checkpoints | step-response probe `lora_playground/update_noise.py`, `results/step_response/`; drain fraction from `docs/notes/shared_step_size_central_flow.md` §9.1 |
| Figure 4, $\operatorname{tr}C$ | saved step-2000 adapters | `scripts/analysis/tangent_noise_spectrum.py --noise_only` |

Limits of the measurements: one seed; three step sizes per rank in the fits; the Llama split depends on the averaging coefficient (floors 3% to 19% larger with 0.995); the average trails the weights by about 100 steps and the drain lets the run progress a little, both of which enlarge $F$.
