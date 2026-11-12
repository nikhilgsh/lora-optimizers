# Rank dependence of the best merged step size

Figures are in `notebooks/sstar_collapse.ipynb`. Optimizer PoLoRA, data OpenMathInstruct-2, one seed.

## 1. Question

- $r$ is the LoRA rank.
- $S$ is the size of one training step, the Frobenius norm of the change $B\,dA + dB\,A$ of a merged weight matrix, median over the adapted matrices.
- $\mathcal L(S, r)$ is the eval loss after 2000 steps at step size $S$, and $S^*(r)$ the step size that minimises it.

On Llama-3.2-1B trained for 9000 steps at a fixed learning rate, $S^*$ lies between 0.027 and 0.031 at every rank with no trend (Figure 1a, c). With $S$ held constant for 2000 steps, $S^*$ falls from 0.038 at r16 to 0.033 at r256, which is $S^* \propto r^{-0.05}$ (Figure 1b, c). The same fixed-learning-rate runs read at step 2000 give $r^{-0.02}$ with $\bar S$ averaged over steps 0 to 2000 (Figure 1c), and $r^{-0.05}$ with $\bar S$ averaged over steps 1000 to 2000, which removes the early steps where a fixed learning rate gives larger steps at high rank. Holding $S$ constant therefore does not change the drift at 2000 steps. At 9000 steps the late-half average gives $r^{-0.01}$. The model below is fitted at 2000 steps. On Qwen2.5-0.5B, $S^*$ is 0.0101 at r16 and 0.0080 at r256. The question is why $S^*$ depends so weakly on rank.

**Summary.**
- Model (§2): if the loss on the mean path and the floor are power laws in step size and rank, $S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}$.
- Fit (§3): the two parts are close to power laws, and they grow with rank at similar rates, $\alpha \approx \beta \approx 0.1$. By (3) that is what makes $S^*$ nearly rank-free. On Llama the exponents in $S$ also change with rank, which the shared-exponent model leaves out.
- (3) relates the rank dependence of $S^*$ to that of the two parts. It does not predict $S^*$ from anything independent of the loss curves it is fitted to.
- Central flow (§4): the floor is $\tfrac{S}{4}\operatorname{tr}(JC)$, the gradient noise seen through the step response, which gives $\alpha$ and is checked on Qwen up to a constant factor. A further assumption gives $\beta$ from the mean gradient seen through the step response, which is not yet measured.
- Open (§5).

# Part I. Model

## 2. Power-law model

Noisy gradients make the weights fluctuate around a smoother trajectory, the mean path. $\bar{\mathcal L}(S, r)$ is the eval loss on the mean path, and

$$F(S, r) = \mathcal L(S, r) - \bar{\mathcal L}(S, r)$$

is the **floor**, the loss that the fluctuation costs. A larger step travels further along the mean path, which lowers $\bar{\mathcal L}$, and fluctuates more, which raises $F$. We model both as power laws,

$$\bar{\mathcal L}(S, r) = \mathcal L_0(r) + c_L\, r^{\beta} S^{-\kappa}, \qquad F(S, r) = c_F\, r^{\alpha} S^{\nu}, \tag{1}$$

with $\kappa, \nu > 0$ and an offset $\mathcal L_0(r)$ that does not depend on $S$. Setting $\partial L/\partial S = 0$ for $\mathcal L = \bar{\mathcal L} + F$ gives

$$\kappa\, c_L\, r^{\beta} S^{-\kappa} = \nu\, c_F\, r^{\alpha} S^{\nu}, \tag{2}$$

so the best step size is

$$S^*(r) = \Bigl(\frac{\kappa\, c_L}{\nu\, c_F}\Bigr)^{1/(\kappa+\nu)} r^{(\beta-\alpha)/(\kappa+\nu)}. \tag{3}$$

Reading (3):
- $S^*$ is independent of rank when the mean-path loss and the floor grow with rank at the same rate, $\beta = \alpha$.
- A difference $\beta - \alpha$ moves $S^*$ by that difference divided by $\kappa + \nu$, which is large when the mean-path loss falls steeply with $S$ and the floor rises steeply.
- $\mathcal L_0(r)$ does not enter $S^*$.

Assumptions, each tested in §3:
- (M1) The floor is a power law in $S$ and $r$, with one exponent $\nu$ at every rank.
- (M2) The excess of the mean-path loss over $\mathcal L_0(r)$ is a power law in $S$ and $r$, with one exponent $\kappa$ at every rank.
- (M3) The procedure used for $\bar{\mathcal L}$ approximates the mean path. This one has no ground truth to test against.

# Part II. Measurements

## 3. The model fitted to the two parts

**Procedures for $\bar{\mathcal L}$.**
- Llama: running average of the weights with coefficient 0.99, at three step sizes per rank. $\bar{\mathcal L}$ is the eval loss at the averaged weights.
- Qwen: draining, at three learning rates per rank. The run continues for 500 steps at one tenth of its learning rate and $\bar{\mathcal L}$ is the eval loss afterwards. r256 is left out because it ran at step sizes 1.6 to 1.7 times smaller than the other ranks.

**Fit.** Least squares on $\ln F$ and on $\bar{\mathcal L}$, with the exponents shared across ranks and one $\mathcal L_0$ per rank (Figure 2).

| | Llama | Qwen |
|---|---|---|
| $\alpha$, rank exponent of the floor | $+0.12$ | $+0.18$ |
| $\beta$, rank exponent of the mean-path excess | $+0.07$ | $+0.12$ |
| $\kappa + \nu$ | 2.9 | 2.2 |
| $(\beta-\alpha)/(\kappa+\nu)$ | $-0.016$ | $-0.032$ |

What the figures show:
1. **The two parts are close to power laws** (Figure 2). The Llama r16 floor sits below its line, the visible failure of (M1).
2. **The exponents in $S$ are shared on Qwen but not on Llama**: in Figure 2 the Llama ranks cross the line at different slopes. Fitted at each rank separately (three points per rank, so without error estimates), $\nu$ rises from 0.76 at r16 to 0.95 at r256 and $\kappa$ from 1.3 to 2.6.
3. **The fitted model reproduces $S^*$** within 7% at every Llama rank (Figure 3). This is a consistency check, not a test: the fits use $\bar{\mathcal L}$ and $F$ at three step sizes around the minimum, and $\mathcal L = \bar{\mathcal L} + F$, so a good fit to the two parts places the minimum close to where the loss has it.
4. **The shared-exponent model gives a weaker drift** on Llama than observed, $r^{-0.016}$ against $r^{-0.05}$, because it leaves out the change of $\nu$ and $\kappa$ with rank in item 2.

A test of the model would predict $S^*$ in a setting it was not fitted to: for example, measure $\alpha$ and $\beta$ at one horizon or batch size and predict how $S^*$ moves when that setting changes.

Limits:
- One seed. Differences of 0.001 in $\bar{\mathcal L}$ move a per-rank $\kappa$ noticeably, and each per-rank $\kappa$ is fitted from three points with three parameters.
- The Llama split depends on the averaging coefficient. With 0.995 the floors are 3% to 19% larger, more so at high rank and large $S$.
- The average trails the weights by about 100 steps, so $F$ contains the loss gained over those steps. Draining also lets the run progress a little, which enlarges $F$ on Qwen.

Sources: fit `scripts/analysis/sstar_powerlaw_fit.py` (library `lora_playground/sstar_powerlaw.py`, output `results/real_river/sstar_powerlaw_fit.json`); runs `results/frob_step/`, `results/frob_ema/`, `results/frob_ema_l40s/`, `results/real_river/central_flow_arms.json`.

## 4. A central-flow account of $\alpha$ and $\beta$

**Goal.** By (3), $S^*$ is rank-free exactly when $\alpha = \beta$. The exponents in $S$, $\nu$ and $\kappa$, only set how far a difference $\beta - \alpha$ moves $S^*$, and they are measured in §3. So the account needs only the rank exponents: why the floor grows with rank as $r^\alpha$ and the mean-path excess as $r^\beta$. The argument holds for any optimizer.

### 4.1 Definitions

- $i = 1, \dots, L$ indexes the adapted weight matrices, and $\Delta W_{i,t} = B_i\,dA_i + dB_i\,A_i$ is the change of matrix $i$ at step $t$.
- $S_t = \operatorname{median}_i \|\Delta W_{i,t}\|_F$, the step size of §1.
- $w$: all $W_i$ stacked into one vector. $\mathcal T_r$: the subspace of changes of $w$ that the rank-$r$ factors can make, $\{B_i X_i + Y_i A_i\}_i$. $D = \dim\mathcal T_r = \sum_i r\,(d_{{\rm in},i} + d_{{\rm out},i} - r)$. All vectors and matrices below live in $\mathcal T_r$.
- $u_t = -\Delta w_t / S_t$: the step direction, so that $\operatorname{median}_i \|u_{i,t}\|_F = 1$.
- $g_t$: the minibatch gradient of the loss, projected onto $\mathcal T_r$. $\bar g(w)$: its expectation over minibatches. $\xi_t = g_t - \bar g(w_t)$: the gradient noise, with covariance $C$.
- $H$: the Hessian of the expected loss on $\mathcal T_r$.
- $J = \partial u_t/\partial g_t$: how the step direction changes with the fresh gradient, with the optimizer state held fixed.
- $\bar w_t$: the mean path (A2). $\delta_t = w_t - \bar w_t$, with stationary covariance $\Sigma$.

### 4.2 Assumptions

- (A1) Linear response: $u_t = \bar u_t + J\,(g_t - \bar g(\bar w_t))$ near the mean path, with $J$ fixed over the window. This is a first-order Taylor expansion. The noise is not small (A2), so it holds when the normalisation of the step barely changes between minibatches, which is the case when the noise is spread over many directions.
- (A2) Noise dominates: $\|\bar g\|^2 \ll \operatorname{tr}C$, so the average step direction is $J\bar g$ and the mean path is $\bar w_{t+1} = \bar w_t - S\,J\,\bar g(\bar w_t)$. Measured: $\|\bar g\|^2/\operatorname{tr}C$ is 0.006 to 0.013 on Llama (CF §10.6).
- (A3) Quadratic loss around the mean path: $\bar g(\bar w + \delta) = \bar g(\bar w) + H\delta$.
- (A4) Small step: $S\,\|JH\| \ll 1$.
- (A5) $J$ is symmetric and invertible on $\mathcal T_r$. True for a diagonal preconditioner and for a polar step, whose Jacobian is a Hessian (of the nuclear norm).
- (A6) $\xi_t$ is independent of $\delta_t$ and of earlier noise.
- (A7) Rank changes the mean path only through its speed: the mean-path loss after $T$ steps depends on $(S, r)$ only through $S\,m(r)$, where $m = \bar g^\top J\bar g$, compared between ranks at equal mean-path loss.

### 4.3 The floor

Subtracting the mean path from the iterate and taking covariances (A1–A6):

$$
\begin{aligned}
\delta_{t+1} &= \delta_t - S J\,(H\delta_t + \xi_t) && \text{A1, A2, A3}\\
\Sigma &= (I - SJH)\,\Sigma\,(I - SJH)^\top + S^2 J C J && \text{A6, stationarity}\\
JH\Sigma + \Sigma HJ &= S\,JCJ && \text{drop the } S^2 \text{ term (A4), } J^\top = J \text{ (A5)}\\
2\operatorname{tr}(H\Sigma) &= S\operatorname{tr}(JC) && \text{multiply by } J^{-1} \text{ on the left, take the trace}
\end{aligned}
$$

The floor is the average excess loss of the iterate over the mean path. Expanding the loss to second order (A3), the linear term averages to zero because $\delta$ has mean zero, so

$$F = \tfrac12\operatorname{tr}(H\Sigma) = \frac S4\,N, \qquad N = \operatorname{tr}(JC). \tag{8}$$

- The curvature $H$ cancels. $N$ is the gradient noise seen through the step response.
- Rank: $\alpha$ is the rank exponent of $N$ at fixed $S$.
- Step size: (8) gives $\nu = 1$ if $N$ does not depend on $S$. Measured $\nu$ is 0.86 on Llama and 0.98 on Qwen (§3), so $N$ depends on $S$ only weakly. That dependence does not enter the rank question.

### 4.4 Check of (8) on Qwen2.5-0.5B

The probe `lora_playground/update_noise.py` reloads a step-2000 PoLoRA checkpoint, takes one step on each of 32 independent minibatches, and estimates $S\,N$ from the covariance between each step and the gradient that produced it (CF §9.1; `results/step_response/resp_r*.json`).

| | r16 | r32 | r64 | r128 | r256 |
|---|---|---|---|---|---|
| measured floor $F$ / predicted $\tfrac S4 N$ | 0.25 | 0.23 | 0.23 | 0.23 | 0.22 |

- The ratio is flat in rank, so (8) gives the rank dependence of the floor: $N \propto r^{0.20}$ over r16–r128, against $\alpha = 0.18$ from §3.
- The level is off by a factor of about 4. The 500-step drain releases an estimated 0.37 to 0.48 of the fluctuation (CF §9.1), about half of the gap; the rest is unexplained. A constant factor does not change $\alpha$.

### 4.5 How $N$ should grow with rank

**Step 1: the noise in $\mathcal T_r$ grows in proportion to its dimension.** If the adapter's directions are oriented like random directions with respect to the noise, projecting the full noise covariance $C_{\rm full}$ (dimension $D_{\rm full}$) onto $\mathcal T_r$ keeps the fraction $D/D_{\rm full}$ of it on average:

$$\mathbb E\bigl[\operatorname{tr} C\bigr] = \frac{D}{D_{\rm full}}\operatorname{tr} C_{\rm full}, \qquad\text{so}\qquad \operatorname{tr}C \propto D \propto r .$$

Measured (notebook Figure 4a): $\operatorname{tr}C \propto D^{1.00}$ on Qwen over r16–r128, and $D^{0.78}$ on Llama, whose added directions are quieter than random ones.

**Step 2: a normalised gradient step passes on the square root of the noise.** For $u = c\,g/\|g\|$, with $c$ the constant that fixes the median per-matrix norm at 1:

$$
\begin{aligned}
J &\approx c\,I/\|g\| && \text{the derivative of } \|g\| \text{ affects one direction out of } D\\
\|g\| &\approx \sqrt{\operatorname{tr}C} && \text{A2, and the norm concentrates for large } D\\
N = \operatorname{tr}(JC) &\approx c\,\sqrt{\operatorname{tr}C} \;\propto\; r^{1/2} && \text{Step 1}
\end{aligned}
$$

The same holds for a preconditioner that whitens the noise. The prediction for such optimizers is $\alpha = 1/2$.

**Measured for PoLoRA:** $N \propto r^{0.20}$ on Qwen, not $r^{1/2}$, although $\operatorname{tr}C \propto r^{1.00}$ there. The polar step therefore passes on less of the added noise than a normalised gradient step does, and explaining $\alpha$ for PoLoRA requires the Jacobian of the polar step. The same probe on AdamW checkpoints (running, `results/step_response_adam/`) tests the prediction $\alpha = 1/2$ for a diagonal preconditioner.

### 4.6 The mean-path excess

By A2 one step lowers the mean-path loss by $S\,m$ to first order, with $m = \bar g^\top J\bar g$. By A7 and the power law (1), $\bar{\mathcal L} - \mathcal L_0 \propto (S\,m)^{-\kappa}$, so with $m \propto r^{a_m}$

$$\beta = -\kappa\,a_m. \tag{9}$$

Not yet measured.

### 4.7 Result

With $N \propto r^{a_N}$:

$$\alpha = a_N, \qquad \beta = -\kappa\,a_m, \qquad S^* \text{ rank-free} \iff a_N = -\kappa\,a_m .$$

$S^*$ is rank-free when the noise seen through the step response grows with rank as fast as the mean gradient seen through it falls, weighted by $\kappa$. Both can be measured with the probe at matched $S$.

## 5. Open

1. Why PoLoRA's step response passes on only $r^{0.20}$ of the noise when the noise grows as $r^{1.00}$.
2. $a_m$ on either model, which tests (9).
3. The factor of about 4 between the predicted and the measured floor on Qwen.
4. AdamW: whether $N \propto r^{1/2}$, as Step 2 predicts, and if so whether $\beta \approx 1/2$ too, as its rank-free $S^*$ would require.
