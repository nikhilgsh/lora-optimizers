# Rank dependence of the best merged step size

Figures are in `notebooks/sstar_collapse.ipynb`. Optimizer PoLoRA, data OpenMathInstruct-2, one seed.

## 1. Question

- $r$ is the LoRA rank.
- $S$ is the size of one training step, the Frobenius norm of the change $B\,dA + dB\,A$ of a merged weight matrix, median over the adapted matrices.
- $L(S, r)$ is the eval loss after 2000 steps at step size $S$, and $S^*(r)$ the step size that minimises it.

On Llama-3.2-1B trained for 9000 steps at a fixed learning rate, $S^*$ lies between 0.027 and 0.031 at every rank with no trend (Figure 1a, c). With $S$ held constant for 2000 steps, $S^*$ falls from 0.038 at r16 to 0.033 at r256, which is $S^* \propto r^{-0.05}$ (Figure 1b, c). The same fixed-learning-rate runs read at step 2000 give $r^{-0.02}$ with $\bar S$ averaged over steps 0 to 2000 (Figure 1c), and $r^{-0.05}$ with $\bar S$ averaged over steps 1000 to 2000, which removes the early steps where a fixed learning rate gives larger steps at high rank. Holding $S$ constant therefore does not change the drift at 2000 steps. At 9000 steps the late-half average gives $r^{-0.01}$. The model below is fitted at 2000 steps. On Qwen2.5-0.5B, $S^*$ is 0.0101 at r16 and 0.0080 at r256. The question is why $S^*$ depends so weakly on rank.

**Summary.**
- Model (§2): if the loss on the mean path and the floor are power laws in step size and rank, $S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}$.
- Fit (§3): the two parts are close to power laws, and they grow with rank at similar rates, $\alpha \approx \beta \approx 0.1$. By (3) that is what makes $S^*$ nearly rank-free. On Llama the exponents in $S$ also change with rank, which the shared-exponent model leaves out.
- (3) relates the rank dependence of $S^*$ to that of the two parts. It does not predict $S^*$ from anything independent of the loss curves it is fitted to.
- Central flow (§4): the floor is $\tfrac{S}{4}\operatorname{tr}(JC)$, the gradient noise seen through the step response, which gives $\alpha$ and is checked on Qwen up to a constant factor. A further assumption gives $\beta$ from the mean gradient seen through the step response, which is not yet measured.
- Open (§5).

# Part I. Model

## 2. Power-law model

Noisy gradients make the weights fluctuate around a smoother trajectory, the mean path. $\bar L(S, r)$ is the eval loss on the mean path, and

$$F(S, r) = L(S, r) - \bar L(S, r)$$

is the **floor**, the loss that the fluctuation costs. A larger step travels further along the mean path, which lowers $\bar L$, and fluctuates more, which raises $F$. We model both as power laws,

$$\bar L(S, r) = L_0(r) + c_L\, r^{\beta} S^{-\kappa}, \qquad F(S, r) = c_F\, r^{\alpha} S^{\nu}, \tag{1}$$

with $\kappa, \nu > 0$ and an offset $L_0(r)$ that does not depend on $S$. Setting $\partial L/\partial S = 0$ for $L = \bar L + F$ gives

$$\kappa\, c_L\, r^{\beta} S^{-\kappa} = \nu\, c_F\, r^{\alpha} S^{\nu}, \tag{2}$$

so the best step size is

$$S^*(r) = \Bigl(\frac{\kappa\, c_L}{\nu\, c_F}\Bigr)^{1/(\kappa+\nu)} r^{(\beta-\alpha)/(\kappa+\nu)}. \tag{3}$$

Reading (3):
- $S^*$ is independent of rank when the mean-path loss and the floor grow with rank at the same rate, $\beta = \alpha$.
- A difference $\beta - \alpha$ moves $S^*$ by that difference divided by $\kappa + \nu$, which is large when the mean-path loss falls steeply with $S$ and the floor rises steeply.
- $L_0(r)$ does not enter $S^*$.

Assumptions, each tested in §3:
- (M1) The floor is a power law in $S$ and $r$, with one exponent $\nu$ at every rank.
- (M2) The excess of the mean-path loss over $L_0(r)$ is a power law in $S$ and $r$, with one exponent $\kappa$ at every rank.
- (M3) The procedure used for $\bar L$ approximates the mean path. This one has no ground truth to test against.

# Part II. Measurements

## 3. The model fitted to the two parts

**Procedures for $\bar L$.**
- Llama: running average of the weights with coefficient 0.99, at three step sizes per rank. $\bar L$ is the eval loss at the averaged weights.
- Qwen: draining, at three learning rates per rank. The run continues for 500 steps at one tenth of its learning rate and $\bar L$ is the eval loss afterwards. r256 is left out because it ran at step sizes 1.6 to 1.7 times smaller than the other ranks.

**Fit.** Least squares on $\ln F$ and on $\bar L$, with the exponents shared across ranks and one $L_0$ per rank (Figure 2).

| | Llama | Qwen |
|---|---|---|
| $\alpha$, rank exponent of the floor | $+0.12$ | $+0.18$ |
| $\beta$, rank exponent of the mean-path excess | $+0.07$ | $+0.12$ |
| $\kappa + \nu$ | 2.9 | 2.2 |
| $(\beta-\alpha)/(\kappa+\nu)$ | $-0.016$ | $-0.032$ |

What the figures show:
1. **The two parts are close to power laws** (Figure 2). The Llama r16 floor sits below its line, the visible failure of (M1).
2. **The exponents in $S$ are shared on Qwen but not on Llama**: in Figure 2 the Llama ranks cross the line at different slopes. Fitted at each rank separately (three points per rank, so without error estimates), $\nu$ rises from 0.76 at r16 to 0.95 at r256 and $\kappa$ from 1.3 to 2.6.
3. **The fitted model reproduces $S^*$** within 7% at every Llama rank (Figure 3). This is a consistency check, not a test: the fits use $\bar L$ and $F$ at three step sizes around the minimum, and $L = \bar L + F$, so a good fit to the two parts places the minimum close to where the loss has it.
4. **The shared-exponent model gives a weaker drift** on Llama than observed, $r^{-0.016}$ against $r^{-0.05}$, because it leaves out the change of $\nu$ and $\kappa$ with rank in item 2.

A test of the model would predict $S^*$ in a setting it was not fitted to: for example, measure $\alpha$ and $\beta$ at one horizon or batch size and predict how $S^*$ moves when that setting changes.

Limits:
- One seed. Differences of 0.001 in $\bar L$ move a per-rank $\kappa$ noticeably, and each per-rank $\kappa$ is fitted from three points with three parameters.
- The Llama split depends on the averaging coefficient. With 0.995 the floors are 3% to 19% larger, more so at high rank and large $S$.
- The average trails the weights by about 100 steps, so $F$ contains the loss gained over those steps. Draining also lets the run progress a little, which enlarges $F$ on Qwen.

Sources: fit `scripts/analysis/sstar_powerlaw_fit.py` (library `lora_playground/sstar_powerlaw.py`, output `results/real_river/sstar_powerlaw_fit.json`); runs `results/frob_step/`, `results/frob_ema/`, `results/frob_ema_l40s/`, `results/real_river/central_flow_arms.json`.

## 4. A central-flow account of $\alpha$ and $\beta$

**Goal.** Express the two rank exponents of the model (1), $\alpha$ for the floor and $\beta$ for the mean-path loss, through quantities that can be measured without the loss-against-$S$ curves. Each step is marked **exact** (follows from the previous steps), **assumed**, or **measured** (checked on a named run).

**Setting.**
- $w$ is the vector of all adapted merged weights. One training step is $w_{t+1} = w_t - S\,u_t$, where $u_t$ is the step direction of PoLoRA scaled to unit size, so that $S$ alone sets the step size.
- $g_t$ is the minibatch gradient of the loss with respect to $w$ at step $t$. It is the full-data gradient plus a noise term $\xi_t$ with mean zero and covariance $C$: $g_t = \nabla\ell(w_t) + \xi_t$.
- $H$ is the Hessian of the loss, the curvature.

**Step 1. The step direction responds linearly to the gradient.** *Assumed.*

Over the range of gradients met near the mean path, the direction changes in proportion to the change of the gradient:

$$u_t = \bar u + J\,(g_t - \bar g), \tag{4}$$

where $\bar g$ is the mean gradient, $\bar u$ the direction it produces, and $J$ the Jacobian of the direction with respect to the gradient: how much the unit-size step turns when the gradient changes. We take $J$ symmetric and positive on the directions the adapter can move, which holds for a polar step (the polar factor is the gradient of the nuclear norm, so its Jacobian is a Hessian). $J$ depends on the rank, and it is the only place in the argument where the optimizer enters.

**Step 2. The mean path is preconditioned gradient descent with preconditioner $SJ$.** *Assumed.*

When the gradient noise is much larger than the mean gradient, the normalisation inside $u$ is set by the noise, and the average of (4) over the noise is the linear response to the mean gradient:

$$\text{average of } u_t = J\,\nabla\ell(w_t).$$

The mean path, the trajectory of the averaged weights $\bar w_t$, therefore follows

$$\bar w_{t+1} = \bar w_t - S\,J\,\nabla\ell(\bar w_t). \tag{5}$$

The assumption that noise dominates is supported by the ratio of mean-gradient energy to noise energy through the trained factors at the averaged weights, 0.006 to 0.013 on Llama (CF §10.6).

**Step 3. The weights jitter around the mean path.** *Exact, given Steps 1–2, a quadratic loss near the mean path, and a small step.*

Let $\delta_t = w_t - \bar w_t$ be the distance from the mean path. Near the mean path the gradient is

$$g_t = \nabla\ell(\bar w_t) + H\,\delta_t + \xi_t,$$

so (4) and (5) give

$$\delta_{t+1} = \delta_t - S\,J\,(H\,\delta_t + \xi_t). \tag{6}$$

The first term inside the bracket pulls the weights back towards the mean path, and the second, the noise, pushes them away. When the two balance, the covariance $\Sigma$ of $\delta_t$ stops changing. Taking the covariance of both sides of (6), with $\xi_t$ independent of $\delta_t$:

$$\Sigma = (I - SJH)\,\Sigma\,(I - SJH)^\top + S^2\,J\,C\,J.$$

Expanding and keeping the terms of lowest order in $S$ (the term $S^2 JH\Sigma HJ$ is smaller than the others by a factor $S\|JH\|$, which is small when the step is small):

$$J H \Sigma + \Sigma H J = S\,J\,C\,J. \tag{7}$$

**Step 4. The floor is $S/4$ times the noise seen through the step response.** *Exact, given Step 3 and $J$ invertible on the directions the adapter can move.*

With a quadratic loss, the loss at $\bar w_t + \delta_t$ exceeds the loss at $\bar w_t$ by $\tfrac12\,\delta_t^\top H\,\delta_t$ on average (the linear term averages to zero), so the floor is

$$F = \tfrac12\,\operatorname{tr}(H\Sigma).$$

To evaluate it, multiply (7) on the left by $J^{-1}$ and take the trace. The first term gives $\operatorname{tr}(H\Sigma)$. The second gives $\operatorname{tr}(J^{-1}\Sigma H J) = \operatorname{tr}(\Sigma H) = \operatorname{tr}(H\Sigma)$, since a trace is unchanged by cyclic permutation. The right side gives $S\,\operatorname{tr}(C J)$. Hence $2\operatorname{tr}(H\Sigma) = S\operatorname{tr}(JC)$ and

$$F = \frac{S}{4}\,\operatorname{tr}(J\,C). \tag{8}$$

The curvature $H$ has cancelled: the floor depends only on how the gradient noise $C$ is seen through the step response $J$. Two consequences for the model (1):
- $F$ is proportional to $S$, so $\nu = 1$. Measured: $\nu$ = 0.86 on Llama and 0.98 on Qwen (§3).
- $\alpha$ is the rank exponent of $N(r) = \operatorname{tr}(JC)$, the gradient noise as seen through the step response.

**Step 5. Check of (8) on Qwen2.5-0.5B.** *Measured.*

The step-response probe (`lora_playground/update_noise.py`) reloads the step-2000 checkpoint of the upper-learning-rate run, takes one optimizer step on 32 independent minibatches, and measures the covariance between the step and the gradient that produced it. That covariance is $S\,\operatorname{tr}(JC)$, corrected for the weight of the fresh gradient in the momentum (`results/step_response/resp_r*.json`). Against the drained floor $F$ of the same run:

| | r16 | r32 | r64 | r128 | r256 |
|---|---|---|---|---|---|
| measured $F$ / predicted $\tfrac{S}{4}\operatorname{tr}(JC)$ | 0.25 | 0.23 | 0.23 | 0.23 | 0.22 |

- **The rank dependence agrees.** The ratio is flat across rank, so $\alpha$ is the rank exponent of $\operatorname{tr}(JC)$: $+0.20$ over r16–r128, against $+0.18$ from the fit of §3.
- **The level does not.** The measured floor is about a quarter of the prediction. Draining for 500 steps releases only part of the fluctuation, an estimated 0.37 to 0.48 of it (CF §9.1), which accounts for about half of the gap. The rest is not accounted for. Momentum is not the cause on a toy model: with momentum and polar steps the estimator reproduces the true floor to within 2% at small steps, and to 0.71–0.82 of it at large ones (CF §9.1, `scripts/toy/step_response_floor.py`). The level does not affect $\alpha$ as long as the missing factor does not depend on rank, which the flat ratio supports.

**Step 6. The mean-path loss depends on rank through the speed of the mean path.** *Assumed.*

By (5), one step lowers the mean-path loss by $S\,m$ to first order, where

$$m = \nabla\ell^\top J\,\nabla\ell$$

is the mean-gradient energy as seen through the step response. We assume that changing the rank changes the mean path only by changing its speed: the mean-path loss after $T$ steps depends on $S$ and $r$ only through the product $S\,m(r)$, with $m$ compared between ranks at equal loss. With the power law $\bar L - L_0 \propto (S\,m)^{-\kappa}$ of (1), this gives

$$\beta = -\kappa \times (\text{rank exponent of } m). \tag{9}$$

**Step 7. The condition for a rank-free $S^*$.** *Exact, given Steps 4 and 6.*

From (8) and (9), with $n_N$ and $n_m$ the rank exponents of $N = \operatorname{tr}(JC)$ and of $m$:

$$\alpha = n_N, \qquad \beta = -\kappa\,n_m, \qquad \beta = \alpha \iff n_N = -\kappa\,n_m.$$

In words: $S^*$ is rank-free when the growth with rank of the noise seen through the step response is matched by the fall with rank of the mean gradient seen through it, weighted by how fast the mean-path loss falls with $S$. Both $n_N$ and $n_m$ can be measured with the step-response probe at matched $S$ (the probe already records the mean-gradient term $\langle\bar g, \bar u\rangle$ that $m$ needs), which tests the condition without using the loss-against-$S$ curves. Not yet measured: $n_m$ on either model, and $n_N$ on Llama.

## 5. Open

1. The level of (8): what accounts for the factor of about 4 between the predicted and the measured floor on Qwen.
2. Whether (9) holds: $n_m$ at matched $S$, on both models.
3. Why, on Llama, $\nu$ and $\kappa$ rise with rank, which the shared-exponent model leaves out.
