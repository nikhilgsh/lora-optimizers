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

**Goal.** Express $\alpha$ (rank exponent of the floor) and $\beta$ (rank exponent of the mean-path excess) through quantities measured without the loss-against-$S$ curves. The argument applies to any optimizer; only Step 5 uses PoLoRA data.

**Definitions.**
- $i = 1, \dots, L$ indexes the adapted weight matrices. $\Delta W_{i,t} = B_i\,dA_i + dB_i\,A_i$ is the first-order change of matrix $i$ at step $t$.
- $S_t = \operatorname{median}_i \|\Delta W_{i,t}\|_F$, the step size of §1.
- $w$: all $W_i$ stacked into one vector. $\mathcal T_r$: the subspace of changes of $w$ that rank-$r$ factors can make to first order, $\{B_i\,X_i + Y_i\,A_i\}_i$. All vectors and matrices below are restricted to $\mathcal T_r$.
- $u_t = -\Delta w_t / S_t$: the **step direction**. By construction $\operatorname{median}_i \|u_{i,t}\|_F = 1$.
- $g_t$: the minibatch gradient of the loss with respect to $w$, projected onto $\mathcal T_r$. $\bar g(w)$: its expectation over minibatches. $\xi_t = g_t - \bar g(w_t)$: the gradient noise, with covariance $C$.
- $H$: the Hessian of the expected loss on $\mathcal T_r$.
- $J = \partial u_t / \partial g_t$: the Jacobian of the step direction with respect to the fresh gradient of step $t$, with the optimizer state (momentum, preconditioner) held fixed. For a step whose direction is $P g$ normalised to median-Frobenius size 1, $J = P/\|P g\|$ up to the normalisation's own derivative.
- $\bar w_t$: the **mean path**, defined by Assumption A2.
- $\delta_t = w_t - \bar w_t$, and $\Sigma$ its covariance once stationary.

**Assumptions.**
- (A1) Linear response: near the mean path, $u_t = \bar u_t + J\,(g_t - \bar g(\bar w_t))$ with $J$ the same at every step of the window considered. This is the first-order Taylor expansion of the map from gradient to step direction. The deviation $g_t - \bar g$ is not small (A2), so the expansion rests on the normalisation being nearly constant across minibatches: for a step $P g/\|P g\|$, $\|P g\|$ concentrates around $\sqrt{\operatorname{tr}(P C P)}$ when the noise is spread over many directions, and the map is then close to linear over the whole noise range.
- (A2) Noise dominates the gradient: $\|\bar g\|^2 \ll \operatorname{tr} C$, so the average of $u_t$ over minibatches is $J\,\bar g(w_t)$, and the mean path obeys $\bar w_{t+1} = \bar w_t - S\,J\,\bar g(\bar w_t)$. Measured support: the ratio $\|\bar g\|^2/\operatorname{tr} C$ through the trained factors at the averaged weights is 0.006 to 0.013 on Llama (CF §10.6).
- (A3) Quadratic loss around the mean path: $\bar g(\bar w + \delta) = \bar g(\bar w) + H\delta$.
- (A4) Small step: $S\,\|JH\| \ll 1$.
- (A5) $J$ is symmetric and invertible on $\mathcal T_r$. True for a diagonal preconditioner (Adam-type) and for a polar step (the polar factor is the gradient of the nuclear norm, so its Jacobian is a Hessian, hence symmetric).
- (A6) The noise $\xi_t$ is independent of $\delta_t$ and of earlier noise.
- (A7) Rank changes the mean path only through its speed: the mean-path loss after $T$ steps depends on $(S, r)$ only through $S\,m(r)$, with $m = \bar g^\top J\,\bar g$ compared between ranks at equal mean-path loss.

**Derivation of the floor.** Uses A1–A6.

$$
\begin{aligned}
\delta_{t+1} &= \delta_t - S J\,(H\delta_t + \xi_t) && \text{subtract the mean path (A2) from the iterate (A1, A3)}\\
\Sigma &= (I - SJH)\,\Sigma\,(I - SJH)^\top + S^2 J C J && \text{covariance of both sides, A6, stationarity}\\
JH\Sigma + \Sigma HJ &= S\,JCJ && \text{expand, drop } S^2 JH\Sigma HJ \text{ (A4), } J^\top = J \text{ (A5)}\\
\operatorname{tr}(H\Sigma) + \operatorname{tr}(J^{-1}\Sigma H J) &= S\operatorname{tr}(CJ) && \text{multiply on the left by } J^{-1} \text{ (A5), take the trace}\\
2\operatorname{tr}(H\Sigma) &= S\operatorname{tr}(JC) && \operatorname{tr}(J^{-1}\Sigma H J) = \operatorname{tr}(\Sigma H)
\end{aligned}
$$

The floor (§2) is $F = \mathcal L - \bar{\mathcal L}$: the expected loss at the iterate $w = \bar w + \delta$ minus the loss on the mean path $\bar w$. Expanding the loss to second order around $\bar w$ (A3) and averaging over $\delta$:

$$
\begin{aligned}
\mathcal L(\bar w + \delta) &= \mathcal L(\bar w) + \bar g(\bar w)^\top\delta + \tfrac12\,\delta^\top H\,\delta && \text{A3}\\
F = \mathbb E\bigl[\mathcal L(\bar w + \delta)\bigr] - \mathcal L(\bar w) &= \tfrac12\,\mathbb E\bigl[\delta^\top H\,\delta\bigr] && \mathbb E[\delta] = 0, \text{ since the first line of the block above is linear in } \delta \text{ and driven by zero-mean noise}\\
&= \tfrac12\operatorname{tr}(H\Sigma) && \mathbb E[\delta^\top H\delta] = \operatorname{tr}(H\,\mathbb E[\delta\delta^\top])
\end{aligned}
$$

With $\operatorname{tr}(H\Sigma) = \tfrac S2\operatorname{tr}(JC)$ from the last line of the block above,

$$F = \frac{S}{4}\,N, \qquad N = \operatorname{tr}(J C). \tag{8}$$

$H$ cancels: $N$ is the gradient noise weighted by the step response. $J$ and $C$ are evaluated at the weights and optimizer state reached at step $T$, so $N$ depends on $S$ and $r$.

**Ansatz for $N$.**

$$N(S, r) = c_N\, r^{a_N} S^{b_N}, \qquad\text{so by (8)}\qquad F = \tfrac{c_N}{4}\, r^{a_N} S^{1 + b_N}, \quad \alpha = a_N,\quad \nu = 1 + b_N. \tag{8a}$$

**Why this form.** Take a normalised preconditioned step, $u = c\,P g/\|P g\|$, with $P$ the preconditioner and $c$ the constant that makes the median per-matrix norm 1 ($c \approx \sqrt L$ when the matrices have similar norms).

$$
\begin{aligned}
J &= \frac{c}{\|Pg\|}\Bigl(P - \frac{P g\, g^\top P^\top P}{\|Pg\|^2}\Bigr) \approx \frac{c\,P}{\|Pg\|} && \text{the second term removes one direction out of } D \text{; drop it for } D \gg 1\\
\|Pg\|^2 &\approx \operatorname{tr}(P C P^\top) && \text{noise dominates (A2) and its norm concentrates for } D \gg 1\\
N = \operatorname{tr}(JC) &\approx c\,\frac{\operatorname{tr}(PC)}{\sqrt{\operatorname{tr}(PCP^\top)}} && \text{substitute}\\
&= c\,\sqrt{D}\;\bar\sigma, \qquad \bar\sigma = \tfrac1D\operatorname{tr}\bigl(C^{1/2}\bigr) && \text{for a whitening preconditioner } P = C^{-1/2}
\end{aligned}
$$

Here $D = \dim\mathcal T_r = \sum_i r\,(d_{{\rm in},i} + d_{{\rm out},i} - r)$ is the number of directions the adapter can move, and $\bar\sigma$ is the mean noise standard deviation per direction.
- Rank: $D \propto r$ for $r \ll d$, exactly, so $\sqrt D$ contributes $r^{1/2}$. $\bar\sigma$ contributes how noisy the added directions are. A power law in $r$ assumes that this changes smoothly over r16–r256.
- Step size: $D$ and $c$ do not depend on $S$. $S$ enters only through $\bar\sigma$, the noise level at the point reached after $T$ steps. A larger $S$ reaches a lower loss, where the noise is typically somewhat smaller, so $b_N$ is expected small and negative.
- PoLoRA's polar step is not of the form $P g/\|Pg\|$. The measurements below show the difference matters.

**What the ansatz implies and what is measured.**

| | prediction from (8a) | measured |
|---|---|---|
| $a_N$ (Qwen, probe) | $= \alpha$ | $a_N = +0.20$ (r16–r128), $\alpha = +0.18$ |
| $b_N$ (Qwen) | $= \nu - 1$, small, negative | $\nu - 1 = -0.02$; $b_N$ not measured |
| $b_N$ (Llama) | $= \nu - 1$, small, negative | $\nu - 1 = -0.14$, between $-0.24$ (r16) and $-0.05$ (r256); $b_N$ not measured |
| rank exponent of $D$ (Qwen) | 1 | 1.00 |
| rank exponent of $\sigma_{\rm rms} = \sqrt{\operatorname{tr}C/D}$ (Qwen) | $a_N - \tfrac12 = -0.30$ | $-0.002$ |

**The noise per direction does not depend on rank.** $\sigma_{\rm rms}$ is the root-mean-square noise per direction of $\mathcal T_r$, an upper bound on $\bar\sigma$, measured by Lanczos on the tangent space at the step-2000 weights of the upper-learning-rate Qwen runs (`results/tangent_noise/table_hi.json`, fields `sigma2` $= \operatorname{tr}C$ and `tangent_dim` $= D$). Over r16–r128, $\operatorname{tr}C \propto r^{1.00}$ and $D \propto r^{1.00}$, so $\sigma_{\rm rms}$ is rank-free.
- With rank-free noise per direction, the normalised-step model predicts $N \propto \sqrt{\operatorname{tr} C} \propto r^{1/2}$, both for $P = C^{-1/2}$ and for $P = I$. The probe measures $N \propto r^{0.20}$.
- So the model of this paragraph fails for PoLoRA. The noise reaching the adapter grows as $r^{1/2}$ in norm, and the step response of PoLoRA absorbs $r^{0.30}$ of it. Explaining $a_N$ therefore requires the Jacobian of the polar step, not the noise.
- Whether $\sigma_{\rm rms}$ is a good proxy for $\bar\sigma$ depends on how the noise spectrum spreads; the two agree when the noise is equal across directions.

Measuring $a_N$ and $b_N$ directly requires the probe at several $S$ per rank. It needs checkpoints with optimizer state at step 2000; these exist only for the upper learning rate on Qwen (`/mnt/ceph/users/nghosh/lora_ckpt/e10_stepresp_qwen05/`).

**Derivation of the mean-path excess.** Uses A2 and A7.
- By A2, one step lowers the mean-path loss by $S\,m$ to first order, with $m = \bar g^\top J\,\bar g$.
- By A7 and the power law (1), $\bar{\mathcal L} - \mathcal L_0 \propto (S\,m)^{-\kappa}$, so

$$\beta = -\kappa\, a_m, \tag{9}$$

where $m(r) \propto r^{a_m}$.

**Result.** From (8) and (9):

$$\alpha = a_N, \qquad \beta = -\kappa\,a_m, \qquad \beta = \alpha \iff a_N = -\kappa\,a_m.$$

**Check of (8) on Qwen2.5-0.5B (PoLoRA).** The probe `lora_playground/update_noise.py` reloads a step-2000 checkpoint, takes one optimizer step on each of 32 independent minibatches $b$, and estimates $S\,N = -\operatorname{Cov}_b(\langle g_b, \Delta w_b\rangle)/k$, where $k = (1-\beta_1)(1+\beta_1)$ is the weight of the fresh gradient in the Nesterov momentum (CF §9.1; `results/step_response/resp_r*.json`). Compared with the drained floor of the same run:

| | r16 | r32 | r64 | r128 | r256 |
|---|---|---|---|---|---|
| measured $F$ / $\tfrac{S}{4}N$ | 0.25 | 0.23 | 0.23 | 0.23 | 0.22 |

- Rank dependence: agrees. $a_N = +0.20$ over r16–r128, against $\alpha = +0.18$ from §3.
- Level: the measured floor is $0.23\times$ the prediction. The 500-step drain releases an estimated 0.37–0.48 of the fluctuation (CF §9.1), about half of the gap. The rest is unexplained. On a toy model with momentum and polar steps the estimator reproduces the true floor to within 2% at small steps (CF §9.1, `scripts/toy/step_response_floor.py`), so the estimator is not the cause there.
- A level factor that does not depend on rank leaves $\alpha$ unchanged.

**Not yet measured.** $a_m$ on either model, $a_N$ on Llama, the $S$-dependence of $N$, and A7.

## 5. Open

1. The level of (8): what accounts for the factor of about 4 between the predicted and the measured floor on Qwen.
2. Whether (9) holds: $a_m$ at matched $S$, on both models.
3. Why, on Llama, $\nu$ and $\kappa$ rise with rank, which the shared-exponent model leaves out.
