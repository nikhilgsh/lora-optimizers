# Rank dependence of the best merged step size

Optimizer PoLoRA, data OpenMathInstruct-2, one seed throughout. "CF" is `docs/notes/shared_step_size_central_flow.md`, the data record.

## 1. Question

- $r$ is the LoRA rank and $T$ the number of training steps.
- $S$ is the size of one training step, the Frobenius norm of the change $B\,dA + dB\,A$ of a merged weight matrix, median over the adapted matrices.
- $L(S, r)$ is the eval loss after $T$ steps at step size $S$, and $S^*(r)$ the step size that minimises it.

On Llama-3.2-1B with $S$ held constant for $T = 2000$ steps, $S^*$ barely moves with rank. Each value is the minimum of a parabola in $\ln S$ through the losses at five step sizes (CF §12.1):

| rank | r16 | r32 | r64 | r128 | r256 |
|---|---|---|---|---|---|
| $S^*$ | 0.038 | 0.036 | 0.035 | 0.033 | 0.033 |

This is $S^* \propto r^{-0.05}$. On Qwen2.5-0.5B, $S^*$ is 0.0101 at r16 and 0.0080 at r256 (CF §6.1). The question is why $S^*$ depends so weakly on rank.

**Summary.**
- Model (§2): if the loss on the mean path and the floor are power laws in step size and rank, $S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}$.
- Fit (§3): fitted to the two parts separately, the model gives the level of $S^*$ within 7% and near-independence of rank, because $\alpha \approx \beta \approx 0.1$. It gives a drift of $r^{-0.016}$ on Llama, a third of the measured one, because the exponents $\nu$ and $\kappa$ change with rank there.
- Open (§4): why $\alpha$ and $\beta$ take these values.

# Part I. Model

Noisy gradients make the weights fluctuate around a smoother trajectory, the mean path. $\bar L(S, r)$ is the eval loss on the mean path and

$$F(S, r) = L(S, r) - \bar L(S, r)$$

is the **floor**, the loss that the fluctuation costs.

## 2. Power-law model

A larger step travels further along the mean path in $T$ steps, which lowers $\bar L$, and fluctuates more, which raises $F$. We model both as power laws,

$$\bar L(S, r) = L_0(r) + c_L\, r^{\beta} S^{-\kappa}, \qquad F(S, r) = c_F\, r^{\alpha} S^{\nu}, \tag{1}$$

with $\kappa, \nu > 0$ and an offset $L_0(r)$ that does not depend on $S$. Setting $\partial L/\partial S = 0$ for $L = \bar L + F$ gives

$$\kappa\, c_L\, r^{\beta} S^{-\kappa} = \nu\, c_F\, r^{\alpha} S^{\nu}, \tag{2}$$

so the best step size and its dependence on rank are

$$S^*(r) = \Bigl(\frac{\kappa\, c_L}{\nu\, c_F}\Bigr)^{1/(\kappa+\nu)} r^{(\beta-\alpha)/(\kappa+\nu)}. \tag{3}$$

Reading (3):
- $S^*$ is independent of rank when the mean-path loss and the floor grow with rank at the same rate, $\beta = \alpha$.
- A difference $\beta - \alpha$ moves $S^*$ by that difference divided by $\kappa + \nu$, which is large when the mean-path loss falls steeply with $S$ and the floor rises steeply.
- $L_0(r)$ does not enter $S^*$.

Assumptions of the model, each tested in §3:
- (M1) The floor is a power law in $S$ and $r$, with one exponent $\nu$ at every rank.
- (M2) The excess of the mean-path loss over $L_0(r)$ is a power law in $S$ and $r$, with one exponent $\kappa$ at every rank.
- (M3) The procedure used for $\bar L$ (weight averaging or draining, §3) approximates the mean path. This one is not testable against a ground truth.

# Part II. Measurements

## 3. The model fitted to the two parts

**Procedures for $\bar L$.**
- Llama: running average of the weights with coefficient 0.99. $\bar L$ is the eval loss at the averaged weights and $F = L - \bar L$, at step 2000. Runs hold $S$ at 0.0255, 0.036 or 0.051 (`results/frob_ema/`, `results/frob_ema_l40s/`).
- Qwen: draining. The run continues for 500 steps at one tenth of its learning rate and $\bar L$ is the eval loss afterwards. Three learning rates per rank, a factor 2 apart (`results/qwen_drain3/`). r256 is left out because its step sizes are 1.6 to 1.7 times smaller than at the other ranks.

**Fit.** $F$ is fitted by least squares on $\ln F$ and $\bar L$ by nonlinear least squares, each with the exponents shared across ranks and one free $L_0$ per rank (`scripts/analysis/sstar_powerlaw_fit.py`, output `results/real_river/sstar_powerlaw_fit.json`).

| | Llama, r16 to r256 | Qwen, r16 to r128 |
|---|---|---|
| points (rank, $S$) | 15 | 12 |
| $\alpha$, rank exponent of $F$ | $+0.12$ | $+0.18$ |
| $\nu$, step-size exponent of $F$ | 0.86 | 0.98 |
| $\beta$, rank exponent of the mean-path excess | $+0.07$ | $+0.12$ |
| $\kappa$, step-size exponent of the mean-path excess | 2.06 | 1.17 |
| rms residual of $\ln F$ | 0.046 | 0.035 |
| rms residual of $\bar L$ | 0.00019 | 0.00008 |
| $(\beta-\alpha)/(\kappa+\nu)$ from (3) | $-0.016$ | $-0.032$ |

$S^*$ from (3) with the fitted constants, against the minima of §1:

| | r16 | r32 | r64 | r128 | r256 |
|---|---|---|---|---|---|
| Llama, model | 0.0354 | 0.0350 | 0.0346 | 0.0342 | 0.0338 |
| Llama, measured | 0.038 | 0.036 | 0.035 | 0.033 | 0.033 |
| Qwen, model | 0.0098 | 0.0096 | 0.0094 | 0.0092 | |

What the tables show:
1. **The model gives the level of $S^*$** within 7% at every Llama rank, from fits to $\bar L$ and $F$ that never see the location of the minimum.
2. **The model gives near-independence of rank** because $\alpha$ and $\beta$ are close (0.12 and 0.07 on Llama) and $\kappa + \nu$ is about 3.
3. **The model under-predicts the drift on Llama**, $r^{-0.016}$ against $r^{-0.05}$.

**Test of (M1) and (M2): exponents fitted per rank.**

| | r16 | r32 | r64 | r128 | r256 |
|---|---|---|---|---|---|
| Llama $\nu$ | 0.76 | 0.78 | 0.87 | 0.95 | 0.95 |
| Llama $\kappa$ | 1.28 | 2.23 | 1.98 | 2.03 | 2.61 |
| Qwen $\nu$ | 0.96 | 1.09 | 0.97 | 0.89 | |
| Qwen $\kappa$ | 1.56 | 1.02 | 1.13 | 1.05 | |

- On Llama both exponents rise with rank, from r16 to r256 by 0.19 for $\nu$ and by 1.3 for $\kappa$, so (M1) and (M2) do not hold there. With shared exponents the rank dependence of the curves is carried by $\alpha$ and $\beta$ alone, which is why the fitted drift is weaker than the measured one.
- On Qwen the exponents show no trend with rank over r16 to r128, apart from $\kappa$ at r16.
- Each per-rank $\kappa$ comes from three points and three parameters, so it is exactly determined and has no error estimate.

Limits:
- One seed. A loss difference between two step sizes is 0.002 to 0.005, so differences of order 0.001 in $\bar L$ move $\kappa$ noticeably.
- The Llama split depends on the averaging coefficient. With 0.995 the floors are 3% to 19% larger, more so at high rank and large $S$.
- The average trails the weights by about 100 steps, so $F$ contains the loss gained over those steps. Draining also progresses the run a little, which enlarges $F$ on Qwen.
- The Llama r16 runs are on L40S and the others on Blackwell. The one configuration run on both (r16, $S = 0.036$) agrees to 0.0002 in $\bar L$.
- The Llama minima of §1 come from five step sizes and the loss at the iterate, the fits from three step sizes and the two parts.

## 4. Open

1. Why the floor grows with rank ($\alpha$ = 0.12 on Llama, 0.18 on Qwen).
2. Why the mean-path excess grows with rank at nearly the same rate ($\beta$ = 0.07 and 0.12).
3. Why, on Llama, $\nu$ and $\kappa$ rise with rank, which is what moves $S^*$ beyond the shared-exponent model.
