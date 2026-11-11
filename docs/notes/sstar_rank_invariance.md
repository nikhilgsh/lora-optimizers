# Rank dependence of the best merged step size

Figures are in `notebooks/sstar_collapse.ipynb`. Optimizer PoLoRA, data OpenMathInstruct-2, one seed.

## 1. Question

- $r$ is the LoRA rank.
- $S$ is the size of one training step, the Frobenius norm of the change $B\,dA + dB\,A$ of a merged weight matrix, median over the adapted matrices.
- $L(S, r)$ is the eval loss after 2000 steps at step size $S$, and $S^*(r)$ the step size that minimises it.

On Llama-3.2-1B trained for 9000 steps at a fixed learning rate, $S^*$ lies between 0.027 and 0.031 at every rank with no trend (Figure 1a, c). With $S$ held constant for 2000 steps, $S^*$ falls from 0.038 at r16 to 0.033 at r256, which is $S^* \propto r^{-0.05}$ (Figure 1b, c). The same fixed-learning-rate runs read at step 2000 give $r^{-0.02}$ with $\bar S$ averaged over steps 0 to 2000 (Figure 1c), and $r^{-0.05}$ with $\bar S$ averaged over steps 1000 to 2000, which removes the early steps where a fixed learning rate gives larger steps at high rank. Holding $S$ constant therefore does not change the drift at 2000 steps. At 9000 steps the late-half average gives $r^{-0.01}$. The model below is fitted at 2000 steps. On Qwen2.5-0.5B, $S^*$ is 0.0101 at r16 and 0.0080 at r256. The question is why $S^*$ depends so weakly on rank.

**Summary.**
- Model (§2): if the loss on the mean path and the floor are power laws in step size and rank, $S^* \propto r^{(\beta-\alpha)/(\kappa+\nu)}$.
- Fit (§3): fitted to the two parts separately, the model gives $S^*$ within 7% at every Llama rank. It gives near-independence of rank because the two parts grow with rank at similar rates, $\alpha \approx \beta \approx 0.1$.
- The model gives a drift of $r^{-0.016}$ on Llama, a third of the observed one, because the exponents in $S$ change with rank there.
- Open (§4): why $\alpha$ and $\beta$ take these values.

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
3. **The model gives $S^*$ within 7%** at every Llama rank, from fits that never see the location of the minimum (Figure 3).
4. **The model under-predicts the drift on Llama**, $r^{-0.016}$ against $r^{-0.05}$. With shared exponents the rank dependence is carried by $\alpha$ and $\beta$ alone, and the change of $\nu$ and $\kappa$ with rank in item 2 is left out.

Limits:
- One seed. Differences of 0.001 in $\bar L$ move a per-rank $\kappa$ noticeably, and each per-rank $\kappa$ is fitted from three points with three parameters.
- The Llama split depends on the averaging coefficient. With 0.995 the floors are 3% to 19% larger, more so at high rank and large $S$.
- The average trails the weights by about 100 steps, so $F$ contains the loss gained over those steps. Draining also lets the run progress a little, which enlarges $F$ on Qwen.

Sources: fit `scripts/analysis/sstar_powerlaw_fit.py` (library `lora_playground/sstar_powerlaw.py`, output `results/real_river/sstar_powerlaw_fit.json`); runs `results/frob_step/`, `results/frob_ema/`, `results/frob_ema_l40s/`, `results/real_river/central_flow_arms.json`.

## 4. Open

1. Why the floor grows with rank, as $r^{0.12}$ on Llama and $r^{0.18}$ on Qwen.
2. Why the mean-path excess grows with rank at a similar rate, $r^{0.07}$ and $r^{0.12}$.
3. Why, on Llama, $\nu$ and $\kappa$ rise with rank, which is what moves $S^*$ beyond the shared-exponent model.
