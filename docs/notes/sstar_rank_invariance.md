# Rank dependence of the best merged step size

**Status.** That the best step size is nearly independent of LoRA rank is measured (§1), not derived. §2–§3 are definitions and one exact condition. §4 and §5 split the loss into its two sides on Qwen2.5-0.5B and on Llama-3.2-1B. The split shows how each side changes with rank. It cannot test the condition or predict how the best step size moves, because the difference of the two sides is the slope of the loss itself (§3). On Llama the added floor grows with rank faster than the gain; on Qwen the difference is not resolved. No explanation is offered (§6).

Optimizer: PoLoRA. Data: OpenMathInstruct-2. One seed throughout. "CF" is `shared_step_size_central_flow.md`, the data record.

## 1. What is measured

- $r$ is the LoRA rank and $T$ the number of training steps.
- $S$ is the size of one training step: the Frobenius norm of the change $B\,dA + dB\,A$ of a merged weight matrix, median over the adapted matrices.
- $L(S, r)$ is the eval loss after $T$ steps at step size $S$, and $S^*(r)$ the step size that minimises it.

**Llama-3.2-1B**, $S$ held constant, $T = 2000$ (CF §12.1):

| rank | $S = 0.018$ | $0.0255$ | $0.036$ | $0.051$ | $0.072$ |
|---|---|---|---|---|---|
| r16 | 0.4616 | 0.4583 | 0.4569 | 0.4576 | 0.4605 |
| r32 | 0.4515 | 0.4478 | 0.4462 | 0.4476 | 0.4519 |
| r64 | 0.4424 | 0.4381 | 0.4367 | 0.4380 | 0.4433 |
| r128 | 0.4358 | 0.4320 | 0.4310 | 0.4333 | 0.4384 |
| r256 | 0.4293 | 0.4253 | 0.4240 | 0.4268 | 0.4333 |

At every rank the loss is lowest at $S = 0.036$ and rises on both sides. A parabola in $\ln S$ through each row has its minimum at 0.038, 0.036, 0.035, 0.033, 0.033, which is $S^* \propto r^{-0.05}$.

**Qwen2.5-0.5B**, fixed learning rate, $T = 2000$: $S^*$ is 0.0101 at r16 and 0.0080 at r256, which is $S^* \propto r^{-0.08}$ from two ranks (CF §6.1).

## 2. Mean path and fluctuation

Noisy gradients make the weights fluctuate around a smoother trajectory, the **mean path**. The loss splits accordingly:

- $\bar L(S, r)$ is the eval loss on the mean path.
- $F(S, r) = L(S, r) - \bar L(S, r)$ is the **floor**, the loss that the fluctuation costs.

$L = \bar L + F$ is a definition. The mean path is not observed directly; two procedures approximate it. Averaging the weights over recent steps removes the fluctuation (Llama runs of §5); the average trails the weights by about 100 steps. Continuing the run for 500 steps at one tenth of the step size lets the fluctuation relax (**draining**; Qwen runs of §4); the run also progresses a little during the drain, which enlarges both the measured floor and the measured fluctuation.

A larger step travels further along the mean path in $T$ steps, so $\bar L$ falls as $S$ grows. A larger step also fluctuates more, so $F$ rises with $S$. Their sum has the minimum seen in §1.

## 3. The balance that sets the best step size

At a minimum of $L = \bar L + F$ inside the range of $S$,

$$\underbrace{-\frac{\partial\bar L}{\partial\ln S}}_{\text{gain}}(S^*, r) = \underbrace{\frac{\partial F}{\partial\ln S}}_{\text{added floor}}(S^*, r). \tag{1}$$

The **gain** is the loss saved on the mean path when $S$ is multiplied by $e$; the added floor is what the same change costs. Equation (1) needs only that both are smooth in $S$.

Since $L = \bar L + F$, the gain minus the added floor is $-\partial L/\partial\ln S$ identically. Equation (1) is therefore the statement that $L$ has its minimum at $S^*$, and every way of splitting $L$ gives the same $S^*$. What a split adds is how the slope of $L$ divides between the two sides.

Differentiating (1) along $S^*(r)$, with $\Delta$ = gain minus added floor:

$$\frac{\mathrm d\ln S^*}{\mathrm d\ln r} = \frac{\partial\Delta/\partial\ln r}{-\,\partial\Delta/\partial\ln S}\bigg|_{S^*}.$$

The numerator is how differently the two sides change with rank. The denominator is the curvature of $L$ in $\ln S$. Both are properties of $L(S, r)$ alone; a split only says how the numerator divides between the gain and the added floor. Measuring the two sides is therefore a decomposition of the drift of $S^*$, not a test of it.

## 4. The two sides on Qwen2.5-0.5B

Runs: fixed learning rate, 2000 steps and a 500-step drain, two learning rates per rank a factor 2 apart (CF §6.1). $S_{\rm lo}$ and $S_{\rm hi}$ are the mean step sizes over steps 1000–2000 of the two runs. All quantities come from saved adapters and logs.

- $F$ is the eval loss at step 2000 minus the eval loss after the drain, for the run at $S_{\rm lo}$.
- $D$ is the merged weights at step 2000 minus the merged weights after the drain, for the same run: the displacement that the drain removes.
- $P$ is the drained merged weights at $S_{\rm hi}$ minus those at $S_{\rm lo}$: the extra progress of the larger step.
- $\Delta L(P)$ is the drop of the eval loss from one end of $P$ to the other, on 24 eval batches. The gain is $\Delta L(P)/\ln(S_{\rm hi}/S_{\rm lo})$.
- $k_D$ is the second difference of the loss along $D$ on the same 24 batches, a direct curvature.

| | r16 | r32 | r64 | r128 | r256 | power of $r$, r16–r128 |
|---|---|---|---|---|---|---|
| $S_{\rm lo}$ | 0.0048 | 0.0048 | 0.0050 | 0.0047 | 0.0029 | $-0.01 \pm 0.02$ |
| $S_{\rm hi}$ | 0.0085 | 0.0082 | 0.0085 | 0.0080 | 0.0053 | |
| floor $F$ | 0.0016 | 0.0017 | 0.0021 | 0.0023 | 0.0017 | $+0.20 \pm 0.04$ |
| $\|D\|_F$ | 0.61 | 0.59 | 0.59 | 0.54 | 0.37 | $-0.05$ |
| $k_D$ | 0.0053 | 0.0060 | 0.0070 | 0.0076 | 0.0142 | $+0.18 \pm 0.01$ |
| gain | 0.0045 | 0.0049 | 0.0053 | 0.0062 | 0.0072 | $+0.15 \pm 0.01$ |
| $\|P\|_F$ | 10.0 | 8.9 | 8.3 | 7.7 | 5.7 | $-0.12$ |
| $\Delta L(P)/\|P\|_F$ | $2.6\times10^{-4}$ | $2.9\times10^{-4}$ | $3.3\times10^{-4}$ | $4.3\times10^{-4}$ | $7.7\times10^{-4}$ | $+0.25 \pm 0.03$ |

(`scripts/analysis/central_flow_arms.py`, output `results/real_river/central_flow_arms.json`. Powers are straight-line fits of the logarithm over r16–r128, whose step sizes agree within 8%; the $\pm$ is the standard error of that four-point fit. r256 ran at a step size $1.7\times$ smaller and is not in the fits.)

What the table shows, for r16–r128 at $S \approx 0.0048$:

1. **The floor and the gain both grow with rank**, as $r^{0.20}$ and $r^{0.15}$.
2. **Their quotient does not resolve a trend.** Floor over gain goes as $r^{+0.05 \pm 0.05}$, and between $0$ and $+0.10$ under the alternative definitions listed below.
3. **The displacements shrink slightly with rank while the loss changes over them grow.** $\|D\|_F$ and $\|P\|_F$ go as $r^{-0.05}$ and $r^{-0.12}$. The loss change per unit displacement along the progress grows as $r^{0.25}$, and the curvature measured along the removed displacement as $r^{0.18}$.

Items 1 and 3 are measurements and explain nothing. Item 2 is compatible both with (1) holding at a rank-free $S^*$ and with the measured drift of $S^*$ on this model; it cannot tell them apart.

**Dependence on $S$.** A third run per rank at twice the upper learning rate gives three step sizes $S_1 < S_2 < S_3$ (`results/qwen_drain3/`). Here the gain is taken from the drained eval losses of the training logs, and $\gamma$ is the power of $S$ between the gain on $[S_1, S_2]$ and on $[S_2, S_3]$.

| rank | $S_1, S_2, S_3$ | $\nu$ on $[S_1,S_2]$, $[S_2,S_3]$ | gain on $[S_1,S_2]$, $[S_2,S_3]$ | $\gamma$ |
|---|---|---|---|---|
| r16 | 0.0048, 0.0085, 0.0151 | 0.92, 0.99 | 0.0053, 0.0022 | $-1.6$ |
| r32 | 0.0048, 0.0082, 0.0137 | 1.02, 1.16 | 0.0058, 0.0034 | $-1.0$ |
| r64 | 0.0050, 0.0085, 0.0135 | 0.92, 1.02 | 0.0060, 0.0034 | $-1.1$ |
| r128 | 0.0047, 0.0080, 0.0125 | 0.85, 0.94 | 0.0067, 0.0039 | $-1.1$ |
| r256 | 0.0029, 0.0053, 0.0093 | 1.05, 1.02 | 0.0075, 0.0050 | $-0.7$ |

- The floor is proportional to $S$ on both intervals at all five ranks.
- The gain falls with $S$, roughly as $1/S$, with the same power at r32–r128, a steeper one at r16 and a shallower one at r256, whose step sizes are $1.6\times$ smaller and which is left out of the powers of $r$ below.
- Powers of $r$ over r16–r128. On $[S_1, S_2]$: gain $+0.10 \pm 0.02$, added floor $\partial F/\partial\ln S$ $+0.13 \pm 0.03$. On $[S_2, S_3]$: gain $+0.26 \pm 0.09$, added floor $+0.08 \pm 0.06$. The sign of the difference changes between the two intervals, so on this model the difference is not resolved.
- The gain equals the added floor at $S$ = 0.0095, 0.0094, 0.0095, 0.0096 for r16…r128. By the identity of §3 this is the minimum of $L$ through the three step sizes. It shows no drift of $S^*$ over r16–r128; the $r^{-0.08}$ of §1 rests on r16 and r256 only.
- The third step size is on different hardware (Blackwell) from the first two (H200, L40S), and $S_3$ varies by 20% across rank.

Limits:

- Four ranks, one seed. Dropping one rank moves the powers within these ranges: floor 0.19 to 0.25, gain 0.13 to 0.16, $\Delta L(P)/\|P\|_F$ 0.19 to 0.28.
- The table above the powers is at $S_{\rm lo}$, about half of $S^*$ (0.008–0.010), and the gain is a finite difference over a ratio $S_{\rm hi}/S_{\rm lo}$ of 1.68–1.84 that varies with rank.
- The floor row is $F$, not $\partial F/\partial\ln S$. On these runs $F \propto S^{\nu}$ with $\nu$ between 0.85 and 1.05 (CF §6.1).
- Two eval sets are mixed: $F$ uses the eval loss of the training log, the gain and $k_D$ use 24 batches. The floor on those 24 batches is 0.0017, 0.0014, 0.0018, 0.0024 for r16–r128, a power of about $+0.17$ and not monotone.
- The gain from the eval losses of the training logs has power $+0.10 \pm 0.02$.
- $D$ and $F$ both include progress made during the drain; its size is not measured.
- This is the model on which $S^*$ drifts most.

## 5. The two sides on Llama-3.2-1B

Runs: $S$ held constant at 0.0255, 0.036 or 0.051 for 2000 steps (`results/frob_ema/`, `results/frob_ema_l40s/`; analysis `scripts/analysis/frob_ema_arms.py`). $\bar L$ is the eval loss at a running average of the weights with coefficient 0.99, read at step 2000, and $F = L - \bar L$. The gain and the added floor are finite differences over the two intervals $[0.0255, 0.036]$ and $[0.036, 0.051]$, which lie on either side of $S^* \approx 0.035$.

| rank | $\bar L$ at the three $S$ | $F$ at the three $S$ | gain, lower / upper | added floor, lower / upper |
|---|---|---|---|---|
| r16 | 0.4514, 0.4482, 0.4461 | 0.0069, 0.0088, 0.0116 | 0.0094 / 0.0061 | 0.0057 / 0.0080 |
| r32 | 0.4399, 0.4359, 0.4340 | 0.0078, 0.0104, 0.0134 | 0.0118 / 0.0054 | 0.0076 / 0.0086 |
| r64 | 0.4296, 0.4250, 0.4227 | 0.0085, 0.0116, 0.0155 | 0.0133 / 0.0067 | 0.0089 / 0.0114 |
| r128 | 0.4232, 0.4187, 0.4165 | 0.0087, 0.0122, 0.0168 | 0.0130 / 0.0064 | 0.0100 / 0.0133 |
| r256 | 0.4163, 0.4117, 0.4099 | 0.0088, 0.0124, 0.0170 | 0.0132 / 0.0054 | 0.0104 / 0.0132 |
| power of $r$ | | $+0.12 \pm 0.03$ at $S = 0.036$ | $+0.11 \pm 0.04$ / $-0.01 \pm 0.05$ | $+0.21 \pm 0.04$ / $+0.21 \pm 0.04$ |

$\nu$ is the power of $S$ of $F$ between adjacent step sizes; $\gamma$ is the power of $S$ of the gain between the two intervals, taken at their geometric midpoints.

What the table shows:

1. **The floor is close to proportional to $S$.** $\nu$ is 0.7–1.0 over the ten intervals.
2. **The gain falls steeply with $S$.** Between the two intervals it drops by a factor 1.5 at r16 and 2.0–2.4 at the other ranks ($\gamma$ from $-1.3$ to $-2.6$).
3. **The added floor grows with rank.** Its power of $r$ is $+0.22$ and $+0.21$ on the two intervals, and between $+0.14$ and $+0.27$ under the variants listed in the limits.
4. **The gain grows with rank more slowly.** On the lower interval its power is $+0.11$ (between $+0.04$ and $+0.16$ under the variants); it rises from r16 to r64 and is flat from there. On the upper interval it is about zero ($-0.03$ to $+0.06$).
5. **The difference has a stable sign.** The power of the gain minus that of the added floor is between $-0.07$ and $-0.22$ in every variant: higher rank pays relatively more floor. This is the direction in which $S^*$ drifts in §1. By §3 it decomposes that drift and does not test it.

Limits:

- One seed. A loss difference between two step sizes is about 0.002–0.005, so each gain carries an error of order 0.001–0.002 and $\gamma$ an error of about $\pm 0.5$. The gains on the upper interval (0.0061, 0.0054, 0.0067, 0.0064, 0.0054) differ by less than that error.
- The $\pm$ of each power is the scatter about a straight line (five ranks on each interval) and does not include the error of each gain.
- Variants (computed before the r64 run at $S = 0.051$ finished, so their upper-interval values use four ranks): dropping r16 gives gain $+0.05$ / $+0.01$ and added floor $+0.15$ / $+0.22$; dropping r256 gives $+0.16$ / $+0.04$ and $+0.27$ / $+0.25$; reading step 1750 without r16 gives $+0.04$ / $-0.03$ and $+0.14$ / $+0.16$.
- The split depends on the averaging coefficient. With 0.995 the floors are 3–19% larger, more so at high rank and large $S$; the powers of rank change by at most 0.07 and $\gamma$ is $-1.0$ to $-1.7$. With 0.998 the average trails by 500 steps of a 2000-step run and the split is not usable.
- The average trails the weights by about 100 steps, so $F$ contains the loss gained over those steps, and it does not remove slow wandering, whose cost is counted in $\bar L$.
- The r16 row is from L40S at all three step sizes, the other rows from Blackwell. The one configuration run on both (r16, $S = 0.036$) agrees to 0.0001 in $\bar L$, which would shift a gain by about 0.0004.

## 6. Open

1. Why the floor grows with rank: on Llama the added floor as $r^{0.14}$ to $r^{0.27}$; on Qwen the floor as $r^{0.2}$ and the added floor as $r^{0.08}$ to $r^{0.13}$.
2. Why, on Llama, the gain grows with rank more slowly than the added floor.
3. What sets the curvature of $L$ in $\ln S$, which fixes how far a given difference between 1 and 2 moves $S^*$.
