# Rank dependence of the best merged step size

**Status.**
- Measured: the best step size $S^*$ moves little with LoRA rank, as $r^{-0.05}$ on Llama-3.2-1B. On Qwen2.5-0.5B it moves as $r^{-0.08}$ between r16 and r256 and not at all over r16 to r128 (Part II, §4 and §6).
- Exact: Part I writes the drift $\mathrm d\ln S^*/\mathrm d\ln r$ in terms of how two parts of the loss scale with rank and with step size (Corollary 3). The decomposition is an identity in $L$, so it attributes the drift to its parts and cannot test it.
- Measured: on Llama the parts give a drift of $-0.04$ to $-0.08$, against $-0.05$ from the minima directly. On Qwen the parts do not resolve its sign (Part II, §5–§6).
- Not established: why the parts scale with rank as they do (§7).

Optimizer PoLoRA, data OpenMathInstruct-2, one seed throughout. "CF" is `docs/notes/shared_step_size_central_flow.md`, the data record.

# Part I. Definitions and exact relations

No measurement enters this part.

## 1. Quantities

- $r$ is the LoRA rank and $T$ the number of training steps.
- $S$ is the size of one training step, the Frobenius norm of the change $B\,dA + dB\,A$ of a merged weight matrix, median over the adapted matrices.
- $L(S, r)$ is the eval loss after $T$ steps at step size $S$, and $S^*(r)$ the step size that minimises it.

## 2. Mean path and floor

Noisy gradients make the weights fluctuate around a smoother trajectory, the **mean path**. Let $\bar L(S, r)$ be the eval loss on the mean path, and define the **floor**

$$F(S, r) = L(S, r) - \bar L(S, r),$$

the loss that the fluctuation costs. Part I holds for any function $\bar L$; Part II fixes $\bar L$ by one of two procedures, weight averaging or draining. The rates of change of the two sides with $\ln S$ are the **gain** and the **added floor**,

$$g(S, r) = -\frac{\partial\bar L}{\partial\ln S}, \qquad f(S, r) = \frac{\partial F}{\partial\ln S}.$$

The intended picture, a larger step travelling further along the mean path ($g > 0$) and fluctuating more ($f > 0$), is a property to be measured, not an assumption of Part I. At a given $S$ and $r$ we write the logarithmic derivatives of $g$ and $f$ as local powers,

$$\gamma = \frac{\partial\ln g}{\partial\ln S},\quad b = \frac{\partial\ln g}{\partial\ln r}, \qquad \mu = \frac{\partial\ln f}{\partial\ln S},\quad a = \frac{\partial\ln f}{\partial\ln r}. \tag{1}$$

The quantities in (1) are definitions, not an ansatz: each is a derivative at one point, and nothing assumes it is constant.

**Assumptions of Part I.**
- (A1) $S^*$ lies inside the range of $S$ considered, so it is a stationary point of $L$.
- (A2) $L$ extends from the integer ranks to a function of continuous $\ln r$, and $\Delta = g - f$ is continuously differentiable in $(\ln S, \ln r)$ near $S^*$.
- (A3) $g = f \neq 0$ at $S^*$, which is needed to divide by $g$ in Corollary 3.

**Assumptions of the estimates in Part II.** Part II does not observe the derivatives (1) at $S^*$. It estimates them by finite differences, which are exact only if the following hold. Each is checked where the data allow (§5, §6).
- (E1) $\ln g$ and $\ln f$ are linear in $\ln S$ across the measured step sizes, so a finite difference over a factor 1.4 to 1.8 in $S$ equals the derivative at $S^*$.
- (E2) $\ln g$ and $\ln f$ are linear in $\ln r$ across the measured ranks, so a straight-line fit gives the derivative at every rank.
- (E3) The procedure for $\bar L$ (weight averaging or draining) approximates the mean path closely enough that its $F$ and $\bar L$ are the ones meant in §2. This one cannot be checked against a ground truth, and a different procedure gives a different split (but the same $S^*$, by Proposition 1).

## 3. The balance and the drift

**Proposition 1 (balance).** At a minimum of $L$ inside the range of $S$,

$$g(S^*, r) = f(S^*, r). \tag{2}$$

*Proof.* Since $L = \bar L + F$, the difference $\Delta = g - f$ equals $-\partial L/\partial\ln S$, which vanishes at an interior minimum. ∎

Every split of $L$ therefore gives the same $S^*$. What a split adds is how the slope of $L$ divides between the two sides.

**Proposition 2 (drift).** If $\Delta$ is continuously differentiable in $(\ln S, \ln r)$ and $\partial^2 L/\partial(\ln S)^2 > 0$ at $S^*$,

$$\frac{\mathrm d\ln S^*}{\mathrm d\ln r} = \frac{\partial\Delta/\partial\ln r}{-\,\partial\Delta/\partial\ln S}\bigg|_{S^*}.$$

*Proof.* Differentiate $\Delta(S^*(r), r) = 0$ in $\ln r$ and solve, which the implicit function theorem permits because $-\partial\Delta/\partial\ln S = \partial^2 L/\partial(\ln S)^2 \neq 0$. ∎

**Corollary 3 (drift in powers).** If $g = f \neq 0$ at $S^*$, then with the powers (1) evaluated at $S^*$,

$$\frac{\mathrm d\ln S^*}{\mathrm d\ln r} = \frac{b - a}{\mu - \gamma}. \tag{3}$$

*Proof.* By (1), $\partial\Delta/\partial\ln r = b\,g - a\,f$ and $\partial\Delta/\partial\ln S = \gamma\,g - \mu\,f$. At $S^*$, (2) gives $g = f$, so the ratio in Proposition 2 is $(b-a)g / \bigl((\mu-\gamma)g\bigr)$. ∎

Reading (3), with $g > 0$ at $S^*$:
- The numerator times $g$ is $-\partial^2 L/\partial\ln S\,\partial\ln r$, and the denominator times $g$ is the curvature $\partial^2 L/\partial(\ln S)^2$, which is positive. $S^*$ therefore falls with rank exactly when $a > b$.
- These two products do not depend on the split. How the curvature divides into $\mu$ and $-\gamma$, and how the cross derivative divides into $b$ and $a$, does depend on it.
- Equation (3) decomposes the drift and cannot contradict it, except through the error of estimating the powers.

# Part II. Measurements

## 4. The best step size

**Llama-3.2-1B**, $S$ held constant, $T = 2000$ (CF §12.1):

| rank | $S = 0.018$ | $0.0255$ | $0.036$ | $0.051$ | $0.072$ |
|---|---|---|---|---|---|
| r16 | 0.4616 | 0.4583 | 0.4569 | 0.4576 | 0.4605 |
| r32 | 0.4515 | 0.4478 | 0.4462 | 0.4476 | 0.4519 |
| r64 | 0.4424 | 0.4381 | 0.4367 | 0.4380 | 0.4433 |
| r128 | 0.4358 | 0.4320 | 0.4310 | 0.4333 | 0.4384 |
| r256 | 0.4293 | 0.4253 | 0.4240 | 0.4268 | 0.4333 |

At every rank the loss is lowest at $S = 0.036$. A parabola in $\ln S$ through each row has its minimum at 0.038, 0.036, 0.035, 0.033 and 0.033 for r16 to r256, which is $S^* \propto r^{-0.05}$.

**Qwen2.5-0.5B**, fixed learning rate, $T = 2000$: $S^*$ is 0.0101 at r16 and 0.0080 at r256, so $S^* \propto r^{-0.08}$ from two ranks (CF §6.1).

## 5. The split on Llama-3.2-1B

**Procedure.** The mean path is approximated by a running average of the weights with coefficient 0.99. $\bar L$ is the eval loss at the averaged weights and $F = L - \bar L$, both at step 2000. Runs hold $S$ at 0.0255, 0.036 or 0.051 (`results/frob_ema/`, `results/frob_ema_l40s/`, analysis `scripts/analysis/frob_ema_arms.py`). The gain and the added floor are finite differences over the intervals $[0.0255, 0.036]$ and $[0.036, 0.051]$, which lie on either side of $S^* \approx 0.035$.

| rank | $\bar L$ at the three $S$ | $F$ at the three $S$ | $g$, lower / upper | $f$, lower / upper |
|---|---|---|---|---|
| r16 | 0.4514, 0.4482, 0.4461 | 0.0069, 0.0088, 0.0116 | 0.0094 / 0.0061 | 0.0057 / 0.0080 |
| r32 | 0.4399, 0.4359, 0.4340 | 0.0078, 0.0104, 0.0134 | 0.0118 / 0.0054 | 0.0076 / 0.0086 |
| r64 | 0.4296, 0.4250, 0.4227 | 0.0085, 0.0116, 0.0155 | 0.0133 / 0.0067 | 0.0089 / 0.0114 |
| r128 | 0.4232, 0.4187, 0.4165 | 0.0087, 0.0122, 0.0168 | 0.0130 / 0.0064 | 0.0100 / 0.0133 |
| r256 | 0.4163, 0.4117, 0.4099 | 0.0088, 0.0124, 0.0170 | 0.0132 / 0.0054 | 0.0104 / 0.0132 |
| power of $r$ | | $+0.12 \pm 0.03$ at $S = 0.036$ | $b$: $+0.11 \pm 0.04$ / $-0.01 \pm 0.05$ | $a$: $+0.21 \pm 0.04$ / $+0.21 \pm 0.04$ |

Powers of $S$. With $S_1 = 0.0255$, $S_2 = 0.036$, $S_3 = 0.051$ and $h = \ln\sqrt 2$, the spacing of the interval midpoints in $\ln S$,

$$\nu = \frac{\ln\bigl(F(S_{i+1})/F(S_i)\bigr)}{\ln(S_{i+1}/S_i)}, \qquad \gamma = \frac{\ln(g_{\rm upper}/g_{\rm lower})}{h}, \qquad \mu = \frac{\ln(f_{\rm upper}/f_{\rm lower})}{h},$$

where $\nu$ is the power of the floor itself, given for reference.

| | r16 | r32 | r64 | r128 | r256 | median |
|---|---|---|---|---|---|---|
| $\nu$, lower / upper | 0.72 / 0.79 | 0.84 / 0.72 | 0.89 / 0.85 | 0.97 / 0.92 | 0.99 / 0.91 | 0.87 |
| $\mu$ | 0.98 | 0.36 | 0.71 | 0.82 | 0.69 | 0.71 |
| $\gamma$ | $-1.25$ | $-2.26$ | $-1.98$ | $-2.04$ | $-2.58$ | $-2.04$ |

What the tables show:
1. **The floor grows close to proportionally with $S$**, with $\nu$ between 0.7 and 1.0. Since $\nu$ rises with rank, the floor itself ($r^{0.12}$ at $S = 0.036$) grows with rank more slowly than the added floor.
2. **The gain falls steeply with $S$**, with $\gamma$ between $-1.25$ and $-2.58$.
3. **The added floor grows with rank** as $r^{0.21}$ on both intervals.
4. **The gain grows with rank more slowly**, as $r^{0.11}$ on the lower interval, where it rises from r16 to r64 and is flat above, and as $r^{-0.01}$ on the upper.
5. **Corollary 3 with these powers.** With $\mu - \gamma = 0.71 + 2.04 = 2.75$ from the medians, $b - a$ of $-0.10$ (lower interval) and $-0.22$ (upper) give drifts of $-0.04$ and $-0.08$, against $-0.05$ from the minima of §4. Since (3) is an identity, the agreement checks only the finite differences.
6. **Sizes of the two split-independent quantities.** Measured in units of $g$ at $S^*$, the cross derivative $-\partial^2 L/\partial\ln S\,\partial\ln r$ is $-0.10$ to $-0.22$ and the curvature $\partial^2 L/\partial(\ln S)^2$ about 2.75. The drift is small because the first is small relative to the second. Its division into $\mu$ and $-\gamma$ depends on the averaging coefficient (see the limits), so it is a property of the 0.99 average, not of $L$.

Checks of the estimation assumptions:
- (E1) fails at the level that matters. The rank powers differ between the two intervals ($b$ is $+0.11$ on the lower and $-0.01$ on the upper), so the powers are not constant over a factor 2 in $S$. The drift from Corollary 3 inherits this as its range, $-0.04$ to $-0.08$. With only two intervals, $\gamma$ and $\mu$ are single finite differences and their own constancy is untested.
- (E2) fails for the gain on the lower interval, which rises from r16 to r64 and is flat above. The added floor is close to linear in $\ln r$ (scatter $\pm 0.04$).
- (E3) is unchecked. Changing the averaging coefficient from 0.99 to 0.995 changes the split (limits below).

Limits:
- One seed. A loss difference between two step sizes is 0.002 to 0.005, so each gain carries an error of order 0.001 to 0.002 and $\gamma$ an error of about $\pm 0.5$. The upper-interval gains (0.0061, 0.0054, 0.0067, 0.0064, 0.0054) differ by less than that error.
- The $\pm$ of each power is the scatter about a straight line in $\ln r$ over five ranks and leaves out the error of each gain.
- Variants, computed with four ranks on the upper interval: dropping r16 gives $b$ = $+0.05$ / $+0.01$ and $a$ = $+0.15$ / $+0.22$. Dropping r256 gives $+0.16$ / $+0.04$ and $+0.27$ / $+0.25$. Reading step 1750 without r16 gives $+0.04$ / $-0.03$ and $+0.14$ / $+0.16$. The sign of $b - a$ is negative in every variant, between $-0.07$ and $-0.22$.
- The split depends on the averaging coefficient. With 0.995 the floors are 3% to 19% larger, more so at high rank and large $S$, the rank powers change by at most 0.07, and $\gamma$ lies between $-1.0$ and $-1.7$. With 0.998 the average trails by 500 steps of a 2000-step run and the split is not usable.
- The average trails the weights by about 100 steps, so $F$ contains the loss gained over those steps. Slow wandering of the weights is not removed by the average, so its cost counts in $\bar L$.
- The r16 row ran on L40S at all three step sizes and the other rows on Blackwell. The one configuration run on both (r16, $S = 0.036$) agrees to 0.0002 in $\bar L$ (0.4480 and 0.4482), which would shift a gain by about 0.0006.

## 6. The split on Qwen2.5-0.5B

**Procedure.** The mean path is approximated by **draining**: the run continues for 500 steps at one tenth of its learning rate, which lets the fluctuation relax. $F$ is the eval loss at step 2000 minus the eval loss after the drain. The run also progresses a little during the drain, which enlarges both $F$ and the measured fluctuation. Runs use a fixed learning rate, three per rank, each a factor 2 above the previous (CF §6.1, `results/qwen_drain3/`). $S_1 < S_2 < S_3$ are the mean step sizes over steps 1000 to 2000. Analysis: `scripts/analysis/central_flow_arms.py`, output `results/real_river/central_flow_arms.json`.

| rank | $S_1, S_2, S_3$ | $\nu$ on $[S_1,S_2]$, $[S_2,S_3]$ | $g$ on $[S_1,S_2]$, $[S_2,S_3]$ | $\gamma$ |
|---|---|---|---|---|
| r16 | 0.0048, 0.0085, 0.0151 | 0.92, 0.99 | 0.0053, 0.0022 | $-1.6$ |
| r32 | 0.0048, 0.0082, 0.0137 | 1.02, 1.16 | 0.0058, 0.0034 | $-1.0$ |
| r64 | 0.0050, 0.0085, 0.0135 | 0.92, 1.02 | 0.0060, 0.0034 | $-1.1$ |
| r128 | 0.0047, 0.0080, 0.0125 | 0.85, 0.94 | 0.0067, 0.0039 | $-1.1$ |
| r256 | 0.0029, 0.0053, 0.0093 | 1.05, 1.02 | 0.0075, 0.0050 | $-0.7$ |

Powers of $r$ over r16 to r128, whose step sizes agree within 8% (r256 ran at step sizes 1.6 to 1.7 times smaller and is left out):

| | $[S_1, S_2]$ | $[S_2, S_3]$ |
|---|---|---|
| $b$ (gain) | $+0.10 \pm 0.02$ | $+0.26 \pm 0.09$ |
| $a$ (added floor) | $+0.13 \pm 0.03$ | $+0.08 \pm 0.06$ |

What the tables show:
1. **The floor is proportional to $S$** on both intervals at all five ranks.
2. **The gain falls about as $1/S$**, with $\gamma$ near $-1.1$ at r32 to r128.
3. **The sign of $b - a$ changes between the intervals**, $-0.03$ on the lower and $+0.18$ on the upper. With $\mu - \gamma \approx 2.1$, Corollary 3 gives drifts of $-0.01$ and $+0.09$. The gain measured along the progress $P$ below scales as $r^{+0.15}$ instead of $r^{+0.10}$, which would make $b - a \approx +0.02$ on the lower interval too. The split does not resolve the sign of the drift on this model.
4. **The gain equals the added floor** at $S$ = 0.0095, 0.0094, 0.0095 and 0.0096 for r16 to r128, from log-linear interpolation of $g$ and $f$ between the interval midpoints. This is the minimum of that interpolant, the counterpart of Proposition 1 for finite differences, and it shows no drift over r16 to r128. The $r^{-0.08}$ of §4 rests on r16 and r256 only.

Direct measurements from saved adapters on 24 eval batches. Norms are taken over all 168 adapted matrices together.
- $D$ is the merged weights at step 2000 minus those after the drain, for the run at $S_1$, which is the displacement the drain removes. $k_D$ is the second difference of the loss along $D$ (field `k_f0.5` of `results/real_river/river_valley_5rank.json`).
- $P$ is the drained merged weights of the run at $S_2$ minus those of the run at $S_1$, the extra progress of the larger step, and $\Delta L(P)$ the drop of the eval loss along it.

| | r16 | r32 | r64 | r128 | r256 | power of $r$, r16 to r128 |
|---|---|---|---|---|---|---|
| $F$ at $S_1$ | 0.0016 | 0.0017 | 0.0021 | 0.0023 | 0.0017 | $+0.20 \pm 0.04$ |
| $\|D\|_F$ | 0.61 | 0.59 | 0.59 | 0.54 | 0.37 | $-0.05$ |
| $k_D$ | 0.0053 | 0.0060 | 0.0070 | 0.0076 | 0.0142 | $+0.18 \pm 0.01$ |
| $\|P\|_F$ | 10.0 | 8.9 | 8.3 | 7.7 | 5.7 | $-0.12$ |
| $\Delta L(P)/\|P\|_F$ | $2.6\times10^{-4}$ | $2.9\times10^{-4}$ | $3.3\times10^{-4}$ | $4.3\times10^{-4}$ | $7.7\times10^{-4}$ | $+0.25 \pm 0.03$ |

The displacements shrink slightly with rank while the loss changes along them grow. This describes the rank growth of the floor and of the gain without explaining it.

Limits:
- One seed and four ranks in each fit. Dropping one rank moves the powers of $F$ within 0.19 to 0.25 and of $\Delta L(P)/\|P\|_F$ within 0.19 to 0.28.
- The third step size ran on Blackwell, the first two on H200 and L40S, and $S_3$ varies by 20% across rank.
- Two eval sets are mixed. $F$ uses the eval loss of the training log, while $k_D$ and $\Delta L(P)$ use 24 batches, on which the floor is 0.0017, 0.0014, 0.0018 and 0.0024 for r16 to r128.
- The progress made during the drain is included in $D$ and $F$, and its size is not measured.

## 7. Open

1. Why the added floor grows with rank: as $r^{0.21}$ on Llama, and as $r^{0.08}$ to $r^{0.13}$ on Qwen.
2. Why, on Llama, the gain grows with rank more slowly, and on Qwen does not.
3. What sets the curvature of $L$ in $\ln S$ at $S^*$, about 2.75 in units of $g$ on Llama, which by Corollary 3 fixes how far a given difference between $a$ and $b$ moves $S^*$.
