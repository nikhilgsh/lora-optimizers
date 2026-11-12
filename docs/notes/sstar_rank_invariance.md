# Rank dependence of the best merged step size

## 1. Question

- $r$: the LoRA rank.
- $S$: the size of one training step, the Frobenius norm of the change $B\,dA + dB\,A$ of a merged weight matrix, median over the adapted matrices.
- $\mathcal L(S, r)$: the eval loss after a fixed number of steps $T$ at step size $S$. $S^*(r)$: the step size that minimises it.

With the PoLoRA optimizer, the best step size $S^*$ changes by at most about 15% from r16 to r256 (Figure 1). Why does it barely depend on rank?

## 2. Power-law model

Noisy gradients make the weights fluctuate around a smoother trajectory, the **mean path**. Let $\bar{\mathcal L}(S, r)$ be the eval loss on the mean path, and

$$F(S, r) = \mathcal L(S, r) - \bar{\mathcal L}(S, r)$$

the **floor**, the loss that the fluctuation costs. A larger step travels further along the mean path, which lowers $\bar{\mathcal L}$, and fluctuates more, which raises $F$. We model both as power laws,

$$\bar{\mathcal L}(S, r) = \mathcal L_0(r) + c_{\rm m}\, r^{\beta} S^{-\kappa}, \qquad F(S, r) = c_F\, r^{\alpha} S^{\nu}, \tag{1}$$

with $\kappa, \nu > 0$ and an offset $\mathcal L_0(r)$ independent of $S$. Setting $\partial\mathcal L/\partial S = 0$ gives

$$S^*(r) = \Bigl(\frac{\kappa\, c_{\rm m}}{\nu\, c_F}\Bigr)^{1/(\kappa+\nu)} r^{(\beta-\alpha)/(\kappa+\nu)}. \tag{2}$$

- $S^*$ is independent of rank exactly when the floor and the mean-path excess $\bar{\mathcal L} - \mathcal L_0$ grow with rank at the same rate, $\alpha = \beta$.
- The exponents $\kappa$ and $\nu$ only set how far a mismatch $\beta - \alpha$ moves $S^*$.

The fitted exponents (Figure 2) give a rank exponent of $S^*$ within 0.04 of zero on both models:

| | $\alpha$ | $\beta$ | $\kappa$ | $\nu$ | $(\beta-\alpha)/(\kappa+\nu)$ |
|---|---|---|---|---|---|
| Llama-3.2-1B, r16–r256 | 0.12 | 0.07 | 2.06 | 0.86 | −0.016 |
| Qwen2.5-0.5B, r16–r128 | 0.18 | 0.12 | 1.17 | 0.98 | −0.032 |

On Llama, $\kappa$ fitted at each rank separately ranges from 1.3 to 2.6. The question is then why $\alpha \approx \beta$.

## 3. Derivation of $\alpha$ and $\beta$

### 3.1 Definitions

- $i = 1, \dots, L$ indexes the adapted weight matrices. $w$: all of them stacked into one vector.
- $\mathcal T_r$: the subspace of changes of $w$ that rank-$r$ factors can make, $\{B_i X_i + Y_i A_i\}_i$. Its dimension is $D = \sum_i D_i$, with $D_i = r\,(d_{{\rm in},i} + d_{{\rm out},i} - r)$ for $r \le \min(d_{{\rm in},i}, d_{{\rm out},i})$. All vectors below live in $\mathcal T_r$.
- $u_t = -\Delta w_t / S$: the step, normalised so that its median per-matrix Frobenius norm is 1.
- $g_t = \bar g(w_t) + \xi_t$: the minibatch gradient projected onto $\mathcal T_r$, its expectation $\bar g$, and the noise $\xi_t$ with covariance $C$.
- $H$: the Hessian of the expected loss.
- $J = \partial u_t/\partial g_t$: the response of the step to the current minibatch gradient, with the optimizer state held fixed.
- $\bar u = \mathbb E[u_t]$ and $\delta u_t = u_t - \bar u = J\xi_t$: the mean step and its fluctuation.
- $\bar w_t$: the mean path, $\bar w_{t+1} = \bar w_t - S\,\bar u(\bar w_t)$. $\delta_t = w_t - \bar w_t$, with stationary covariance $\Sigma$.

The step and the gradient each have a noise part and a mean part, which give four energies and two cross terms:

| | gradient | step | cross term |
|---|---|---|---|
| noise | $\operatorname{tr}C = \mathbb E\|\xi\|^2$ | $Q = \mathbb E\|\delta u\|^2$ | $N = \mathbb E\langle \xi, \delta u\rangle = \operatorname{tr}(JC)$ |
| mean | $G = \|\bar g\|^2$ | $M = \|\bar u\|^2$ | $m = \langle \bar g, \bar u\rangle$ |

The normalisation fixes the total energy of the step, $\mathbb E\|u\|^2 = M + Q$, but not its split between $M$ and $Q$. Each cross term is bounded by its two energies, and by Cauchy–Schwarz the alignments

$$\rho_\xi = \frac{N}{\sqrt{Q\,\operatorname{tr}C}}, \qquad \rho_g = \frac{m}{\sqrt{M\,G}}$$

lie in $[0, 1]$. $\rho_\xi = 1$ iff $J$ is a multiple of the identity on the support of $C$, and $\rho_g = 1$ iff the mean step is parallel to the mean gradient. We call the case $\rho_\xi = \rho_g = 1$ at every rank the **isotropic case**.

Two further definitions complete the list.

- $j_g = m/G$: the gain of the mean step along the mean gradient.
- $a_X$: the rank exponent of a quantity $X$, defined by $X \propto r^{a_X}$ at fixed $S$.

### 3.2 Assumptions

- (A1) Linear response: $u_t = \bar u(\bar w_t) + J\,(g_t - \bar g(\bar w_t))$, with $J$ fixed over the window.
- (A2) Quadratic loss around the mean path: $\bar g(\bar w + \delta) = \bar g(\bar w) + H\delta$.
- (A3) Small step: $S\,\|JH\| \ll 1$.
- (A4) $J$ symmetric and invertible. Both a diagonal preconditioner and a polar step satisfy A4, since the Jacobian of a polar step is a Hessian of the nuclear norm.
- (A5) $\xi_t$ independent of $\delta_t$ and of earlier noise.
- (A6) Rank changes the mean path only through its speed $S\,j_g$ and a prefactor $E(r)$, the amount of loss the mean path has to remove:
$$\bar{\mathcal L}(S, r) - \mathcal L_0(r) = E(r)\,\bigl(S\,j_g(r)\,T\bigr)^{-\kappa}.$$

### 3.3 The floor

Subtracting the mean path from the iterate and taking covariances gives the floor in terms of $N$:

$$
\begin{aligned}
\delta_{t+1} &= \delta_t - S J\,(H\delta_t + \xi_t) && \text{A1, A2}\\
\Sigma &= (I - SJH)\,\Sigma\,(I - SJH)^\top + S^2 J C J && \text{A5, stationarity}\\
JH\Sigma + \Sigma HJ &= S\,JCJ && \text{drop the } S^2 \text{ term (A3), } J^\top = J \text{ (A4)}\\
2\operatorname{tr}(H\Sigma) &= S\operatorname{tr}(JC) && \text{multiply by } J^{-1} \text{ on the left, take the trace}\\
F = \tfrac12\operatorname{tr}(H\Sigma) &= \tfrac S4\,N && \text{A2, } \delta \text{ of mean zero}
\end{aligned}
\tag{3}
$$

Since the curvature $H$ cancels, the rank exponent of the floor is that of $N$, $\alpha = a_N$. On Qwen the measured floor divided by $\tfrac S4 N$ is 0.22 to 0.25 at every rank. So (3) misses the level of the floor by a factor of about 4 but gives its rank dependence, with $a_N = 0.23$ against the fitted $\alpha = 0.18$.

### 3.4 How $N$ grows with rank

Writing $N$ through its alignment, $N = \rho_\xi\sqrt{Q\,\operatorname{tr}C}$, splits $\alpha$ exactly into three exponents:

$$\alpha = a_N = \tfrac12 a_Q + \tfrac12 a_C + a_{\rho_\xi}. \tag{4}$$

- **$a_C$, the noise in $\mathcal T_r$.** If the column space of $B_i$ and the row space of $A_i$ are uniformly random, the expected projector onto the part of $\mathcal T_r$ in layer $i$ commutes with every rotation of rows and columns, so the projector equals $\tfrac{D_i}{d_{{\rm in},i} d_{{\rm out},i}} I$. Random factors therefore give $\operatorname{tr}C \propto D$, and $D \propto r$ when $r \ll d_{{\rm in},i} + d_{{\rm out},i}$. The measured $a_C$ is 1.00 on Qwen over r16–r128. On Llama $\operatorname{tr}C \propto D^{0.78}$, so the trained factors there take up less noise at higher rank than random factors would.
- **$a_Q$, the noise energy of the step.** On Qwen $Q$ is about half of $\mathbb E\|u\|^2$ at every rank, and $a_Q = -0.07$.
- **$a_{\rho_\xi}$, the alignment.** On Qwen $a_{\rho_\xi} = -0.23$, so the response of the PoLoRA step to the minibatch noise departs further from a multiple of the identity as rank grows.

In the isotropic case, (4) would give $\alpha = \tfrac12(a_Q + a_C) = 0.46$ on Qwen. A normalised gradient step $u = c\,g/\|g\|$ is close to this case, since its Jacobian $J = \tfrac{c}{\|g\|}(I - \hat g \hat g^\top)$ with $\hat g = g/\|g\|$ differs from a multiple of the identity in one direction only. The fitted $\alpha = 0.18$ is smaller by about $|a_{\rho_\xi}|$.

### 3.5 How the mean-path excess grows with rank

Matching A6 to the mean-path term of (1) gives $r^\beta \propto E\,j_g^{-\kappa}$, so $\beta = a_E - \kappa\,a_{j_g}$. Writing $j_g$ through its alignment, $j_g = \rho_g\sqrt{M/G}$, gives

$$\beta = a_E - \kappa\,a_{\rho_g} - \tfrac{\kappa}{2}\,(a_M - a_G). \tag{5}$$

A6 places the gradient energy $G$ in the prefactor $E$ and not in the speed, although the mean path lowers the loss by $S\,m = S\,j_g\,G$ per step to first order. An exact example under A2 shows why.

- Let the mean step be parallel to the mean gradient, $\bar u = j_g\,\bar g$. The mean path is then gradient descent at rate $S j_g$. In the eigenbasis of $H$, with curvature $h_k$ and initial excess $e_k$ in direction $k$, its excess after $T$ steps is $\sum_k e_k\, e^{-2 S j_g h_k T}$.
- Suppose a larger rank adds directions with the same distribution of $(h_k, e_k)$. The sum is then $D$ times a function of $S j_g T$, so $E$ and $G$ both grow as $D$ while the speed stays $S j_g$.
- A larger $G$ is therefore more loss to remove, not a faster path. Taking the speed to be $S\,m$ would count the growth of $G$ as a faster path.

The four exponents in (5) stand as follows on Qwen.

- **$a_G$** is 0.87.
- **$a_M$** is −0.08. Like $Q$, the mean energy $M$ is about half of $\mathbb E\|u\|^2$ at every rank.
- **$a_E$** is not measured. The example gives $a_E = a_G$ for random factors.
- **$a_{\rho_g}$** is not measured.

### 3.6 Result

By (4) and (5), $S^*$ is rank-free ($\alpha = \beta$) when

$$\tfrac12 a_Q + \tfrac12 a_C + a_{\rho_\xi} = a_E - \kappa\,a_{\rho_g} - \tfrac{\kappa}{2}\,(a_M - a_G).$$

On Qwen ($\kappa = 1.17$), the isotropic case with $a_E = a_G$ predicts exponents far from the fitted ones:

| | isotropic case | fitted |
|---|---|---|
| $\alpha$ | 0.46 | 0.18 |
| $\beta$ | 1.43 | 0.12 |

- For the floor, the measured $a_{\rho_\xi} = -0.23$ accounts for most of the gap.
- For the mean path, (5) with $a_E = a_G$ and the fitted $\beta$ requires $a_{\rho_g} = 1.1$, so the alignment of the mean step with the mean gradient would grow about tenfold from r16 to r128. Because $\rho_g \le 1$, a tenfold growth requires $\rho_g \le 0.1$ at r16.

## 4. Open

1. Measure $\rho_g$ at r16–r128, to test the prediction $a_{\rho_g} \approx 1.1$. It needs $\langle \bar g, \bar u\rangle$, which the step-response probe accumulates but does not log, and $G$ from the tangent-noise probe.
2. $a_E$ has no measurement independent of $\beta$. With three step sizes per rank and a free $\mathcal L_0(r)$, the fitted $\beta$ is close to degenerate with $\mathcal L_0(r)$.
3. Why the alignment $\rho_\xi$ of the PoLoRA step falls with rank.
4. The factor of about 4 between the predicted and the measured floor.
5. Momentum. A1 treats the step as responding only to the current minibatch gradient, and (3) does not model the momentum buffer. With $\beta_1$ set to 0 in the probe, $N$ is 1.4 times larger, and $M$ falls to about 1% of $\mathbb E\|u\|^2$ with $a_M = -0.44$.
6. The same decomposition for AdamW, and for Llama, where $a_C = 0.78$.

## Sources

Optimizer PoLoRA, data OpenMathInstruct-2, one seed. Figures: `notebooks/sstar_collapse.ipynb`.

| item | runs | analysis |
|---|---|---|
| Figure 1, $S^*$ against rank | Llama fixed learning rate, 9000 steps (`sstar_collapse.load_grid()`); Llama $S$ held constant, 2000 steps (`results/frob_step/`) | parabola in $\ln S$ per rank |
| Figure 2 and the table in §2, fit of (1) | Llama: averaged weights, coefficient 0.99 (`results/frob_ema/`, `results/frob_ema_l40s/`); Qwen: 500-step drain at one tenth of the learning rate (`results/real_river/central_flow_arms.json`) | `scripts/analysis/sstar_powerlaw_fit.py` → `results/real_river/sstar_powerlaw_fit.json` |
| Check of (3) | Qwen step-2000 checkpoints | step-response probe `lora_playground/update_noise.py`, `results/step_response/`; drain fraction from `docs/notes/shared_step_size_central_flow.md` §9.1 |
| $a_N, a_Q, a_M, a_C, a_G, a_{\rho_\xi}$ (Qwen, r16–r128, momentum as checkpointed) | `results/step_response/resp_r*.json`, `results/tangent_noise/r*_hi.json` | `python scripts/analysis/step_response_exponents.py [--momentum off]` |
| Figure 4, $\operatorname{tr}C$ | saved step-2000 adapters | `scripts/analysis/tangent_noise_spectrum.py --noise_only` |

Limits of the measurements:

- One seed, and three step sizes per rank in the fits.
- The Llama split into $F$ and $\bar{\mathcal L}$ depends on the averaging coefficient. With 0.995 the floors are 3% to 19% larger.
- The weight average trails the weights by about 100 steps, and the drain lets the run progress a little. Both enlarge $F$.
- The step-response and tangent-noise probes use different checkpoints and batch sizes, so the rank exponent of $\rho_\xi$ is meaningful but its level is not.
- Exponents on Qwen stop at r128 because its key and value projections are 128 wide.
