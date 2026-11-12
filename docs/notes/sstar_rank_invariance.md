# Rank dependence of the best merged step size

## 1. Question

- $r$: the LoRA rank.
- $S$: the size of one training step, the Frobenius norm of the change $B\,dA + dB\,A$ of a merged weight matrix, median over the adapted matrices.
- $\mathcal L(S, r)$: the eval loss after a fixed number of steps $T$ at step size $S$. $S^*(r)$: the step size that minimises it.

The best step size $S^*$ barely depends on rank: from r16 to r256 it changes by at most about 15% (Figure 1). Why?

## 2. Power-law model

Noisy gradients make the weights fluctuate around a smoother trajectory, the **mean path**. Let $\bar{\mathcal L}(S, r)$ be the eval loss on the mean path, and

$$F(S, r) = \mathcal L(S, r) - \bar{\mathcal L}(S, r)$$

the **floor**, the loss that the fluctuation costs. A larger step travels further along the mean path, which lowers $\bar{\mathcal L}$, and fluctuates more, which raises $F$. Model both as power laws:

$$\bar{\mathcal L}(S, r) = \mathcal L_0(r) + c_{\rm m}\, r^{\beta} S^{-\kappa}, \qquad F(S, r) = c_F\, r^{\alpha} S^{\nu}, \tag{1}$$

with $\kappa, \nu > 0$ and an offset $\mathcal L_0(r)$ independent of $S$. Setting $\partial\mathcal L/\partial S = 0$:

$$S^*(r) = \Bigl(\frac{\kappa\, c_{\rm m}}{\nu\, c_F}\Bigr)^{1/(\kappa+\nu)} r^{(\beta-\alpha)/(\kappa+\nu)}. \tag{2}$$

- $S^*$ is independent of rank exactly when the floor and the mean-path excess grow with rank at the same rate, $\alpha = \beta$.
- $\kappa$ and $\nu$ only set how far a mismatch $\beta - \alpha$ moves $S^*$.

Measured (Figure 2):

| | $\alpha$ | $\beta$ | $\kappa$ | $\nu$ | $(\beta-\alpha)/(\kappa+\nu)$ |
|---|---|---|---|---|---|
| Llama-3.2-1B, r16–r256 | 0.12 | 0.07 | 2.06 | 0.86 | −0.016 |
| Qwen2.5-0.5B, r16–r128 | 0.18 | 0.12 | 1.17 | 0.98 | −0.032 |

On Llama the per-rank $\kappa$ ranges from 1.3 to 2.6. The question becomes: why $\alpha \approx \beta$?

## 3. A central-flow account of $\alpha$ and $\beta$

### 3.1 Definitions

- $i = 1, \dots, L$ indexes the adapted weight matrices. $w$: all of them stacked into one vector.
- $\mathcal T_r$: the subspace of changes of $w$ that rank-$r$ factors can make, $\{B_i X_i + Y_i A_i\}_i$. Its dimension is $D = \sum_i D_i$, $D_i = r\,(d_{{\rm in},i} + d_{{\rm out},i} - r)$ for $r \le \min(d_{{\rm in},i}, d_{{\rm out},i})$. All vectors below live in $\mathcal T_r$.
- $u_t = -\Delta w_t / S$: the step, normalised so that its median per-matrix Frobenius norm is 1.
- $g_t = \bar g(w_t) + \xi_t$: the minibatch gradient (projected onto $\mathcal T_r$), its expectation $\bar g$, and the noise $\xi_t$ with covariance $C$.
- $H$: the Hessian of the expected loss.
- $J = \partial u_t/\partial g_t$: how the step responds to the fresh gradient, with the optimizer state held fixed.
- $\bar u = \mathbb E[u_t]$ and $\delta u_t = u_t - \bar u = J\xi_t$: the mean step and its fluctuation.
- $\bar w_t$: the mean path, $\bar w_{t+1} = \bar w_t - S\,\bar u(\bar w_t)$. $\delta_t = w_t - \bar w_t$, with stationary covariance $\Sigma$.

The step and the gradient each split into a noise part and a mean part. Four energies and two cross terms describe them:

| | gradient | step | cross term (gradient · step) |
|---|---|---|---|
| noise | $\operatorname{tr}C = \mathbb E\|\xi\|^2$ | $Q = \mathbb E\|\delta u\|^2$ | $N = \mathbb E\langle \xi, \delta u\rangle = \operatorname{tr}(JC)$ |
| mean | $G = \|\bar g\|^2$ | $M = \|\bar u\|^2$ | $m = \langle \bar g, \bar u\rangle$ |

- The normalisation fixes the step's total energy: $\mathbb E\|u\|^2 = M + Q$.
- Two alignments, both in $[0, 1]$ by Cauchy–Schwarz:
$$\rho_\xi = \frac{N}{\sqrt{Q\,\operatorname{tr}C}}, \qquad \rho_g = \frac{m}{\sqrt{M\,G}}.$$
  $\rho_\xi = 1$ iff $J$ is a multiple of the identity on the support of $C$. $\rho_g = 1$ iff the mean step is parallel to the mean gradient.
- $j_g = m/G$: the gain of the mean step along the mean gradient.
- Rank exponents: $a_X$ is defined by $X \propto r^{a_X}$ at fixed $S$, for every quantity $X$ above.

### 3.2 Assumptions

- (A1) Linear response: $u_t = \bar u(\bar w_t) + J\,(g_t - \bar g(\bar w_t))$, with $J$ fixed over the window.
- (A2) Quadratic loss around the mean path: $\bar g(\bar w + \delta) = \bar g(\bar w) + H\delta$.
- (A3) Small step: $S\,\|JH\| \ll 1$.
- (A4) $J$ symmetric and invertible. True for a diagonal preconditioner and for a polar step, whose Jacobian is a Hessian of the nuclear norm.
- (A5) $\xi_t$ independent of $\delta_t$ and of earlier noise.
- (A6) Rank changes the mean path only through its speed $S\,j_g$ and the amount of loss it has to remove, $E(r)$:
$$\bar{\mathcal L}(S, r) - \mathcal L_0(r) = E(r)\,\bigl(S\,j_g(r)\,T\bigr)^{-\kappa}.$$

### 3.3 The floor: $\alpha = a_N$

Subtracting the mean path from the iterate and taking covariances:

$$
\begin{aligned}
\delta_{t+1} &= \delta_t - S J\,(H\delta_t + \xi_t) && \text{A1, A2}\\
\Sigma &= (I - SJH)\,\Sigma\,(I - SJH)^\top + S^2 J C J && \text{A5, stationarity}\\
JH\Sigma + \Sigma HJ &= S\,JCJ && \text{drop the } S^2 \text{ term (A3), } J^\top = J \text{ (A4)}\\
2\operatorname{tr}(H\Sigma) &= S\operatorname{tr}(JC) && \text{multiply by } J^{-1} \text{ on the left, take the trace}
\end{aligned}
$$

The floor is the average excess loss of the iterate over the mean path. To second order (A2), with $\delta$ of mean zero,

$$F = \tfrac12\operatorname{tr}(H\Sigma) = \frac S4\,N. \tag{3}$$

The curvature cancels. The floor's rank exponent is that of $N$: $\alpha = a_N$.

Check (Qwen): the measured floor divided by $\tfrac S4 N$ is 0.22 to 0.25 at every rank, so (3) gives the rank dependence of the floor ($a_N = 0.23$, against $\alpha = 0.18$), though not its level.

### 3.4 How $N$ grows with rank

By the definition of $\rho_\xi$, exactly,

$$N = \rho_\xi\sqrt{Q\,\operatorname{tr}C} \quad\Longrightarrow\quad \alpha = a_N = \tfrac12 a_Q + \tfrac12 a_C + a_{\rho_\xi}. \tag{4}$$

The three terms:

- **$a_C$, the noise in $\mathcal T_r$.** If the column space of $B_i$ and the row space of $A_i$ are uniformly random, the expected projector onto layer $i$'s part of $\mathcal T_r$ is $\tfrac{D_i}{d_{{\rm in},i} d_{{\rm out},i}} I$ (it commutes with every rotation of rows and columns). So random factors give $\operatorname{tr}C \propto D$, and $D \propto r$ when $r \ll d_{{\rm in},i} + d_{{\rm out},i}$. Measured: $a_C = 1.00$ on Qwen (r16–r128); on Llama $\operatorname{tr}C \propto D^{0.78}$, so the trained factors there take up less noise at higher rank than random ones.
- **$a_Q$, the step's noise energy.** The normalisation fixes $M + Q$; it does not say how the step splits it. Measured on Qwen: $Q$ is about half the step's energy at every rank, $a_Q = -0.07$.
- **$a_{\rho_\xi}$, the alignment.** Measured on Qwen: $a_{\rho_\xi} = -0.23$. PoLoRA's step responds to the fresh noise less and less like a multiple of the identity as rank grows.

Isotropic case. If $J$ were a multiple of the identity ($\rho_\xi = 1$ at every rank), (4) would give $\alpha = \tfrac12(a_Q + a_C) = 0.46$ on Qwen. A normalised gradient step $u = c\,g/\|g\|$ is close to this case: $J = \tfrac{c}{\|g\|}(I - \hat g \hat g^\top)$. The measured $\alpha = 0.18$ is smaller because of $a_{\rho_\xi}$.

### 3.5 How the mean-path excess grows with rank

By A6, $\beta = a_E - \kappa\,a_{j_g}$. By the definition of $\rho_g$, exactly, $j_g = \rho_g\sqrt{M/G}$, so

$$\beta = a_E - \kappa\,a_{\rho_g} - \tfrac{\kappa}{2}\,(a_M - a_G). \tag{5}$$

Why A6 separates speed $j_g$ from amount $E$. The mean path lowers the loss by $S\,m = S\,j_g\,G$ per step to first order, and $m$ grows with rank for two reasons that act differently:

- *Example (exact under A2).* Let the mean step be parallel to the mean gradient, $\bar u = j_g\,\bar g$. The mean path is then gradient descent at rate $S j_g$, and in the eigenbasis of $H$ (curvatures $h_k$, initial excess $e_k$ per direction) its excess after $T$ steps is $\sum_k e_k\, e^{-2 S j_g h_k T}$.
- If a larger rank adds directions with the same distribution of $(h_k, e_k)$, the sum is $D$ times a function of $S j_g T$: the amount $E$ and the gradient energy $G$ both grow as $D$, and the speed is $S j_g$.
- So growth of $G$ with rank is more loss to remove, not a faster path. Writing the speed as $S\,m$ would count it as a faster path.

The terms of (5):

- **$a_G$.** Measured on Qwen: $a_G = 0.87$.
- **$a_M$.** Measured on Qwen: $a_M = -0.08$; like $Q$, $M$ is about half the step's energy at every rank.
- **$a_E$.** Not measured. The example gives $a_E = a_G$ for random factors.
- **$a_{\rho_g}$.** Not measured.

### 3.6 Result

From (4) and (5), $S^*$ is rank-free ($\alpha = \beta$) when

$$\tfrac12 a_Q + \tfrac12 a_C + a_{\rho_\xi} = a_E - \kappa\,a_{\rho_g} - \tfrac{\kappa}{2}\,(a_M - a_G).$$

On Qwen ($\kappa = 1.17$), with the measured terms:

| | isotropic ($\rho_\xi = \rho_g = 1$ at every rank, $a_E = a_G$) | measured |
|---|---|---|
| $\alpha$ | 0.46 | 0.18 (fit), 0.23 ($a_N$) |
| $\beta$ | 1.43 | 0.12 |

- Neither exponent matches the isotropic case. The floor's departure is measured: $a_{\rho_\xi} = -0.23$.
- For the mean path, (5) with $a_E = a_G$ and the measured $\beta = 0.12$ predicts $a_{\rho_g} = 1.1$: the mean step's alignment with the mean gradient grows about tenfold from r16 to r128. Since $\rho_g \le 1$, this needs $\rho_g \le 0.1$ at r16.

## 4. Open

1. Measure $\rho_g$ at r16–r128, to test the prediction $a_{\rho_g} \approx 1.1$. It needs $\langle \bar g, \bar u\rangle$, which the step-response probe accumulates but does not log, and $G$ from the tangent-noise probe.
2. $a_E$ has no measurement independent of $\beta$. With three step sizes per rank and a free $\mathcal L_0(r)$, the fitted $\beta$ is close to degenerate with $\mathcal L_0(r)$.
3. Why PoLoRA's $\rho_\xi$ falls with rank.
4. The factor of about 4 between the predicted and the measured floor.
5. Momentum. A1 treats the step as responding only to the fresh gradient. With $\beta_1$ set to 0 in the probe, $N$ is 1.4× larger and $M$ is about 1% of the step's energy instead of half, with $a_M = -0.44$. The floor derivation does not model the momentum buffer.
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

Limits of the measurements: one seed; three step sizes per rank in the fits; the Llama split depends on the averaging coefficient (floors 3% to 19% larger with 0.995); the average trails the weights by about 100 steps and the drain lets the run progress a little, both of which enlarge $F$. The step-response and tangent-noise probes use different checkpoints and batch sizes, so only the rank exponents of $\rho_\xi$ are meaningful, not its level. Exponents on Qwen stop at r128 because its key and value projections are 128 wide.
