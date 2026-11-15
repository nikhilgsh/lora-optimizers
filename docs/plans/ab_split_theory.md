# How should a LoRA optimizer split its step between the two factors? A two-block noisy-quadratic problem

## Motivation

A LoRA adapter on a weight matrix $W_0\in\mathbb R^{d_{\rm out}\times d_{\rm in}}$ is $W = W_0 + BA$ with $A\in\mathbb R^{r\times d_{\rm in}}$ (random init) and $B\in\mathbb R^{d_{\rm out}\times r}$ (zero init). A factor step $(\mathrm dA,\mathrm dB)$ moves the merged weight, to first order, by two pieces,
$$U = \underbrace{B\,\mathrm dA}_{u_A} + \underbrace{\mathrm dB\,A}_{u_B}.$$
The optimizers we study (DiMuon: per-factor diagonal conditioning around a polar map) set the **direction** of each factor step, while the **size** is controlled by a schedule on the merged step norm $S(t)=\operatorname{median}_{\text{pairs}}\|U\|_F$. Tuning one global $S(t)$ leaves exactly one free degree per matrix: the **split**
$$w = \frac{\|u_B\|_F^2}{\|u_A\|_F^2+\|u_B\|_F^2}\in(0,1),$$
the share of the merged step's squared norm carried by $\mathrm dB\,A$. Equivalently, at fixed $S$, choosing $w$ is choosing the ratio of factor learning rates $\eta_B/\eta_A$: for steps spread evenly over the rank, $w/(1-w)\approx(\eta_B\|A\|_F)^2/(\eta_A\|B\|_F)^2$. Unlike $\eta_B/\eta_A$, $w$ is invariant to the rescaling $(A,B)\mapsto(cA,c^{-1}B)$.

We want a **principle** for $w$ — ideally per matrix — that (i) explains which split wins in our runs, (ii) predicts the optimum from measurable quantities, and (iii) says whether and how it relates to known relative-learning-rate rules (LoRA+, per-layer trust ratios, the noisy quadratic model). It is the two-block case of a general question: how should a fixed step budget be allocated across parameter blocks with different curvature and gradient noise?

## Measured facts (Llama-3.2-1B, OpenMathInstruct-2, $r=256$, DiMuon, $S(t)$ decaying linearly to 0 over 4000 steps, one seed)

1. **Final eval loss at matched $S_0$** (σ ≈ 0.0017 is the run-to-run noise of the setting):

   | $S_0$ | 0.0382 | 0.054 | 0.0764 | 0.108 |
   |---|---|---|---|---|
   | balanced, $w=0.5$ | 0.38111 | **0.37887** | 0.37987 | — |
   | DiMuon's own split | 0.38131 | 0.37775 | **0.37675** | 0.37812 |

   Tuned against tuned, DiMuon's split beats balanced by 0.0021 (≈1.2σ). A fixed $w=0.75$ at $S_0=0.0764$ is running (`results/ab_split/fw75_hi.out`).
2. **DiMuon's own split** is set by the factor sizes: it gives $\|\mathrm dA\|_F=\|\mathrm dB\|_F$, so $w\approx\|A\|_F^2/(\|A\|_F^2+\|B\|_F^2)$ (correlation 0.993 over 112 matrices at step 1000). $w$ starts near 1 ($B=0$), falls, and levels off at 0.59–0.71 (larger $S$ → lower), staying above 0.5 because $A$'s random init (‖A₀‖²_F = r/3) never decays.
3. **Branch curvature.** With $G$ the Gauss–Newton matrix of the token cross-entropy and $c(u)=u^\top Gu/\|u\|^2$: for the whole step jointly $c_A/c_B\approx2.55$; per matrix, the equal-curvature-cost share $w^\star_i=c_A/(c_A+c_B)$ has median 0.658, range 0.45–0.91, and varies by module type and depth. DiMuon's $w$ tracks $w^\star$ across module types (correlation of the 7 module means 0.94) but not within a module type (0.01–0.63). Files: `results/ab_split/curvature.json`, `results/ab_split/curv_estimators.json`.
4. **Signal fraction.** The fraction of each piece along the expected gradient, $\omega_A,\omega_B$, is nearly equal for the two pieces in every probe variant (`results/ab_split/w_star.json`, `results/ab_split/probe_noise.json`).
5. **A one-step model fails.** Maximizing first-order decrease minus $\lambda\cdot$(curvature cost) per step, calibrated on the balanced-vs-DiMuon gap, cannot fit the sign flip at $S_0=0.0382$. Greedy one-step objectives are noise-dominated here and are not acceptable as the principle.

## The problem

Build the smallest model that captures the split question and solve it:

- **Two blocks** (the pieces $u_A$, $u_B$, or more generally two parameter groups) in a **noisy quadratic**: each block has curvature $c_k$ (possibly a spectrum), gradient noise of some covariance (state the assumption, e.g. aligned with curvature), and an initial distance to the optimum.
- **Normalized updates.** The per-block step size is set directly (polar/sign-type steps), not proportional to the gradient. Contrast with gradient-proportional SGD; arXiv 2611.16560 (SignSGD functional scaling law; text in `docs/papers/schedloss_2611.16560.txt`) finds effective curvature $H^{1/2}$ for sign-type updates.
- **Shared budget.** One global step size and one decaying schedule $S(t)$, tuned; the only per-block choice is the split $w$ (or $w(t)$).
- **Objective.** Final loss after $T$ steps (long-run), not one-step decrease.

Deliverables:

1. The optimal $w$ (and whether it should vary with $t$) as a function of $(c_A,c_B)$, the noise levels, the signal fractions $\omega_A,\omega_B$, $T$ and the schedule. Mark each link in the derivation as exact, measured, or assumed.
2. Whether the equal-curvature-cost rule $E_Ac_A=E_Bc_B$ (step size along each piece $\propto c^{-1/2}$) is optimal in some regime, and which.
3. Where LoRA+ ($\eta_B=\lambda\eta_A$, $\lambda\gg1$ fixed, from infinite-width feature-learning arguments, arXiv 2402.12354) and the noisy quadratic model of Zhang et al. 2019, "Which Algorithmic Choices Matter at Which Batch Sizes?" (arXiv ID 1907.04164 from memory, verify; per-direction preconditioner $H^{-p}$) sit in this model. A rough mapping of LoRA+ ($\lambda=16$, Adam-like steps) into our $w$ gives $w\approx0.99$.
4. Checks against the facts above, before any claim: does the model order balanced < DiMuon at $S_0\in\{0.054,0.0764\}$ and reproduce the near-tie at $S_0=0.0382$? Does its predicted per-matrix $w$ correlate with the measured $w^\star$ pattern? What does it predict for $w=0.75$? A toy simulation should first reproduce the measured ordering before it is used to compare rules.

Out of scope: the overall schedule shape $S(t)$ (separately established: linear decay in $S$ is as good as any shape tested), and cross-matrix curvature coupling (the joint $c$ is larger than per-matrix values; ignore at first, note if the conclusion depends on it).
