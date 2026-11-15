# How should a LoRA optimizer split its step between the two factors? A two-block noisy-quadratic problem

## Motivation

A LoRA adapter on a weight matrix $W_0\in\mathbb R^{d_{\rm out}\times d_{\rm in}}$ is $W = W_0 + BA$ with $A\in\mathbb R^{r\times d_{\rm in}}$ (random init) and $B\in\mathbb R^{d_{\rm out}\times r}$ (zero init). A factor step $(\mathrm dA,\mathrm dB)$ moves the merged weight, to first order, by two pieces,
$$U = \underbrace{B\,\mathrm dA}_{u_A} + \underbrace{\mathrm dB\,A}_{u_B}.$$
The optimizers we study (DiMuon: per-factor diagonal conditioning around a polar map) set the **direction** of each factor step, while the **size** is controlled by a schedule on the merged step norm $S(t)=\operatorname{median}_{\text{pairs}}\|U\|_F$. Tuning one global $S(t)$ leaves exactly one free degree per matrix: the **split**
$$w = \frac{\|u_B\|_F^2}{\|u_A\|_F^2+\|u_B\|_F^2}\in(0,1),$$
the share of the **sum of branch squared norms** carried by $\mathrm dB\,A$. With $E_k=\|u_k\|_F^2$ and branch cosine $\rho=\langle u_A,u_B\rangle_F/\sqrt{E_AE_B}$, $\|U\|_F^2=(E_A+E_B)\,[1+2\rho\sqrt{w(1-w)}]$, so $w$ is a share of the merged squared norm only when $\rho=0$. Measured $\rho$ is small: median 0.11 (range 0.05–0.22 over matrices) in the DiMuon run, 0.12 in the balanced run (`merged_step` events in `results/ab_split/{pf,bal}_hi.out`). Each matrix's total branch energy is fixed by DiMuon's own step and one global multiplier sets the median merged norm, so the relative scales across matrices are fixed and $w$ is the only per-matrix choice. Equivalently, at fixed $S$, choosing $w$ is choosing the ratio of factor learning rates $\eta_B/\eta_A$: for steps spread evenly over the rank, $w/(1-w)\approx(\eta_B\|A\|_F)^2/(\eta_A\|B\|_F)^2$. Unlike $\eta_B/\eta_A$, $w$ is invariant to the rescaling $(A,B)\mapsto(cA,c^{-1}B)$.

We want a **principle** for $w$ — ideally per matrix — that (i) explains which split wins in our runs, (ii) predicts the optimum from measurable quantities, and (iii) says whether and how it relates to known relative-learning-rate rules (LoRA+, per-layer trust ratios, the noisy quadratic model). It is the two-block case of a general question: how should a fixed step budget be allocated across parameter blocks with different curvature and gradient noise?

## Measured facts (Llama-3.2-1B, OpenMathInstruct-2, $r=256$, DiMuon, $S(t)$ decaying linearly to 0 over 4000 steps, one seed)

1. **Final eval loss at matched $S_0$** (σ ≈ 0.0017 is the run-to-run noise of the setting):

   | $S_0$ | 0.0382 | 0.054 | 0.0764 | 0.108 |
   |---|---|---|---|---|
   | balanced, $w=0.5$ | 0.38111 | **0.37887** | 0.37987 | — |
   | DiMuon's own split | 0.38131 | 0.37775 | **0.37675** | 0.37812 |

   Tuned against tuned, DiMuon's split beats balanced by 0.0021 (≈1.2σ). A fixed $w=0.75$ at $S_0=0.0764$ is running (`results/ab_split/fw75_hi.out`).
2. **DiMuon's own split** is set by the factor sizes: it gives $\|\mathrm dA\|_F=\|\mathrm dB\|_F$, so $w\approx\|A\|_F^2/(\|A\|_F^2+\|B\|_F^2)$ (correlation 0.993 over 112 matrices at step 1000). $w$ starts near 1 ($B=0$), falls, and levels off at 0.59–0.71 (larger $S$ → lower), staying above 0.5 because $A$'s random init (‖A₀‖²_F = r/3) never decays.
3. **Branch curvature.** With $G$ the Gauss–Newton matrix of the token cross-entropy and $c(u)=u^\top Gu/\|u\|^2$: for the whole step jointly $c_A/c_B\approx2.55$; per matrix, the equal-curvature-cost share $w_{\rm eq,i}=c_A/(c_A+c_B)$ has median 0.658, range 0.45–0.91, and varies by module type and depth. ($w_{\rm eq}$ is a hypothesis; $w^\star$ is reserved for a demonstrated optimum. Equalizing $c_AE_A=c_BE_B$ minimizes $\max(c_AE_A,c_BE_B)$, not the total cost, which alone would put all energy in the less-curved branch.) DiMuon's $w$ tracks $w_{\rm eq}$ across module types (correlation of the 7 module means 0.94) but not within a module type (0.01–0.63). Files: `results/ab_split/curvature.json`, `results/ab_split/curv_estimators.json`.
4. **Signal fraction.** The fraction of each piece along the expected gradient, $\omega_A,\omega_B$, is nearly equal for the two pieces in every probe variant (`results/ab_split/w_star.json`, `results/ab_split/probe_noise.json`).
5. **A one-step model fails.** Maximizing first-order decrease minus $\lambda\cdot$(curvature cost) per step, calibrated on the balanced-vs-DiMuon gap, cannot fit the sign flip at $S_0=0.0382$. Greedy one-step objectives are noise-dominated here and are not acceptable as the principle.

## The problem

Start from the explicit two-scalar sign model (all of it **assumed**; results inside it can be exact without describing DiMuon exactly): errors $x_A,x_B$, loss $F=\tfrac12(c_Ax_A^2+c_Bx_B^2)$, gradients $g_{k,t}=c_kx_{k,t}+\sigma_kz_{k,t}$ with independent standard normal $z$, updates $x_{k,t+1}=x_{k,t}-a_{k,t}\operatorname{sign}(g_{k,t})$ with $a_{A,t}=S_t\sqrt{1-w_t}$, $a_{B,t}=S_t\sqrt{w_t}$; minimize $\mathbb E\,F(x_T)$. Solve for constant $w$ first, then a predetermined $w_t$; a $w$ that reacts to the stochastic state is a different problem. The optimum must depend on the initial errors $x_A(0),x_B(0)$ (with curvature spectra, on how that error is spread over directions), not only on curvature and noise; signal fractions are emergent in this model, not free constants. The within-matrix cross term $u_A^\top Gu_B$ and the second-order merged change $\Delta B\,\Delta A$ are neglected first, each as a stated assumption; at $B=0$ the branch $u_A$ vanishes, so the surrogate starts after startup.

Then generalize as needed:

- **Two blocks** (the pieces $u_A$, $u_B$, or more generally two parameter groups) in a **noisy quadratic**: each block has curvature $c_k$ (possibly a spectrum), gradient noise of some covariance (state the assumption, e.g. aligned with curvature), and an initial distance to the optimum.
- **Normalized updates.** The per-block step size is set directly (polar/sign-type steps), not proportional to the gradient. Contrast with gradient-proportional SGD; arXiv 2611.16560 (SignSGD functional scaling law; text in `docs/papers/schedloss_2611.16560.txt`) finds effective curvature $H^{1/2}$ for sign-type updates.
- **Shared budget.** One global step size and one decaying schedule $S(t)$, tuned; the only per-block choice is the split $w$ (or $w(t)$).
- **Objective.** Final loss after $T$ steps (long-run), not one-step decrease.

Deliverables:

1. The optimal $w$ (and whether it should vary with $t$) as a function of $(c_A,c_B)$, the noise levels, the signal fractions $\omega_A,\omega_B$, $T$ and the schedule. Mark each link in the derivation as exact, measured, or assumed.
2. Whether the equal-curvature-cost rule $E_Ac_A=E_Bc_B$ (step size along each piece $\propto c^{-1/2}$) is optimal in some regime, and which.
3. Where LoRA+ ($\eta_B=\lambda\eta_A$, $\lambda\gg1$ fixed, from infinite-width feature-learning arguments, arXiv 2402.12354) and the noisy quadratic model of Zhang et al. 2019, "Which Algorithmic Choices Matter at Which Batch Sizes?" (arXiv 1907.04164; per-direction preconditioner $H^{-p}$) sit in this model. A rough mapping of LoRA+ ($\lambda=16$, Adam-like steps) into our $w$ gives $w\approx0.99$.
4. Checks against the facts above, before any claim. The $S_0=0.0382$ difference (+0.0002) is far below noise, and for two independent runs the σ of a difference is ≈0.0024, so the 0.0021 tuned-vs-tuned gap is under 1σ on its own; the stronger evidence is the paired comparisons (same seed and data order) favoring DiMuon at $S_0=0.054$ and $0.0764$. So: is the model compatible with the near-tie and with the trend at larger $S_0$? Does its predicted per-matrix $w$ correlate with the measured $w^\star$ pattern? What does it predict for $w=0.75$? A toy simulation should first reproduce the measured ordering before it is used to compare rules.

Out of scope: the overall schedule shape $S(t)$ (separately established: linear decay in $S$ is as good as any shape tested), and cross-matrix curvature coupling (the joint $c$ is larger than per-matrix values; ignore at first, note if the conclusion depends on it).
