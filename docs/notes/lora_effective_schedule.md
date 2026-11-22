# The effective schedule of a LoRA magnitude rule

DRAFT.

## 1. Question

A learning-rate schedule $\eta_t$ is meant to set the size of each step. In LoRA the optimizer steps the factors, while the loss sees only the merged weights, so the realized step in the merged weights,
$$U_t = \tfrac{\alpha}{r}\bigl(B_t\,dA_t + dB_t\,A_t\bigr),$$
can follow a different schedule from $\eta_t$. Define the **schedule warp** of a pair as
$$\rho_t = \|U_t\|_F/\eta_t,$$
logged by the trainer as `merged_tangent_over_lr_median` (the median over the 112 adapted matrices, every 100 steps). A rule with constant $\rho_t$ realizes the schedule it is given. The merged Frobenius rule (`--cw_merged_fro`) has $\rho_t = 1$ by construction.

This note asks whether the warp of the standard rules explains why the merged rule removes most of Nyström's batch-128 penalty (`preconditioner_batch_mystery.md`), and what theory model fits better than the noisy quadratic model (NQM).

## 2. Analogy with normalized layers

Defazio (arXiv 2506.02285) explains the end-of-training rise of the gradient norm in LLM training through a symmetry.
- A weight $x$ followed by a normalization layer has $\langle g, x\rangle = 0$, so its effective step size is set by $\|x\|$.
- Under SGD with weight decay $\lambda$, $\|x\|$ relaxes to a steady state with $\|g\|/\|x\| = \sqrt{2\lambda/\gamma_t}$.
- A schedule $\gamma_t$ moves that steady state, and near the end of training the weights cannot track it, so the effective step departs from $\gamma_t$.
- The fix (AdamC) rescales weight decay as $\lambda_t = \lambda\,\gamma_t/\gamma_{\max}$, which makes the steady state independent of the schedule.

LoRA has the analogous symmetry: the loss is invariant to $(A, B) \to (cA, B/c)$, so
$$\langle G_A, A\rangle = \langle G_B, B\rangle = \tfrac{\alpha}{r}\langle G, BA\rangle,$$
with $G$ the gradient in the merged weights. The factor norms are therefore free to drift, and the merged step depends on them. Our runs use no weight decay (`weight_decay 0.0` in every run below), so nothing pins the norms. The merged rule plays the role of AdamC: it sets $\|U_t\|_F$ directly, whatever the factors do.

## 3. What sets $\rho_t$ for each rule

With $s = \alpha/r$ (here $s = 1$):

- **DiMuon.** Each factor step has $\|dA\|_F = \|dB\|_F = \eta k$ with $k = \sqrt r\,(r/32)^{0.175}$. Submultiplicativity gives
$$\rho_t \le s\,k\,\bigl(\sigma_{\max}(A_t) + \sigma_{\max}(B_t)\bigr),$$
  so the warp grows with the factor norms. This is the normalized-layer mechanism.
- **Standard polar rule** (PoLoRA, Nyström). $\sigma_{\max}(dA) = c_A\rho$ and $\sigma_{\max}(dB) = c_B\rho$ with $\rho = \eta/(c_A\sigma_{\max}(B) + c_B\sigma_{\max}(A))$, so $\|U_t\|_2 \le s\,\eta_t$ and
$$\rho_t \le s\,\sqrt{\operatorname{srank}(U_t)}, \qquad \operatorname{srank}(U) = \|U\|_F^2/\|U\|_2^2 .$$
  The factor norms cancel. Writing $\rho_t = u_t\sqrt{\operatorname{srank}(U_t)}$ with $u_t = \|U_t\|_2/\eta_t \le s$, the warp is set by the shape of the step, not its scale. In the CE toy the bound is slack by 2–5× ($u_t$ = 0.17–0.29 for PoLoRA), and $u_t$, not the stable rank, sets the warp's level (`results/lora_teacher_ce/rside_2x2_summary.txt`).
- **Merged rule.** $\rho_t = 1$.

## 4. Measurements (Llama-3.2-1B r256, OpenMathInstruct-2, linear decay, tuned lr)

Drift of the warp, $\rho_{\rm last}/\rho_{\rm step\,100}$ (1 means the realized schedule is the linear decay):

| optimizer | batch 16 | batch 128 |
|---|---|---|
| Nyström | 0.60 | 0.81 |
| PoLoRA | 0.64 | 0.82 |
| DiMuon | 1.95 | 1.54 |

Sources: `logs/{lowrank_linear_llama32_openmath_r256_k256, bsz_lowrank_lin0_k256_llama32_openmath_r256_b128_ext, rebuttal_lin0_polora_llama32_openmath_r256, bsz_kldiag_lin0_llama32_openmath_r256_b128, lin0_dimuon_llama32_openmath_r256, bsz_dimuon_lin0_llama32_openmath_r256_b128}`, field `merged_tangent_over_lr_median`.

- The polar rules decay faster than the schedule they are given and DiMuon decays slower, both in the directions §3 predicts.
- For Nyström the warp is smaller at batch 128 than at batch 16.

Final adapter norm (`param_l2`, all factors):

| run | final $\|\theta\|_2$ |
|---|---|
| Nyström, batch 16, standard | 271 |
| Nyström, batch 128, standard | 238 |
| Nyström, batch 128, merged rule (lr 0.34) | 284 |
| DiMuon, batch 16 | 198 |
| DiMuon, batch 128 | 218 |

At batch 128 the standard Nyström rule grows the factors less than at batch 16, and the merged rule restores the growth. One run per row, so this is an observation, not a mechanism.

## 5. Test: the NQM driven by the measured warp

`scripts/theory/nqm_effective_schedule.py` runs protocol A of `scripts/theory/nqm_protocol.py` (fixed tokens, linear decay, lr tuned per arm and batch; $a = 1.5$, $\beta = 0.15$, $T = 9000$ at batch 16) with the per-step lr multiplied by the measured shape $\rho_t/\rho_0$ of each LLM run. Results in `results/nqm_protocol/effsched.json`.

Change in tuned final loss from the measured shape, relative to a flat warp, for the whitening arm ($p = 0.5$, every optimum interior):

| noise scale $B_0$ | shape | batch 16 | batch 128 |
|---|---|---|---|
| 1024 | Nyström | +0.0029 | +0.0024 |
| 1024 | DiMuon | +0.0007 | +0.0003 |
| 16384 | Nyström | +0.0040 | +0.0021 |
| 16384 | DiMuon | −0.0023 | −0.0027 |

- The falling polar warp costs the whitening arm 0.002–0.004 in final loss, a size comparable to the LLM's gain from the merged rule at batch 128 (at least 0.0025).
- It costs less at batch 128 than at batch 16. **In the NQM the warp is not a batch-specific penalty**, so it predicts that the merged rule helps Nyström at both batch sizes, not mainly at batch 128.
- The weaker arms ($p = 0, 0.25$) at $B_0 = 1024$ have tuned lrs at the stability edge of the grid, so their rows in the json are bounds.

## 6. Predictions and open questions

1. **Merged rule at batch 16.** The NQM reading predicts a gain for Nyström at batch 16 as well, of similar size. Stage 2 (Nyström and DiMuon with the merged rule at batch 16) tests it. If the gain appears only at batch 128, the warp is not the mechanism and the factor-norm dynamics (§4, second table) become the lead.
2. **Toy decomposition** (running). A Nyström arm that fixes only the warp ($\|U_t\|_F = \eta_t$ per pair with the standard rule's A/B split) against the full merged rule separates the warp from the A/B normalization.
3. **A better theory model.** The NQM lacks the factor dynamics that set $\rho_t$. The candidate is a quadratic loss in the merged weights with $W = BA$, the real magnitude rules, and gradient noise aligned with the Gauss–Newton matrix, which is the setting of the CE toy's sweep K. It is the only model so far that reproduces the shrinking of the strong preconditioner's gain with batch (from −10.7% to −2.0%). The next derivation is $\rho_t$ in closed form for that model under each rule and its dependence on batch size.
4. **Gradient-norm monitoring.** Defazio's signature of a warped effective schedule is a rise of the gradient norm near the end of training. The LLM runs log the adapter norm (`param_l2`) but not the gradient norm; the toy decomposition logs both.
5. **Strength of the r-side preconditioner.** Tested in the CE toy (sweep G setting, 3 seeds; `results/lora_teacher_ce/rside_2x2_summary.txt`) as r × r whitening on or off crossed with the standard and merged rules. $w$ is the tuned final loss with whitening minus without, paired over seeds (negative: whitening helps):

   | batch | $w$, standard rule | $w$, merged rule |
   |---|---|---|
   | 16 | −0.00027 ± 0.00005 | +0.00015 ± 0.00004 |
   | 128 | −0.00009 ± 0.00023 | −0.00025 ± 0.00009 |

   The merged rule does not uncover a hidden r-side benefit at batch 16, and the batch-128 interaction is under 1 SE, so in the toy the r-side result is not a schedule-warp artefact. Only the whitened arm's warp falls over training (to 0.77×); without r × r whitening it is flat. Why an r-side conditioner changes a polar step so little is §7.

## 7. The r-side conditioner under a polar step

**Setup.** One LoRA pair with $A \in \mathbb R^{r\times d}$ ($r < d$), $B \in \mathbb R^{D\times r}$ and merged weight $W = sBA$. Let $M \in \mathbb R^{r\times d}$ be $A$'s momentum, of full row rank, with polar decomposition
$$M = PQ, \qquad P = (MM^\top)^{1/2} \succ 0, \qquad Q = \operatorname{polar}(M) = P^{-1}M,\quad QQ^\top = I_r .$$
An r-side conditioner is an invertible $X \in \mathbb R^{r\times r}$: DiMuon's diagonal $L$, or a curvature power $C^{-p}$ with $C = s^2B^\top HB$, $H = \mathbb E[\delta\delta^\top]$ the output-gradient second moment. Both DiMuon ($L\,\operatorname{polar}(LMR)\,R$, `third_party/dimuon.py`) and PoLoRA ($C_B^{-1/2}\,z_A\,Q^{-1/2}$ with $z_A$ the polar step of the whitened momentum, `optim.py` `CurvatureWhitenLoRA`) apply it on both sides of the polar map, as $X\operatorname{polar}(XM)$. The lemma below concerns the inner factor; the outer factor rescales the $r$ units of the step and is not reduced to a rotation. The LLM ablation of DiMuon's r side and the toy's r × r on/off test (§6 item 5) removed both factors.

**Lemma.** $\operatorname{polar}(XM) = \operatorname{polar}(XP)\,Q$.

*Proof.* Write $XP = OS$ with $O \in O(r)$ orthogonal and $S \succ 0$. Then $XM = OSQ$, $(XM)(XM)^\top = OS^2O^\top$, and $\operatorname{polar}(XM) = OS^{-1}O^\top\cdot OSQ = OQ$. $\square$

**Consequences.**
1. A polar step conditioned on the r side is always $OQ$ with $O = \operatorname{polar}(XP) \in O(r)$. Its row space (the $d$-side directions) and its singular values (all 1) are those of the unconditioned step $Q$. The conditioner chooses only the rotation $O$.
2. $O = I$ exactly when $XP$ is symmetric positive definite; for symmetric positive definite $X$, exactly when $X$ commutes with $P$. The overlap with the unconditioned step is
$$\cos\bigl(\operatorname{polar}(XM), Q\bigr) = \operatorname{tr}(O)/r .$$
3. In the merged weights the step $dA = -\eta\,OQ$ moves $W$ by $-\eta s\,BOQ$: column $j$ of $BO$, a combination of $B$'s columns fixed by $O$, carries the step's row $q_j$. The question for the r side is therefore which rotation to apply, not which r-side metric.

**Best rotation.** With $G_A = sB^\top G_W$ the factor gradient, the first-order decrease of the step $-\eta\,OQ$ is
$$\eta\,\langle G_A, OQ\rangle = \eta\,\operatorname{tr}(ON^\top), \qquad N = G_AQ^\top \in \mathbb R^{r\times r},$$
maximized over $O(r)$ by the orthogonal Procrustes solution $O_1 = \operatorname{polar}(N)$, with value $\|N\|_*$ against $\operatorname{tr}(N)$ at $O = I$. If the momentum is the current gradient ($M = G_A$), then $N = P \succ 0$ and $O_1 = I$: the unrotated step is already first-order optimal, and a rotation gains only where momentum and gradient disagree. Under the K-FAC model ($\nabla^2_W \approx \Sigma_x\otimes H$), the second-order term is
$$\tfrac{\eta^2}{2}\operatorname{tr}\bigl(O^\top C O K\bigr), \qquad K = Q\Sigma_xQ^\top,$$
which depends on $O$ only when $C$ and $K$ do not commute. By von Neumann's trace inequality its minimum over $O(r)$ is $\sum_i \lambda_i^{\downarrow}(C)\,\lambda_i^{\uparrow}(K)$, reached by pairing the high-curvature directions of $C$ with the low-input-energy directions of $K$.

**Related work.** ARO (Gong et al., arXiv 2602.09006, §3.2) selects a rotation by the same Procrustes argument, but uses it to change the coordinates in which a base optimizer acts, and notes (Remark 5) that this has no effect when the base map is rotation-equivariant, as the polar map is. The rotation here acts after the polar map, inside LoRA's $r$-dimensional gauge. Pion (Shi et al., arXiv 2605.12492) rotates the weight matrix itself, preserving its singular values.

**Measurements** (Llama-3.2-1B r256; `results/rside_conditioning/summary.txt`, medians over 112 matrices; $\mathrm{spread}$ = standard deviation of $\ln$ eigenvalues; $U\Sigma V^\top$ the SVD of $BA$; $R = U^\top HU$):

| | DiMuon, batch 16 | DiMuon, merged rule, batch 128 | Nyström, batch 16 |
|---|---|---|---|
| spread of $C$ in the balanced gauge / of $\Sigma$ / of $R$ | 0.89 / 0.35 / 0.74 | 0.80 / 0.36 / 0.65 | 0.58 / 0.34 / 0.53 |
| $\cos$ at $p = 1/4$ / $1/2$ | 0.997 / 0.988 | 0.998 / 0.993 | 0.998 / 0.989 |

The r-side curvature is far from isotropic (most of its spread is in $R$, not $\Sigma$), yet the conditioned polar step stays within $\cos \ge 0.988$ of the unconditioned one; the lowest values are in the key and value projections (0.93–0.95 at $p = 1/2$). The identity $\cos = \operatorname{tr}(O)/r$ holds to $6\times10^{-13}$. Across matrices the relative commutator $\|XP - PX\|_F/\|XP\|_F$ ranks $1 - \cos$ almost perfectly (Spearman 0.96–0.998), with medians 0.14–0.22 at $p = 1/4$ and 0.26–0.43 at $p = 1/2$; DiMuon's own diagonal conditioner has 0.03–0.10 and $\cos \ge 0.9993$. The commutators are moderate, and the polar map reduces them to $1-\cos \approx 0.002$–$0.012$, while $C$ and $MM^\top$ share eigenvectors only weakly (mean best overlap of $P$'s top-8 eigenvectors with $C$'s, 0.25–0.51, against about 0.21 for a random basis). The best-rotation gains could not be measured: on 16 held-out contexts the gradient is nearly orthogonal to $Q$ (median $\cos(N, I)$ between −0.006 and −0.003, and $\langle G_A, Q\rangle < 0$ for 66–86% of matrices), so the reference decrease at $O = I$ is about zero (`results/rside_conditioning/summary.txt`, follow-up section).

## 8. Where the adapter grows relative to curvature

**Question.** Does an optimizer grow $W = sBA$ along directions of high or low curvature, and does its conditioner decide which? Let $W = U\Sigma V^\top$ and let $h_i$ be the exact Gauss–Newton curvature of the token-mean loss along $u_iv_i^\top$. Write $\rho = \operatorname{Spearman}(\sigma_i, h_i)$ over the $r$ directions of one matrix; $\rho > 0$ means $W$ is largest along steep directions. All LLM numbers are medians over 112 matrices of Llama-3.2-1B r256 (`results/sigma_curvature/summary.txt`, built by `scripts/diag/sigma_curvature.py`).

| checkpoint | $\rho$, Gauss–Newton | $\rho$, K-FAC | $\bar h$, top 10% of $\sigma$ / bottom 10% |
|---|---|---|---|
| DiMuon, batch 16, step 1000 | +0.71 | +0.71 | 1.9 |
| DiMuon, merged rule, batch 128, step 375 | +0.89 | +0.89 | 2.6 |
| Nyström, batch 16, step 9000 | −0.93 | −0.93 | 0.24 |

These checkpoints place $W$ at opposite ends of the curvature spectrum, and K-FAC reproduces the Gauss–Newton ranking (Spearman 0.94–0.97 between the two over directions). The Nyström checkpoint differs from the DiMuon ones in more than the optimizer; the trajectory below shows that Nyström alone does not produce $\rho < 0$. This resembles the river-valley picture of AMUSE (arXiv 2605.22432), in which the update is spread evenly across curvature early and concentrated along flat directions late. It also matches the r-side result of §6: r × r whitening leads early and the identity late.

**Accuracy of the d-side conditioners.** Along d-side probe directions $v$ (eigenvectors of the dense K-FAC factor $S$), each conditioner's prediction $v^\top Mv$ is compared with the exact Gauss–Newton curvature (Nyström checkpoint, layers 3 and 11; the DiMuon checkpoint gives the same pattern). The correlation is between log curvatures; the slope is that of $\log h$ on $\log v^\top Mv$, which is 1 when the conditioner sees the right range and above 1 when it compresses it:

| $M$ | input side: corr / slope | output side: corr / slope |
|---|---|---|
| dense K-FAC $S$ | 0.999 / 1.04 | 0.994 / 0.77 |
| Nyström's applied metric $D^{1/2}(I+U(K-I)U^\top)D^{1/2}$ | 0.94 / 1.43 | 0.97 / 1.29 |
| diagonal of $S$ | 0.93 / 2.74 | 0.95 / 1.74 |
| DiMuon's momentum-energy diagonal | 0.92 / 2.04 | 0.95 / 1.92 |

All three approximations rank directions about equally well. They differ in range: the diagonals compress the curvature spread by a factor of two to three in the exponent, Nyström's metric by about 1.4. The exception is the input side of the key and value projections, where both DiMuon's diagonal and Nyström's metric track the curvature poorly (corr 0.15–0.55) while the plain diagonal of $S$ does not (0.93).

**Direct fit of the d-side metric to its target.** Under `--precond one-sided` the estimator whitens by $C_B = C_A = I_r$, so the d-side factor it tracks is the second moment of the factor gradient $G$ at fixed parameters,
$$T_A = \tfrac1r\,\mathbb E[G_A^\top G_A] \in \mathbb R^{d_{\rm in}\times d_{\rm in}}, \qquad T_B = \tfrac1r\,\mathbb E[G_BG_B^\top] \in \mathbb R^{d_{\rm out}\times d_{\rm out}}.$$
Each metric $M$ is scored by the Gaussian divergence at its best scale, $\mathrm{KL}(\tilde T\,\|\,M) = \min_c \mathrm{KL}(\mathcal N(0,\tilde T)\,\|\,\mathcal N(0,cM))$, where $\tilde T = T/\lambda_{\max} + \delta I$ is damped as the optimizer damps.
- Run: checkpoints of the batch-128 Nyström run with the WSD schedule at lr 0.20.
- Matrices: all seven projections of layers 3 and 11.
- Truth: $T$ is estimated from fresh microbatch gradients as the second moment of the full-batch gradient.
- Metrics: Nyström's applied $\hat Q = D^{1/2}(I + U(K-I)U^\top)D^{1/2}$; the exact diagonal $\operatorname{diag}\tilde T$; an oracle that adds to $\operatorname{diag}\tilde T$ its 256 largest-KL eigen-corrections in diagonally whitened coordinates.

Medians over the 14 matrices of a side, in nats:

| step | side | $\mathrm{KL}(\tilde T\|\operatorname{diag}\tilde T)$ | $\mathrm{KL}(\tilde T\|\hat Q)$ | $\mathrm{KL}(\tilde T\|\text{oracle})$ | $\mathrm{KL}(\hat Q)/\mathrm{KL}(\operatorname{diag})$ |
|---|---|---|---|---|---|
| 281 | input | 991 | 496 | 244 | 0.50 |
| 281 | output | 517 | 345 | 189 | 0.76 |
| 1125 | input | 930 | 324 | 241 | 0.35 |
| 1125 | output | 466 | 205 | 178 | 0.49 |

- Nyström's diagonal $D$ coincides with $\operatorname{diag}\tilde T$, so its whole gain over the diagonal comes from the low-rank part. That part improves through training and by the last step closes 88% as much of the diagonal's divergence as the oracle on the input side.
- The estimate's own noise, the KL between estimates from disjoint halves of the data, has a median below 4% of $\mathrm{KL}(\tilde T\|\operatorname{diag}\tilde T)$ on the input sides. The widest output sides (gate, up) remain noise-limited, so their scores are lower bounds.

Because the step applies $M^{-1/2}$ rather than $M$, two step-level measures check the ranking:
- the spread (standard deviation) of $\log\operatorname{eig}(\tilde T^{1/4}M^{-1/2}\tilde T^{1/4})$, which vanishes when $M \propto \tilde T$;
- $1-\cos$ between the steps $\bar G_AM^{-1/2}$ and $\bar G_A\tilde T^{-1/2}$ from the mean gradient $\bar G$.

| side, last step (medians) | spread: $\hat Q$ / diag / oracle | $1-\cos$: $\hat Q$ / diag / oracle |
|---|---|---|
| input | 0.41 / 0.53 / 0.34 | 0.065 / 0.33 / 0.052 |
| output | 0.32 / 0.43 / 0.27 | 0.070 / 0.17 / 0.032 |

Both measures order the metrics as KL does in nearly every pairwise comparison, and $\hat Q$ beats the diagonal on 98% of matrices by both KL and step cosine.

**Key and value inputs: target, not estimator.** On the k and v input sides Nyström's divergence ratio matches the query's, so the sketch tracks $T_A$ there, and what differs is $T_A$ itself.

Per token $G_A = \sum_t e_tx_t^\top$ with $e_t = \partial\ell/\partial(Ax_t)$, so $T_A$ is an input covariance reweighted by $w_t = \|e_t\|^2$, plus cross-token terms. With $S_x = \mathbb E[xx^\top]$ and $S_w = \mathbb E[w\,xx^\top]$, nearly all of $\mathrm{KL}(S_x\|T_A)$ already appears in $\mathrm{KL}(S_x\|S_w)$, so the reweighting, not the cross-token terms, separates the two.

At the last step (layer 3 / layer 11; effective rank is $\exp$ of the spectral entropy):

| module | $\mathrm{KL}(S_x\|T_A)$ | $\mathrm{KL}(T_A\|S_x)$ | eff. rank $S_x$ | eff. rank $T_A$ |
|---|---|---|---|---|
| q | 587 / 482 | 59 / 88 | 72 / 134 | 70 / 165 |
| k | 621 / 441 | 355 / 231 | 72 / 134 | 73 / 225 |
| v | 664 / 475 | 1099 / 913 | 72 / 134 | 6 / 20 |
| o | 58 / 75 | 45 / 65 | 150 / 251 | 94 / 257 |

- For q, and likewise gate, up and down, the divergence runs one way: $T_A$ is $S_x$ with some directions suppressed.
- For k and especially v it runs both ways, and the value input's $T_A$ collapses onto a handful of directions.
- The earlier poor k/v tracking of Gauss–Newton curvature is therefore a property of the gradient second moment the estimator targets, not an estimation error (`scripts/diag/dside_kl_fit.py`, `scripts/diag/dside_step_err.py`; `results/dside_kl_fit/summary.txt`, `step_err_summary.txt`).

**Would an $S_x$ metric on k/v pick higher-SNR directions?** Let $\mathrm{SNR}_j$ be the batch signal-to-noise ratio of the gradient along direction $e_j$, estimated as in `scripts/diag/rside_snr.py`. The recipe's step $\Delta = \operatorname{msign}(\bar G_AW)W$ with $W = M^{-1/2}$ places on $e_j$ the energy share $s_j = \|\Delta e_j\|^2/\|\Delta\|^2$, and its SNR-weighted energy is
$$E_{\rm snr}(M) = \sum_j s_j\,\mathrm{SNR}_j.$$
The ratio $E_{\rm snr}(S_x)/E_{\rm snr}(T_A)$, averaged over both layers and the last two checkpoints, in two bases ($e_j$ from $S_x$, and from the $T_A$ of a held-out half of the data):

| module | basis $S_x$ | basis $T_A$ (held out) |
|---|---|---|
| q | 0.96 | 1.04 |
| k | 0.99 | 1.15 |
| v | 0.76 | 0.94 |
| o | 0.95 | 0.99 |

The $S_x$ metric moves the value step toward lower-SNR directions in both bases. On the key input it gains in only one basis, and it loses to Nyström's applied metric in both (ratio 0.66–0.80), so the idea is dropped (`scripts/diag/dside_snr.py`, `results/dside_kl_fit/snr_summary.txt`).

**Cross-module output metrics.** The test stacks the output-side factor gradients of q, k, v ($d = 3072$) and of gate, up ($d = 16384$) in one layer. Its truth $T = \mathbb E[gg^\top]/r$ is the stacked analogue of $T_B$. The cross-module information is $I = \mathrm{KL}(\tilde T\|\mathrm{blockdiag}\,\tilde T)$, i.e. how far the exact separate truths fall short. It doubles when the microbatch count halves (qkv 2.5 → 5.5 nats, gate/up 90 → 180 at step 1125), which is pure $1/M$ estimation noise. With that bias removed, $2I(M) - I(M/2)$ is within 2 nats of zero for qkv at steps 562 and 1125 and for gate/up at step 1125 (12–15 at step 562), against $\mathrm{KL}(\tilde T\|\mathrm{diag})$ of 900–3450.

- The per-channel gate–up correlation is $|\rho_i| \le 0.004$ at the 90th percentile.
- Cross blocks kept inside each GQA group change nothing.
- A fused diagonal + rank-768 oracle on qkv beats three separate rank-256 oracles: 217 / 144 nats against 320 / 236 at layers 3 / 11. There is no cross information to fit, so this gain can only come from moving rank between modules.

**Attention heads.** On the q and k output sides a head-block-diagonal truth (64 numbers per row) closes 0.90–0.99 of the diagonal's KL. The diagonal + rank-256 oracle closes 0.68–0.96, and Nyström 0.40–0.57. The v output side is coupled across heads (head-block 0.58 / 0.78, rank-256 0.93), and the o input side strongly so (head-block 0.49 / 0.41, rank-256 0.77 / 0.71). See `scripts/diag/cross_block_fit.py` and `results/cross_block_fit/summary.txt`.

**Cross-layer metrics.** The same test across adjacent layers $(L, L+1) = (3,4), (11,12)$ stacks the 2048-dim residual-space sides q_A, gate_A (read the residual) and o_B, down_B (write it), each member block scaled to its own $\lambda_{\max}$ before damping. The cross information of every pair is again pure $1/M$ noise: $I$ doubles at $M/2$, and $2I(M) - I(M/2)$ is −2.0 to +3.5 nats against a joint $\mathrm{KL}(\tilde T\|\mathrm{diag})$ of 775–1940 at steps 562 and 1125, for the same module in adjacent layers and for writer → reader pairs alike. A joint Kronecker metric $\Sigma\otimes I_r$ on the current factors therefore has nothing to fit. That metric contracts the rank index of two different LoRA pairs, whose rank coordinates have no shared meaning. A rotation-invariant measure, the unbiased linear CKA of the per-microbatch $\mathrm{vec}(g)$, does find dependence: 0.35–0.62 between o_B or down_B of adjacent layers, 0.1–0.26 writer → reader, 0.05–0.15 between input sides, against a null of $0.000 \pm 0.003$. The gradients co-vary across layers, but only in a form that a rank-aligned cross term could reach.

- Reusing layer $L$'s exact truth as layer $L+1$'s metric loses to $L+1$'s own diagonal at layers 3 → 4 (closed −0.16 to +0.01, debiased). At 11 → 12 it closes 0.11–0.38, below the recipe's own Nyström metric (0.52–0.71 at step 1125, 0.40–0.67 at 562) and far below an independent-data estimate of the layer's own truth (0.85–0.98). The same split by depth appeared for borrowed low-rank bases in another run (`results/share_lowrank/k256_const_step9000.log`: −0.01 to 0.11 at layers 0/1, 0.21–0.38 at 7/8).
- One residual-space metric cannot serve both a writer and the next reader: either side's truth as the other's metric is worse than the target's diagonal (closed −0.05 to −0.73 at both steps). Keeping the target's diagonal and borrowing only the source's correlation gains at most 0.07.

See `scripts/diag/cross_layer_fit.py` and `results/cross_layer_fit/summary.txt`.

**Structure of the cross-layer coupling.** Write each member gradient as a token sum $g = \sum_t u_t v_t^\top$, with $u_t$ the residual-side vector ($\delta_t = \partial L/\partial(\text{module output})$ for o_B, down_B; the normed residual $x_t$ for q_A, gate_A) and $v_t$ the rank-side vector. At step 1125 the writers' $\delta_t$ is moderately shared between adjacent layers: the median per-token cosine is 0.54–0.68 against a null of 0.00. The rank coupling is a rotation $g_{L+1} \approx g_L R$. The orthogonal Procrustes $R$, fit on half the microbatches, reaches a held-out correlation of 0.17–0.22, while $R = I$ and a null-fit $R$ give 0. The rotation predicted from the shared $\delta$, $\mathrm{polar}(\sum_t \langle\delta^L_t, \delta^{L+1}_t\rangle z^L_t z^{L+1\top}_t)$, overlaps it at 0.89–0.94 and gives the same correlation. The rotation recovers little. Its squared correlation is 0.03–0.05 against a CKA of 0.34–0.61. After rotating, the Kronecker cross share is 0.03–0.07, below the 0.1 threshold. The readers and writer → reader pairs stay at ${\sim}0$. The $\Sigma\otimes I_r$ block sees only $|\mathrm{tr}\,C|/(\sqrt r\|C\|_F) \le 0.007$ of the rank cross moment $C = \mathbb E[g_L^\top g_{L+1}]$. After alignment, the cross block is close to $C\otimes S$ with $S$ the layer's own residual-side moment (Frobenius cosine 0.70–0.93).
- Stacking does not change the step. $\mathrm{msign}([g_L \mid g_{L+1}])$ and $[\mathrm{msign}\,g_L \mid \mathrm{msign}\,g_{L+1}]$ agree at cosine 0.94–0.97, the same as for gradients of two unrelated batches.
- TEON's alignment criterion (left = residual side) holds only for the readers. There $|\langle u_1^L, u_1^{L+1}\rangle| = 0.78$–0.90 equals its unrelated-batch null, a static direction that CKA centers out. The rank side is at chance.
- Within a layer, vec($g_B$) co-varies too (CKA gate|up 0.48–0.50, q|k 0.24–0.31). For gate|up no rank rotation captures it ($|\mathrm{tr}\,C|/(\sqrt r\|C\|_F) = 0.003$, Procrustes correlation $\le 0.006$).

See `scripts/diag/cross_layer_structure.py` and `results/cross_layer_structure/summary.txt`.

**Two-layer likelihood.** The held-out Gaussian log-likelihood of per-microbatch gradients sizes the cross-layer coupling directly, without a rotation. For the writers o_B and down_B at layer pairs (3,4) and (11,12), the $d\times 2r$ stack $H_i = [G_{L,i} \mid G_{L+1,i}]$ is modeled as matrix normal, $\mathrm{vec}\,H \sim \mathcal N(0, \tilde Q\otimes P)$. Each model is fit by flip-flop MLE (`nlalib.matnormal`) on one microbatch parity and scored on the other ($M = 768$ per data block, two blocks). Gains are in nats per microbatch at step 1125:
- A full rank-side $\tilde Q$ with cross block $C$ beats $\mathrm{blockdiag}(Q_L, Q_{L+1})$ under the same shared $P$ by 6.4k–9.4k. That is 3.2–4.4% of the within-layer d-side structure gain ($Q\otimes P$ against $Q\otimes\mathrm{diag}\,P$, summed over the two layers, 185k–213k). The $i\leftrightarrow i+32$ null gives −76 to −82, and the two blocks agree within 1%. Step 562 gives 3.4–4.9%.
- One $P$ shared by both layers costs 30k–45k, so the joint $C\otimes S$ model loses to independent per-layer Kronecker models by 21k–38k.
- Whitening each layer by its own d-side factor first leaves $C$ at 3.5–5.2%. The factor is either the fit half's one-sided $P$ or the checkpoint's Nyström metric.
- Stacking vertically with aligned ranks, the $2d\times 2d$ d-side cross block scores −5.3k to −5.9k, no better than its null (−5.1k to −5.6k).
- Dividing each microbatch gradient by its Frobenius norm changes neither the linear CKA (0.34–0.62 before and after) nor $C$'s share (3.2–4.3%). This holds per layer, or with one scale shared by the two layers.
- Adjacent writers' per-direction energies $\|v^\top G_i\|^2$ co-vary across microbatches with median correlation 0.57–0.76. This holds in every direction family: top eigenvectors of the pooled d-side moment, random, and static mean. The layer 8 away gives 0.35–0.55. Most of this is a per-microbatch loudness shared across depth. After normalization, random directions fall to 0.13–0.28 and the far layer to ${\sim}0$. The top eigen-directions keep 0.34–0.55, and for o_B the first static-mean direction keeps 0.69–0.86.

With $Q = I$, the held-out log-likelihood gap between two d-side metrics equals $r$ times their best-scale KL gap to the test half's second moment. It reproduces `dside_kl_fit`'s Nyström-against-diagonal gap to within 0.98–1.00.

See `scripts/diag/two_layer_likelihood.py` and `results/two_layer_likelihood/summary.txt`.

**TEON joint msign along the static residual direction.** The readers' shared top residual-side singular vector $s$ is static: it overlaps the normalized activation mean at 0.82–0.95 for q, k and gate. TEON's rank-one lemma predicts that a joint msign over the layer stack, which keeps the residual side as the common dimension, pushes $s$ once in total. Per-layer msign pushes it once per layer. Let $r_E = \sum_L\|W^{\rm joint}_L s\|^2 / \sum_L\|W_L s\|^2$ and $f_s = \|W_L s\|^2/\|W_L\|_F^2$, where $W$ is the step direction before the magnitude rule.
- On raw B128 gradients the readers hit TEON's bound, $r_E = 0.51$–0.55 for $K = 2$. Here $s$ carries 13–57% of the gradient energy. The unrelated-depth pair (3, 11) also reaches 0.53–0.71, so the effect does not depend on adjacency.
- Exact msign caps $f_s$ at $1/r = 0.0039$. After the recipe's d-side metric (diag + Nyström, as the one-sided step whitens and un-whitens), the readers' $f_s$ is $10^{-5}$–$10^{-4}$, below a random direction's $5\times10^{-4}$, and their $r_E$ is 0.74–1.23. The writers reach $r_E = 0.72$–0.82 at adjacent pairs, against 0.88–0.95 at the far pair, with $f_s = 3$–$7\times10^{-4}$.
- Under the per-pair Frobenius rule the joint and per-layer steps agree at cosine 0.96–0.98, for adjacent and far pairs alike.
The metric already suppresses $s$, so TEON's mechanism has almost nothing left to act on (steps 562 and 1125, 12 B128 draws).

See `scripts/diag/teon_static.py` and `results/teon_static/summary.txt`.

**Effective preconditioning power.** For each side, let $\lambda_j, v_j$ be the eigenpairs of the dense K-FAC factor, $g_j = \|Gv_j\|^2$ the gradient energy and $d_j = \|\Delta v_j\|^2$ the energy of one realized optimizer step. Fitting
$$g_j \propto \lambda_j^{\gamma}, \qquad d_j/g_j \propto \lambda_j^{-2p}$$
gives the gradient's tilt $\gamma$ and the step's effective power $p$; the step's own tilt is $s = \gamma - 2p$.

| checkpoint | $\gamma$ (input / output) | $p$ | $s$ | sign $s$ = sign $\rho$ |
|---|---|---|---|---|
| DiMuon, batch 16 | 1.02 / 0.61 | 0.27 / 0.13 | +0.50 / +0.23 | 90% |
| DiMuon, merged rule, batch 128 | 1.01 / 0.58 | 0.24 / 0.13 | +0.55 / +0.20 | 100% |
| Nyström, batch 16 | 1.02 / 0.59 | 0.53 / 0.33 | −0.04 / −0.10 | 78% |

The gradient's tilt is the same in all three runs; Nyström divides by curvature about twice as strongly, enough to turn the step's tilt from steep to slightly flat. Each fit uses one probe step per checkpoint, at the run's base lr.

**Persistence in the toy.** The CE toy does not reproduce the opposite signs: $\rho < 0$ for every arm. To see why, take a fixed basis $v_j$ (the K-FAC eigenvectors of one side), the summed step energy $E_j = \sum_t\|\Delta_tv_j\|^2$, the net displacement $N_j = \|\sum_t\Delta_tv_j\|^2$, and the persistence $\pi_j = N_j/(nE_j)$, which is 1 when every step along $v_j$ has the same sign and about $1/n$ for a random walk. On a log scale the slopes against $\lambda_j$ satisfy $s_N = s_E + s_\pi$. On the input side of the first matrix (batch 128):

| arm | $s_E$ | $s_\pi$ | $s_N$ | $\rho$ |
|---|---|---|---|---|
| DiMuon, merged rule | +0.62 | −1.22 | −0.60 | −0.46 |
| Nyström, merged rule | +0.40 | −0.97 | −0.57 | −0.77 |
| Nyström, identity r side | +0.41 | −0.97 | −0.57 | −0.76 |

Steps along steep directions cancel ($s_\pi \approx -1$) in every arm, so the net displacement favours flat directions even though step energy favours steep ones. sign $s_N$ matches sign $\rho$ in 10 of 12 input-side cases, against 2 of 12 for sign $s_E$ (batches 128 and 16; `results/sigma_curvature/toy_summary.txt`, part 5). In the toy the cancellation, not the conditioner, sets the sign. **LLM trajectory.** The batch-128 Nyström run with the merged rule, identity r side and WSD schedule (lr 0.20) kept checkpoints and step accumulators on four matrices (`results/sigma_curvature/wsd_trajectory_summary.txt`):

| step | $\rho$ (median) | fraction $\rho > 0$ | $p$ (input / output) | $s_\pi$ (median of 8 sides) | $s_N$ |
|---|---|---|---|---|---|
| 112 | +0.86 | 0.96 | 0.29 / 0.19 | −0.08 | +0.13 |
| 562 | +0.72 | 0.86 | 0.41 / 0.25 | −0.11 | −0.02 |
| 1125 | +0.63 | 0.74 | 0.43 / 0.26 | −0.11 | −0.04 |

- $\rho$ starts positive and falls steadily, with $p$ rising, but stays positive; the other two lrs follow the same path. The batch-16 checkpoint's −0.93 therefore depends on its configuration, not on Nyström alone.
- Steps along steep directions cancel in the LLM too ($s_\pi < 0$ in every module, side, window and lr), but ten times more weakly than in the toy, and sign $s_N$ matches sign $\rho$ only at chance (4 of 8).

**Dominant and bulk components (AMUSE, arXiv 2605.22432).** Let $r_{\rm dom}(v) = \|P_k v\|/\|v\|$, with $P_k$ the projection onto the top-$k$ Gauss–Newton eigenvectors over all LoRA factors (Lanczos, 16 contexts). The values below are for $k = 10$ (`results/amuse_rdom/summary.txt`):

| vector | $r_{\rm dom}$ |
|---|---|
| gradient | 0.16–0.33 |
| momentum | 0.11–0.32 |
| realized step | 0.0002–0.008 |

- The polar step removes the dominant component by one to three orders of magnitude in every run.
- From the same state, a whitened r side lowers $r_{\rm dom}$ of the step to 0.5–0.7 times that of the identity r side.
- The dominant part of the step carries a small share of its squared norm (about $10^{-6}$ at $k=100$ late in training), but not a small share of its curvature. Let $f_{\rm dom}(k)$ be the share of $\Delta^\top G\Delta$ in the top $k$ eigendirections (`results/amuse_rdom/summary.txt`, tables 6–9):

  | state | step $f_{\rm dom}(100)$, identity / whitened | gradient $f_{\rm dom}(100)$ | $\Delta^\top G\Delta/\|\Delta\|^2$, identity / whitened |
  |---|---|---|---|
  | WSD run, step 112 | 0.47 / 0.45 | 0.88 | 2.6e-3 / 1.8e-3 |
  | WSD run, step 562 | 0.072 / 0.062 | 0.76 | 2.7e-4 / 1.7e-4 |
  | whitened run, step 394 | 0.086 / 0.068 | 0.86 | 6.2e-4 / 2.2e-4 |

  The polar map moves the step's curvature out of the top directions: from 76–88% for the gradient to 6–9% for the step after the first few hundred steps. Early in training, about half of the step's curvature is still there. Half of $\operatorname{tr}G$ sits in the top 500–2000 eigendirections, and 90% in the top 13k–21k. Whitening lowers the dominant share by only 10–20% relative to identity, and lowers the step's overall curvature per unit norm 1.6–2.8×. If that does anything, it should favour whitening, the opposite of the measured r-side ordering, so this channel does not explain identity's advantage.
- Dominant components oscillate between consecutive steps only early in training (consecutive cosine −0.85 at step 112, about 0 by step 281).

**Does persistence explain where whitening helps?** The hypothesis: whitening pays when it moves step energy into persistent directions and costs when it moves energy into directions whose steps cancel. To test it, three arms were replayed for 32 steps from the same recipe checkpoint (steps 281 and 562 of the batch-128 WSD lr-0.20 run). The arms were the recipe, the recipe with a whitened r side (`product`), and the recipe with a diagonal d side ($K=1$). All three saw the same batches, and the low-rank refresh was frozen. The bases are fixed at the start: on the r side, the eigenvectors of $C_B$ and $C_A$ (112 matrices); on the d side, those of Nyström's $\hat Q$ and $\hat P$ (layers 3 and 11). With $\pi_j$ as above, pooled over aligned windows of $n$ steps, the cross-fitted persistence-weighted energy is $P_x = \sum_j\pi_j\bar e_j/\sum_j\bar e_j$, where $\bar e_j$ is the arm's own step energy and $\pi_j$ is pooled over both arms. With an arm's own $\pi$, $P_x$ reduces to the basis-free $\sum N/(n\sum E)$. Medians over matrices, with 95% bootstrap intervals over matrices:

| state | r side: $P_x$ identity / whitened | r side: own | d side: $P_x$ Nyström / diagonal | d side: own |
|---|---|---|---|---|
| step 281, $n = 32$ | 1.000 / 0.995 (A / B) | 0.988 / 0.986 | 1.030 [1.023, 1.045] / 1.015 [1.008, 1.023] | 1.09 / 1.05 |
| step 562, $n = 32$ | 1.000 / 0.996 | 0.990 / 0.987 | 1.041 [1.031, 1.056] / 1.011 [1.008, 1.027] | 1.12 / 1.07 |

- **r side.** The prediction (identity / whitened > 1) fails. Whitening moves step energy into the lowest quarter of $C$, 0.25 → 0.43, but $\pi_j$ is flat across $C$ on the input side (Spearman with $c_j$ ≈ 0) and slightly higher at low $c$ on the output side (−0.24). The whitened trajectory is therefore as persistent as the identity one or slightly more, and over 32 steps its training loss is also slightly lower.
- **d side.** The prediction holds, but the effect is small. $\pi_j$ rises toward low $\hat Q$ eigenvalues (Spearman −0.4 to −0.5), and Nyström puts more energy there than the diagonal (0.43 against 0.30 on the input side), which raises $P_x$ by 1–4%. Most of Nyström's 5–12% gain in its own persistence is a rise of $\pi_j$ within directions, not a change of allocation.
- Persistence over 8–32 steps therefore does not explain the r-side ordering. The replay branches from an identity-r-side state, and at step 562 the lr fell only 5% over the window (`scripts/diag/persistence_replay.py`, `scripts/diag/persistence_principle.py`, `results/persistence_principle/summary.txt`).

**Structure of the wide MLP d-side factors.** On the 8192-wide sides the checkpoint's Nyström metric leaves the most KL to the one-sided truth $T$ (step 1125, layers 3 and 11; `results/dside_kl_fit/summary.txt`). The SwiGLU algebra is exact per token: up's output gradient is $\delta u = \varphi\odot(W_d^\top\delta)$, with $\varphi = \mathrm{SiLU}(\text{gate preactivation})$, $\delta$ the gradient at the down-projection output, and $W_d$ including its LoRA delta (0.21–0.25 of $\|W\|$). This suggests $T_{\rm up_B}\approx(W_d^\top S_\delta W_d)\odot\mathbb E[\varphi\varphi^\top]$ with $S_\delta = \mathbb E[\|z\|^2\delta\delta^\top]$. Scored held-out (statistics and diagonal from disjoint rows; `scripts/diag/mlp_wide_structure.py`, `results/mlp_wide_structure/summary.txt`), KL relative to Nyström:

| model (extra stored numbers per side) | up_B L3 | up_B L11 | down_A L3 | down_A L11 |
|---|---|---|---|---|
| diag + rank-1024 oracle | 0.70 | 0.70 | 0.49 | 0.52 |
| diagonal gate only, $D_\Phi^{1/2}KD_\Phi^{1/2}$ (4.2M) | 1.01 | 1.29 | 1.97 | 2.18 |
| full Hadamard $K\odot\mathbb E[\varphi\varphi^\top]$ (71M) | 0.38 | 0.74 | 1.22 | 1.33 |
| rank-1 $\mathbb E[\varphi\varphi^\top]$, $S_\delta$ from the stored down_B metric (16k) | 0.47 | 0.91 | — | — |
| token-exact per-token moment (67M) | 0.19 | 0.26 | 0.16 | 0.14 |

- On up_B the gain comes from the off-diagonal gate correlations $\mathbb E[\varphi_i\varphi_j]$, not from the per-channel gate scale, which cancels against the truth's diagonal. A rank-1 $\Phi$ keeps most of it, and it meets the 2× bar at layer 3 only.
- On down_A, gate and up read the same input, so the product form fails. The per-token moment $\mathbb E[\|e\|^2hh^\top]$ is close to $T$, but it has no compact form here.
- The generic route needs rank ≈ 2048 on up_B: its diagonal-whitened spectrum is a broad power law (slope ≈ −0.6 to −0.7, $k_{50}\approx 270$).
- Over all 16 layers the up_B gain is a mid-depth effect: the Hadamard model with $\Phi$ from a Gaussian pre-activation kernel reaches 0.41–0.59 × Nyström at layers 2–9 but 0.97–1.66 × at layers 12–15, and 0.66 × summed over layers. The polar-step error follows the KL ordering (layers 2–10: 1 − cos 0.13–0.21 against Nyström's 0.24–0.34). A joint Gaussian kernel for down_A, which models the shared input, only matches Nyström. Decomposing the error rung by rung (`results/mlp_wide_structure/summary.txt`, tables L, GL, U, G): dropping cross-token terms and flattening the per-token weight cost nothing, while the independence factorization costs 2× at layer 3 rising to 12× at layer 15. Magnitudes of $W_d^\top\delta$ and $\varphi$ are nearly uncorrelated (|corr| ≤ 0.2), so the coupling is directional. The best uniform rule (kernel-$\Phi$ Hadamard base + rank-256 correction) is 0.56 × Nyström summed over layers but 1.18 × at layer 15. On gate_B, measured with 5.5× more microbatches, Nyström is within 3× of the noise floor and every SwiGLU model loses (1.3–1.7×).

**Head-block base under the Nyström part (`--head_block_base on`).** On the q/k/v output sides and the o input side, the diagonal base $D$ of $\hat P = D^{1/2}(I + U(K-I)U^\top)D^{1/2}$ is replaced by $\tilde H = \mathrm{blockdiag}_h(H_b/x_{\max} + \delta I)$, the EMA of the $64 \times 64$ head blocks of the same one-sided statistic, and the rank-$k$ part is estimated in $\tilde H$-whitened coordinates. Two 319-step branches from the batch-128 WSD lr-0.20 recipe's step-281 checkpoint (flag on and off, the parent's own batches, refreshes at 400 and 600) were scored at step 600 against the truth $T$ from 1536 microbatches. The realized metric applied at step 601 has 2.7–3.0× less $\mathrm{KL}(\tilde T\|M)$ than realized Nyström on q_B and 5.7–6.4× less on k_B, at layers 3 and 11 and against either branch's truth. On v_B the reduction is 1.2–1.7× and on o_A 1.03–1.07×. The polar-step error $1-\cos$ falls from 0.24–0.30 to 0.10–0.14 (q_B) and from 0.17–0.24 to 0.04–0.06 (k_B). The realized metric still sits 3–5× above the bare head-block oracle on q_B, and the cause is not measured. On the same batches, the branch with the flag on has eval loss 0.0006, 0.0009 and 0.0011 below the off branch at steps 375, 500 and 600 (one seed). Step time at batch 128 is unchanged (`results/head_block_base/summary.txt`, `scripts/diag/head_block_score.py`).

## 9. Which schedule wins: progress-limited against noise-limited

The functional scaling law for sign-like updates (arXiv 2611.16560, Thm 3.1) writes the loss of a schedule as a progress term, which decays with the intrinsic time $t = \sqrt B\sum\eta$, plus a noise term injected at rate $\eta/\sqrt B$. When the progress term dominates at the end of training, holding the peak lr (WSD) wins. When the noise term dominates, a longer decay wins (`results/schedule_fsl/theory_phase_summary.txt`, which also gives the phase diagram).

As a proxy, take the loss drop during the decay phase divided by the hold-phase slope scaled to the run length, from WSD50 runs at each tuned lr. A lower ratio means more progress-limited:

| | batch 16 | batch 128 |
|---|---|---|
| DiMuon | 0.88 | 0.87 |
| Nyström, merged rule, identity r side | 0.59 | 0.43 |

The schedule preferences follow the proxy:
- DiMuon prefers linear decay at batch 16. At batch 128, a 25% hold and linear decay tie within 1σ, and WSD50 is worse than both.
- Nyström ties at batch 16, with or without 8× fewer steps. At batch 128 it prefers a hold, and WSD50 is the best of the hold fractions tested (`preconditioner_batch_mystery.md` §6, hold-fraction table).

The theory's prediction that a batch change at fixed tokens costs nothing fails here: Nyström's best final rises by 0.0017 from batch 16 to 128.

An FSL fit to the batch-128 curves gets the whitened arm's decay-shape ranking (linear < cosine < quadratic) right. It misses WSD50's late-decay gain for the identity arm, recovering only about a third of it (`results/schedule_fsl/mfro_nystrom_summary.txt`).
