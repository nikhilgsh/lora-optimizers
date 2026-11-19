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

   The merged rule does not uncover a hidden r-side benefit at batch 16, and the batch-128 interaction is under 1 SE, so in the toy the r-side result is not a schedule-warp artefact. Only the whitened arm's warp falls over training (to 0.77×); without r × r whitening it is flat.
