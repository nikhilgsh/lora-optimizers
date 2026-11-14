# Shared optimal step size $\bar S^*$ across LoRA rank

Data as of 2026-11-08. Unless a section says otherwise, the setting is Llama-3.2-1B on OpenMathInstruct-2 (`packed_v1.1`), seed 0, 9000 steps, and every number is single-seed.
Commands that regenerate each table are listed under Reproduce.
What is and is not established about why $\bar S^*$ is shared across rank is in `docs/notes/sstar_rank_invariance.md`; its data record is `docs/notes/shared_step_size_central_flow.md`. The rank independence is measured, not derived.

## Definitions

**Step size.**
- $U = B_0\,\mathrm dA + \mathrm dB\,A_0$ is the first-order merged update of one optimizer step for one LoRA pair, with $A \in \mathbb R^{r\times d_{in}}$, $B \in \mathbb R^{d_{out}\times r}$ and raw factors ($\alpha/r = 1$).
- $S(t) = \operatorname{median}_\ell \|U_\ell\|_F$ is the median over the 112 LoRA pairs. It has two sources, which agree to 3% at PoLoRA r16 $\eta^*$ (0.0287 vs 0.0297):
  - event `merged_step` (`train.py`), measured from parameter deltas for any optimizer;
  - for the constant-lr PoLoRA grid, $\eta$ times the field `product_tangent_over_lr_median` of event `optim_step` (`optim.py`).
- $\bar S$ is the mean of $S(t)$ over the run, and $g = \bar S/\eta$ is the step's Frobenius norm per unit learning rate.
- $\bar S^*$ is the $\bar S$ that minimizes the final eval loss, read off a quadratic in $\log\bar S$ through the 3 runs around the minimum. The constant-lr PoLoRA value instead comes from `sstar_collapse.fit_shared_sstar`, a joint fit with a shared $\log S^*$ and a per-rank loss offset and curvature. $\eta^*$ is the learning rate at $\bar S^*$.
- $\|U\|_2$ is the spectral norm and $\mathrm{srank} = \|U\|_F^2/\|U\|_2^2$. Both are medians over pairs from event `merged_spectrum`.

**Loss along the step.** With $f(t) = \ell(\theta + tU) - \ell(\theta) \approx a t + b t^2$ and $\Delta\ell(t) = f(t)$:
- $a = 4\Delta\ell(\tfrac12) - \Delta\ell(1)$ and $b = 2(\Delta\ell(1) - 2\Delta\ell(\tfrac12))$, from event `loss_delta` (`--loss_delta_probe_fp32`, 32 fixed held-out sequences, every 100 steps, every 50 in `e5_modsplit_*`, steps $\ge 1000$);
- $t^* = -\bar a/(2\bar b)$ is the line-search minimum along the step, in units of the step;
- $\kappa_u = 2\bar b/\bar S^2$ is the curvature along the step per unit $S^2$.

**Update noise** (`lora_playground/update_noise.py`). One checkpoint is reloaded 16 times and takes one step on fresh microbatches each time.
- $N$ is the between-draw RMS scatter of $U$ per pair, and $\mathrm{signal} = \|\mathbb E\,U\|_F$, bias-corrected. The reported ratio is the median of $N/\mathrm{signal}$.
- $f = N/S$ is the noise fraction of the step.

**Activation-weighted size** (`lora_playground/activation_step.py`, 57,688 held-out tokens $x$).
- $\mathrm{act} = \sqrt{\mathbb E_x\|Ux\|^2}$.
- $\mathrm{align} = \mathrm{act}^2/(\|U\|_F^2\,\mathbb E\|x\|^2/d_{in})$, which is 1 when $U$ ignores the input covariance $\Sigma_x$.

**Drained quantities.** Draining a run means resuming it at its learning rate $\times 0.1$ until the eval loss stops falling quickly (250–500 steps).
- $F$, the noise floor, is the eval loss released by draining.
- $q = F/\bar S^2$ is the floor per unit $S^2$.
- $c = \mathbb E\|U_{\text{noise}}\|_F^2/(4F\eta)$, with the noise energy summed over the 112 pairs from the update-noise probe at the drained checkpoint.
- $D = BA(T) - BA(\text{drained})$ is the floor displacement of one run.
- $P = BA(\eta_b)_{\text{drained}} - BA(\eta_a)_{\text{drained}}$ is the progress displacement between runs at adjacent learning rates $\eta_a < \eta_b$.
- $\beta = -\mathrm dL_{\text{drained}}/\mathrm d\log\bar S$ is the progress per unit $\log \bar S$.
- $n_{\text{eff}}(X) = (\|X\|_*/\|X\|_F)^2$ is the per-layer effective number of directions of a displacement $X$.

## 1. Observations

### 1.1 $\bar S^*$ by rank, optimizer and schedule

$\bar S^*$ is shared across rank within an (optimizer, schedule) pair.

| optimizer | schedule | rank: $\bar S^*$ | best final loss per rank |
|---|---|---|---|
| PoLoRA (`kl-diag-polar-lora`) | constant | r16 0.0296, r32 0.0281, r64 0.0294, r128 0.0290, r256 0.0300 (joint fit 0.0294) | 0.4152, 0.3993, 0.3852, 0.3743, 0.3643 |
| PoLoRA | cosine | r16 0.054, r256 0.051 | 0.4062, 0.3496 |
| PoLoRA, quarter batch (`grad_accum 1`) | constant | r16 0.0177, r256 0.0176 | 0.4533, 0.4148 |
| Dimuon (`dimuon-lora`) | constant | r64 0.0145, r128 0.0130 | 0.3971, 0.3833 |
| Dimuon | cosine | r16 0.039, r256 0.031 | 0.4039, 0.3498 |
| AdamW | constant | r16 0.0138, r256 0.0116 | 0.4213, 0.3816 |
| AdamW | cosine | r256 0.032 | 0.3549 |

- $\bar S^*$ differs between optimizers and between schedules, so matching $\bar S$ transfers a learning rate only within one optimizer and one schedule.
- $\bar S$ does not determine the loss across schedules. At r256, PoLoRA constant $\eta^*$ ($\bar S = 0.027$) reaches 0.3643, while cosine at $\eta = 0.03$ ($\bar S = 0.031$) reaches 0.3529.
- Fit caveats:
  - the Dimuon constant grids have 3 points each;
  - Dimuon r16 cosine has a flat minimum, and its grid spacing is about $2\times$ in $\bar S$;
  - AdamW cosine diverged at $\eta = 5.5\times10^{-4}$, which is not one of the 3 fit points.

### 1.2 Frobenius and spectral norm of the step

The shared quantity is $\|U\|_F$, not $\|U\|_2$. Values are taken at steps $\ge 1000$ from the fp32 probe runs (`logs/e3_fp32probe_*`).

| run | $\eta$ | $\bar S = \|U\|_F$ | $\|U\|_2$ | srank | final loss |
|---|---|---|---|---|---|
| PoLoRA full r16 ($\eta^*$) | 1.76e-2 | 0.0297 | 0.0070 | 17.8 | 0.4150 |
| PoLoRA full r256 ($\eta^*$) | 1.16e-2 | 0.0282 | 0.0024 | 121 | 0.3640 |
| PoLoRA quarter r16 ($\eta^*$) | 1e-2 | 0.0174 | 0.0042 | 17.4 | 0.4533 |
| PoLoRA quarter r256 ($\eta^*$) | 5.5e-3 | 0.0167 | 0.0015 | 125 | 0.4148 |
| quarter r16, $\tfrac12\eta^*$ / $2\eta^*$ | 5e-3 / 2e-2 | 0.0088 / 0.0337 | 0.0022 / 0.0080 | 15.9 / 18.3 | 0.4575 / 0.4572 |
| quarter r256, $\tfrac12\eta^*$ / $2\eta^*$ | 2.75e-3 / 1.1e-2 | 0.0103 / 0.0266 | 0.0010 / 0.0023 | 127 / 119 | 0.4188 / 0.4185 |

- At $\eta^*$, $\|U\|_F$ matches within $1.05\times$ across ranks, while $\|U\|_2$ differs $2.9\times$.
- srank depends on rank and not on $\eta$. Changing $\eta$ scales the step per direction without changing how many directions the step uses.

### 1.3 Base model

$\bar S^*$ is set by the base model, not by the rank. The runs are PoLoRA on Qwen2.5-0.5B and OpenMathInstruct-2 at 2000 steps, on the pretrained checkpoint and on the same architecture at random init (`--random_init_base`).
- Learning rates: five per base at r16 ($2\times$ spacing pretrained, $4\times$ random-init), seven at r256 (the same five plus two past the edge).
- Qwen2.5-0.5B's k and v projections are 128 wide, below r256. The r256 ladders run on commit 39700c3, which restricts PoLoRA's whitener to the factor's range on pairs with $r > \min(d_{in}, d_{out})$ and is inert otherwise, so the r16 rows (earlier code) are comparable. Earlier r256 runs on this model are not valid.

| base, step 2000 | $\eta^*_{16}$ / $\eta^*_{256}$ | $\bar S^*_{16}$ / $\bar S^*_{256}$ | ratio | $\bar S^*$ 16–84% range under loss jitter ($\sigma = 0.0017$), r16 / r256 | best loss r16 / r256 | $t^*$ at $\eta^*$, r16 / r256 |
|---|---|---|---|---|---|---|
| pretrained | 0.006 / 0.003 | 0.0101 / 0.0080 | 0.79 | 0.0083–0.0127 / 0.0063–0.0097 | 0.3771 / 0.3701 | 0.62 / 0.34 |
| random init | 0.064 / 0.256 | 0.192 / 0.193 | 1.00 | 0.191–0.193 / 0.193–0.194 (the $\sigma$ anchor is for losses near 0.4) | 2.813 / 1.924 | 0.52 / 0.56 |

- $\bar S^*$ is shared across rank on both bases while $\eta^*$ moves in opposite directions (down $2\times$ pretrained, up $4\times$ random-init).
- Between the two bases $\bar S^*$ differs about $20\times$. Llama-3.2-1B at the same horizon sits at 0.0363 / 0.0371 (§1.4).
- Pretrained caveat: each ladder's three fitted losses span under $1.5\sigma$, so the jitter range is wide and the rank ratio is loosely pinned.
- Random-init caveat: the r16 grid is $4\times$ in $\eta$ and its two best losses differ by 0.014, and the r256 minimum is peaked. Both runs are far from converged at this horizon.

### 1.4 Attention-only and MLP-only adapters

Each subset of adapted modules shares $\bar S^*$ across rank when trained alone. The runs are PoLoRA at 2000 steps, five learning rates at $2\times$ spacing per rank (six at MLP-only r256), fp32 probe every 50 steps. Attention-only adapts q, k, v, o (64 pairs) and MLP-only adapts gate, up, down (48 pairs). The full-model row is the constant-lr grid of §1.1 read at step 2000, where its $\bar S^*$ is 0.0363 / 0.0371 (r16 / r256) against 0.0296 / 0.0300 at 9000.

| adapted set, step 2000 | $\eta^*_{16}$ / $\eta^*_{256}$ | ratio | $\bar S^*_{16}$ / $\bar S^*_{256}$ | ratio | $g$ at $\eta^*$, r16 / r256 |
|---|---|---|---|---|---|
| all 112 pairs | 0.017 / 0.010 | 0.59 | 0.0363 / 0.0371 | 1.02 | 1.72 / 3.35 |
| attention only | 0.0176 / 0.0232 | 1.32 | 0.0395 / 0.0468 | 1.18 | 1.64 / 2.15 |
| MLP only | 0.0352 / 0.0232 | 0.66 | 0.0645 / 0.0657 | 1.02 | 1.60 / 2.95 |

- Each subset alone shares $\bar S^*$ across rank (to 18% and 2%), at $1.1$–$1.3\times$ (attention) and $1.8\times$ (MLP) the full model's value at the same horizon. The full model's $\eta^*$ is at or below either subset's at both ranks (r256: 0.010 against 0.0232 for both).
- The per-pair step is local. At a matched learning rate the subset's $\bar S$ equals the full model's median over the same pairs (r16 at 0.0176: attention 0.0288 vs 0.0298, MLP 0.0299 vs 0.0309; r256 at 0.0116: 0.0312 vs 0.0315 and 0.0420 vs 0.0408). Splitting the adapted set moves $\eta^*$, not $g$.
- The attention pairs inside the full model at the joint $\eta^*$ do not share $\bar S$ across rank (predicted ratio 0.74 from their in-model $\bar S$), while attention alone does (1.18). The difference is the learning rate the full model picks. For MLP the in-model prediction 1.0 / 0.65 ($\bar S^*$ ratio / $\eta^*$ ratio) matches the measured 1.02 / 0.66.
- Attention-only r16 caveat: 0.0352 ties 0.0176 at $\Delta\ell = 10^{-4}$, which would make the $\eta^*$ ratio 0.66.
- $t^*$ over steps 1000–2000 (window means, 90% bootstrap CI over 21 probes): MLP-only 0.52–0.96 at both ranks and attention-only r256 0.56–0.89, every CI containing $\tfrac12$. Attention-only r16 is 0.20–0.48, consistent with its drift at $z = 1.4$–2.7 (§3.1).

## 2. Decomposition into progress and noise floor

### 2.1 Ansatz

Near the optimum, with $x = \log S$ and a per-rank offset $L_{0,r}$,

$$L(S) = L_{0,r} - \beta_r\,x + q_r S^2, \qquad S^* = \sqrt{\beta_r/(2q_r)}, \qquad \frac{\mathrm d^2L}{\mathrm dx^2}\Big|_{S^*} = 2\beta_r . \tag{1}$$

Here $\beta_r$ is taken from the swap test (§2.2, the lead of a high run per $\log(S_1/S^*)$) and $q_r = F/S^2$ from the floor test (§2.3). No number from the final-loss grid enters.

| run | $\beta$ | $q$ | $S^*$ predicted | $\bar S^*$ measured | $\mathrm d^2L/\mathrm dx^2$ predicted / fit |
|---|---|---|---|---|---|
| PoLoRA r16 | 0.0114 | 7.4 | 0.028 | 0.0296 | 0.023 / 0.017 |
| PoLoRA r256 | 0.0130 | 10.2 | 0.025 | 0.0300 | 0.026 / 0.027 |
| AdamW r256 | 0.0148 | 72 | 0.0101 | 0.0116 | — |

- $S^*$ is rank-free iff $\beta_r/q_r$ is. From r16 to r256, $\beta$ rises $1.14\times$ and $q$ rises $1.38\times$.
- With the stationary floor $F = cN^2/(4\eta)$ and $N = fS$, $q = cf^2/(4\eta)$. If $cf^2$ is rank-free ($c$ is in §2.3, and $N/\mathrm{signal}$ is in §3.3), then $q_{256}/q_{16} = \eta^*_{16}/\eta^*_{256} = 1.52$, against 1.38 measured.
- The same identity predicts the batch-size shift. With $f^2 \propto 1/(\text{batch size})$ at fixed state, $S^*_{1/4}/S^*_1 = \sqrt{N^2_1/N^2_{1/4}}$ = 0.51 (r16) and 0.61 (r256) from the same-checkpoint noise probes (§3.3), against the measured 0.59 at both ranks.
- Written in terms of $g$: $\eta^* = 2\beta/(cf^2g^2)$ and $S^* = 2\beta/(cf^2g)$, with $g^* = 1.68$ at r16 and 2.55 at r256. A rank-free $S^*$ therefore requires $\beta_r \propto g_r$.
- Caveat on the assumption $F \propto S^2$: the finite differences $\Delta F$ of §2.2 give exponents 1.1–1.4 (r16) and 2.0 (r256). With exponent 1.3 the r16 prediction moves to 0.038.

### 2.2 Swap test

The swap test splits the loss offset of an off-optimum run into a noise-floor part that disappears within 250 steps and a progress part that persists for thousands. A low run has $\eta_1 < \eta^*$ and a high run has $\eta_1 > \eta^*$. Phase 1 trains `swap_step` steps at $\eta_1$. Phase 2 resumes that checkpoint at $\eta_2 = \eta^*$ (`--resume_override_lr`) for 2000 more steps, at full batch.
- $\mathrm{off}(t) = \ell_{\text{swapped}}(t) - \ell_{\eta^*}(t)$ against the un-swapped $\eta^*$ run at the same step, and $\mathrm{off}_0 = \ell_{\eta_1}(\text{swap}) - \ell_{\eta^*}(\text{swap})$ is the offset carried into the swap.
- Fit: $\mathrm{off}(t) = \mathrm{off}_\infty + (\mathrm{off}(t_1) - \mathrm{off}_\infty)\,e^{-(t-t_1)/\tau}$, anchored at the first eval after the swap, with $\tau$ on a grid, $\mathrm{off}_\infty$ in closed form, and $f_\infty = \mathrm{off}_\infty/\mathrm{off}_0$.

| run (r256) | $\mathrm{off}_0$ | off at +250 / +1000 / +2000 | $\tau$ (steps) | $\mathrm{off}_\infty$ |
|---|---|---|---|---|
| PoLoRA 0.003 → 0.0116 at 1000 | +0.013 | +0.031 / +0.015 / +0.009 | 730 | +0.007 ($f_\infty = 0.53$) |
| PoLoRA 0.03 → 0.0116 at 1000 | +0.009 | −0.008 / −0.009 / −0.006 | unresolved | lead, slow drift |
| AdamW 3e-5 → 7.6e-5 at 3000 | +0.020 | +0.033 / +0.025 / +0.019 | 1740 | +0.010 ($f_\infty = 0.52$) |
| AdamW 1.7e-4 → 7.6e-5 at 3000 | +0.005 | −0.013 / −0.016 / −0.014 | immediate | −0.015 (flat lead) |

| run (r16, swap at 1000 to $\eta^* = 0.0176$) | $\mathrm{off}_0$ | off at +250 / +1000 / +2000 | $\tau$ (steps) | $\mathrm{off}_\infty$ |
|---|---|---|---|---|
| PoLoRA 0.003 → 0.0176 | +0.0275 | +0.030 / +0.015 / +0.009 | 615 | +0.008 ($f_\infty = 0.28$) |
| PoLoRA 0.03 → 0.0176 | +0.0004 | −0.0056 / −0.0040 / −0.0017 | unresolved | lead, decaying |
| PoLoRA 0.1 → 0.0176 | +0.0186 | −0.0049 / −0.0047 / −0.0017 | unresolved | lead, decaying |

At r16, phase 1 reproduced the reference run at the same $\eta_1$ to within 0.0003.

- The offset of a run at $\eta_1 \ne \eta^*$ is $\mathrm{off}(t) = [F(\eta_1) - F(\eta^*)] - \mathrm{lead}(t)$, where $\mathrm{lead}(t)$ is the amount by which the drained loss of the $\eta_1$ run lies below that of the $\eta^*$ run (negative for a low run).
- The floor difference $F(\eta_1) - F(\eta^*)$ disappears within 250 steps of a learning-rate drop. Both r256 high runs are below the $\eta^*$ run at the first eval, by 0.017 for PoLoRA and 0.020 for AdamW.
- The lead relaxes over 700–1700 steps and only about halfway ($f_\infty \approx 0.5$ for both optimizers at r256). The AdamW lead stayed flat for 2000 steps.
- The lead relaxes faster at r16, where the low run has $\tau = 615$ and $f_\infty = 0.28$ against 730 and 0.53 at r256, and the lead of the high run is 0.0017 by +2000 against 0.006 at r256.
- $S$ at a fixed $\eta$ depends on the trajectory, with opposite sign per optimizer. After the swap the PoLoRA r256 high run has $S$ 18% below the $\eta^*$ run (0.0251 vs 0.0305, mean over steps $\ge 2000$) and the AdamW high run 22% above (0.0131 vs 0.0107).

**Finite differences against the $\eta^*$ run.** $S_1$ is the mean $S$ over the first 1000 steps at $\eta_1$, $S^*$ the same at $\eta^*$, and $\Delta S = S_1 - S^*$.
- High runs: $\mathrm{lead} = -\mathrm{off}(+250)$ and the floor difference is $\Delta F = \mathrm{off}_0 - \mathrm{off}(+250) = F(\eta_1) - F(\eta^*)$.
- Low run: the progress deficit $-\mathrm{lead}$ lies in $[\mathrm{off}_0, \mathrm{off}_0 + F(\eta^*)]$, because $F(\eta_{\text{low}}) - F(\eta^*) \in [-F(\eta^*), 0]$, with $F(\eta^*)$ from §2.3.

| high run | $S_1/S^*$ | lead | lead / $\Delta S$ | lead / $\log(S_1/S^*)$ | $\Delta F$ / $\Delta S$ | $\Delta F$ / $\log(S_1/S^*)$ |
|---|---|---|---|---|---|---|
| r16 0.03 | 1.64 | 0.0056 | 0.29 | 0.0114 | 0.31 | 0.012 |
| r16 0.1 | 4.31 | 0.0049 | 0.05 | 0.0034 | 0.23 | 0.016 |
| r256 0.03 | 1.86 | 0.0081 | 0.23 | 0.0130 | 0.48 | 0.028 |

| low run | $S^*/S_1$ | deficit bracket | per $\log(S^*/S_1)$ | per $\Delta S$ |
|---|---|---|---|---|
| r16 0.003 | 5.0 | 0.0275 – 0.034 | 0.017 – 0.021 | 1.1 – 1.4 |
| r256 0.003 | 2.8 | 0.013 – 0.020 | 0.013 – 0.020 | 0.5 – 0.8 |

- The lead (above $S^*$) and the deficit (below $S^*$) are consistent with rank-free per unit $\log S$. The floor difference $\Delta F$ is not ($2.3\times$ per unit $\log S$, $1.5\times$ per unit $S$).
- The lead saturates, since the r16 run at 0.1 carries no more lead than the run at 0.03.
- The loss of the low run rises after the switch up to $\eta^*$, by 0.0027 at r16 and by 0.0184 at r256. The r256 rise exceeds the whole floor $F(\eta^*)$, so the rise is a transient of the switch and $\mathrm{off}(+250)$ does not isolate the lead of the low run.

### 2.3 Floor test

The noise floor $F$ at $\eta^*$ is rank-free within PoLoRA. The $\eta^*$ checkpoint of the probe run is resumed at $\eta^*/10$ with eval every 25 (r16) or 50 steps, and $F$ is bracketed against the run the checkpoint came from (`ref`, resolved from the checkpoint's `meta.json`).
- $\mathrm{upper}(t) = \mathrm{ref}(t_0) - \ell_{\text{drained}}(t)$ and $\mathrm{lower}(t) = \mathrm{ref}(t) - \ell_{\text{drained}}(t)$, with $t_0$ the resume step. The lower bound subtracts the reference's own descent and exists only at its eval steps.
- $c$ uses momentum as checkpointed and `grad_accum` 4. For an isotropic quadratic with noise covariance $C$, preconditioner $K$ and batch size $m$, $F = \eta\,\mathrm{tr}(KCK)/(4m)$ and $c\,\eta = \mathrm{tr}(KCK)/\mathrm{tr}(KC)$.

| run (resume step) | $F$ at +250 steps [lower, upper] | $c$ |
|---|---|---|
| PoLoRA r16 (6500) | 0.0053 – 0.0062 | 111 – 130 |
| PoLoRA r256 (5250) | 0.0062 – 0.0072 | 116 – 134 |
| AdamW r256 (5750) | 0.0095 – 0.0099 | 1690 – 1760 |

- Within PoLoRA the floor at the shared $\bar S^*$ is rank-free to 15%, and $c$ is the same at both ranks.
- Across optimizers $c$ differs $14\times$ while $\bar S^*$ differs $2.5\times$, so $c$ alone does not set $\bar S^*$.
- Scaling of $F$ with $\eta$, as the PoLoRA r256/r16 ratio: $F \propto \mathbb E\|U_{\text{noise}}\|_F^2/\eta$ predicts 1.21 against the measured 1.0–1.36. $1/\eta^2$ gives 1.84 and $\eta^0$ gives 0.80, both outside the bracket.
- Caveat on $c$: it summarizes a nonlinear step map, not a preconditioner eigenvalue. One-step scatter with momentum off is only $2\times$ the scatter with momentum on for PoLoRA, and the linear momentum-EMA model ($F_{\text{single}}/F_{\text{true}} = (1-\beta_1)^2$) is off by $10^4$.

**EMA floor at unchanged $\eta^*$.** $F_{\text{EMA}}(t) = \ell(w_t) - \ell(\bar w_t)$, with $\bar w_t$ the bias-corrected exponential moving average (decay 0.995) of the merged weights, from the same snapshots trained on at $\eta^*$.

| steps after $t_0$ | r16 $F_{\text{EMA}}$ / lr10 drop | r256 $F_{\text{EMA}}$ / lr10 drop |
|---|---|---|
| 100 | 0.0045 / 0.0041 | |
| 150 | | 0.0059 / 0.0055 |
| 200 | 0.0064 / 0.0056 | |
| 250 | | 0.0077 / 0.0072 |
| 300 | 0.0071 / 0.0066 | 0.0081 / 0.0078 |

- At matched steps $F_{\text{EMA}}$ sits at or above the lr/10 drop $\mathrm{upper}(t)$ and agrees with it to about 10%, so the learning-rate drop releases nothing beyond the noise floor.
- At decay 0.99 the r16 value at +300 equals the lr/10 drop (0.0066) and the r256 value is below the lr/10 drop (0.0074 vs 0.0078), because a 100-step average under-averages the slow modes.
- Both curves still rise at +300, so every $F$ quoted here is a lower bound and every $c$ an upper bound.

**Drain time against curvature.** The comparison of $F$ with $b\tau/2$ is inconclusive.
- A single-$\tau$ fit of the lr/10 rows to $F(1 - e^{-t/\tau})$ gives $\tau$ = 97–117 (r16) and 135–161 (r256).
- A single-$\tau$ Ornstein–Uhlenbeck fit to the EMA curve gives 47–53 and 60–65, with $F$ = 0.0100–0.0111 and 0.0125–0.0136.
- The floor has more than one timescale, so $F/(b\tau/2)$ spans 0.95–3.5 at r16 depending on which $\tau$ is used.

Provenance: the floor runs were executed on the local RTX A6000 from the checkpoints in `/mnt/ceph/users/nghosh/lora_ckpt/noise_test_snapshots`. The EMA runs (`results/ema_floor/polora_full_r{16,256}.out`, event `ema_eval`) ran on L40S.

### 2.4 Progress and floor displacements on a real model

Setting (e9, e9b): Qwen2.5-0.5B, 2000 steps then 500 at learning rate $\times 0.1$, one pair of adjacent learning rates per rank at fractions of $\eta^*$ that differ by rank.

| rank | r16 | r32 | r64 | r128 | r256 |
|---|---|---|---|---|---|
| $\eta_a$ / $\eta_b$ | 3e-3 / 6e-3 | 2.2e-3 / 4.4e-3 | 1.7e-3 / 3.4e-3 | 1.3e-3 / 2.6e-3 | 7.5e-4 / 1.5e-3 |

**Curvature at the drained adapter of the lower learning rate $\eta_a$.**

| quantity | r16 | r256 |
|---|---|---|
| eval-loss curvature along $P$ | $3.6\times10^{-5}$ | $1.2\times10^{-4}$ |
| eval-loss curvature along $D$ | $5.3\times10^{-3}$ | $1.4\times10^{-2}$ |
| curvature along $D$ / along $P$ | 150 | 110 |
| loss change from adding $P$ | $-0.0025$ | $-0.0044$ |
| loss change from adding $D$ | $+0.0017$ | $+0.0015$ |

$\|P\| \approx 16\|D\|$ at both ranks.

**Ansatz from the drained pieces alone.** $\bar S$ comes from the phase-1 logs (0.00515 at r16 3e-3, 0.00298 at r256 7.5e-4). $\beta$ is the gain of $P$ per $\ln(\bar S_b/\bar S_a)$ and $q = F/\bar S^2$ with $F$ the cost of $D$.

| | r16 | r256 | ratio |
|---|---|---|---|
| $\beta$ | 0.0045 | 0.0070 | 1.56 |
| $q$ | 65 | 173 | 2.67 |
| $\sqrt{\beta/2q}$ | 0.0059 | 0.0045 | 0.76 |

- The predicted ratio 0.76 compares with the measured 0.78 at $T = 2000$ (`results/e8_sstar_mechanism.json`).
- Absolute values are about 35% below the grid optimum, as in the toys (§4.3).
- $F$ is taken at the lower learning rate, so $q$ relies on $F \propto S^2$.

**Rank dependence of $\beta$.** $\beta$ is not rank-free. Three measurements give $\beta_{256}/\beta_{16}$ between 1.14 and 1.56.
- Swap test (§2.2): 0.0114 / 0.0130.
- Drained pieces (this section): 0.0045 / 0.0070.
- Slope of $L$ against $\log(\bar S t)$ for $t \ge 1000$ on the Llama T4000 ladders: 0.0103–0.0105 at r16 (flat in learning rate) and 0.0134–0.0176 at r256 (0.0159 at $\eta^*$).

$\bar S^*$ is shared because $q$ rises with rank by a similar factor (1.38–2.67), and $\bar S^*$ depends only on $\sqrt{\beta/q}$.

**Dimension of $P$.** Progress is not low-dimensional. The table gives the fraction of the loss gain of $P$ kept by its rank-$k$ truncation.

| $k$ | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| r16 ($P$ has rank $\le 32$) | 0.12 | 0.30 | 0.37 | 1.00 |
| r256 | 0.01 | 0.035 | 0.13 | 0.46 |

**First-order gain per direction** (24 held-out batches). With $P = \sum_i s_i u_i v_i^\top$ and $G$ the eval-loss gradient at $BA(\eta_a)$, direction $i$ contributes $s_i\rho_i$ with $\rho_i = -u_i^\top G v_i$.
- The first-order gain per unit nuclear norm, $-\langle G, P\rangle/\|P\|_*$, is $7.3\times10^{-6}$ (r16) and $6.6\times10^{-6}$ (r256), a ratio of 0.90, against a ratio of 2.7 per unit Frobenius norm.
- At r256 the gain carried by the top-$k$ directions tracks their share of $\|P\|_*$ (0.02 / 0.03 / 0.11 / 0.40 against 0.01 / 0.04 / 0.13 / 0.41 at $k = 1/4/16/64$).
- The first-order gain exceeds the measured gain (0.0042 vs 0.0024 at r16, 0.0065 vs 0.0047 at r256).

### 2.5 Per-direction structure of $P$ and $D$ across five ranks

Same e9 / e9b runs, 16 held-out batches. Slopes are log-log in $r$ over $r = 16$–256.

| quantity | values (r16 → r256) | slope in $r$ |
|---|---|---|
| $n_{\text{eff}}(P)$ | 22.6 / 40.2 / 73.1 / 130 / 226 | 0.83 |
| $n_{\text{eff}}(D)$ | 24.5 at r16, 229 at r256 | 0.81 |
| $\|P\|_F/\bar S$ | 1560–1940 | −0.02 |
| $\|D\|_F/\bar S$ | 110–123 | 0.00 |
| loss gain per $\|P\|_*$ | 2.6–4.6 $\times10^{-6}$ | −0.02 |
| floor per $\|D\|_*$ | $4.8\times10^{-5}$ at r16, 2.6–3.2 $\times10^{-5}$ for $r \ge 32$ | — |
| curvature along $P$ | | 0.41 |
| curvature along $D$ | | 0.32 |
| cross-block share of the curvature along $D$ | 0.84–0.89 at every rank | — |

- The rank sets how many directions progress and floor spread over ($n_{\text{eff}} \propto r^{0.82}$). Their Frobenius size is set by $\bar S$ alone, and their loss change per unit nuclear norm is close to rank-free. Both $\beta$ and $q$ carry the factor $\sqrt{n_{\text{eff}}}$ through $\|\cdot\|_*$, which cancels in $\sqrt{\beta/2q}$.
- From r16 to r256, $\|P\|_*$ and $\|D\|_*$ both rise $1.7\times$ (584 → 991, 38.4 → 63.6).
- At the two end ranks the loss change per unit nuclear norm is $-4.2\times10^{-6}$ / $-4.6\times10^{-6}$ for progress (ratio 1.10) and $+4.8\times10^{-5}$ / $+2.6\times10^{-5}$ for the floor (ratio 0.54). In the five-rank table the floor ratio is carried by r16 alone.
- Gain and floor spread over directions in proportion to the singular values. At r256 the top 1 / 4 / 16 / 64 directions of $D$ carry 0.01 / 0.04 / 0.13 / 0.40 of the floor against 0.01 / 0.03 / 0.13 / 0.41 of $\|D\|_*$.
- The curvature along $D$ is mostly cross-block (blocks perturbed one at a time) at every rank, so the cross-layer contribution is not rank-specific.

**Subspace overlap of $P$ and $D$.** $P$ and $D$ share input-side directions. The table gives the overlap $\|V_{P,k}^\top V_{D,k}\|_F^2/k$ of the top-$k$ right singular subspaces (left singular subspaces for the output side), as a median over pairs.

| rank ($k$) | r16 (16) | r32 (16) | r64 (32) | r128 (64) | r256 (128) |
|---|---|---|---|---|---|
| input side | 0.71 | 0.55 | 0.59 | 0.59 | 0.60 |
| output side | 0.12 | 0.07 | 0.08 | 0.13 | 0.23 |

Random subspaces give 0.018–0.143. Progress and floor spread over the same input subspace, which sets their common $n_{\text{eff}}$, and differ in output direction.

**Gradient energy and input variance in that subspace.** $V$ holds the top-$n_{\text{eff}}$ right singular vectors of $X \in \{P, D\}$. The table reports $\|GV\|_F^2/k$ and $\mathrm{tr}(V^\top\Sigma_xV)/k$ relative to $\mathrm{tr}\,\Sigma_x/d_{in}$, as medians over pairs.

| subspace | gradient energy, r16 → r256 (slope) | input variance, r16 → r256 (slope) |
|---|---|---|
| $P$ | $1.29 \to 0.74 \times10^{-5}$ ($-0.20$) | $0.89 \to 0.55$ ($-0.18$) |
| $D$ | $3.17 \to 1.06 \times10^{-5}$ ($-0.41$) | $1.59 \to 0.73$ ($-0.29$) |
| random | $1.7\times10^{-5}$ at every rank | 0.98 at every rank |

- Progress lies on lower-variance inputs than random, and the floor at r16 lies on higher-variance ones, which accounts for r16's higher floor per unit nuclear norm.
- The per-direction energies are not rank-free, so they do not by themselves explain why the loss change per unit nuclear norm is close to rank-free from r32 to r256.

## 3. Explanations ruled out

### 3.1 A fixed line-search minimum $t^*$, or an edge of stability seen by the one-step probe

$t^*$ sits in 0.5–0.8 at every $\eta$, on and off the optimum (90% bootstrap CI over steps):

| run | $t^*$ |
|---|---|
| PoLoRA full r16 / r256 ($\eta^*$) | 0.60 [0.45, 0.75] / 0.78 [0.61, 0.95] |
| AdamW full r256 ($\eta^*$) | 0.64 [0.51, 0.77] |
| PoLoRA quarter r16, $\tfrac12\eta^*$ / $\eta^*$ / $2\eta^*$ | 0.70 / 0.66 / 0.61 |
| PoLoRA quarter r256, $\tfrac12\eta^*$ / $\eta^*$ / $2\eta^*$ | 0.48 / 0.48 / 0.52 |

**Why $t^*$ stays near $\tfrac12$.** $a + b = \Delta\ell(1)$ is the probe's own per-step loss change, so

$$t^* = \tfrac12 - \frac{\mathrm{drift}}{2\bar b},$$

with $\mathrm{drift}$ the mean per-step change of the probe set's loss (`loss_before_mean` at the last probe minus the first, per step).
- Every learning rate descends slowly, $\mathrm{drift} = -1$ to $-2.5\times10^{-5}$ per step, while $\bar b \propto \bar S^{0.9}$. So $t^*$ is $\tfrac12$ plus a small positive term that is largest at the slowest learning rates.
- The $t^*$ implied by the drift alone is 0.51–0.72 in every run.
- The probe's mean $\Delta\ell(1)$ agrees with the probe set's own drift with $z$ of rms 0.95 over 29 fp32-probe runs. The e5 attention-only r16 runs with $t^* < \tfrac12$ are at $z = 1.4$–2.7.
- Per-probe $\Delta\ell(1)$ scatters $1$–$5\times\bar b$, so a 21-probe window resolves $t^*$ only to about $\pm 0.3$.

**$\kappa_u \propto 1/\bar S$ follows from the same identity.** $\bar b \approx -\bar a$, and the first-order gain per unit step $-\bar a/\bar S$ does not depend on the learning rate (log-slope against $\bar S$ between $-0.38$ and $+0.04$ on the six fp32 ladders), so $\kappa_u = 2\bar b/\bar S^2$ has log-slope $-0.97$ to $-1.34$. A self-tuned curvature is not needed.

**Edge-of-stability reading.** Islamov et al. (arXiv 2603.05002) define the directional smoothness along the step in the optimizer's own norm, $\Lambda = [L(w+\Delta) - L(w) - \langle\nabla L, \Delta\rangle]/(\tfrac12\|\Delta\|^2)$, with descent iff $\Lambda \le 2/\eta$. In the probe's terms $\Lambda = 2b/\|U\|^2$ and descent iff $t^* \ge \tfrac12$, which is the stationarity identity above.
- Every fp32 ladder (full model, quarter batch, attention-only, MLP-only) sits at $t^* = 0.5$–0.9 from $\eta^*/4$ to $4\eta^*$, with the excess over $\tfrac12$ set by how fast the run is still descending. So $t^* \approx \tfrac12$ does not single out $\eta^*$.
- The toys give the same reading, with $t^* \gg 1$ below $S^*$ (still descending at $T$) and $t^* \approx 0.5$ at and above $S^*$ (at the noise floor). The grid-best learning rate at $T = 3000$ first reaches $t^* \le 0.6$ at $T = 1000$–2500.
- Not tested: a curvature independent of the step. The test of the edge-of-stability reading proper is the top eigenvalue of the preconditioned Hessian against $2/\eta$ across learning rates.
- What holds in the toys: the time to reach $t^* \approx \tfrac12$ collapses across ranks as a function of $\eta\,\lambda_{\max}(A\Sigma_xA^\top)$ for SGD (spread $1.2$–$1.6\times$ against $5$–$20\times$ in $\eta$ alone) and not for signSGD (a systematic $r^{-0.2}$ trend).

**Single-step diagnostics cannot locate $\eta^*$.** At a fixed optimizer state the PoLoRA step is $U = \eta\,h(\text{state})$, so every ratio of step quantities ($t^*$ given $\kappa_u \propto 1/S$, $N/\mathrm{signal}$, align) depends on $\eta$ only through the trajectory's state.

### 3.2 Output change $\mathrm{act}$ as the shared quantity

One step from a checkpoint at $\eta^*$, full batch:

| run | $\|U\|_F$ | act | align |
|---|---|---|---|
| PoLoRA r16 | 0.0295 | 0.0216 | 4.5 |
| PoLoRA r256 | 0.0273 | 0.0077 | 1.05 |
| AdamW r256 | 0.0114 | 0.0093 | 8.1 |

act differs $2.8\times$ across PoLoRA ranks. The r16 step loads onto high-variance input directions and the r256 step does not.

### 3.3 Minibatch noise with a per-step trade-off model

The model is $\Delta\ell \approx -\gamma S + \tfrac12 hS^2(1 + N^2/\mathrm{signal}^2)$, which gives $S^* \propto 1/(1 + N^2/\mathrm{signal}^2)$.

| | $N/\mathrm{signal}$, full → quarter batch (same checkpoint) | predicted $S^*_{1/4}/S^*_{1}$ | measured |
|---|---|---|---|
| PoLoRA r16 | 1.03 → 2.03 | 0.40 | 0.59 |
| PoLoRA r256 | 1.01 → 1.67 | 0.53 | 0.59 |

- At $\eta^*$, $N/\mathrm{signal}$ is equal across ranks (1.03 vs 1.01). The model nevertheless predicts different batch-size shifts at r16 and r256, while the measured shift is identical. The stationary-floor form of §2.1 predicts 0.51 / 0.61 from the same probes.
- AdamW r256 has $N/\mathrm{signal} = 0.48$ at full batch.
- Caveat: the quarter-batch noise was measured on checkpoints reached by full-batch training.

### 3.4 Input curvature of the trained $A$ as the quantity that sets $\eta^*$

The hypothesis is that the loss-optimal learning rate is a fixed multiple of the inverse input-side curvature of the trained factor $A_T$:

$$\eta^*\,\lambda_{\max}(A_T\Sigma_xA_T^\top) = \text{const across rank}. \tag{2}$$

The SGD cross-entropy toy obeys (2) (§4.2). On the real model (2) was tested on the $\eta^*$ PoLoRA adapters exported from the floor-test snapshots ($\eta^*_{16}/\eta^*_{256} = 1.52$; 64 held-out openmath batches, 113k tokens). The exports hold no whitening state, so only the raw curvature is measured.

- Every LoRA layer's input covariance is a spike plus a heavy tail ($\lambda_1/\lambda_2 \approx 4$–5, $\lambda_1/\bar\lambda \approx 350$–960, effective rank 16–57), with top eigenvector $v_1$.
- The trained $A$ is far from random overlap at both ranks. A PEFT-init random $A$ gives $\lambda_{\max}(A\Sigma_xA^\top)$ ratios r256/r16 of 10–16, while the trained ratio is 0.78 in median and 1.17 paired per layer.
- The trained $A$ rotates away from the spike ($\|A v_1\|^2$ at 0.04–0.5 of the random value in all types but `gate_proj` at r16).
- The input variance of $A$'s rows, $\mathrm{tr}(A\Sigma_xA^\top)/\|A\|_F^2$, has r256/r16 ratio 0.67 (median over 112 layers) against the real $q$ ratio 1.38.

Per module type, (2) predicts $\lambda_{\max}(A_T\Sigma_xA_T^\top)_{256}/(\cdot)_{16} = 1.52$.

| type | `q` | `k` | `v` | `o` | `gate` | `up` | `down` |
|---|---|---|---|---|---|---|---|
| trained ratio | 1.66 | 1.64 | 1.33 | 1.30 | 0.12 | 0.36 | 0.65 |
| top eigenvalue / trace, r16 → r256 | 0.15 → 0.13 | 0.15 → 0.14 | 0.14 → 0.05 | 0.12 → 0.03 | 0.15 → 0.04 | 0.13 → 0.03 | 0.17 → 0.04 |

- In the full model the attention projections follow (2) quantitatively. The MLP projections do not, since their r256 adapters spread $A$'s rows over many input directions (top/trace 0.03–0.04) and sit well below the r16 curvature.
- On each subset trained alone (§1.4), (2) fails for both subsets.

| subset | prediction of (2), $\eta^*$ ratio / $\bar S^*$ ratio | measured |
|---|---|---|
| attention only | 0.6–0.77 / 0.68–0.87 | 1.32 / 1.18 |
| MLP only | 1.5–8 / 2.4–13 | 0.66 / 1.02 |

## 4. Toy models

Each toy trains a LoRA student $W_0 + BA$ against a teacher with a power-law spectrum (exponent $\alpha$) on inputs with covariance $\Sigma_x$. Every `results/toy/<name>.json` stores its full `args`.

### 4.1 Linear regression toy

Linear teacher $W^*$, $\Sigma_x \propto k^{-1}$, minibatch input sampling plus label noise, $d = 4096$, $r \in \{4, 16, 64\}$, trained with Adam or the whitened polar step of `CurvatureWhitenLoRA`.

- Gate: a configuration is read only if every rank is still log-linear in $t$ with a constant cross-rank slope ratio (real: 0.7–0.9 for r16/r256 over 500–9000). At $d \le 1024$ the low ranks hit the rank-$r$ approximation ceiling and the sharing decays with $T$. At $d = 4096$ the gate passes.
- Reproduced:
  - $\bar S^*(T)$ rank-free in exponent at every $T$ for Adam ($-0.01$ to $-0.11$) and for the whitened polar step ($+0.12$ to $-0.12$), with $\eta^* \propto r^{-0.4}$ to $r^{-0.6}$;
  - the ansatz (1) predicts the toy optimum low, $S^*_{\rm pred}/S^*_{\rm grid} = 0.72$ / 0.73 / 0.80 at r4 / 16 / 64 with $\beta$ from the 0.5× and 2× runs (0.49–0.73 with $\beta$ from the swap arm, `scripts/toy/probe_readout.py`), consistent with the $\sqrt{\nu/2}$ bias for $\nu \approx 1$;
  - the quarter-batch shift 0.44 / 0.45 / 0.58 (mean 0.49, ansatz 0.50, real 0.59);
  - $N/\mathrm{signal} = 0.48$ at every rank and learning rate, equal to real AdamW's 0.48;
  - the floor's drain time grows with rank;
  - with two jointly trained LoRA layers, an early spread of 1.11.
- Not reproduced:
  - $\kappa_u \propto S^{-1.1}$ in the real runs, while $\kappa_u$ rises with $S$ in every toy (fixed quadratic landscape);
  - $t^*$ is not in a band;
  - $c$ is $O(1)$ against 111–134 (PoLoRA) and ${\sim}1700$ (AdamW);
  - the late spread is 1.5 against 1.07.
- The toy's route to the sharing differs from the real one. In the toy, $q$ is flat in $r$ with $c \propto 1/\eta^*$, and $\beta$ stays bounded because the up-swap lead saturates at high rank (stiff directions oscillate). In the real runs $c$ is flat, $q \propto 1/\eta^*$, and $\beta_{\text{up}}/\kappa = 0.37 / 0.34$ with no saturation.

### 4.2 Cross-entropy toy

$z = V(W_0 + BA)x$ with a fixed random readout $V$, labels sampled from a teacher $W_0 + \Delta^*$ of the same form (teacher entropy 0.39 nats, initial KL 0.42, as the real runs' floor), population loss $\mathrm{KL}(\text{teacher}\,\|\,\text{student})$, $d = K \in \{1024, 2048\}$, $r \in \{4, 16, 64\}$, optional RMSNorm after the adapted layer.

**Adam.**
- $\bar S^*$ is rank-free (exponent $+0.01$ to $+0.10$ at $d = 2048$, spread 1.15–1.43 over $T = 100$–3000, $\eta^* \propto r^{-0.44}$), with or without the normalization.
- The cross-rank slope-ratio gate passes (1.10 / 1.00 / 0.69), and $t^* \approx 0.5$ at and above $S^*$.
- A flat teacher spectrum ($\alpha = 0$) weakens the sharing to $\bar S^* \propto r^{+0.13}$, spread 1.4–1.5 ($d = 1024$), so the rank cancellation is not forced by the loss alone.

**Mechanisms ruled out in the cross-entropy toy.**
- Curvature regulation. Along the factor path the curvature $\kappa$ is two plateaus, $\approx 5$ for $S \le S^*/10$ and $0.7$–$1.0$ from $S^*$ to $10 S^*$, with $S^*$ at the foot of the crossover. SGD shares with no consistent fall of $\kappa$ at all.
- Normalization or weight-scale growth. The no-norm toy shares equally, and $\|W_0 + BA\|_F$ is constant to 0.3% below $6 S^*$, which bounds any scale effect on $\kappa$ at $4.2\times$ against the $7\times$ fall.
- Step composition. The noise fraction $f^2 = 0.17$ is flat in $S$, and the curvatures along the drift and the noise directions coincide. The curvature along the step has its minimum at $S^*$ (r4: $1.64 \to 0.83 \to 1.6$, r16: $1.23 \to 0.56 \to 1.2$, r64: $1.06 \to 0.40 \to 1.34$).

**SGD with momentum.** $\bar S^*$ is 0.0083 / 0.0079 / 0.0083 at $T = 100$, with $\eta^* \propto r^{-0.5}$.
- The loss-optimal learning rate obeys relation (2) of §3.4, in which $\lambda_{\max}(A_T\Sigma_xA_T^\top)$ is the input-side curvature of the update to $B$. The product $\eta^*\,\lambda_{\max}(A_T\Sigma_xA_T^\top)$ is the same number across ranks at every $T$ (exponent in $r$ between $-0.19$ and $0.00$ over $T = 100$–3000, against $-0.46$ to $-0.66$ for $\eta^*$ alone). The products with $\lambda_{\max}(B^\top MB)$ and $\lambda_{\max}(M)$ are not rank-free.
- The up-side excess loss grows as $\eta^{2.7\text{--}3.8}$, the $2/(2-\eta\lambda)$ divergence of a run sitting at a fixed fraction of its stability edge.
- Over the extended ranks $r \in \{1, 4, 16, 64, 256\}$, (2) holds to $\pm 20\%$ while $\eta^*$ spans $10\times$.
- $\lambda_{\max}$ is a single spike $\lambda_1\|A_Tv_1\|^2$ on $\Sigma_x$'s top direction $v_1$ (68–92%), with $\|A_Tv_1\|^2 \approx r/d + 0.012$. It is alignment-dominated below $r = 16$ and random-overlap-dominated ($\propto r$) above.
- $v_1$ carries 1–3% of $\|U\|_F^2$ and the top 64 input directions 9–18% at every rank, while $g^2$ grows as $r^{0.82}$ in the directions orthogonal to $v_1$ (means over evals 1000–3000 at $\eta^*$). So $\eta^* \propto 1/(\lambda_1\|A_Tv_1\|^2)$ is set by $v_1$ and $g \propto r^{0.41}$ by the rest of the input spectrum.
- The sharing of $\bar S^*$ in this toy is therefore a numerical coincidence of two exponents, since $S^* \propto r^{0.41}/\|A_Tv_1\|^2$ with $\|A_Tv_1\|^2 \propto r^{0.47}$ over $r = 1$–256. Over $r = 4$–64 at $d = 1024$, $g \propto r^{0.43\text{--}0.47}$ and $\lambda_{\max} \propto r^{0.29\text{--}0.65}$, and their ratio has exponent $-0.18$ to $+0.09$. $\bar S^*$ rises from r1 to r4 and falls $\propto r^{-0.29}$ from r64 to r256.
- Isotropic $\Sigma_x$ gives no usable optimum at $d = 1024$ in 3000 steps. Over a learning-rate grid of $10^{-6}$–$10^{-2}$ the loss moves from 0.420 to at best 0.404 and is non-monotone in the learning rate.

**signSGD.** signSGD shares $\bar S^*$ through neither relation (2) nor the route of real PoLoRA.
- With momentum, $\bar S^*$ at $T = 3000$ is 0.0021 / 0.0052 / 0.0051 / 0.0048 / 0.0043 for $r = 1/4/16/64/256$ (flat over 4–256, spread 1.21, only $r = 1$ low), with the same shape without momentum.
- $\eta^*\lambda_{\max}(A\Sigma_xA^\top) \propto r^{-0.21}$ to $r^{-0.25}$, so (2) does not hold.
- At $\eta^*$ (no momentum), $\kappa_u$ is 0.85 / 0.75 / 0.63 / 1.05 over $r = 4$–256 and $t^*$ is 0.62–0.66, both roughly rank-free, while $g \propto r^{0.5}$. So $\kappa_u g \propto r^{0.28}$, against the rank-free $\kappa_u g$ of real PoLoRA.

### 4.3 Polar-step toys with one and several adapted layers

PoLoRA polar step with momentum, $r \in \{16, 256\}$, cross-entropy on labels sampled from a teacher $W_0 + \Delta^*$ (spectrum $i^{-\alpha}$), inputs with spectrum $i^{-x_\alpha}$.

**Where $\bar S^*$ is shared.**
- $\bar S^*_{256}/\bar S^*_{16} \in [0.77, 1.4]$ in 20 of 27 single-layer settings (one seed each), while $\eta^*_{256}/\eta^*_{16}$ is 0.5–1.0.
- The sharing breaks when r256 has much more to learn than r16 (flat teacher, $\alpha \le 0.5$: ratio 2.5–3.9) or for a steep input spectrum ($x_\alpha = 2$: 1.7–2.2).
- With four adapted layers (5 seeds, 5-point vertex on a $1.2\times$ learning-rate grid) the ratio is 0.63 / 0.69 / 0.81 at $T = 500$ / 1000 / 2000, against the real T4000 ladder's 0.59 / 0.66 / 0.78 (`results/e8_sstar_mechanism.json`). One layer gives 1.43 / 1.33 at $T = 1000$ / 2000.

**Ansatz check.** The ansatz (1) holds where sharing breaks (13 settings, 2–3 seeds; `--drain_steps 500` at learning rate $\times 0.1$, $\beta$ and $q$ over $\pm 2$ grid learning rates).
- Predicted $\bar S^*_{256}/\bar S^*_{16}$ is 0.81–2.36 against measured 0.93–2.64, with rms of $\log(\text{pred}/\text{meas}) \approx 0.15$.
- Absolute $S^*$ is predicted 20–30% low at both ranks.
- The flat teacher breaks the sharing through $\beta$ ($\beta_{256}/\beta_{16} = 3.3$–4.5) and the steep input spectrum through $q$ ($q_{256}/q_{16} = 0.16$–0.23).
- The stationary-floor prediction $q_{256}/q_{16} = \eta^*_{16}/\eta^*_{256}$ of §2.1 fails here (1.05–1.99 predicted, 0.16–1.06 measured).

**Floor geometry.** $q \approx \tfrac12 k_D (\|D\|/S)^2$ plus a first-order term, with $k_D$ the eval-loss curvature along $D$.
- One layer: $(\|D\|/S)^2_{256}/(\cdot)_{16} = 0.47$–0.64 in every setting. The $k_D$ ratio tracks the input variance along $D$ (correlation 0.90) and the input variance of $A$'s rows (0.91), down to 0.25–0.36 at $x_\alpha = 2$.
- Four layers: $k_D$ ratio 1.3–2.1 and $q$ ratio 1.1–2.2 (one layer 0.5–0.7), carried by cross-layer terms (cross-layer share of $k_D$ 0.65 at r256 against 0.30–0.47 at r16, 3 seeds).

**Dimension of $P$.** Where $\bar S^*$ is shared, the rank-4 truncation of $P$ keeps all of the loss gain at both ranks. Under a flat teacher ($\alpha = 0.5$) r256 keeps 0.28–0.33 at $k = 16$ on the rate pair just below $\eta^*$ (0.18–0.49 over the pairs below $\eta^*$). The real progress is not low-dimensional (§2.4), so the toy's route to a rank-free $\beta$ is not the real one.

## 5. Open

- **Slopes at $S^*$.** $\bar S^*$ is where $\mathrm d\,\mathrm{floor}/\mathrm dS = \mathrm d\,\mathrm{lead}/\mathrm dS$. Over a 1.6–1.9× jump in $S$ the lead and floor slopes are the same order at both ranks (lead 0.29 / 0.23, floor 0.31 / 0.48 per unit $S$, §2.2), but a single seed with 1.6–4× jumps cannot pin either slope at $S^*$. A ladder at 1.2–1.4× $S^*$ would.
- **Why $\beta_r/q_r$ is rank-free**, which by (1) is the whole question (equivalently $\beta_r \propto g_r$, §2.1). With $\|P\|_F$ and $\|D\|_F$ both proportional to $\bar S$ (§2.5), $\beta/q$ is proportional to the loss gain per $\|P\|_*$ divided by the floor per $\|D\|_*$, times $\sqrt{n_{\text{eff}}(P)/n_{\text{eff}}(D)}$. Two facts are therefore unexplained: $n_{\text{eff}}(P)$ and $n_{\text{eff}}(D)$ scale with rank by the same exponent (0.83 and 0.81), and the ratio of the two per-nuclear-norm loss changes is close to rank-free from r32 to r256. The value of the exponent does not enter.
- **Why $c$ is rank-free within an optimizer**, and why it differs $14\times$ between PoLoRA and AdamW.
- **Why the Frobenius norm**, which sums over directions, matters and not the per-direction size $\|U\|_2$.
- **The whitened operator** that PoLoRA's step uses has not been measured (it needs a run that keeps optimizer state), nor has the top eigenvalue of the preconditioned Hessian against $2/\eta$ (§3.1).
- **Why the MLP factors spread** over many input directions at r256 while the attention factors keep a fixed top curvature (§3.4).

## Reproduce

- Tables of §1.1–1.2: `python scripts/analysis/shared_step_size_table.py`, which writes `results/shared_step_size/{table,probe_runs}.json`. Probe-run params: `params/e3_fp32probe_*.json`. Cosine grids: `params/e3_cosine_*`.
- Constant-lr PoLoRA joint fit: `lora_playground.sstar_collapse` (`load_grid`, `collapse_points(grid, 9000)`, `fit_shared_sstar`).
- Base model (§1.3): `python scripts/analysis/e4_topdown_readout.py` (reads `logs/e4_reduce_qwen05_*` for r16 and `logs/e4{b,c}_qwen05_*_r256` for r256; params `params/e4_reduce_qwen05_{pretrained,randinit}.json`, `params/e4{b,c}_qwen05_{pretrained,randinit}_r256.json`). It prints the ladders, the vertex $\bar S^*$ and the jitter range.
- Module split (§1.4): `python scripts/analysis/e5_modsplit_readout.py` (reads `logs/e5_modsplit_*`; params `params/e5_modsplit_{attn,mlp}_r{16,256}.json`). The same-horizon full-model row is `collapse_points(load_grid(), 2000)`. Per-subset medians: `shared_step_size_by_module.py`.
- Swap test (§2.2): `scripts/sweep/sweep_swap_test.sh`, `params/e3_swap_llama32_openmath_r{256,16}.json`, then `python scripts/analysis/swap_test_table.py <group>` → `results/swap_test/<group>.json`.
- Floor test (§2.3): `scripts/diag/update_noise_run.py --floor`, then `python scripts/analysis/floor_test_bracket.py` → `results/floor_test/bracket.json`. EMA fit: `scripts/analysis/ema_floor_fit.py` → `results/ema_floor/fit.json`.
- Drained pairs (§2.4): `scripts/sweep/drain_adapter_task.sh`. Truncation: `scripts/analysis/real_river_loss.py` → `results/real_river/e9_*.json`. Per-direction gain: `scripts/analysis/real_direction_rate.py` → `results/real_river/e9_direction_rate.json`. Curvature along $P$ and $D$: `scripts/analysis/real_river_valley.py` → `results/real_river/e9_river_valley.json`.
- Per-direction structure (§2.5): `scripts/analysis/real_per_direction.py` → `results/real_river/perdir/`; `scripts/analysis/perdir_powerlaw.py` → `results/real_river/perdir_powerlaw.json`; `scripts/analysis/pd_subspace_overlap.py`; `scripts/analysis/per_direction_physics.py` → `results/real_river/physics_r*.json`.
- Stationarity reading of the probe (§3.1): `python scripts/analysis/loss_delta_stationarity.py <log groups> --json results/shared_step_size/loss_delta_stationarity.json`.
- Activation-weighted size (§3.2): `python scripts/diag/update_noise_run.py <source log> <ckpt> <out.json> --act 32`. Results are in `results/activation_step/`.
- Noise test (§3.3): `python scripts/diag/update_noise_run.py <source log> <ckpt> <out.json> 16 4,1`. Results are in `results/update_noise/`.
- Real-model input spectrum (§3.4): `python scripts/diag/lora_input_spectrum.py --adapter /mnt/ceph/users/nghosh/lora_ckpt/_gradspec/<adapter> --out results/lora_input_spectrum/<adapter>.json`, results `results/lora_input_spectrum/polora_r{16,256}_step{5500,4750}.json`.
- Toys (§4):
  - linear: `scripts/toy/toy.py shared`, `scripts/toy/toy.py shared_deep`, probes `shared_sstar_probe.py`, results in `results/toy/`;
  - cross-entropy: `scripts/toy/toy.py shared_ce`, `scripts/toy/toy.py shared_cenorm` (serves both former cenorm scripts; logs the window-averaged probe, telescoping check, noise fraction, drift and noise curvature, $\Sigma_x$ spectrum fields and the step-energy split); results `results/toy/cenorm_*.json`, `abl_*.json`, `c2_*.json` (SGD: `c2_sgd_none_g1e-4to1e-2.json`, `c2s_sgd_none_spec{,_r1,_r256}.json`), `c3_sgd_none_xiso_g1e-6to1e-2.json` (isotropic), `c4_signsgd_none{,_r1,_r256}.json`, `c5_signsgd_nomom{,_r1,_r256}.json`, `c6_sgd_none_usplit_r{1,4,16,64,256}.json` (step-energy split);
  - rank exponents: `python scripts/toy/toy_exponents.py <json>`; time to reach $t^* \approx \tfrac12$: `python scripts/toy/t_edge.py` → `results/toy/t_edge_c2s_c6_c5.txt`;
  - polar-step toys: `scripts/toy/toy.py nonlinear_h2`, `scripts/toy/toy.py deep`, launchers and readouts in `scripts/toy/fan/` (`ansatz_check.py`, `floor_readout.py`), results `results/toy/fan/` and `results/toy/kdsplit/`.
