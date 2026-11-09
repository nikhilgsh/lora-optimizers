# Shared optimal step size $\bar S^*$ across LoRA rank

Status as of 2026-11-08. Llama-3.2-1B on OpenMathInstruct-2 (`packed_v1.1`), seed 0, 9000 steps.
All numbers are single-seed. Regenerate the tables with
`python scripts/analysis/shared_step_size_table.py`, which writes `results/shared_step_size/{table,probe_runs}.json`,
and with `lora_playground/sstar_collapse.py` for the constant-lr PoLoRA fit.

## Definitions

- $U = B_0\,\mathrm dA + \mathrm dB\,A_0$ is the first-order merged update of one optimizer step for one LoRA pair.
  Here $A \in \mathbb R^{r\times d_{in}}$ and $B \in \mathbb R^{d_{out}\times r}$, and the raw factors are used ($\alpha/r = 1$).
- $S(t) = \eta(t)\cdot\operatorname{median}_\ell \|U_\ell\|_F/\eta(t)$ is the median over the 112 LoRA pairs.
  It has two sources, and they agree to 3% at PoLoRA r16 $\eta^*$ (0.0287 vs 0.0297):
  - event `merged_step` (`train.py`, measured from parameter deltas, any optimizer);
  - for the constant-lr PoLoRA grid, event `optim_step` field `product_tangent_over_lr_median` (`optim.py`).
- $\bar S$ is the mean of $S(t)$ over the run.
- $\bar S^*$ is the $\bar S$ minimizing final eval loss. It is read off a quadratic in $\log\bar S$ through the 3 runs around the minimum.
  The constant-lr PoLoRA value instead comes from `sstar_collapse.fit_shared_sstar`, a joint fit with shared $\log S^*$ and per-rank floor and curvature.
- $\|U\|_2$ is the spectral norm, and $\mathrm{srank} = \|U\|_F^2/\|U\|_2^2$. Both come from event `merged_spectrum`, as medians over pairs.
- Loss along the step, with $f(t) = \ell(\theta + tU) - \ell(\theta) \approx a t + b t^2$:
  - $a = 4\Delta\ell(\tfrac12) - \Delta\ell(1)$ and $b = 2(\Delta\ell(1) - 2\Delta\ell(\tfrac12))$;
  - these come from event `loss_delta` (`--loss_delta_probe_fp32`, 32 fixed held-out sequences, every 100 steps, every 50 in `e5_modsplit_*`, steps $\ge 1000$);
  - $t^* = -\bar a/(2\bar b)$ is the line-search minimum along the step, in units of the step;
  - $\kappa_u = 2\bar b/\bar S^2$ is the curvature along the step per unit $S^2$.
- Update noise, from `lora_playground/update_noise.py`:
  - reload one checkpoint 16 times and take one step on fresh microbatches each time;
  - $N$ is the between-draw RMS scatter of $U$ per pair, and $\mathrm{signal} = \|\mathbb E\,U\|_F$, bias-corrected;
  - the reported ratio is the median of $N/\mathrm{signal}$.
- Activation-weighted size, from `lora_playground/activation_step.py`, over 57,688 held-out tokens $x$:
  - $\mathrm{act} = \sqrt{\mathbb E_x\|Ux\|^2}$;
  - $\mathrm{align} = \mathrm{act}^2/(\|U\|_F^2\,\mathbb E\|x\|^2/d_{in})$, which is 1 when $U$ ignores the input covariance.

## 1. $\bar S^*$ is shared across rank within an (optimizer, schedule) pair

| optimizer | schedule | rank: $\bar S^*$ | best final loss per rank |
|---|---|---|---|
| PoLoRA (`kl-diag-polar-lora`) | constant | r16 0.0296, r32 0.0281, r64 0.0294, r128 0.0290, r256 0.0300 (joint fit 0.0294) | 0.4152, 0.3993, 0.3852, 0.3743, 0.3643 |
| PoLoRA | cosine | r16 0.054, r256 0.051 | 0.4062, 0.3496 |
| PoLoRA, quarter batch (`grad_accum 1`) | constant | r16 0.0177, r256 0.0176 | 0.4533, 0.4148 |
| Dimuon (`dimuon-lora`) | constant | r64 0.0145, r128 0.0130 | 0.3971, 0.3833 |
| Dimuon | cosine | r16 0.039, r256 0.031 | 0.4039, 0.3498 |
| AdamW | constant | r16 0.0138, r256 0.0116 | 0.4213, 0.3816 |
| AdamW | cosine | r256 0.032 | 0.3549 |

- $\bar S^*$ differs between optimizers and between schedules, so the transfer rule (match $\bar S$) holds only within one optimizer and one schedule.
- Fit caveats:
  - the Dimuon constant grids have 3 points each;
  - Dimuon r16 cosine has a flat minimum, and its grid spacing is about $2\times$ in $\bar S$;
  - AdamW cosine diverged at $\eta = 5.5\times10^{-4}$, which is not one of the 3 fit points.
- $\bar S$ does not determine the loss across schedules. At r256, PoLoRA constant $\eta^*$ ($\bar S = 0.027$) reaches 0.3643, while cosine at $\eta = 0.03$ ($\bar S = 0.031$) reaches 0.3529.

## 2. The shared quantity is $\|U\|_F$, not $\|U\|_2$

Values at steps $\ge 1000$, from the fp32 probe runs (`logs/e3_fp32probe_*`).

| run | $\eta$ | $\bar S = \|U\|_F$ | $\|U\|_2$ | srank | final loss |
|---|---|---|---|---|---|
| PoLoRA full r16 ($\eta^*$) | 1.76e-2 | 0.0297 | 0.0070 | 17.8 | 0.4150 |
| PoLoRA full r256 ($\eta^*$) | 1.16e-2 | 0.0282 | 0.0024 | 121 | 0.3640 |
| PoLoRA quarter r16 ($\eta^*$) | 1e-2 | 0.0174 | 0.0042 | 17.4 | 0.4533 |
| PoLoRA quarter r256 ($\eta^*$) | 5.5e-3 | 0.0167 | 0.0015 | 125 | 0.4148 |
| quarter r16, $\tfrac12\eta^*$ / $2\eta^*$ | 5e-3 / 2e-2 | 0.0088 / 0.0337 | 0.0022 / 0.0080 | 15.9 / 18.3 | 0.4575 / 0.4572 |
| quarter r256, $\tfrac12\eta^*$ / $2\eta^*$ | 2.75e-3 / 1.1e-2 | 0.0103 / 0.0266 | 0.0010 / 0.0023 | 127 / 119 | 0.4188 / 0.4185 |

- At $\eta^*$, $\|U\|_F$ matches within $1.05\times$ across ranks, while $\|U\|_2$ differs $2.9\times$.
- srank depends on rank and not on $\eta$. Changing $\eta$ scales the step per direction but does not change how many directions it uses.

## 3. Explanations tested and ruled out

**(a) A fixed line-search minimum $t^*$ at the optimum.** Ruled out. $t^*$ sits in 0.5–0.8 at every $\eta$, both on and off the optimum (90% bootstrap CI over steps):

| run | $t^*$ |
|---|---|
| PoLoRA full r16 / r256 ($\eta^*$) | 0.60 [0.45, 0.75] / 0.78 [0.61, 0.95] |
| AdamW full r256 ($\eta^*$) | 0.64 [0.51, 0.77] |
| PoLoRA quarter r16, $\tfrac12\eta^*$ / $\eta^*$ / $2\eta^*$ | 0.70 / 0.66 / 0.61 |
| PoLoRA quarter r256, $\tfrac12\eta^*$ / $\eta^*$ / $2\eta^*$ | 0.48 / 0.48 / 0.52 |

- Why $t^*$ stays put: $a + b = \Delta\ell(1)$ is the probe's own per-step loss change, so $t^* = \tfrac12 - \mathrm{drift}/(2\bar b)$ with $\mathrm{drift}$ the mean per-step change of the probe set's loss (`loss_before_mean` at the last probe minus the first, per step). Every rate descends slowly, $\mathrm{drift} = -1$ to $-2.5\times10^{-5}$ per step, while $\bar b \propto \bar S^{0.9}$, so $t^*$ is $\tfrac12$ plus a small positive term that is largest at the slowest rates; the $t^*$ implied by the drift alone is 0.51–0.72 in every cell, and the probe's mean $\Delta\ell(1)$ agrees with the probe set's own drift with $z$ of rms 0.95 over 29 fp32-probe runs (`scripts/analysis/loss_delta_stationarity.py` → `results/shared_step_size/loss_delta_stationarity.json`; the e5 attention-only r16 cells with $t^* < \tfrac12$ are $z = 1.4$–2.7). Per-probe $\Delta\ell(1)$ scatters 1–5$\times$ $\bar b$, so a 21-probe window resolves $t^*$ only to about $\pm 0.3$.
- $\kappa_u \propto 1/\bar S$ follows from the same identity: $\bar b \approx -\bar a$, and the first-order gain per unit step $-\bar a/\bar S$ is rate-free (log-slope against $\bar S$ between $-0.38$ and $+0.04$ on the six fp32 ladders), so $\kappa_u = 2\bar b/\bar S^2$ has log-slope $-0.97$ to $-1.34$. A self-tuned curvature is not needed.

**(b) Output change $\mathrm{act}$.** Ruled out as the shared quantity. One step from a checkpoint at $\eta^*$, full batch:

| run | $\|U\|_F$ | act | align |
|---|---|---|---|
| PoLoRA r16 | 0.0295 | 0.0216 | 4.5 |
| PoLoRA r256 | 0.0273 | 0.0077 | 1.05 |
| AdamW r256 | 0.0114 | 0.0093 | 8.1 |

- act differs $2.8\times$ across PoLoRA ranks. The r16 step loads onto high-variance input directions; the r256 step does not.

**(c) Minibatch noise with the simplest trade-off model.** Not supported. The model is $\Delta\ell \approx -gS + \tfrac12 hS^2(1 + N^2/\mathrm{signal}^2)$, which gives $S^* \propto 1/(1 + N^2/\mathrm{signal}^2)$.

| | $N/\mathrm{signal}$, full → quarter batch (same checkpoint) | predicted $S^*_{1/4}/S^*_{1}$ | measured |
|---|---|---|---|
| PoLoRA r16 | 1.03 → 2.03 | 0.40 | 0.59 |
| PoLoRA r256 | 1.01 → 1.67 | 0.53 | 0.59 |

- At $\eta^*$, $N/\mathrm{signal}$ is equal across ranks (1.03 vs 1.01). But the model predicts different batch-size shifts for the two ranks, while the measured shift is identical.
- AdamW r256 has $N/\mathrm{signal} = 0.48$ at full batch.
- Caveat: the quarter-batch noise was measured on checkpoints reached by full-batch training.

**Why single-step diagnostics cannot locate $\eta^*$.**
- At a fixed optimizer state, the PoLoRA step is $U = \eta f(\text{state})$.
- So every ratio of step quantities ($t^*$ given $\kappa_u \propto 1/S$, $N/\mathrm{signal}$, align) depends on $\eta$ only through the trajectory's state.
- For that reason an off-optimum noise test (PoLoRA full batch at $\tfrac12\eta^*$ and $2\eta^*$) was dropped before it finished.

**(d) Swap test: which part of a run's loss offset survives a switch to $\eta^*$.** Phase 1 trains `swap_step` steps at $\eta_1$, phase 2 resumes that checkpoint at $\eta_2 = \eta^*$ (`--resume_override_lr`) for 2000 more steps, r256, full batch.
- $\mathrm{off}(t) = \ell_{\text{swapped}}(t) - \ell_{\eta^*}(t)$ against the un-swapped $\eta^*$ run at the same step; $\mathrm{off}_0 = \ell_{\eta_1}(\text{swap}) - \ell_{\eta^*}(\text{swap})$ is the offset carried into the swap.
- Fit $\mathrm{off}(t) = \mathrm{off}_\infty + (\mathrm{off}(t_1) - \mathrm{off}_\infty)\,e^{-(t-t_1)/\tau}$ anchored at the first eval after the swap, $\tau$ on a grid, $\mathrm{off}_\infty$ in closed form; $f_\infty = \mathrm{off}_\infty/\mathrm{off}_0$.

| cell (r256) | $\mathrm{off}_0$ | off at +250 / +1000 / +2000 | $\tau$ (steps) | $\mathrm{off}_\infty$ |
|---|---|---|---|---|
| PoLoRA 0.003 → 0.0116 at 1000 | +0.013 | +0.031 / +0.015 / +0.009 | 730 | +0.007 ($f_\infty = 0.53$) |
| PoLoRA 0.03 → 0.0116 at 1000 | +0.009 | −0.008 / −0.009 / −0.006 | unresolved | lead, slow drift |
| AdamW 3e-5 → 7.6e-5 at 3000 | +0.020 | +0.033 / +0.025 / +0.019 | 1740 | +0.010 ($f_\infty = 0.52$) |
| AdamW 1.7e-4 → 7.6e-5 at 3000 | +0.005 | −0.013 / −0.016 / −0.014 | immediate | −0.015 (flat lead) |

- Reading: the offset of a run at $\eta' \ne \eta^*$ is $\Delta(S) = \mathrm{floor}(S) - \mathrm{lead}(S, t)$. The floor is shed within 250 steps of a rate drop (both high arms sit below the $\eta^*$ run at the first eval, by 0.017 for PoLoRA and 0.020 for AdamW). The lead, the head start or deficit the early trajectory built, relaxes on 700–1700 steps and only halfway ($f_\infty \approx 0.5$ for both optimizers); the AdamW lead stayed flat for 2000 steps.
- $S$ at a fixed $\eta$ is a trajectory property with opposite sign per optimizer: after the swap the PoLoRA high arm steps 18% below the $\eta^*$ run (0.0251 vs 0.0305, mean over steps $\ge 2000$) and the AdamW high arm 22% above (0.0131 vs 0.0107).
- Same design at r16 (`params/e3_swap_llama32_openmath_r16.json`, swap at 1000 to $\eta^* = 0.0176$; phase 1 reproduced each arm's reference to within 0.0003):

| cell (r16) | $\mathrm{off}_0$ | off at +250 / +1000 / +2000 | $\tau$ (steps) | $\mathrm{off}_\infty$ |
|---|---|---|---|---|
| PoLoRA 0.003 → 0.0176 | +0.0275 | +0.030 / +0.015 / +0.009 | 615 | +0.008 ($f_\infty = 0.28$) |
| PoLoRA 0.03 → 0.0176 | +0.0004 | −0.0056 / −0.0040 / −0.0017 | unresolved | lead, decaying |
| PoLoRA 0.1 → 0.0176 | +0.0186 | −0.0049 / −0.0047 / −0.0017 | unresolved | lead, decaying |

- Finite differences against the $\eta^*$ run, with $S_1$ the mean $S$ over the first 1000 steps at the arm's rate, $S^*$ the same at $\eta^*$, $\Delta S = S_1 - S^*$; for the high arms $\mathrm{lead} = -\mathrm{off}(+250)$ and shed floor $= \mathrm{off}_0 - \mathrm{off}(+250) = F(\eta_1) - F(\eta^*)$; for the low arm the progress deficit lies in $[\mathrm{off}_0, \mathrm{off}_0 + F(\eta^*)]$ because $F(\eta_{\text{low}}) - F(\eta^*) \in [-F(\eta^*), 0]$ ($F(\eta^*)$ from §3(e)). Single seed.

| arm | $S_1/S^*$ | lead | lead / $\Delta S$ | lead / $\log(S_1/S^*)$ | shed floor / $\Delta S$ | shed floor / $\log(S_1/S^*)$ |
|---|---|---|---|---|---|---|
| r16 0.03 | 1.64 | 0.0056 | 0.29 | 0.0114 | 0.31 | 0.012 |
| r16 0.1 | 4.31 | 0.0049 | 0.05 | 0.0034 | 0.23 | 0.016 |
| r256 0.03 | 1.86 | 0.0081 | 0.23 | 0.0130 | 0.48 | 0.028 |

| low arm | $S^*/S_1$ | deficit bracket | per $\log(S^*/S_1)$ | per $\Delta S$ |
|---|---|---|---|---|
| r16 0.003 | 5.0 | 0.0275 – 0.034 | 0.017 – 0.021 | 1.1 – 1.4 |
| r256 0.003 | 2.8 | 0.013 – 0.020 | 0.013 – 0.020 | 0.5 – 0.8 |

- The progress half (hidden lead above $S^*$, deficit below) is consistent with rank-free per unit $\log S$; the floor half is not ($2.3\times$ per unit $\log S$, $1.5\times$ per unit $S$). The lead saturates: the r16 0.1 arm carries no more lead than the 0.03 arm. The low arm's rise after the switch up to $\eta^*$ (0.0027 at r16, 0.0184 at r256, the latter above the whole $\eta^*$ floor) is a switch-up transient, so $\mathrm{off}(+250)$ does not isolate the low arm's lead. Relaxation is faster at r16: low-arm $\tau$ 615 with $f_\infty = 0.28$ against 730 and 0.53 at r256, and the high-arm lead is 0.0017 by +2000 against 0.006 at r256.
- Scripts: `scripts/sweep/sweep_swap_test.sh`, `params/e3_swap_llama32_openmath_r{256,16}.json`, `scripts/analysis/swap_test_table.py <group>` → `results/swap_test/<group>.json`.

**(e) Floor test: the noise floor at $\eta^*$, drained by dropping the rate.** Resume the $\eta^*$ checkpoint of the probe run at $\eta^*/10$, eval every 25 (r16) or 50 steps, and bracket the drained floor $F$ against the run the checkpoint came from (`ref`, resolved from the checkpoint's `meta.json`):
- $\mathrm{upper}(t) = \mathrm{ref}(t_0) - \mathrm{floor}(t)$ and $\mathrm{lower}(t) = \mathrm{ref}(t) - \mathrm{floor}(t)$, $t_0$ the resume step; the second subtracts the reference's own descent and exists only at its eval steps.
- $c = \mathbb E\|U_{\text{noise}}\|_F^2 / (4 F \eta)$, with the noise energy summed over the 112 pairs from the update-noise probe at the same checkpoint (momentum as checkpointed, `grad_accum` 4). For an isotropic quadratic with noise covariance $C$ and preconditioner $P$, $F = \eta\,\mathrm{tr}(PCP)/(4B)$ and $c\,\eta = \mathrm{tr}(PCP)/\mathrm{tr}(PC)$.

| run (resume step) | $F$ at +250 steps [lower, upper] | $c$ |
|---|---|---|
| PoLoRA r16 (6500) | 0.0053 – 0.0062 | 111 – 130 |
| PoLoRA r256 (5250) | 0.0062 – 0.0072 | 116 – 134 |
| AdamW r256 (5750) | 0.0095 – 0.0099 | 1690 – 1760 |

- Within PoLoRA the floor at the shared $\bar S^*$ is rank-free to 15%, and $c$ is the same at both ranks. Across optimizers $c$ differs $14\times$ while $\bar S^*$ differs $2.5\times$, so $c$ alone does not set $\bar S^*$.
- Scaling of $F$ with $\eta$, PoLoRA r256/r16 ratio: $F \propto \mathbb E\|U_{\text{noise}}\|_F^2/\eta$ predicts 1.21 against the measured 1.0–1.36; $1/\eta^2$ gives 1.84 and $\eta^0$ gives 0.80, both outside the bracket.
- Caveat on $c$: it summarizes a nonlinear step map, not a preconditioner eigenvalue. One-step scatter with momentum off is only $2\times$ the scatter with momentum on for PoLoRA, and the linear momentum-EMA model ($F_{\text{single}}/F_{\text{true}} = (1-\beta_1)^2$) is off by $10^4$.
- EMA floor at unchanged $\eta^*$: $F_{\text{EMA}}(t) = \ell(w_t) - \ell(\bar w_t)$, with $\bar w_t$ the bias-corrected exponential moving average of the merged weights at $\beta = 0.995$, from the same snapshots trained on at $\eta^*$ (`results/ema_floor/polora_full_r{16,256}.out`, event `ema_eval`, run on L40S). At matched steps after $t_0$ it sits at or above the lr/10 drop $\mathrm{upper}(t)$ and agrees with it to about 10%, so the rate drop releases nothing beyond the noise floor. At $\beta = 0.99$ the r16 point at +300 ties the drop (0.0066) and the r256 point sits below it (0.0074 vs 0.0078), as a 100-step average under-averages the slow modes. Both curves still rise at +300, so every $F$ quoted here is a lower bound and every $c$ an upper bound.

| steps after $t_0$ | r16 $F_{\text{EMA}}$ / lr10 drop | r256 $F_{\text{EMA}}$ / lr10 drop |
|---|---|---|
| 100 | 0.0045 / 0.0041 | |
| 150 | | 0.0059 / 0.0055 |
| 200 | 0.0064 / 0.0056 | |
| 250 | | 0.0077 / 0.0072 |
| 300 | 0.0071 / 0.0066 | 0.0081 / 0.0078 |

- Drain time against curvature, $F$ vs $b\tau/2$ with $b$ the curvature along the step (Definitions): inconclusive. A single-$\tau$ fit of the lr/10 rows to $F(1 - e^{-t/\tau})$ gives $\tau$ = 97–117 (r16) and 135–161 (r256); a single-$\tau$ Ornstein–Uhlenbeck fit to the EMA curve (`scripts/analysis/ema_floor_fit.py` → `results/ema_floor/fit.json`) gives 47–53 and 60–65 with $F$ = 0.0100–0.0111 and 0.0125–0.0136. The floor has more than one timescale, so $F/(b\tau/2)$ spans 0.95–3.5 at r16 depending on which $\tau$ is used.
- Provenance: the floor runs were executed on the local RTX A6000 (`scripts/diag/update_noise_run.py --floor`, from the checkpoints in `/mnt/ceph/users/nghosh/lora_ckpt/noise_test_snapshots`); the bracket is `scripts/analysis/floor_test_bracket.py` → `results/floor_test/bracket.json`.

## 4. Open

- $\bar S^*$ is where $\mathrm d\,\mathrm{floor}/\mathrm dS = \mathrm d\,\mathrm{lead}/\mathrm dS$. The floor at $\bar S^*$ is rank-free within PoLoRA (§3(e)). Over a 1.6–1.9× jump in $S$ the lead and floor slopes are the same order at both ranks (lead 0.29 / 0.23, floor 0.31 / 0.48 per unit $S$, §3(d)), but which unit is rank-free differs between the two halves (progress per $\log S$, floor in neither), and a single seed with 1.6–4× jumps cannot pin either slope at $S^*$; a ladder at 1.2–1.4× $S^*$ would.
- Why $c$ is rank-free within an optimizer, and why it differs $14\times$ between PoLoRA and AdamW, is open.
- Why does the Frobenius norm, which sums over directions, matter rather than the per-direction size $\|U\|_2$?
- Why the real progress rate $\beta$ and the floor coefficient $q$ rise together with rank (1.14–1.56 and 1.38–2.67, §5): r256 descends its river faster in $\log t$ and also has steeper walls along the floor displacement.

## 5. Closed form, toy program, and the edge of stability

**Ansatz.** Near the optimum, with $x = \log S$: $L(S) = a_r - \beta_r\,x + q_r S^2$, where $\beta_r$ is the progress per unit $\log S$ (the undecayed hidden lead of a swap arm per $\log(S_1/S^*)$, §3(d)) and $q_r = F/S^2$ is the floor per unit $S^2$ (§3(e)). Then $S^* = \sqrt{\beta/2q}$ and $\mathrm d^2L/\mathrm d x^2 = 2\beta$ at the optimum. No number from the final-loss grid enters.

| run | $\beta$ | $q$ | $S^*$ predicted | $\bar S^*$ measured | bowl curvature predicted / fit |
|---|---|---|---|---|---|
| PoLoRA r16 | 0.0114 | 7.4 | 0.028 | 0.0296 | 0.023 / 0.017 |
| PoLoRA r256 | 0.0130 | 10.2 | 0.025 | 0.0300 | 0.026 / 0.027 |
| AdamW r256 | 0.0148 | 72 | 0.0101 | 0.0116 | — |

- $S^*$ is rank-free iff $\beta_r/q_r$ is: from r16 to r256 $\beta$ rises $1.14\times$ and $q$ $1.38\times$. With the stationary floor $F = c N^2/(4\eta)$ and $N = fS$ ($f$ the noise fraction), $q = c f^2/(4\eta)$, so $q_{256}/q_{16} = \eta^*_{16}/\eta^*_{256} = 1.52$ predicted against 1.38 measured. The same identity predicts the batch-size shift: $f^2 \propto 1/B$ at fixed state gives $S^*_{1/4}/S^*_1 = \sqrt{N^2_1/N^2_{1/4}}$ = 0.51 (r16) and 0.61 (r256) from the same-checkpoint noise probes (§3(c)), against the measured 0.59 at both ranks.
- Soft spot: the $S^2$ floor law. The shed-floor finite differences give exponents 1.1–1.4 (r16) and 2.0 (r256); with exponent 1.3 the r16 prediction moves to 0.038.
- Where the rank cancels, written out: $\eta^* = 2\beta/(c f^2 g^2)$ and $S^* = 2\beta/(c f^2 g)$ with $g = S/\eta$ the step's Frobenius per unit rate ($g^* = 1.68$ at r16, 2.55 at r256). Why $\beta_r \propto g_r$ is the open mechanism.

**Toy model** (`scripts/toy/shared_sstar_toy.py`, `shared_sstar_deep.py`, probes `shared_sstar_probe.py`, results in `results/toy/`): a linear teacher $W^*$ with power-law spectrum (exponent $\alpha$) and input covariance $\Sigma_x \propto k^{-1}$, a LoRA student $W_0 + BA$ trained with Adam or the whitened polar step of `CurvatureWhitenLoRA`, minibatch input sampling plus label noise, $d = 4096$, $r \in \{4, 16, 64\}$.
- Gate: a configuration is read only if every rank is still log-linear in $t$ with a constant cross-rank slope ratio (real: 0.7–0.9 for r16/r256 over 500–9000). At $d \le 1024$ the low ranks hit the rank-$r$ approximation ceiling and the sharing decays with $T$; at $d = 4096$ the gate passes.
- Reproduced: $\bar S^*(T)$ rank-free in exponent at every $T$ for Adam ($-0.01$ to $-0.11$) and for the whitened polar step ($+0.12$ to $-0.12$), with $\eta^* \propto r^{-0.4}$ to $r^{-0.6}$; the ansatz with two-sided $\beta$ predicts the toy optimum to 0.86–1.09 at every rank; the quarter-batch shift 0.44 / 0.45 / 0.58 (mean 0.49, ansatz 0.50, real 0.59); the noise fraction $N/\mathrm{signal} = 0.48$ at every rank and rate, equal to real AdamW's 0.48; the floor's drain time growing with rank; with two jointly trained LoRA layers, an early spread of 1.11.
- Not reproduced: the curvature along the step, $\kappa_u \propto S^{-1.1}$ in the real runs, rises with $S$ in every toy (fixed quadratic landscape); $t^*$ is not in a band; $c$ is $O(1)$ against 111–134 (PoLoRA) and $\sim 1700$ (AdamW); the late spread is 1.5 against 1.07.
- The linear toy's route to the sharing differs from the real one: its $q$ is flat in $r$ with $c \propto 1/\eta^*$, and its $\beta$ stays bounded because the up-swap lead saturates at high rank (stiff directions oscillate), while the real runs have $c$ flat, $q \propto 1/\eta^*$, and $\beta_{\text{up}}/\kappa = 0.37 / 0.34$ with no saturation.

**Cross-entropy toy** (`scripts/toy/shared_sstar_ce.py`, `shared_sstar_cenorm.py`, `shared_sstar_cenorm2.py`; results `results/toy/cenorm_*.json`, `abl_*.json`, `c2_*.json`, `c3_*.json`): $z = V(W_0 + BA)x$ with a fixed random readout $V$, labels sampled from a teacher $W_0 + D^*$ of the same form (teacher entropy 0.39 nats, initial KL 0.42, as the real runs' floor), population loss $\mathrm{KL}(\text{teacher}\,\|\,\text{student})$, $d = K \in \{1024, 2048\}$, $r \in \{4, 16, 64\}$, optional RMSNorm after the adapted layer.
- Reproduced: $\bar S^*$ rank-free for Adam (exponent $+0.01$ to $+0.10$ at $d = 2048$, spread 1.15–1.43 over $T = 100$–3000; $\eta^* \propto r^{-0.44}$) with or without the normalization, and for SGD with momentum ($\bar S^*$ 0.0083 / 0.0079 / 0.0083 at $T = 100$, $\eta^* \propto r^{-0.5}$); the cross-rank slope-ratio gate (1.10 / 1.00 / 0.69); $t^* \approx 0.5$ at and above $S^*$.
- What is ruled out as the carrier: (i) curvature regulation — along the factor path $\kappa$ is two plateaus, $\approx 5$ for $S \le S^*/10$ and $0.7$–$1.0$ from $S^*$ to $10 S^*$, with $S^*$ at the foot of the crossover; SGD shares with no consistent $\kappa$ fall at all. (ii) normalization or weight-scale growth — the no-norm toy shares equally, and $\|W_0 + BA\|_F$ is constant to 0.3\% below $6 S^*$, bounding any scale effect on $\kappa$ at $4.2\times$ against the $7\times$ fall.
- Spectrum dependence: a flat teacher spectrum ($\alpha = 0$) weakens the sharing to $\bar S^* \propto r^{+0.13}$, spread 1.4–1.5 (Adam, $d = 1024$), so the rank cancellation is not forced by the loss alone.
- SGD with momentum (`c2_sgd_none_g1e-4to1e-2.json`): the loss-optimal rate is set by the input-side curvature of the $B$ factor's update, $\eta^*\,\lambda_{\max}(A_T\Sigma_xA_T^\top)$ being the same number across ranks at every $T$ (exponent in $r$ between $-0.19$ and $0.00$ over $T = 100$–3000, against $-0.46$ to $-0.66$ for $\eta^*$ alone); the products with $\lambda_{\max}(B^\top MB)$ and $\lambda_{\max}(M)$ are not rank-free. The up-side excess loss grows as $\eta^{2.7\text{--}3.8}$, the $2/(2-\eta\lambda)$ divergence of a run sitting at a fixed fraction of its stability edge. The rank cancellation written out: $S^* = C\,g/\lambda_{\max}(A_T\Sigma_xA_T^\top)$ with $C$ rank-free, $g = S/\eta \propto r^{0.43\text{--}0.47}$ and $\lambda_{\max}(A_T\Sigma_xA_T^\top) \propto r^{0.29\text{--}0.65}$, both functions of the adapted $A_T$; their ratio has exponent $-0.18$ to $+0.09$. The step-composition reading of $\kappa$ is dead: the noise fraction $f^2 = 0.17$ is flat in $S$ and the curvature along the drift and the noise directions coincide; $\kappa$ along the step has its minimum at $S^*$ (r4: $1.64 \to 0.83 \to 1.6$, r16: $1.23 \to 0.56 \to 1.2$, r64: $1.06 \to 0.40 \to 1.34$). Rank extension $r \in \{1, 4, 16, 64, 256\}$ (`c2s_sgd_none_spec{,_r1,_r256}.json`): the law $\eta^*\lambda_{\max}(A_T\Sigma_xA_T^\top) = \text{const}$ holds to $\pm 20\%$ over the full range while $\eta^*$ spans $10\times$, and $\lambda_{\max}$ is a single spike $\lambda_1\|A_Tq_1\|^2$ on $\Sigma_x$'s top direction (68–92\%), with $\|A_Tq_1\|^2 \approx r/d + 0.012$: alignment-dominated below $r = 16$, random-overlap-dominated ($\propto r$) above. So the toy's $\bar S^*$ sharing is a coincidence of $r = 4$–64 at $d = 1024$; $\bar S^*$ rises from r1 to r4 and falls $\propto r^{-0.29}$ from r64 to r256. Isotropic $\Sigma_x$ gives no usable optimum at $d = 1024$ in 3000 steps (`results/toy/c3_sgd_none_xiso_g1e-6to1e-2.json`): over a rate grid of $10^{-6}$–$10^{-2}$ the loss moves from 0.420 to at best 0.404 and the curves are non-monotone in the rate, so it says nothing about sharing either way.

Where the two sides of $S^* = g\,\eta^*$ live (`c6_sgd_none_usplit_r{1,4,16,64,256}.json`, means over evals 1000–3000 at $\eta^*$): the top input direction $q_1$ carries 1–3\% of $\|U\|_F^2$ and the top 64 directions 9–18\% at every rank, while $g^2$ grows as $r^{0.82}$ in the directions orthogonal to $q_1$. So the edge is set by $q_1$ ($\eta^* \propto 1/(\lambda_1\|A_Tq_1\|^2)$, exact) and the step size by the bulk of the input spectrum ($g \propto r^{0.41}$); $S^* \propto r^{0.41}/\|A_Tq_1\|^2$ with $\|A_Tq_1\|^2 \propto r^{0.47}$ over $r = 1$–256 is the whole cancellation, and it is numerical, not structural.

signSGD is not the SGD crossover (`c4_signsgd_none{,_r1,_r256}.json`, `c5_signsgd_nomom{,_r1,_r256}.json`): with momentum, $\bar S^*$ at $T = 3000$ is 0.0021 / 0.0052 / 0.0051 / 0.0048 / 0.0043 for $r = 1/4/16/64/256$ (flat over 4–256, spread 1.21; only $r = 1$ is low), and the same shape without momentum; its $\eta^*\lambda_{\max}(A\Sigma_xA^\top) \propto r^{-0.21}$ to $r^{-0.25}$, so the Euclidean edge law is not its law; nor is its cancellation PoLoRA's: at $\eta^*$ its $\kappa_F = 2b/S^2$ (0.85 / 0.75 / 0.63 / 1.05 over $r = 4$–256, no momentum) and $t^*$ (0.62–0.66) are roughly rank-free while $g \propto r^{0.5}$, so $\kappa_F g \propto r^{0.28}$ there against the rank-free $\kappa_F g$ of real PoLoRA.

**Polar-step toys, one and several adapted layers** (`scripts/toy/h2_nonlinear_toy.py`, `scripts/toy/deep_sstar_toy.py`; launchers and readouts in `scripts/toy/fan/`; results `results/toy/fan/`; commits 679c4e2–2bd1ccd). PoLoRA polar step with momentum, $r \in \{16, 256\}$, CE on labels sampled from a teacher $W_0 + D^*$ (spectrum $i^{-\alpha}$), inputs with spectrum $i^{-x_\alpha}$.
- $\bar S^*$ is approximately shared across rank in most settings: $\bar S^*_{256}/\bar S^*_{16} \in [0.77, 1.4]$ in 20 of 27 single-layer settings (one seed each), while $\eta^*_{256}/\eta^*_{16}$ is 0.5–1.0.
- It breaks when r256 has much more to learn than r16 (flat teacher, $\alpha \le 0.5$: 2.5–3.9) or for a steep input spectrum ($x_\alpha = 2$: 1.7–2.2).
- With several adapted layers (depth 4, 5 seeds, 5-point vertex on a $1.2\times$ rate grid) the ratio is 0.63 / 0.69 / 0.81 at $T = 500$ / 1000 / 2000 (real T4000 ladder: 0.59 / 0.66 / 0.78, `results/e8_sstar_mechanism.json`); one layer gives 1.43 / 1.33 at $T = 1000$ / 2000.
- The ansatz holds where sharing breaks (`--drain_steps 500`, rate $\times 0.1$; $P$ = drained loss, $F = L(T) - P$, $\beta = -\mathrm dP/\mathrm d\log S$ and $q = F/S^2$ over $\pm 2$ grid rates; `scripts/toy/fan/ansatz_check.py`, 13 settings, 2–3 seeds): predicted $\bar S^*_{256}/\bar S^*_{16}$ 0.81–2.36 against measured 0.93–2.64, rms of $\log(\text{pred}/\text{meas}) \approx 0.15$; absolute $S^*$ is predicted 20–30% low at both ranks. The two breaks go through different terms: flat teacher through $\beta$ ($\beta_{256}/\beta_{16} = 3.3$–4.5), steep input through $q$ ($q_{256}/q_{16} = 0.16$–0.23). The stationary-floor law $q_{256}/q_{16} = \eta^*_{16}/\eta^*_{256}$ fails here (1.05–1.99 predicted, 0.16–1.06 measured).
- Floor geometry (`floor_geometry` in both toy scripts; `scripts/toy/fan/floor_readout.py`): with $D = BA(T) - BA(\text{drained})$, $q \approx \tfrac12 k_D (\|D\|/S)^2$ plus a first-order term, $k_D$ the eval-loss curvature along $D$. One layer: $(\|D\|/S)^2_{256}/(\cdot)_{16} = 0.47$–0.64 in every setting; $k_D$ ratio tracks the input variance along $D$ (correlation 0.90; also the input variance of $A$'s rows, $\mathrm{tr}(A\Sigma_xA^\top)/\|A\|_F^2$, 0.91), down to 0.25–0.36 at $x_\alpha = 2$. Depth 4: $k_D$ ratio 1.3–2.1 and $q$ ratio 1.1–2.2 (one layer 0.5–0.7), carried by cross-layer terms (cross-layer share of $k_D$ 0.65 at r256 against 0.30–0.47 at r16, 3 seeds; `results/toy/kdsplit/`). The real adapters' input variance of $A$'s rows has ratio 0.67 (median over 112 layers, `results/lora_input_spectrum/`) against the real $q$ ratio 1.38.
- Progress dimension: rank-$k$ truncation of $P_{ab} = BA(\eta_b) - BA(\eta_a)$ between adjacent drained rates, fraction of the loss gain kept. Toy (one layer, `river_geometry`): where $\bar S^*$ is shared, $k = 4$ keeps all of it at both ranks; under a flat teacher r256 keeps 0.28–0.33 at $k = 16$. Real (e9: Qwen2.5-0.5B, r16 at 3e-3 / 6e-3, r256 at 7.5e-4 / 1.5e-3, 2000 steps then 500 at rate $\times 0.1$; `scripts/sweep/drain_adapter_task.sh`, `scripts/analysis/real_river_loss.py`, `results/real_river/e9_*.json`): $k = 1/4/16/64$ keeps 0.12 / 0.30 / 0.37 / 1.00 at r16 ($P$ has rank $\le 32$) and 0.01 / 0.035 / 0.13 / 0.46 at r256. The real progress is not low-dimensional, so the toy's route to a rank-free $\beta$ is not the real one.
- Per-direction rate on the same drained pairs (`scripts/analysis/real_direction_rate.py`, `results/real_river/e9_direction_rate.json`, 24 held-out batches): with $P = \sum_i s_i u_i v_i^\top$ and $G$ the eval-loss gradient at $BA(\eta_a)$, direction $i$ contributes $s_i\rho_i$, $\rho_i = -u_i^\top G v_i$. The first-order gain per unit nuclear norm, $-\langle G, P\rangle/\|P\|_*$, is $7.3\times10^{-6}$ (r16) and $6.6\times10^{-6}$ (r256), ratio 0.90, against 2.7 per unit Frobenius norm; at r256 the gain carried by the top-$k$ directions tracks their share of $\|P\|_*$ (0.02 / 0.03 / 0.11 / 0.40 against 0.01 / 0.04 / 0.13 / 0.41 at $k = 1/4/16/64$). The first-order gain exceeds the measured gain (0.0042 vs 0.0024 at r16, 0.0065 vs 0.0047 at r256). One rate pair per rank.
- River valley on the real model (`scripts/analysis/real_river_valley.py`, `results/real_river/e9_river_valley.json`): at the drained lower-rate adapter, the eval-loss curvature along the progress $P$ is $3.6\times10^{-5}$ (r16) and $1.2\times10^{-4}$ (r256), along the drained floor displacement $D = BA_{\text{pre}} - BA_{\text{drained}}$ it is $5.3\times10^{-3}$ and $1.4\times10^{-2}$: $P$ is 150$\times$ / 110$\times$ flatter, with $\|P\| \approx 16\|D\|$. Adding $P$ changes the loss by $-0.0025$ / $-0.0044$, adding $D$ by $+0.0017$ / $+0.0015$.
- The ansatz from these drained pieces alone ($\bar S$ from the e9 phase-1 logs: 0.00515 at r16 3e-3, 0.00298 at r256 7.5e-4): $\beta$ = gain of $P$ per $\ln(\bar S_b/\bar S_a)$ = 0.0045 / 0.0070 (ratio 1.56); $q = F/\bar S^2$ with $F$ the cost of $D$ = 65 / 173 (ratio 2.67); $\sqrt{\beta/2q}$ = 0.0059 / 0.0045, ratio 0.76 against the measured T2000 ratio 0.78 (`results/e8_sstar_mechanism.json`). Absolute values are about 35% below the grid optimum, as in the toys. $F$ is taken at the lower rate, so $q$ relies on $F \propto S^2$; one rate pair per rank.
- $\beta$ is the loss's log-slope along the river, but it is not rank-free: the slope of $L$ against $\log(\bar S t)$ for $t \ge 1000$ on the T4000 ladders is 0.0103–0.0105 at r16 (flat in rate) and 0.0134–0.0176 at r256 (0.0159 at $\eta^*$), against $\beta$ = 0.0114 / 0.0130 above; $\beta_{256}/\beta_{16}$ is 1.14–1.56 across the three measurements. $\bar S^*$ is shared because $q$ rises with rank by a similar factor (1.38–2.67), and $\bar S^*$ depends only on $\sqrt{\beta/q}$.
- Per-direction structure of progress and floor (`scripts/analysis/real_per_direction.py`, `results/real_river/perdir/`, 16 held-out batches; r16 / r256): per-layer $n_{\text{eff}} = (\|X\|_*/\|X\|_F)^2$ is 22.6 / 226 for $P$ and 24.5 / 229 for $D$; $\|P\|_*$ and $\|D\|_*$ both rise $1.7\times$ (584 → 991, 38.4 → 63.6). Loss change per unit nuclear norm: progress $-4.2\times10^{-6}$ / $-4.6\times10^{-6}$ (ratio 1.10), floor $+4.8\times10^{-5}$ / $+2.6\times10^{-5}$ (ratio 0.54). Both spread over directions in proportion to their singular values (at r256 the top 1/4/16/64 directions of $D$ carry 0.01 / 0.04 / 0.13 / 0.40 of the floor against 0.01 / 0.03 / 0.13 / 0.41 of $\|D\|_*$). Curvature along $D$ is 84% / 89% cross-block (blocks perturbed one at a time), so the cross-layer route of the depth-4 toy is not rank-specific here. Open: why the floor per unit nuclear norm halves at r256.
- Five ranks (e9b adds r32 at 2.2e-3 / 4.4e-3, r64 at 1.7e-3 / 3.4e-3, r128 at 1.3e-3 / 2.6e-3, same two-phase task; `scripts/analysis/perdir_powerlaw.py`, `results/real_river/perdir_powerlaw.json`). Log-log slopes in $r$ over $r = 16$–256: $n_{\text{eff}}$ of $P$ $0.83$ (22.6 / 40.2 / 73.1 / 130 / 226) and of $D$ $0.81$; $\|P\|_F/\bar S$ $-0.02$ (1560–1940) and $\|D\|_F/\bar S$ $0.00$ (110–123); gain per $\|P\|_*$ $-0.02$ (2.6–4.6 $\times10^{-6}$); floor per $\|D\|_*$ 2.6–3.2 $\times10^{-5}$ for $r \ge 32$ with r16 at $4.8\times10^{-5}$, so the halving above is r16 alone; curvature along $P$ $0.41$ and along $D$ $0.32$; cross-block share of the curvature along $D$ 0.84–0.89 at every rank. So the rank sets how many directions progress and floor spread over ($n_{\text{eff}} \propto r^{0.82}$), their Frobenius size is set by $\bar S$ alone, and their loss change per unit nuclear norm is close to rank-free: $\beta$ and $q$ both carry the factor $\sqrt{n_{\text{eff}}}$ through $\|\cdot\|_*$, which cancels in $\sqrt{\beta/2q}$. One rate pair per rank, at fractions of $\eta^*$ that differ by rank. Open: why $n_{\text{eff}} \propto r^{0.82}$, and why the curvature along $P$ and $D$ grows like $\sqrt{n_{\text{eff}}}$.
- $P$ and $D$ share their input-side directions (`scripts/analysis/pd_subspace_overlap.py`; overlap $\|V_{P,k}^\top V_{D,k}\|_F^2/k$ of the top-$k$ right singular subspaces, median over pairs): 0.71 / 0.55 / 0.59 / 0.59 / 0.60 at r16 / 32 / 64 / 128 / 256 ($k$ = 16, 16, 32, 64, 128; random 0.018–0.143). Output side: 0.12 / 0.07 / 0.08 / 0.13 / 0.23, close to random. So progress and floor spread over the same input subspace, which sets their common $n_{\text{eff}}$, and differ in output direction. Why the loss change per unit nuclear norm is close to rank-free for both is not explained by this.
- Per-direction gradient and input variance in that subspace (`scripts/analysis/per_direction_physics.py`, `results/real_river/physics_r*.json`; top-$n_{\text{eff}}$ right singular vectors $V$ of $X$, $\|GV\|_F^2/k$ and $\mathrm{tr}(V^\top\Sigma_xV)/k$ relative to $\mathrm{tr}\,\Sigma_x/d_{\text{in}}$, median over pairs, r16 → r256): for $P$, gradient energy $1.29 \to 0.74 \times10^{-5}$ (slope $-0.20$) and input variance $0.89 \to 0.55$ ($-0.18$); for $D$, $3.17 \to 1.06\times10^{-5}$ ($-0.41$) and $1.59 \to 0.73$ ($-0.29$); random directions $1.7\times10^{-5}$ and 0.98 at every rank. Progress lies on lower-variance inputs than random and the floor at r16 on higher-variance ones, which accounts for r16's higher floor per unit nuclear norm. The per-direction energies are not rank-free, so they do not by themselves explain why the loss change per unit nuclear norm is close to rank-free from r32 to r256.

**Edge of stability.** Islamov et al. (arXiv 2603.05002) define the directional smoothness along the step in the optimizer's own norm, $D = [L(w+\Delta) - L(w) - \langle\nabla L, \Delta\rangle]/(\tfrac12\|\Delta\|^2)$, with descent iff $D \le 2/\eta$; in the one-step probe's terms $D = 2b/\|U\|^2$ and descent iff $t^* = -a/(2b) \ge \tfrac12$. In the probe's terms the descent condition $t^* \ge \tfrac12$ is the per-step descent condition, and §3(a) shows it is the stationarity identity $t^* = \tfrac12 - \mathrm{drift}/(2\bar b)$: every fp32 ladder (full model, quarter batch, attention-only, MLP-only; §3(a) and the module split below) sits at $t^* = 0.5$–0.9 from $\eta^*/4$ to $4\eta^*$, with the excess over $\tfrac12$ set by how fast the run is still descending. The toys read the same way: $t^* \gg 1$ below $S^*$ (still descending at $T$) and $\approx 0.5$ at and above it (at the noise floor), and the grid-best rate at $T = 3000$ first reaches $t^* \le 0.6$ at $T = 1000$–2500 (`scripts/toy/t_edge.py`, `results/toy/t_edge_c2s_c6_c5.txt`). So $t^* \approx \tfrac12$ does not single out $\eta^*$, and the real $\kappa_u \propto S^{-1.1}$ is the same identity in Frobenius units ($\bar b \approx -\bar a$ with $-\bar a/\bar S$ rate-free, §3(a)), not a self-tuned sharpness. What the probe cannot see is a curvature independent of the step; the top eigenvalue of the preconditioned Hessian against $2/\eta$ across rates would be the test of the edge-of-stability reading proper. What does survive from the toys: the time to reach the edge collapses across ranks as a function of $\eta\,\lambda_{\max}(A\Sigma_xA^\top)$ for SGD (spread 1.2–1.6$\times$ against 5–20$\times$ in $\eta$ alone) and not for signSGD (a systematic $r^{-0.2}$ trend), and the SGD toy's $\eta^* \propto 1/\lambda_{\max}(A\Sigma_xA^\top)$ is the Euclidean instance.

**Real model** (`scripts/diag/lora_input_spectrum.py`, `results/lora_input_spectrum/polora_r{16,256}_step{5500,4750}.json`; the $\eta^*$ PoLoRA adapters exported from the floor-test runs' snapshots, $\eta^*_{16}/\eta^*_{256} = 1.52$; 64 held-out openmath batches, 113k tokens; raw curvature only, since the exports hold no whitening state): every LoRA layer's input covariance is a spike plus a heavy tail ($\lambda_1/\lambda_2 \approx 4$–5, $\lambda_1/\bar\lambda \approx 350$–960, effective rank 16–57). The trained $A$ is far from random overlap at both ranks (a PEFT-init random $A$ gives $\lambda_{\max}(A\Sigma_xA^\top)$ ratios r256/r16 of 10–16; the trained ratio is 0.78 in median, 1.17 paired per layer) and it rotates away from the spike ($\|A q_1\|^2$ at 0.04–0.5 of the random value in all types but gate_proj at r16). Per type, the ratio $\lambda_{\max}(A_T\Sigma_xA_T^\top)_{256}/(\cdot)_{16}$ against the law's prediction 1.52:

| type | q | k | v | o | gate | up | down |
|---|---|---|---|---|---|---|---|
| trained ratio | 1.66 | 1.64 | 1.33 | 1.30 | 0.12 | 0.36 | 0.65 |
| top eigenvalue / trace, r16 → r256 | 0.15 → 0.13 | 0.15 → 0.14 | 0.14 → 0.05 | 0.12 → 0.03 | 0.15 → 0.04 | 0.13 → 0.03 | 0.17 → 0.04 |

The four attention projections follow the toy law quantitatively; the three MLP projections do not — their r256 adapters spread $A$'s rows over many input directions (top/trace 0.03–0.04) and sit well below the r16 curvature. Open: the whitened operator PoLoRA's step actually sees (needs a run that keeps optimizer state), and why the MLP factors spread while the attention factors keep a fixed top curvature.

**Module split** (`params/e5_modsplit_{attn,mlp}_r{16,256}.json`, `logs/e5_modsplit_*`, `scripts/analysis/e5_modsplit_readout.py`; PoLoRA, 2000 steps, five rates at $2\times$ spacing per rank, six at MLP-only r256, fp32 probe every 50 steps). Attention-only adapts q, k, v, o (64 pairs); MLP-only adapts gate, up, down (48 pairs). The full-model comparand is the constant-lr grid of §1 read at step 2000 through `sstar_collapse.load_grid` and `collapse_points(grid, 2000)`; its $\bar S^*$ at 2000 is 0.0363 / 0.0371 (r16 / r256) against 0.0296 / 0.0300 at 9000.

| adapted set, step 2000 | $\eta^*_{16}$ / $\eta^*_{256}$ | ratio | $\bar S^*_{16}$ / $\bar S^*_{256}$ | ratio | $g = \bar S/\eta$ at $\eta^*$, r16 / r256 |
|---|---|---|---|---|---|
| all 112 pairs | 0.017 / 0.010 | 0.59 | 0.0363 / 0.0371 | 1.02 | 1.72 / 3.35 |
| attention only | 0.0176 / 0.0232 | 1.32 | 0.0395 / 0.0468 | 1.18 | 1.64 / 2.15 |
| MLP only | 0.0352 / 0.0232 | 0.66 | 0.0645 / 0.0657 | 1.02 | 1.60 / 2.95 |

- Attention-only r16: 0.0352 ties 0.0176 at $\Delta\ell = 10^{-4}$, which would make the $\eta^*$ ratio 0.66.
- The per-pair step is local. At a matched rate the subset's $\bar S$ equals the full model's median over the same pairs (`shared_step_size_by_module.py` subsets; r16 at 0.0176: attention 0.0288 vs 0.0298, MLP 0.0299 vs 0.0309; r256 at 0.0116: 0.0312 vs 0.0315 and 0.0420 vs 0.0408). Splitting moves $\eta^*$, not $g$.
- Each subset alone shares $\bar S^*$ across rank (to 18% and 2%), at 1.1–1.3$\times$ (attention) and 1.8$\times$ (MLP) the full model's value at the same horizon, and the full model's $\eta^*$ is at or below either subset's at both ranks (r256: 0.010 against 0.0232 for both).
- Pre-registered predictions, both wrong for one subset. The per-type law of the previous paragraph, $\eta^*_T \propto 1/\lambda_{\max}(A_T\Sigma_xA_T^\top)$ with the trained ratios in the table, predicted attention-only $\eta^*_{256}/\eta^*_{16} = 0.6$–0.77 and $\bar S^*$ ratio 0.68–0.87, MLP-only $\eta^*$ ratio 1.5–8 and $\bar S^*$ ratio 2.4–13; measured 1.32 / 1.18 and 0.66 / 1.02, so the law fails for the attention types trained alone and is refuted for the MLP types. The alternative, that each type's $\bar S$ at the joint $\eta^*$ is what it does on its own, predicted MLP-only 1.0 / 0.65 (measured 1.02 / 0.66) and attention-only $\bar S^*$ ratio 0.74 (measured 1.18): the attention pairs inside the full model at the joint $\eta^*$ do not share, attention alone does, and the difference is the rate the full model picks, not the per-pair step.
- $t^*$ over steps 1000–2000 (window means, 90% bootstrap CI over 21 probes): MLP-only 0.52–0.96 at both ranks and attention-only r256 0.56–0.89, every CI containing $\tfrac12$; attention-only r16 0.20–0.48, consistent with its drift at $z = 1.4$–2.7 (§3(a)).

## 6. Base model: $\bar S^*$ is shared across rank on Qwen2.5-0.5B, pretrained and random-init, and differs between bases

Setup (`params/e4_reduce_qwen05_{pretrained,randinit}.json` for r16; `params/e4{b,c}_qwen05_{pretrained,randinit}_r256.json` for r256; `logs/e4_reduce_qwen05_*`, `logs/e4{b,c}_qwen05_*_r256`; `scripts/analysis/e4_topdown_readout.py`):

- PoLoRA on Qwen2.5-0.5B / OpenMathInstruct-2; horizon, batch and fp32 probe cadence as in the module split of §5.
- Two bases: the pretrained checkpoint, and the same architecture at random init (`--random_init_base`).
- Rates: five per base at r16 ($2\times$ spacing pretrained, $4\times$ random-init); seven at r256 (the same five plus two past the edge).
- Qwen2.5-0.5B's k and v projections are 128 wide, below r256. The r256 ladders run on commit 39700c3, which restricts PoLoRA's whitener to the factor's range on pairs with $r > \min(d_{in}, d_{out})$ and is inert otherwise, so the r16 rows (earlier code) are comparable.
- Before 39700c3 every r256 cell went non-finite within 10 steps under `--compile` with TF32 on; those cells are discarded.

| base, step 2000 | $\eta^*_{16}$ / $\eta^*_{256}$ | $\bar S^*_{16}$ / $\bar S^*_{256}$ | ratio | $\bar S^*$ 16–84% range under loss jitter ($\sigma = 0.0017$), r16 / r256 | best loss r16 / r256 | $t^*$ at $\eta^*$, r16 / r256 |
|---|---|---|---|---|---|---|
| pretrained | 0.006 / 0.003 | 0.0101 / 0.0080 | 0.79 | 0.0083–0.0127 / 0.0063–0.0097 | 0.3771 / 0.3701 | 0.62 / 0.34 |
| random init | 0.064 / 0.256 | 0.192 / 0.193 | 1.00 | 0.191–0.193 / 0.193–0.194 (the $\sigma$ anchor is for losses near 0.4) | 2.813 / 1.924 | 0.52 / 0.56 |

- $\bar S^*$ is shared across rank on both bases while $\eta^*$ moves in opposite directions on the two bases (down $2\times$ pretrained, up $4\times$ random-init).
- Between the two bases $\bar S^*$ differs about $20\times$. Llama-3.2-1B at the same horizon (§5) sits at 0.0363 / 0.0371. $\bar S^*$ is set by the base model, not by the rank.
- Pretrained caveat: each ladder's three fitted losses span under $1.5\sigma$, so the jitter range is wide and the rank ratio is loosely pinned.
- Random-init caveat: the r16 grid is $4\times$ in $\eta$ and its two best losses differ by 0.014; the r256 minimum is peaked. Both are far from converged at this horizon.

## Reproduce

- Tables: `scripts/analysis/shared_step_size_table.py`.
- Constant-lr PoLoRA joint fit: `lora_playground.sstar_collapse` (`load_grid`, `collapse_points(grid, 9000)`, `fit_shared_sstar`).
- Noise test: `python scripts/diag/update_noise_run.py <source log> <ckpt> <out.json> 16 4,1`. Results are in `results/update_noise/`.
- Activation-weighted size: `python scripts/diag/update_noise_run.py <source log> <ckpt> <out.json> --act 32`. Results are in `results/activation_step/`.
- Swap test: `python scripts/analysis/swap_test_table.py <group>` (cells from `params/<group>.json`). Floor test: `scripts/diag/update_noise_run.py --floor`, then `python scripts/analysis/floor_test_bracket.py`.
- Probe-run params: `params/e3_fp32probe_*.json`. Cosine grids: `params/e3_cosine_*`.
- Toy program: `scripts/toy/shared_sstar_toy.py` (linear), `shared_sstar_ce.py` / `shared_sstar_cenorm.py` / `shared_sstar_cenorm2.py` (cross-entropy; the last logs the window-averaged probe, telescoping check, noise fraction, drift/noise curvature, $\Sigma_x$ spectrum fields and the step-energy split); every `results/toy/<name>.json` stores its full `args`. Rank exponents: `python scripts/toy/toy_exponents.py <json>`. Edge-reaching time: `python scripts/toy/t_edge.py`.
- Real-model input spectrum: `python scripts/diag/lora_input_spectrum.py --adapter /mnt/ceph/users/nghosh/lora_ckpt/_gradspec/<adapter> --out results/lora_input_spectrum/<adapter>.json` for the two $\eta^*$ PoLoRA adapter exports.
- Module split: `python scripts/analysis/e5_modsplit_readout.py` (reads `logs/e5_modsplit_*`); same-horizon full-model comparand from `collapse_points(load_grid(), 2000)`.
- Stationarity reading of the probe: `python scripts/analysis/loss_delta_stationarity.py <log groups> --json results/shared_step_size/loss_delta_stationarity.json`.
- Base-model reduction (§6): `python scripts/analysis/e4_topdown_readout.py` (reads `logs/e4_reduce_qwen05_*` for r16 and `logs/e4{b,c}_qwen05_*_r256` for r256; prints the ladders, the vertex $\bar S^*$, and the jitter range).
