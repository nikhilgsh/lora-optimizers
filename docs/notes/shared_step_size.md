# Shared optimal step size $\bar S^*$ across LoRA rank

Status as of 2026-11-06. Llama-3.2-1B on OpenMathInstruct-2 (`packed_v1.1`), seed 0, 9000 steps.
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
  - these come from event `loss_delta` (`--loss_delta_probe_fp32`, 32 fixed held-out sequences, every 100 steps, steps $\ge 1000$);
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

- The reason $t^*$ stays put: $\mathrm d\log\kappa_u/\mathrm d\log\bar S = -1.13$ (r16) and $-1.05$ (r256) along the quarter-batch ladders. The curvature along the step falls as about $1/\bar S$, so $t^* = -a/(2b)$ is about constant.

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

## 4. Open

- What over the trajectory sets $\bar S^*$ at a rank-independent $\|U\|_F$? No candidate yet.
- Why does the Frobenius norm, which sums over directions, matter rather than the per-direction size $\|U\|_2$?

## Reproduce

- Tables: `scripts/analysis/shared_step_size_table.py`.
- Constant-lr PoLoRA joint fit: `lora_playground.sstar_collapse` (`load_grid`, `collapse_points(grid, 9000)`, `fit_shared_sstar`).
- Noise test: `python scripts/diag/update_noise_run.py <source log> <ckpt> <out.json> 16 4,1`. Results are in `results/update_noise/`.
- Activation-weighted size: `python scripts/diag/update_noise_run.py <source log> <ckpt> <out.json> --act 32`. Results are in `results/activation_step/`.
- Probe-run params: `params/e3_fp32probe_*.json`. Cosine grids: `params/e3_cosine_*`.
