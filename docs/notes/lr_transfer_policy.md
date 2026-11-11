# Learning-rate transfer across rank: a two-step rule

Status: proposal. One retrospective test on Llama-3.2-1B; not yet tested prospectively.

## Symbols

- $\eta$: learning rate. $\eta^*_r$: the learning rate with the lowest final eval loss at rank $r$.
- $S = \operatorname{median}_\ell \|B_\ell\,dA_\ell + dB_\ell\,A_\ell\|_F$: length of the merged LoRA update per step, median over adapted layers; logged by the trainer as `lr * product_tangent_over_lr_median`.
- $\bar S(r, \eta)$: mean of $S$ over the last half of a run at rank $r$ and learning rate $\eta$ (see "Choice of statistic"). $S^* = \bar S(r, \eta^*_r)$. The retrospective test below predates this choice and uses the mean over the whole run.

## Rule

Given a source rank $r_0$ whose learning rate has been tuned, and a target rank $r$:

1. **Zero-shot.** Train the target at $\eta_0 = \eta^*_{r_0}$. Record $\bar S(r, \eta_0)$.
2. **Calibrate.** If $\bar S(r, \eta_0)$ is within a factor $1.25$ of $S^* = \bar S(r_0, \eta^*_{r_0})$, keep the run. Otherwise retrain at

$$\eta_1 = \eta_0\,\frac{S^*}{\bar S(r, \eta_0)}.$$

The rule needs no model of how $\eta$ maps to $S$: the map is measured once, at the target rank, by the zero-shot run.

## Why

- The best step size $S^*$ does not depend on rank within one model, dataset, optimizer, schedule and horizon (`docs/notes/shared_step_size.md` §1). This is a measured regularity; no mechanism is established (`docs/notes/sstar_rank_invariance.md`).
- $\bar S(r,\eta)/\eta$ does depend on rank, so $\eta^*_r$ can move even though $S^*$ does not. Step 2 corrects exactly that.
- The loss is flat near the optimum. On the Llama-3.2-1B grid the fitted loss rises by about $0.0105\,(\ln \bar S - \ln S^*)^2$ at r64, so a factor $1.25$ in $\bar S$ costs about $0.0005$, or $0.3\sigma$ with $\sigma = 0.0017$. That sets the tolerance in step 2.
- $\bar S$ is not exactly linear in $\eta$ ($\mathrm d\ln\bar S/\mathrm d\ln\eta$ is 0.98 at r16 and 0.71 at r256 on the Llama grid), so $\eta_1$ undershoots the correction slightly. Within the tolerance this does not matter; a second application of step 2 removes it.

## Evidence

**Retrospective test, Llama-3.2-1B / OpenMathInstruct-2 / kl-diag PoLoRA, 9000 steps** (`scripts/analysis/lr_transfer_retro.py`, 24 runs of `sstar_collapse.load_grid()`). $\eta^*_r$ and the losses come from a quadratic fit of final eval loss against $\log\eta$ per rank, so the regrets are differences of fitted values, not of separate training runs.

| rank | $\eta^*_r$ | $S^*$ |
|---|---|---|
| r16 | 0.0178 | 0.0299 |
| r32 | 0.0139 | 0.0277 |
| r64 | 0.0126 | 0.0283 |
| r128 | 0.0122 | 0.0292 |
| r256 | 0.0125 | 0.0311 |

Over the 20 (source, target) pairs:

| | largest regret |
|---|---|
| step 1 only (zero-shot $\eta$) | $0.59\sigma$ (r128 $\to$ r16) |
| steps 1 and 2 | $0.06\sigma$ |

$\bar S(r, \eta_0)/S^*$ ranges from 0.68 to 1.33 across the pairs, so step 2 fires for some pairs and not others.

**Qwen2.5-0.5B, 2000 steps** (two learning rates per rank only, so no regret can be computed). $\eta^*$ is 0.006 at r16 and 0.003 at r256, a case where zero-shot transfer is off by a factor 2. Extrapolating the two r256 runs, $\bar S(256, 0.006) \approx 0.018$ against $0.0085$ at r16, and step 2 gives $\eta_1 \approx 0.0028$.

## Choice of statistic

The central-flow argument singles out one quantity: the distance travelled, $\sum_t S_{\rm all}(t)$ with $S_{\rm all} = \bigl(\sum_\ell \|B_\ell\,dA_\ell + dB_\ell\,A_\ell\|_F^2\bigr)^{1/2}$ the step length over all layers. Dividing by the number of steps and by $\sqrt{\text{number of layers}}$ gives the time mean of the root-mean-square over layers. The median over layers used above is what the grid logs record.

- **Layer statistic.** On the per-layer logs (`sstar_collapse.load_perlayer()`, one run per rank at $\eta = 10^{-2}$) the root-mean-square over layers divided by the median is 0.97–1.01 at every rank, and the mean divided by the median 0.94–0.99. The median and the root-mean-square are interchangeable here.
- **Which statistic has a rank-free optimum.** For each statistic the grid logs carry, the optimum per rank from a quadratic fit of final loss against the log of the statistic, and its largest-to-smallest ratio over r16–r256:

| statistic over layers | time window | max / min of the optimum |
|---|---|---|
| Frobenius, median | last 3000 steps | 1.10 |
| Frobenius, median | whole run | 1.13 |
| Frobenius, max | whole run | 1.23 |
| Frobenius, median | first 1000 steps | 1.38 |
| Frobenius, min | whole run | 1.74 |

- The Frobenius length with a typical-layer statistic and a window covering the run is the rank-free one. The spectral norm of the merged step is not logged in these runs (the logged `finite_step_spectral_norm` is that of the second-order product $dB\,dA$), so it has not been tested.
- **Early windows are biased by rank.** The mean of $S$ over the first 450 steps divided by its mean over the run is 1.06–1.29 at r16 and 1.45–1.57 at r256. Step 2 therefore needs $\bar S$ over the whole zero-shot run, or at least its later part, and cannot be read off a short prefix without a rank-dependent correction.

- **Time window.** Optimum per rank of the layer-median Frobenius step averaged over different windows (same fit):

| window | max / min of the optimum | exponent in rank |
|---|---|---|
| whole run | 1.13 | $+0.025$ |
| last three quarters | 1.09 | $+0.002$ |
| last half | 1.10 | $-0.009$ |
| last third | 1.10 | $-0.014$ |
| last 1000 steps | 1.10 | $-0.020$ |
| steps 1000–3000 | 1.20 | $+0.049$ |
| first 1000 steps | 1.38 | $+0.116$ |

  At a fixed learning rate $S$ starts high and settles, and starts higher at high rank (at $\eta = 10^{-2}$: 0.0187 near step 500 and 0.0169 near step 9000 at r16, against 0.0408 and 0.0228 at r256). A window that leaves out roughly the first quarter is rank-free within the resolution of five ranks and one seed; the late windows cannot be ranked against each other.

Definition adopted: $S$ is the root-mean-square over layers of the merged step's Frobenius norm, and $\bar S$ its mean over the last half of the run. The root-mean-square is the quantity the theory uses and agrees with the median within 3%; the last half excludes the rank-dependent transient and is less noisy on a single run than a short late window. The trainer should log it directly.

## Setting $S$ directly

Evidence in `docs/notes/shared_step_size_central_flow.md` §12.1, §12.2, §12.6.

- **One $S$ works at every rank.** With the median merged step held at a constant $S$ (`--cw_step_schedule`), the best $S$ on Llama-3.2-1B at 2000 steps is 0.038, 0.036, 0.035, 0.033, 0.033 for r16…r256, and the lowest measured loss is at the same grid value at every rank.
- **A constant $S$ is not a drop-in replacement for $\eta$ at a short horizon.** At r128 and r256 the best constant-$S$ run ends 0.0036 and 0.0050 above the run at $\eta = 10^{-2}$. The whole difference is present at step 1000 and does not grow: a fixed $\eta$ takes larger early steps at high rank, which a constant $S$ removes. From step 1000 on the two improve equally. The effect at 9000 steps is untested.
- **The map from $\eta$ to $S$.** $S = \eta\,q$, with $q$ the Frobenius norm of the merged step per unit of its spectral bound. Late in a run $q$ is 168, 198, 216, 224, 228 (log units) for r16…r256, and $\eta^*_r\,q$ is constant within 10%. A zero-shot rule for $\eta$ therefore needs only the late value of $q$, which changes little above r64.
- **Fewer layers.** $\bar S^*\sqrt L$ ($L$ adapted weight matrices) is constant within about 15% between all 16 layers and any 8 of them, and not for 4. Rank invariance holds inside every subset.

## Not covered

- **Other changes than rank.** $S^*$ differs between models, datasets, optimizers and schedules, and moves with horizon and batch size. The rule transfers across rank only.
- **Ranks near or above a layer's width.** $S^*$ itself drifts there (21% lower at r256 than at r16 on Qwen2.5-0.5B, whose key and value projections are 128 wide). The drift is inside the factor-1.25 tolerance in that case; larger rank-to-width ratios are untested.
- **Calibrating from a short run.** Not possible as is: see the early-window bias above.

## To validate

1. Prospective test: pick a source rank, apply the rule to ranks not used to design it (r8, r512 on Llama-3.2-1B), and compare with a grid at those ranks.
2. Log the root-mean-square step length in the trainer and repeat the retrospective test with it.
3. One model where zero-shot transfer fails (Qwen2.5-0.5B r256 from r16) with a proper grid at the target.
