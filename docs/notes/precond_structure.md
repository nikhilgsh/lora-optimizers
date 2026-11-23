# Preconditioner structure for the Nyström LoRA recipe

**Question.** Which structure in the LoRA factor gradients does the Nyström recipe exploit, which structure is left unexploited, and which candidate extensions are worth an LLM run?

**Setting.**

| axis | value |
|---|---|
| model, data | Llama-3.2-1B, OpenMath |
| adapter | LoRA rank $r = 256$ on all seven projections |
| batch, horizon | 128 sequences per step (B128), 1125 steps, one seed |
| recipe | `kl-lowrank-polar-lora`, Nyström rank $k = 256$, merged Frobenius rule (`--cw_merged_fro`), identity rank side (`precond one-sided`), WSD50 schedule (`hold_power`, hold fraction $h = 0.5$) |
| offline checkpoints | recipe at lr 0.20, steps 281 / 562 / 1125 (`logs/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128`, task 1) |

## 1. Where the recipe stands

Each optimizer below is at its own best hold fraction and learning rate, and every optimum is bracketed in lr.

| optimizer | best final eval loss (B128) |
|---|---|
| recipe (Nyström, merged rule, identity rank side, $h = 0.5$) | 0.34578 |
| PoLoRA (diagonal metric), merged rule, identity rank side, $h = 0.25$ | 0.34888 |
| PoLoRA, standard rule, identity rank side, linear decay | 0.34870 |
| DiMuon, $h = 0.25$ | 0.34910 |

- PoLoRA with the merged rule and identity rank side differs from the recipe only in its long-side metric, so the 0.0031 gap measures the rank-256 Nyström correction. The recipe wins at every one of the three learning rates (`logs/mfro_kldiag_wsd{25,50}_onesided_llama32_openmath_r256_b128`).
- The merged rule helps only the Nyström metric. It changes neither PoLoRA nor DiMuon beyond noise.
- Run with shorter schedules, the recipe reaches DiMuon's tuned loss in about 1.09× fewer steps (`logs/mfro_lowrank_wsd50_onesided_hzn{,lo}_*`).
- Its per-step overhead over DiMuon is about 20 ms, so the wall-clock speedup at B128 is the same.

## 2. Fit to the gradient second moment

For one LoRA factor with gradient $G \in \mathbb{R}^{d \times r}$ on its long side, the recipe's estimator targets
$$
T = \tfrac{1}{r}\,\mathbb{E}\big[G G^\top\big] \in \mathbb{R}^{d \times d},
$$
and the step whitens the long side by a metric $M \approx T$ before the polar map. We score a metric by the Gaussian divergence at its best scalar scale,
$$
\mathrm{KL}(T \,\|\, M) = \tfrac12\Big[\operatorname{tr}(M^{-1}T) - d + \log\det M - \log\det T\Big],
$$
which depends on the gradient distribution only through its second moment, so it does not assume Gaussian gradients. A held-out matrix-normal log-likelihood measures the same quantity without forming $T$, and the two methods agree to within 2% (`results/two_layer_likelihood/summary.txt`, Table 0).

Summed over the 14 long sides of one layer at step 1125, Nyström removes about half of the diagonal metric's divergence:

| metric | KL per layer, layer 3 (nats) | layer 11 |
|---|---|---|
| diagonal of $T$ (PoLoRA's target) | 13565 | 12965 |
| Nyström, as realized in the checkpoint | 6322 | 5723 |
| best possible diagonal + rank 256 | 4857 | 4721 |
| best possible diagonal + rank 512 | 3326 | 3164 |

Source: `results/dside_kl_fit/summary.txt` and `results/mlp_wide_structure/rank_curve.json`. Step-level agreement, the cosine between the step under $M$ and under $T$, ranks the metrics in the same order.

**Calibration against loss.** Three measured loss changes are close to proportional to the divergence they remove:

| change | divergence removed per layer (nats) | final-loss change | loss per nat |
|---|---|---|---|
| diagonal → Nyström | 7240 | −0.0031 | 4.3e-7 |
| rank 128 → 256 (oracle difference) | 1550 | −0.0008 | 5.2e-7 |
| rank 256 → 512 (oracle difference) | 1540 | −0.0006 | 3.9e-7 |

The rank changes are single-seed and use oracle rather than realized differences, so the calibration is a rough guide, not a law.

## 3. Which structure is real

| structure | measurement | result |
|---|---|---|
| long side within one matrix | KL of Nyström vs diagonal | large, exploited by Nyström |
| attention heads, q and k output sides | head-block-diagonal truth vs diagonal | heads nearly decoupled |
| attention heads, v output and o input sides | same | heads coupled |
| across modules in a layer (q/k/v, gate/up) | debiased cross information of stacked sides | zero |
| per-head input subspaces | shared vs per-head energy capture | heads share one input space |
| across layers (residual writers o, down) | held-out value of the rank-side cross block $C$ | real but about 4% of within-layer structure |
| SwiGLU structure on the up output side | held-out KL of $K \odot \Phi$ models | fits much better than Nyström at layer 3 |

### 3.1 Attention heads

On the q and k output sides a metric made of per-head blocks (head dimension squared) fits far better than a diagonal-plus-low-rank metric while storing fewer numbers. On v and o the heads are coupled and the low-rank metric wins, matching the Adam-mini Hessian partition (query and key by head, value not; arXiv 2406.16793).

| side | head blocks (KL, layer 3 / 11) | best diagonal + rank 256 |
|---|---|---|
| q output | 35 / 66 | 301 / 223 |
| k output | 2.7 / 2.7 | 17 / 8.7 |
| v output | 16 / 8.9 | 2.6 / 2.9 |
| o input | 497 / 551 | 227 / 265 |

Head blocks with the rank-256 correction kept on top beat both forms on every head side (`results/cross_block_fit/summary.txt`, Table 4b). That combination is now under an LLM test (Section 5).

### 3.2 Cross-module and cross-layer structure

Within a layer, the stacked q/k/v output sides and the stacked gate/up output sides carry no cross information once sampling bias is removed. Across adjacent layers, the residual writers co-vary strongly by a basis-free similarity (linear CKA 0.35–0.61), but almost none of that co-variation is reachable by a factored metric:

- The co-variation comes from the residual-stream gradient $\delta$ being partly shared between adjacent layers (per-token cosine about 0.6), with each layer's rank coordinates rotated relative to the next.
- The rank-side cross block $C$ of the joint model is worth 3.2–4.4% of the within-layer long-side gain, and per-layer whitening or removing per-microbatch loudness leaves that fraction unchanged (`results/two_layer_likelihood/summary.txt`).
- A shared static direction, the activation mean that every layer reads, carries much of the raw gradient energy. Cross-layer stacking of the polar step removes its repeated push in plain Muon (TEON, arXiv 2601.23261).
- The recipe's long-side metric already whitens that direction away, so stacked and per-layer polar steps agree at cosine 0.96–0.98 (`results/teon_static/summary.txt`).

### 3.3 The SwiGLU MLP

The three 8192-wide MLP sides hold about half of what Nyström leaves, and a rank-256 metric is capped there. For one token, the gradient at the up projection's output factors exactly as
$$
\frac{\partial L}{\partial u} = \big(W_{\mathrm{down}}^\top \delta\big) \odot \mathrm{SiLU}(g),
$$
so, if the two factors were independent,
$$
T_{\mathrm{up}} \approx K \odot \Phi, \qquad K = W_{\mathrm{down}}^\top S_\delta W_{\mathrm{down}}, \qquad \Phi = \mathbb{E}\big[\phi\phi^\top\big],
$$
with $S_\delta = \mathbb{E}[\delta\delta^\top]$ ($2048 \times 2048$), $\phi = \mathrm{SiLU}(g)$, and $W_{\mathrm{down}}$ the current down-projection weight including its LoRA update.

| up output side, held-out KL | layer 3 | layer 11 |
|---|---|---|
| Nyström | 1928 | 1565 |
| full $K \odot \Phi$ | 738 | 1159 |
| $\Phi$ as rank one plus diagonal, $S_\delta$ taken from the stored down-side factor | 914 | 1419 |
| noise floor | 499 | 558 |

- The gain lives in the off-diagonal of $\Phi$, the co-firing of different channels' gates. Scaling each channel by its gate strength alone gains nothing.
- The rank-one-plus-diagonal form adds only one vector per side to the stored state.
- Through the known $W_{\mathrm{down}}$ its non-diagonal part has the rank of $S_\delta$, so its inverse square root comes from a Woodbury solve in the residual dimension.
- On the down projection's input side the product form fails, because gate and up read the same input. The exact per-token moment would fit several times better than Nyström, but no compact form for it has been validated.

Source: `results/mlp_wide_structure/summary.txt`.

Over all 16 layers (held-out on new rows; `results/mlp_wide_structure/summary.txt`, tables U, L, K, KD, I), the product form fails at the independence step itself. The per-token moment sits below the noise floor, while factorizing it costs 2× at layer 3 and 12× at layer 15. The two factors are uncorrelated at second order (cross-correlations ≤ 0.03), so the dependence is fourth-order: the covariance of $W_{\mathrm{down}}^\top\delta$ changes with the gate pattern. A Gaussian (Isserlis) correction therefore adds nothing, and mixtures over gate-pattern groups recover most of the gap.

| up output side, ratio to Nyström | sum over 16 layers | worst layer | extra numbers per side |
|---|---|---|---|
| rank-one $\Phi$, stored $S_\delta$, + rank-256 correction | 0.61 | 1.14 (layer 15) | 16k |
| 8 gate-pattern groups, rank-one $\Phi_c$, per-group $S_\delta$, + rank-256 correction | 0.45 | 1.05 (layer 15) | 34M |

- The simplest viable form is the first row. It reuses the stored down-side factor, adds one vector, and keeps Nyström's rank-256 correction on top. It helps most at layers 2–11 and loses slightly at layers 14–15, where the factorization error is largest.
- Gate_B, measured with 5.5× more microbatches, gives the same picture with less headroom: Nyström is within 3× of the floor and every product model loses.

At the last layer the product form fails most (held-out KL 1914 against 155 for the exact per-token moment, Nyström 766). A target-token dependence explains only part of that failure. Splitting tokens by their target id (63 most frequent targets, other, loss-masked) and fitting the product form per group, $\sum_g \pi_g K_g \odot \Phi_g$, lowers the held-out KL to 1071, still 1.4× Nyström and 7× the exact moment. The same split gives a similar relative gain at layer 3 (756 to 604), so the failure is not specific to the last block. Part of the gain at layer 15 may come from the loss-masked tokens alone, whose $\delta$ is exactly zero there; that split was not isolated (`results/mlp_klfit/summary.txt`).

Weighting the gate statistic by each token's gradient energy, $\Phi_\delta = \mathbb{E}[\|W_{\mathrm{down}}^\top\delta\|^2\phi\phi^\top]/\mathbb{E}[\|W_{\mathrm{down}}^\top\delta\|^2]$, improves the product form at every layer, and more than dropping the loss-masked tokens does. Summed over 16 layers the ratio to Nyström goes from 0.69 to 0.50, against 0.56 for the supervised-only $\Phi$. Layer 15 goes from 2.50 to 1.58, against 1.69 for supervised-only. With the rank-256 correction, $K \odot \Phi_\delta$ is 0.43 summed but 1.18 at layer 15. The deployable form (rank-one $\Phi_\delta$, stored $S_\delta$) is 0.54 summed and 1.11 at layer 15, against 0.61 and 1.14 for the unweighted one. The only form within 5% of Nyström at every layer is the rank-one $\Phi_\delta$ shape with a KL-fitted diagonal (Sinkhorn, 10–30 iterations) plus the correction: 0.49 summed and 0.98 at layer 15. Its diagonal is fitted to the fit-half truth, so it is not yet deployable (`results/mlp_dweight/summary.txt`).

## 4. Principle and its limits

The results fit one rule: whiten each axis of the gradient's second moment once, using the cheapest mechanism that can see it.

- The polar map whitens the short (rank) side of every factor from the current gradient. An accumulated rank-side conditioner on top of it only rotates the step, which explains why the identity rank side matches or beats rank-side whitening for every long-side metric tested.
- The polar map cannot see which slice of the long side the step occupies, so the long-side metric carries the curvature information, and a better fit to $T$ there lowers the loss.
- Structure with no counterpart in $T$, such as cross-module correlation, gives nothing to whiten.

Three alternative predictors failed. A one-step expected-decrease measure reversed known orderings, because single B128 gradients are mostly noise late in training (`results/step_rule_efficiency/summary.txt`). An SNR-weighted step energy predicted the rank side but not the long side, and a multi-step persistence measure did not predict the rank side (`results/persistence_principle/summary.txt`).

## 5. Open items

| item | status |
|---|---|
| head-block long-side base for q/k/v output and o input (`--head_block_base on`) | LLM sweep running, lr 0.14/0.20/0.28; predicted gain about 0.0004 from the calibration in Section 2 |
| offline check of the realized head-block metric | passed: realized fit 2.8–3.0× (q) and 5.8–6.4× (k) better than realized Nyström (`results/head_block_base/summary.txt`) |
| MLP up-output metric | best uniform candidate: Sinkhorn-fitted rank-one gate on gradient-weighted statistics under the rank-256 correction, within 5% of Nyström at every layer (`results/mlp_dweight/summary.txt`); not built, waiting on the head-block result |
| per-head polar step on q/k (`--head_split_msign qk`) | built and staged, not submitted |
| robustness of Sections 2–3 on Qwen2.5-1.5B | checkpoint run and offline battery in progress |
| rank tied to side width, $k = r\,(d_{\text{side}}/d_{\text{model}})^{\alpha}$ | parked; overhead relative to Adam stays fixed as models grow, $\alpha = 1/2$ preferred |
| schedule that keeps more of the preconditioner gain (Schedule-Free averaging, Polyak-set step; `docs/papers/schedulefree_polyak_central_flow_note.md`) | parked; mid-run leads shrink under decay because the noise-floor part anneals away, and averaging instead of decay could keep the bias part accumulating |
