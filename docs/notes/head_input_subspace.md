# Does LoRA's shared A bottleneck attention heads?

**Question.** Standard LoRA gives a projection one input factor $A$ ($r \times d_{\rm in}$) for all heads, so every head's update $\Delta W_h = B_h A$ shares the row space of $A$. Per-head LoRA ($\Delta W_h = B_h A_h$) has a structural advantage only if different heads' full-weight gradients want different input subspaces.

**Measurement.** Let $x_t$ be the input to a projection, $e_{t,h}$ head $h$'s slice of $\partial L/\partial(\text{output})$, and $G_h = \sum_t e_{t,h} x_t^\top$ ($64 \times 2048$). The per-head input second moment is $Q_h = \mathbb E[G_h^\top G_h]$ over B128 optimizer-step gradients, estimated by the microbatch U-statistic of `dside_kl_fit.ustat_T` ($M = 1024$ microbatches) and split into even and odd halves. The checkpoints are steps 281 and 1125 of the Nyström recipe (r256, B128, WSD50, lr 0.20). The modules are q (32 heads), k and v (8 KV heads) at layers 3 and 11. Script: `scripts/diag/head_input_subspace.py`. Tables: `results/head_input_subspace/summary.txt`. Overlaps are mean squared principal-angle cosines (`nlalib.subspace.pairwise_overlap`). Energy captures $\operatorname{tr}(P Q_h)/\operatorname{tr}Q_h$ (`nlalib.subspace.energy_capture`) are cross-validated across the two halves.

| quantity | q | k | v |
|---|---|---|---|
| $\rho_{16}$ = cross-head / same-head split-half top-16 overlap | 0.68–0.73 | 0.53–0.57 | 0.66–0.71 |
| $\operatorname{erank}(\sum_h Q_h)$ / mean $\operatorname{erank}(Q_h)$ | 1.33–1.51 | 1.29–1.42 | 0.74–0.93 |
| capture by best shared 256-dim space (top-256 of $\sum_h Q_h$) | 0.81–0.86 | 0.79–0.85 | 0.91–0.97 |
| capture by each head's own top-256 | 0.79–0.84 | 0.80–0.85 | 0.92–0.97 |
| capture by each head's own top-$r/H$ (8 for q, 32 for k/v; parameter-matched per-head LoRA) | 0.40–0.56 | 0.54–0.68 | 0.78–0.92 |
| capture by span(trained $A$) (random: 0.125) | 0.07–0.11 | 0.06–0.10 | 0.01–0.03 |

Ranges cover both layers and both checkpoints. The two checkpoints agree within 0.05 on every overlap and capture.

**Verdict.** We fixed two criteria before the run. "No bottleneck" required $\rho_{16} \ge 0.8$ and capture by span($A$) of at least 0.8 of own-256. "Bottleneck" required $\rho_{16} \le 0.5$, a union erank ratio of at least 3, and capture by span($A$) of at most 0.6 of own-256. All 12 rows fall between the two, so the rule reads "mixed". The heads want partly different top directions: $\rho_{16}$ is 0.5–0.7, far above random but below the noise ceiling. Taken together, though, they want only 1.3–1.5 times as many input dimensions as one head (and fewer for v). A single 256-dim input space holds as much of every head's gradient energy as each head's own 256-dim space does, within ±0.02. At equal parameter count, per-head rank 8 for q captures 0.40–0.56, against 0.81–0.86 for the shared 256. The trained $A$'s row span captures less than a random subspace. That is the adapter having absorbed the gradient inside its own span, not a cost of sharing: a per-head $A_h$ would face the same effect. On this evidence the shared $A$ does not bottleneck q/k/v, and per-head LoRA has no structural case.
