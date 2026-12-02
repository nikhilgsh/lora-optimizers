# θ sweep: frozen predictions

These are the θ model's predictions for the four damped-d-side runs of `results/theta_sweep/`, written and committed
before any of those runs reports a result. The runs use `--damped_placement {raw, whitened} --damped_theta_rule fixed
--damped_theta_value {3e-4, 3e-3}`, which is θ̃ = 3δ and 30δ added on top of polon's floor δ = 1e-4. The control is
`results/polon_seed1/ref.out`.

**Prediction.** Raw damping makes the final loss worse than polon's: by 1.3e-3 at θ̃ = 3δ, about 2 same-seed spreads,
and by 4.7e-3 at θ̃ = 30δ, about 7 spreads. Whitened damping changes the final loss by at most 1.2e-4 at either θ̃,
well inside the ~7e-4 same-seed spread, so its runs should be indistinguishable from polon. The predicted ordering is
polon ≈ wh_th3e-4 ≈ wh_th3e-3 < raw_th3e-4 < raw_th3e-3, at every eval step from 2000 on.

## Predicted ΔL(t) = L_arm(t) − L_polon(t)

Each cell is the model's total ΔL in nats, split into three parts:
- bulk: the noise loss of the deflated bulk, modelled as a power law fit to cross-fit moments;
- resolved: the noise loss of the 20 resolved top directions;
- signal: the head-signal reservoir still remaining at t.

The ± is the paired jackknife SE of the bulk over the 8 shared probes; the other two parts carry no probe SE.

| arm (sweep tag) | t | bulk ± SE | resolved | signal | **total** |
|---|---|---|---|---|---|
| raw, θ̃ = 3e-4 (`raw_th3e-4`) | 2000 | +2.93e-3 ± 0.13e-3 | +1e-7 | −1.06e-3 | **+1.87e-3** |
| | 4500 | +2.68e-3 ± 0.05e-3 | +9e-8 | −0.56e-3 | **+2.12e-3** |
| | 7000 | +2.05e-3 ± 0.02e-3 | +4e-8 | −0.39e-3 | **+1.66e-3** |
| | 9000 | +1.70e-3 ± 0.05e-3 | +8e-9 | −0.36e-3 | **+1.34e-3** |
| raw, θ̃ = 3e-3 (`raw_th3e-3`) | 2000 | +11.21e-3 ± 0.27e-3 | +7e-7 | −4.06e-3 | **+7.15e-3** |
| | 4500 | +9.88e-3 ± 0.11e-3 | +4e-7 | −1.97e-3 | **+7.91e-3** |
| | 7000 | +7.32e-3 ± 0.06e-3 | +2e-7 | −1.30e-3 | **+6.02e-3** |
| | 9000 | +5.83e-3 ± 0.12e-3 | +4e-8 | −1.17e-3 | **+4.66e-3** |
| whitened, θ̃ = 3e-4 (`wh_th3e-4`) | 2000 | +0.24e-3 ± 0.03e-3 | +2e-8 | −0.21e-3 | **+0.03e-3** |
| | 4500 | +0.19e-3 ± 0.01e-3 | +1e-8 | −0.11e-3 | **+0.08e-3** |
| | 7000 | +0.13e-3 ± 0.01e-3 | +5e-9 | −0.08e-3 | **+0.05e-3** |
| | 9000 | +0.10e-3 ± 0.01e-3 | +1e-9 | −0.07e-3 | **+0.02e-3** |
| whitened, θ̃ = 3e-3 (`wh_th3e-3`) | 2000 | +1.64e-3 ± 0.08e-3 | +1e-7 | −1.47e-3 | **+0.17e-3** |
| | 4500 | +1.30e-3 ± 0.04e-3 | +9e-8 | −0.75e-3 | **+0.55e-3** |
| | 7000 | +0.86e-3 ± 0.04e-3 | +4e-8 | −0.52e-3 | **+0.34e-3** |
| | 9000 | +0.59e-3 ± 0.05e-3 | +9e-9 | −0.47e-3 | **+0.12e-3** |

Using the median head-signal mass m instead of the pooled one moves every total by at most 2.7e-4.

## What each placement does to M

Notation, per d side, in polon's normalized units:
- D = diag(q/max q) + δI is polon's floored diagonal of the gradient second moment q.
- R̂ = I + U(K − 1)Uᵀ is the rank-k correction, with U orthonormal (d × k) and eigenvalues K.
- T̂ = D^½ R̂ D^½ is polon's d-side metric, and Y = T̂⁻¹ is the d-side factor of the step.
- M = Y^½ G Y^½ is the noise-averaged preconditioned Gauss-Newton matrix whose spectrum sets the noise loss.

The merged-Frobenius rule fixes each pair's update norm, so changing Y redistributes a fixed step energy across
directions. It does not shrink the step.

The three placements differ as follows:
- **δ-in-D (the rung ladder).** The floor is replaced: D_θ = diag(q/max q) + θI and Y = D_θ^-½ R̂⁻¹ D_θ^-½. Only
  coordinates with q_j/max q ≲ θ lose gain, and the rank-k correction is carried into the new coordinates unchanged.
- **Raw** (optim.py `_dmp_factor`). Y = (T̂ + θ̃I)⁻¹ = (D_{δ+θ̃} + D^½ U(K − 1)Uᵀ D^½)⁻¹. Its diagonal part is exactly
  the rung at θ = δ + θ̃: Λ = I + θ̃D⁻¹ reaches 1 + θ̃/δ, that is 4 and 31, on the smallest-q coordinates. Unlike the
  rung, the rank-k correction stays scaled by the old D^½, so on those coordinates it shrinks relative to the raised
  diagonal. Raw therefore damps the same small-q coordinates as the rung at δ + θ̃, plus the small eigen-directions of
  T̂ inside span U. The model agrees: raw at 3δ gives +1.34e-3, against +1.29e-3 interpolated for the rung at 4δ. Raw
  at 30δ gives +4.66e-3, against +4.30e-3 for the rung at 31δ.
- **Whitened** (optim.py `_dmp_sync` / `_lowrank_group`). Y = (T̂ + θ'D)⁻¹ = D^-½ (R̂ + θ'I)⁻¹ D^-½, with
  θ' = θ̃d/tr D_r. D is untouched. After the scalar 1/(1 + θ') cancels under the merged-Frobenius rule, only the rank-k
  eigenvalues move, K → (K + θ')/(1 + θ'). Directions with K < 1 lose gain, directions with K > 1 gain, and
  coordinates with small q are not damped at all. Because tr D_r/d ≫ δ, θ' is small: its median is 0.014 at θ̃ = 3δ
  (range 0.004–0.13) and 0.14 at θ̃ = 30δ (range 0.04–1.3). The change to M is therefore small.

**Why the model predicts these signs.** Damping the small-q (low-curvature) coordinates under a fixed update norm
moves step energy onto higher-curvature coordinates. This raises the bulk trace τ = tr(PMP) and, faster, its high-z
tail, where z = zfac·λ is an eigenvalue of M in noise-relaxation units:

| metric | τ | μ₂ | μ₃ |
|---|---|---|---|
| polon | 5.78e3 | 29.9 | 3.33 |
| raw 3δ | 6.05e3 | 33.6 | 4.15 |
| raw 30δ | 6.75e3 | 47.9 | 7.77 |
| whitened 3δ | 5.80e3 | 30.4 | 3.41 |
| whitened 30δ | 5.90e3 | 33.2 | 3.97 |

More high-z bulk mass means more injected noise loss. The same redistribution drains the head-signal reservoir
faster, which is a gain, but the gain is 20–80% of the noise cost. In raw damping the noise term dominates. In whitened
damping both terms are small and nearly cancel.

## The δ-in-D ladder (same pipeline, for reference)

Total ΔL(9000) − polon as a function of θ/δ:

| θ/δ | 1e-4 | 1e-2 | 1 | 3 | 10 | 30 | 100 | 1e4 |
|---|---|---|---|---|---|---|---|---|
| total | −0.65e-3 | −1.51e-3 | 0 | +0.93e-3 | +2.43e-3 | +4.24e-3 | +6.49e-3 | +13.5e-3 |

The model's minimum is at θ/δ ≈ 1e-2, that is less damping than polon, at −1.5e-3. Within 7e-4 of that minimum lies
θ/δ ≈ 2e-4 to 0.08, interpolated across ×100 rung gaps. Above polon, the loss rises monotonically with θ.

## Method and caveats

- **State.** All quantities come from the matched polon state `polon_seed1/polon/ckpt_step4500` (lr 0.12, Nesterov,
  ν = 0.0706), with the spectrum held fixed over the whole 9000-step schedule.
  - The sweep runs start from scratch, and their damping starts at the first sketch refresh.
  - The ΔL(2000) cell therefore extrapolates the s4500 spectrum backwards. The 4500–9000 cells are the
    better-founded ones.
- **Arm metrics.** Each arm is built at that state from the optimizer's own code: `_dmp_factor` for raw, and the
  whitened K map, with D_r = D_t.
  - An algebra check against (T̂ + θ̃I)⁻¹ and (T̂ + θ'D)⁻¹ agrees to 8e-8 (fp32 Newton–Schulz root) and to 1e-15.
  - Each arm's step scale comes from the merged-Frobenius rule at polon's fitted per-pair lr, as for every
    counterfactual metric.
- **Bulk.** The bulk is P M P, with P the complement of a 20-step Lanczos basis Q of M on GN contexts [0, 64).
  - τ, μ₂, μ₃ are cross-fit on the disjoint sets [64, 128), [128, 192) and [192, 256), with 8 Rademacher probes
    (seeds 5000–5007) shared by every metric.
  - A three-parameter power law n(λ) ∝ λ^−a is fit exactly to (τ, μ₂, μ₃). Its noise loss comes from the EMA-Nesterov
    recursion.
  - Every fitted top z (at most 7.1e3 for the arms) is below the recursion's stability limit z_crit = 1.22e5.
- **Resolved directions.** They use the eigenvalues of Qᵀ M_B Q, count 1 each. They contribute ≤ 7e-7 everywhere.
- **Signal.** The signal term is the head reservoir of `results/matched_states/ladder.py`.
  - Its y[R] comes from one extraction (`results/theta_ladder_xf/run_fx_xf.sh`), differenced against polon from the
    same extraction.
  - Its b and m were measured at the lr-0.19 polon state.
- **Limits.**
  - The power law is an inferred shape, not a measured density.
  - At the δ ablation the model accounted for ~0.74 of the measured tail drop (`results/bulk_spread/README.md`).
  - The sign of the late δ effect was not established within the same-seed spread (`docs/notes/theta_handoff.md`).
  - The raw predictions (2–7 spreads) are the test of the model. The whitened predictions are a null.

## Reproduce

- Moments: `results/theta_ladder_xf/run_m3.sh <metric>`, with `MS_M3_TB=1` for the arms. The metrics are
  `th<θ>`, `raw<k>` and `wht<k>`, and the wrapper is `xf_ladder.py`.
- Signal inputs: `results/theta_ladder_xf/run_fx_xf.sh`, which runs `extract_arms.py`.
- Tables: `OMP_NUM_THREADS=4 python results/theta_ladder_xf/xf_fit.py`, which writes `xf_fit.json`. Its log is in
  `logs/xf_fit.log`.
