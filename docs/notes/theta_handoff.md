# Principled d-side metric against polon: goal and state

## Goal

Find a principled d-side metric that finishes at least as well as polon. "Principled" means every part of the
metric, damping included, follows from the final-loss objective of `theta_derivation.md` or from statistics the
optimizer already has. No constant is picked from a sweep on this workload.

## Working candidate

  Y_θ = (T̂ + θI)⁻¹ in raw coordinates,  T̂ = D^½ N D^½,  N = UKUᵀ + ℓ(I − UUᵀ).

Here D is the oi tracker's diagonal, and U, K, ℓ are the tracker's PPCA fit in D-whitened coordinates. At θ = 0 this
is exactly the cand arm (`--lowrank_track oi`), which deploys λ = K/ℓ (`optim.py:11396`) on rows whitened by D
(`optim.py:8059–8073`). A raw single-level PPCA, UKUᵀ + ℓ(I − UUᵀ) without D, is not cand. Its bulk would be the
d-side identity, which the cross-fit noise loss ranks far behind polon (Validated links).

The shape was audited against the goal (`results/shape_audit/report.md`). Columns give each premise, its status and
whether a failure changes the shape or only θ.

| premise | status | failure changes |
|---|---|---|
| gain ∝ 1/(T_j + θ) | derived under the myopic objective (`optimal_metric.md` §4, (2′)); assumed under the final-loss objective (`theta_derivation.md` §2.3) | shape |
| raw θI placement | derived: the merged Frobenius rule weights d-side directions uniformly in raw coordinates, up to a rank-r A–B cross term | shape |
| uniform SNR_j | contradicted: pooled band SNR rises about 100× from the lowest band to τ > 9θ₀ (`results/link_L2/bands.log`) | shape |
| exponent 1 | undetermined: rising SNR flattens the gain, κ ∝ τ^1.48 steepens it | shape |
| a finite θ is optimal | contradicted under persistent signal at fixed step norm (θ = ∞ on every side) | θ |

The training evidence does not yet isolate the shape. Final eval loss at step 9000, seed 0, lr 0.12 (bracketed for
cand and ℓ = 1):

| arm | commit | final eval loss |
|---|---|---|
| cand | 10b064e7 | 0.34546 |
| cand with fp32 momentum and δ = 1e-4 | 10b064e7 | 0.34508 |
| ℓ = 1 | 765eed67 | 0.34478 |
| polon | 542474e9 | 0.34405 |
| polon | f53521a8 | 0.34389 |
| polon | 8969f710 | 0.34456 |

- About half of the gap from cand to polon comes from knobs outside the metric: momentum dtype, δ, and the oi tracker
  against polon's Nyström sketch.
- Same-config polon runs on different commits differ by up to 6.7e-4, the size of every gap above.
- No run on disk damps PPCA in either placement.

The audit's three questions:
1. Can the family reach polon at any θ? Open. It first needs the cand family on polon's non-metric knobs.
2. Which premises change the shape? Uniform SNR (contradicted) and exponent 1 (undetermined).
3. Does a derivation support a finite θ under the final-loss objective? No.

## Out of scope: polon's δ

Polon's δ is not θ, so sweeping δ or adding damping on top of polon cannot find θ.
- δ floors polon's whitening diagonal, D = q/max q + δ (`_damped_diag`, `lora_playground/optim.py`). Polon's
  out-of-span level stays ℓ = 1 in whitened coordinates at every δ, so no δ gives Y_θ.
- δ changes D only where q/max q < δ. At δ = 1e-4 that is under 3% of coordinates, and q is static from step 2000 on.
- The effective-lr ratio between the two δ values moves under 1% (`results/eff_gain/`).
- The same `self.delta` also floors the r×r inverses C_A, C_B (`_damped_inv_rr`), so a δ ablation moves two floors.

The δ ablation (`results/delta_checks/`) and the polon-plus-damping sweep (`results/theta_sweep/`,
`docs/plans/theta_sweep_prediction.md`) are therefore not θ evidence. Their final gaps all lie within the same-config
spread of polon (Working candidate).

## Implementation gap

The damping code cannot build Y_θ. `damped_placement` (`_dmp_init`, `optim.py`) damps polon's own
T̂ = D^½(I + UMUᵀ)D^½, with M = K − 1 and level 1 in whitened coordinates. It refuses `lowrank_track` and
`lowrank_level_fit`, so it cannot run on the cand tracker. The θ rules of `damping_theta` carry over:
- `boundary`, the parameter-free damping (15) of `nonmyopic_metric.md`, which places θ where a direction relaxes by
  z₀ = 1 over the run:

  θ₀ = (r/N_tok)·√(ν tr T/(ln d + γ))/S;

- `fixed` and `spectral`, for sweeps.

## What remains to derive

1. **Why the optimum θ is finite.** The family's final-loss optimum is θ = ∞ under persistent signal at fixed step
   norm (§2.3 of `theta_derivation.md`). The proposed rescue, an lr at the momentum stability edge (§2.7), lost its
   premise. Out of sample, top-mode relaxation sits far below the edge (`results/repair_noise/`).
2. **Whole-network noise in per-side terms.** The noise term that passes the checks is
   L_noise = (c₁/2N)·tr f(M), f(μ) = μ²φ(2μS), with M the whole-network metric-weighted curvature. A per-direction
   price-and-drain split overstates it beyond the run's whole loss drop (§2.9). A rule needs tr f(M(θ)) from per-side
   T̂ statistics.
3. **The bulk.** The cross-fit moments admit a power law n(λ) ∝ λ^−2.33. That shape is inferred, not measured, and
   PPCA replaces the bulk by one level ℓ_PPCA.
4. **The head signal.** The model's head signal still uses fitted constants (head curvature and b_head from
   `results/head_xf/`), which a derivation must replace.
5. **One θ for the run or θ(t).** The re-optimized remaining-horizon damping grows as θ(t) ∝ 1/ε(t)
   (`nonmyopic_timevarying.md`). Holding θ fixed costs the model several percent of loss (link L3).

A model variant sets θ only after it passes premise checks 1 (noise injection) and 2 (relaxation z) of §2.9 and
ranks the d-side identity below the candidate. The floor-ablation sign (check 5) is not established and is not a check.

## Validated links

| link | result | where |
|---|---|---|
| own-side Fisher scale | τ/κ = 1.05–1.27× Fisher near θ₀ | `results/theta0_gate/` |
| one basis | GN own block diagonal in T's eigenbasis | `results/link_L6/`, `results/t_vs_gn/tables.md` |
| linear step | polar gain / linear gain 0.89–0.96 | `results/link_L4/` |
| relaxation z | own-side drain × ω_s reproduces z within 2× in every band | `results/repair_z/` |
| noise injection | coherent law ½(ν/b)·tr(H·Cov), cross-fit: 1.24–1.45× measured | `results/pinched_total/table.log` |
| band signal | in τ/θ₀ ∈ [1/9, 9) the "signal" is the noise floor's lagged restoring gradient | `results/theta_pers_attrib/nqm_read.log` |
| no momentum edge | out-of-sample top-mode z is 1500–15000× below in-sample | `results/repair_noise/`, `results/m_spectrum/` |

Cross-fit noise loss at polon s4500 in nats (`results/m_spectrum/README.md`):

| metric | L_noise | ΔL vs polon |
|---|---|---|
| polon | 6.29e-2 | — |
| d-side identity | 1.55e-1 | +9.2e-2 ± 1.0e-3 |

## Retracted: in-sample selection

Ritz vectors came from a GN on one set of contexts, while noise and curvature along them were measured on contexts that
included that set. The overlap inflated top-mode noise and top-mode z by orders of magnitude.
- Contaminated: `docs/notes/gap_model.md` Tables A0 (model column), A1, A2, A3 (top bands) and L1, the edge clip ρ,
  and every "top modes near or above z_c" claim.
- Contaminated scripts: `results/gap_model/modenoise/`, `results/flipflop/modes_wrap.py`, `results/eos_probe/`,
  `results/gap_model/eos_h/`.
- Clean: realized steps, T3/40, traces and random-direction checks.
- `precond_sharpness.measure` now hands the noise estimator contexts disjoint from the GN contexts (commit fc8f3325).

## Next steps

No new training run is needed before the sweep. At one seed the runs on disk cannot rank cand, ℓ = 1 and polon:
every gap in the table above is below σ_AdamW (Table B of `damped_inverse_case.md` lists +1.41e-3 as 0.83σ). A
spread rerun or a knob-matched ℓ = 1 run would not change any decision. Every Y_θ arm instead runs on polon's
non-metric knobs (fp32 momentum, δ = 1e-4) from the start.

1. Implement Y_θ on the cand tracker by porting the raw factorization of `_dmp_factor` (`optim.py`) to the tracker's
   U and K/ℓ, with a CPU test that θ = 0 reproduces cand.
2. Check the shape on cached checkpoints (CPU): whether the measured SNR_j and κ_j support exponent 1.
3. Derive a finite θ under the final-loss objective, or a reason the family's optimum is interior. Freeze θ₀ of (15) on
   cand checkpoints as the order-of-magnitude prediction.
4. Coarse sweep of Y_θ, gated on items 1–3: θ at decades around θ₀, polon as control, canonical horizon, lr
   bracketed at the extreme rungs.

Harness guards from this work: the `selection_split` hook (`# SPLIT:` required when a script selects directions and
measures per-sample data) and the `mechanism_gate` hook (no mechanism hunt before a known-answer and an out-of-sample
check).
