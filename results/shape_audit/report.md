# Audit of Y_θ = (T̂_PPCA + θI)⁻¹ (raw) as the principled d-side candidate

**Verdict.** Don't build the shape as written. It is not cand at θ=0: it drops polon's diagonal D, so the whole bulk becomes the identity. The derivation does support raw θI, but added to a raw estimate of T. The cand tracker already provides one: D^½ N D^½. Build Y_θ = (D^½ N D^½ + θI)⁻¹, with N = ℓ(I−UUᵀ) + UKUᵀ (cand's whitened PPCA). It equals cand exactly at θ=0, and `_dmp_factor` (optim.py:10013) already applies it to polon's sketch. Before any θ sweep, two problems come first. (i) About half of cand's deficit to polon is non-shape. (ii) Under the final-loss objective with persistent signal, the family's optimum is θ=∞, so a finite θ is not derived.

## 1. What each arm deploys (raw d coordinates, scale dropped by the merged Frobenius rule)
- Common direction: S = D^-½ R̂^-½ and SSᵀ = Q̂⁻¹ = D^-½ R̂⁻¹ D^-½ (optim.py:11433-11434, `_lowrank_isqrt` 11492). D^-½ comes from `_rdinv` variant A, D = q/max q + δ (optim.py:2737-2767, `_rdinv_side` 10184-10221). R̂ = I + U(λ−1)Uᵀ (`_lowrank_group` 11366-11420).
- **polon** (track off): λ = K from the Nyström sketch of the whitened rows Zw = Z·D^-½ (11599-11600), refreshed every 200 steps. Y = D^-½ [I + U(K−1)Uᵀ]⁻¹ D^-½, so the out-of-span level is 1 in whitened units, with δ = 1e-4.
- **cand** (oi): λ = oiK/oil (11396). The tracker reads Z̃ = Z·D^-½ (8059, 8073) and keeps whitened PPCA N = ℓP + UKUᵀ with K_i ≥ ℓ (floor on), rebased to the current D (8081-8095). Y = D^-½ N⁻¹ D^-½ = (D^½ N D^½)⁻¹, with δ = 1e-8.
- **ℓ=1** (oi + level_one): λ = oiK (11396). Y = D^-½ [P + UKUᵀ]⁻¹ D^-½, the same shape as polon with a different estimator.
- **So cand is D-whitened PPCA, T̂ = D^½ N D^½, not the raw-coordinate T̂_PPCA.** The proposed raw form needs U and K from raw T and puts one level ℓ on the raw complement, which is a new estimator. Its bulk is the d-side identity on d−k directions. The cross-fit noise loss at polon s4500 is 6.29e-2 for polon and 1.55e-1 for the d-side identity (theta_handoff.md; `results/m_spectrum`, file not opened).
- `damped_placement` raw is (polon T̂ + θ̃I)⁻¹ through Λ = 1 + θ̃/D (10013-10048). Whitened is K → (K+w)/(1+w) (11410-11411). `_dmp_init` refuses the oi tracker (9876-9878).

## 2. Status of each derivation premise
- **(a) Damped-inverse form.** Derived only for the myopic one-step objective (optimal_metric.md §4, Prop 1, eq (2')). In theta_derivation.md §2.3 Prop 4 the family y_j = a/(τ_j+θ) is assumed ("Take ... the family"). §2.5 states that the unrestricted final-loss gain, z(τ/θ*;Z)/τ, is not a damped inverse. Under persistent signal (π ≳ 0.05) the family's optimum is θ = ∞ (§2.3, 112/112 sides).
- **(b) Raw vs whitened placement.** `merged_fro_step` (optim.py:1620-1700) normalizes each factor by its raw Frobenius norm and merges with ‖B dA + dB A‖_F.
  - ‖B dA‖² = Σ_j dA_{:,j}ᵀ (BᵀB) dA_{:,j}: B weights the r side, so every raw d_in coordinate has the same weight, and that holds after any rotation. Hence n_j = 1 in raw d, the same for B (d_out).
  - Nothing in the rule makes n_j ∝ D_j, so whitened placement (θ′D) is not derived. Raw θI is derived from (2'), given (E), (A6), (Lin) and uniform SNR.
  - The A–B cross term 2⟨Bᵀ dB, dA Aᵀ⟩ adds d-side weight along row(A) (and col(B)). That is a rank-r departure from uniform; it is not D. It is listed as contradicted (damped_inverse_case.md §2, theta_audit F3).
  - (2') puts θ on the raw T. It does not say which estimator of T to use, and keeping D is an estimator choice.
- **(c) Uniform SNR.** Contradicted. In bands.log (s4500 cand), pooled SNR is 2.98e-4 at τ/θ₀ ∈ [1/9,1/3), 1.31e-3 at [1/3,3), 2.69e-3 at [3,9) and 2.59e-2 above 9. That is SNR ∝ τ^β with β ≈ 0.4–0.7 across the middle bands.
  - With the measured SNR, (2') gives p_j ∝ τ^β/(τ+θ): gains rise with τ below θ and fall as τ^-(1−β) above it. That is non-monotone and flatter than an inverse.
  - The measured κ ∝ τ^1.48 (Table A) pushes the opposite way, toward a steeper exponent.
  - theta_handoff.md reattributes this band "signal" to the noise floor's lagged restoring gradient. So the measured SNR_j is not a signal measurement, and the exponent is undetermined, not 1.
- **(d) Single-level PPCA bulk.** bulk_spread/README.md describes the bulk of M under polon. Its three cross-fit moments favour a power law, a = 2.33 over z 0.21–8445, over lump-plus-spikes (which misses the tail drop by about 6×). This is inferred, not a measured density.
  - cand's bulk is ℓ·D, which is not flat in raw coordinates. The raw single-level bulk would flatten it, against that evidence.

## 3. Training evidence: eval loss at step 9000, Llama-3.2-1B/OpenMath, r256, B16, linear decay, seed 0
- **Arms:**
  - polon reference (542474e9): 0.34405
  - polon run0 at HEAD (f53521a8): 0.34389
  - polon_seed1/ref (8969f710): 0.34456. Its config has seed 0 despite the directory name, so it is a same-config, cross-commit rerun.
  - polon_seed1/d8: 0.34467
  - run1 (δ = 1e-8): 0.34492
  - cand: 0.34546
  - ℓ=1: 0.34478
  - cand_pm: 0.34508
  - run2 (ℓ=1, δ = 1e-4): 0.34487
  - phi: 0.34606
- **lr ladders** (0.08 / 0.12 / 0.19), each bracketed at 0.12:
  - cand: 0.34739 / 0.34546 / 0.34815
  - ℓ=1: 0.34608 / 0.34478 / 0.34735
  - phi: 0.34760 / 0.34606 / 0.34724
- **Config diff** (the event "config" lines):
  - cand vs ℓ=1: only `lowrank_track_level_one` differs. This is the only pure shape contrast; it also differs in commit (10b064e7 vs 765eed67).
  - cand_pm vs cand: `cw_momentum_dtype` fp32 vs bf16 and `precond_delta` 1e-4 vs 1e-8. Both are non-shape.
  - cand vs polon: shape (level ℓ vs 1) plus estimator knobs: `lowrank_track` oi + floor + rebase + start first vs the Nyström sketch, `lowrank_probe`, `lowrank_ny_store` (inactive once tracking starts), bf16 momentum, and δ.
- **Gap attribution** (cand − polon = +1.41e-3 vs the reference, +1.57e-3 vs run0):
  - Shape (cand − ℓ=1): +6.8e-4.
  - Non-shape (ℓ=1 − polon, same metric shape): +7.3e-4. It is not δ: run2 − ℓ=1 = +9e-5.
  - Momentum dtype + δ recover 3.8e-4 (cand_pm − cand), leaving about 3.5e-4 for the tracker vs sketch, plus noise. No ℓ=1+fp32-momentum or polon+tracker arm exists to split this further.
- **Spread:**
  - Same-config polon runs across commits differ by 1.6e-4 (ref vs run0) and 6.7e-4 (run0 vs seed1/ref).
  - δ = 1e-8 costs +1.03e-3 at f53521a8 but only +1.1e-4 at 8969f710.
  - The 3e-5 / 1.2e-4 same-seed cand / ℓ=1 rerun spreads in polon_lever_ablations.md: I did not find their logs (unverified).
  - The paired-seed s1 runs (results/paired_seed) stop at step 250.
  - Every gap above is 1–2× the cross-commit spread.

## 4. Raw-placement damped PPCA on disk?
- No arm on disk is damped PPCA in either placement. The theta_sweep runs (2b0d472b) damp polon's level-1 T̂. Against the control 0.34456 (a different commit):

  | placement | θ̃ = 3e-4 | θ̃ = 3e-3 |
  |---|---|---|
  | raw | 0.34402 | 0.34491 |
  | whitened | 0.34499 | 0.34449 |

- All four are within ±5.4e-4 of the control. The frozen raw predictions (+1.3e-3, +4.7e-3; theta_sweep_prediction.md) failed.
- The only whitened-damping-of-PPCA data point is ℓ=1 vs cand (θ′ = 1−ℓ on the complement, exact there; the span is not shifted): ℓ=1 is better by 6.8e-4, one seed, about 1× the spread.
- So there is no discriminating evidence for raw vs whitened damping of PPCA.

## 5. Premise ledger (asterisk = a failure would change the SHAPE, not just θ)
| premise | status |
|---|---|
| *(T+θ)⁻¹ form under the final-loss objective | assumed (myopic-derived only); the unrestricted optimum is not a damped inverse |
| *exponent 1 | contradicted both ways: κ ∝ τ^1.48 (steeper), rising SNR (flatter) |
| *uniform SNR_j | contradicted (bands.log); its reattribution to the floor's restoring gradient is unsettled |
| *raw θI placement | derived from n_j uniform in raw (merged_fro_step), up to the rank-r cross term (contradicted premise) |
| *T̂ = raw single-level PPCA | contradicted as "cand at θ=0" (cand is D^½ N D^½); a flat raw bulk is disfavoured by bulk_spread and by the d-identity noise loss |
| *(E) one shared basis | measured for GN vs T (link_L6), not for D |
| (A6) h ∝ T | measured, 1.05–1.27× (theta0_gate) |
| (Lin) linear step | measured 0.89–0.96 (link_L4); polar damping 0.40–0.76 on high-noise directions (msign_det_equiv) |
| finite θ optimal | contradicted under persistent signal (§2.3); the stability-edge rescue is withdrawn (handoff) |
| cand ≈ polon apart from shape | contradicted: about half the gap is estimator/momentum (§3) |

## Next steps, in order
1. Implement raw damping on the cand tracker, (D^½ N D^½ + θI)⁻¹, by porting `_dmp_factor` with U, K/ℓ. Add a CPU test that θ = 0 reproduces cand.
2. Close the non-shape gap first: run ℓ=1 with fp32 momentum and δ = 1e-4. If it reaches polon, the tracker is clean and shape is the only axis left.
3. Measure the same-seed spread at one commit.
4. Only then run a θ sweep, as decades around θ₀ with polon as the control.

What is speculation here: whether a flat raw bulk loses. That rests on model noise losses, not on any training run.
