# theta_origin predictions (written before the measurement)

Setting: polon_seed1 step 4500, layers 5 and 11 (28 sides), T1 = mean over 48 noise batches of xᵀx
(A: x = BᵀG, B: x = A Gᵀ), T2 from 48 disjoint batches. v_j, τ_j = eigenpairs of T1.
Polon's metric Q̂ = D^½ R̂ D^½, D = q̃/q_max, q̃ = q + δ q_max, R̂ = I + U(K − I)Uᵀ.
w_j = D^-½ v_j. Exact split: y_j = v_jᵀQ̂⁻¹v_j = w_jᵀUK⁻¹Uᵀw_j (head) + ‖(I − UUᵀ)w_j‖² (tail).
f_j = ‖Uᵀw_j‖²/‖w_j‖² (in-span fraction). D_T = q̃ · τ̄/AM(q), τ̄ = tr T1/d (q rescaled so its mean matches
mean diag T1). θ_j = 1/(Σ_i v_ji²/D_T,i). PR_j = 1/(d Σ_i v_ji⁴) (1 = flat, 1/3 = Gaussian random, 1/d = one coordinate).

## P1. Tail θ_j against HM(q̃)
- Prediction: over tail directions (f_j < ½), median θ_j / HM(D_T) per side lies in [0.5, 1.5] for most sides
  (median over sides in [0.5, 1.5]); tail v_j are delocalized, median PR_j ≥ 0.15; Pearson corr_i(v_ji², 1/q̃_i)
  is small and positive (median over sides in [0, 0.2]): tail eigenvectors lean toward low-q coordinates.
- Scatter: the per-side tail summary θ_tail = median over tail directions of θ_j explains ≥ 30% of the per-side
  variance of log(θ_fit/HM) (1 − var log(θ_fit/θ_tail) / var log(θ_fit/HM)).
- Kill: median θ_j/HM outside [1/3, 3]; or explained fraction ≤ 0 (θ_tail no better than HM).

## P2. Head check and boundary
- Prediction: directions mostly inside the sketch span (f_j > 0.9) have y_j τ_j ≈ 1 in T units
  (y in D_T units), median over sides in [0.5, 2].
- Boundary: f_j (smoothed over eigen-rank) crosses ½ near eigen-rank k (the sketch rank), within a factor 1.5,
  not at τ_j = θ_fit. Fraction of directions with f_j > ½ ≈ k/d: ~0.5 at d = 512, ~0.125 at d = 2048,
  ~0.03 at d = 8192 (k = 256).
- Kill: head median y τ outside [1/3, 3]; or crossing rank / k outside [1/2, 2] on most sides while the τ = θ_fit
  rank matches within 1.5×.

## P3. Smooth (τ+θ)⁻¹ against a sharp two-piece switch
- Models, each with one free overall scale only where stated, rms of log y with equal weight per log10(τ/τ̄) bin
  (the polon_shape_fit.log weighting):
  (a) y ∝ (τ + θ)⁻¹, θ and scale fitted;
  (b) two-piece, no θ: y = 1/τ_j if f_j ≥ ½ else 1/θ_j (T units, scale fitted);
  (c) soft two-piece, no θ: y = f_j/τ_j + (1 − f_j)/θ_j (T units, scale fitted).
- Prediction: rms(c) ≤ rms(a) on most sides; rms(b) within 1.5× of rms(a) (median over sides).
- Kill: rms(b) and rms(c) both > 2× rms(a) (median): the switch picture does not describe the gain.


Read from `optim.py` `_lowrank_group` (deployed core `lam - 1` on U, complement at 1 in whitened coordinates):
polon deploys its sketch K, ℓ=1 ("L1", `--lowrank_track_level_one`) deploys the tracker's K, cand deploys K/ℓ.
All three whiten by D0 = q/q_max + δ (cand and L1 with `--lowrank_track_rebase`, no tracker diagonal), whose
whitened running average has unit diagonal (optim.py comments at the KLF / oi tracker). So, relative to the head
(K on a unit-diagonal scale), the complement sits at 1 for polon and L1 and at ℓ for cand. In T units the
off-subspace level of each rule is θ_rule,j = c_rule / Σ_i v_ji²/q̃_i, c = 1 (polon, L1), ℓ (cand), and for
delocalized v: θ_rule/τ̄ = c_rule · HM(q + δ q_max)/AM(q), with each run's own q and δ.
States on disk: polon (δ 1e-4) and polon_d8 (δ 1e-8) at steps 2000/4500/7000/8500 (polon_seed1); cand and L1
(both δ 1e-8, bf16 momentum, ns 6, tracker) at steps 250..2000 (long_pair/lin_cand[_l1]_lr0.12). The common step is 2000.

## P4. PPCA-family off-subspace θ
- Prediction (state level): ℓ < 1 on most sides, median over sides in [0.2, 0.8], so θ_cand/θ_L1 = ℓ < 1.
  θ_L1/θ_polon < 1 (δ 1e-8 floors q at a lower level, lowering the harmonic mean), median in [0.3, 0.95];
  θ_d8/θ_polon < 1 at 2000 and 4500, same range.
- Implied training ordering if "larger θ, up to polon's, is better": polon < {L1, d8} < cand in final loss.
  Observed: polon 0.34405 < L1 0.34478 < cand 0.34546; polon beats d8 by 1.03e-3. This is an ordinal prediction
  only; no map from θ to loss is derived, and every gap is below σ_AdamW (one seed), so agreement is weak evidence.
- Kill: median ℓ ≥ 1 (cand not below L1 in θ), or median θ_L1/θ_polon ≥ 1 (L1 not below polon): the θ story
  then fails to order the arms.

## P5 (post hoc, written after P1-P3 results, before computing)
P1 found tail θ_j ≈ HM on every side but θ_j does not explain the scatter of θ_fit/HM; P2-P3 found the switch at
sketch rank k. Hypothesis: θ_fit is a smoothing parameter set by the switch location, i.e. by τ_(k) (the k-th largest
τ) relative to HM.
- Prediction: across sides, log θ_fit is better predicted by a combination of log τ_(k) and log HM than by log HM
  alone: least-squares fit log θ_fit = a + b log τ_(k) + c log HM explains ≥ 50% of the variance of
  log(θ_fit/τ̄) (all in τ̄ units), and θ_fit lies between min(HM, τ_(k)) and max(HM, τ_(k)) on ≥ 70% of sides.
- Kill: explained variance < 20%, or the between-rule holds on < 50% of sides.
- Also check (A3's premise q ∝ diag T): per side HM/AM computed from diag T1 vs from q̃.

# Outcomes (appended after computing; logs in this directory)
- P1: θ_j/HM over tail directions 0.98 [0.88, 1.43], PR 0.30 [0.22, 0.33], corr 0.05 [−0.13, 0.12]: SUPPORTED.
  Scatter part: θ_tail explains −0.12 of the variance of log(θ_fit/HM): KILLED (analyze.log).
- P2: head yτ 1.07 (d 512), 1.13 (2048), 2.27 (8192); overall median within [0.5, 2] but d = 8192 off by 2.3x.
  Boundary r_c/k 1.44 / 0.98 / 0.90 vs #(τ>θ_fit)/k 1.53 / 1.97 / 3.75: switch at k, SUPPORTED at d ≥ 2048,
  coarse at d = 512 (analyze.log).
- P3: rms (a) 0.27, (b) 0.16 (below (a) on 64% of sides), (c) 0.29 (46%): (b) SUPPORTED, (c) ≤ (a) on most sides
  FAILED (analyze.log).
- P4: ℓ = θ_cand/θ_L1 0.37 [0.22, 0.73]: SUPPORTED. θ_L1/θ_polon 0.99 [0.51, 1.07], θ_d8/θ_polon 0.97: outside the
  predicted [0.3, 0.95] (not killed: medians < 1, but barely): the δ floor binds on almost no coordinate.
  Ordering polon < L1, d8 < cand matches in sign; sizes do not follow the θ ratios (p4_ppca_theta.log).
- P5 (post hoc): R² 0.25 with log HM + log τ_(k); θ_fit between HM and τ_(k) on 43% of sides: KILLED (posthoc.log).
  θ_fit identified within 0.33 [0.14, 1.0] decades (fit_width.log).
