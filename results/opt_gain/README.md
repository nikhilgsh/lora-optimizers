# opt_gain: per-column-mode gain profile and a provisional Corollary 12 shortfall

Source: `docs/notes/polar_step_flow.md` Sections 5b (Proposition 7) and 5f (Proposition 11, Corollary 12). Inputs are the
step-400 state and the 10 sides of `results/t_vs_gn`, all already on disk. No new runs were made.

- `opt_gain.py` computes the profile and the shortfall. Its docstring holds every formula.
  Run: `python results/opt_gain/opt_gain.py results/opt_gain/opt_gain.json` (local GPU, about 6 min).
- `table.py` prints `table.txt` from `opt_gain.json`.
- `opt_gain.log` is the run log.

## What is computed

- **Modes.** The eigenvectors q_j and eigenvalues h_j of the d-side sampled-target Fisher at w̄, computed as
  `N_TOK · r · mean fbar` from `CF_share0..3`. The factor r is there because fbar is the mean of ZᵀZ with Z = g/√r. H_r is
  not saved, so the analysis works per **column** mode j with the sum over rows. The row gain α_k of the polar step is
  replaced by one scalar per factor, α_X = tr(A C_r)/tr C_r with A = (τC_r)^(-1/2). This is (S2).
- **Gain** y_j = q_jᵀ Y q_j for each of Y_Φ, Y_cand, I and diag(q)^(-1). The Y matrices are built by
  `results/t_vs_gn/jfun.metric`. The profile is the slope of log(y_j h_j) against log h_j, fitted per mode and over the
  log-spaced h bins. T^(-1) gives a slope of 0 and Y = I gives 1.
- **Noise** n_j = q_jᵀ Cd_raw q_j is the gradient variance per B16 batch along q_j, summed over rows. The A6 check is
  n_j/h_j, compared with c = 1.3/23401, together with the slope of log n_j against log h_j (A6 predicts 1).
- **Signal (PLACEHOLDER)** g2_j = Σ_k (Ḡ1 q_j)_k (Ḡ2 q_j)_k, a split-half product taken from `J_bar_share1..4`. w̄
  averages only 40 iterates, so g2_j still contains residual restoring force. On fast modes the gradient comes from the
  moving valley and the mode cannot consume it, which violates (S3). The plateau of the lagged autocovariance should
  replace this estimate.
- **Loss** follows Proposition 7 per column mode, in absolute loss units with the measured noise:
  L_j = ω_j(−g2_j/(2h_j) + e y_j n_j/4), where ω_j = 1 − exp(−2 e y_j h_j t_h).
  At model level all factors share one learning rate. The step size of factor X is e_X = lr · α_X/‖f_X‖_F, with
  ‖f_X‖_F² = r tr(Y²C_d)/(ν tr(YC_d)). L* is the minimum over lr of the sum over the 10 sides. The script also reports
  the minimum over a separate step size per factor.
- **Reference.** Σ_j ℓ(x*(a_j)) with a_j = 4 SNR_j t_h and SNR_j = g2_j/n_j, where x* solves e^x + x = 1 + a. The
  shortfall is ΔL = L* − reference. The reference cancels in ΔL_Φ − ΔL_cand = L*_Φ − L*_cand.
- **Settings.** t_h ∈ {600, 9000}. B16 uses the measured noise; B128 divides n_j by 8.

## Results

| side | slope of log(y·h): Φ | cand | qinv | n/h ÷ c | slope of log n vs log h | fraction of modes with g2 ≤ 0 |
|---|---|---|---|---|---|---|
| L11 q_proj A | +0.56 | +0.56 | +0.91 | 0.96 | 0.91 | 0.02 |
| L11 q_proj B | +0.33 | +0.28 | +0.42 | 1.30 | 0.90 | 0.09 |
| L11 v_proj B | +0.70 | +0.71 | +0.88 | 1.19 | 0.54 | 0.02 |
| L3 q_proj A | +0.54 | +0.54 | +0.89 | 1.21 | 0.90 | 0.05 |
| L3 q_proj B | +0.46 | +0.40 | +0.55 | 1.81 | 0.89 | 0.15 |
| L3 v_proj B | +0.89 | +0.89 | +0.97 | 2.90 | 0.29 | 0.09 |
| L11 down_proj A | +0.73 | +0.74 | +0.86 | 1.12 | 0.74 | 0.00 |
| L11 up_proj B | +0.79 | +0.79 | +0.85 | 1.46 | 0.68 | 0.02 |
| L3 down_proj A | +0.77 | +0.78 | +0.88 | 1.41 | 0.77 | 0.03 |
| L3 up_proj B | +0.84 | +0.83 | +0.88 | 2.10 | 0.68 | 0.04 |

Y = I has a slope of exactly +1 on every side.

On the same sides, the slope of log x*(a) against log h is 0.02 to 0.20 at B16 with t_h = 600, and 0.01 to 0.08 at
t_h = 9000. That slope is the effective exponent of the optimum gain, where μ*·h ∝ x*.

| setting | L*_Φ − L*_cand (loss) | ΔL_Φ (loss) | share of ΔL_Φ from g2 ≤ 0 modes | part of Φ − cand from g2 ≤ 0 modes |
|---|---|---|---|---|
| B16, t_h = 600 | +8.6e-6 | 3.0e-3 | 0.04 | +1.9e-6 |
| B16, t_h = 9000 | −1.6e-5 | 1.5e-3 | 0.10 | +0.5e-6 |
| B128, t_h = 600 | −1.2e-5 | 1.9e-3 | 0.08 | +1.1e-6 |
| B128, t_h = 9000 | −1.3e-5 | 5.4e-4 | 0.25 | −0.2e-6 |

The per-side breakdown is in `table.txt`.
