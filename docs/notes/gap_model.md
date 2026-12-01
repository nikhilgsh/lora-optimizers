# End-to-end gap model for ℓ=1 − candidate (B16, lr 0.12, linear decay)

The question is whether the whole-network noisy-quadratic model of `polar_step_flow.md` §5i predicts the eval-loss gap
g(t) between the ℓ=1 arm and the candidate from per-state measurements alone, with no fit to the gap. The target is
the M0 fit g(t) = a + b·η(t) over steps 4000–9000, with a = −0.98e-3 and b = +5.66e-3 (`results/t_vs_gn/m0_fit.py`;
reproduced in `results/gap_model/gap_model.log`).

**Result: the model does not predict the gap.**
- Some variants meet the numeric pass criterion (b within 2×, a < 0). Those variants use the concentrated or fitted
  power-law bulk with a single c.
- In every one of them, b comes from top modes near the momentum edge. Their energy is set by the assumed edge clip:
  b_F moves from +3.2e-3 to +9.8e-3 as the clip ratio ρ goes from 0.90 to 0.98.
- They also assign those modes a noise that is measured to be 8–15× lower.
- With the measured per-mode noise, b_F ≤ +2.6e-3, and every variant with a < 0 has b < 0.
- The model's noise injection is 9–100× the per-step noise curvature the run realizes.
- The progress test of Parts B and C integrated T1, which is not signal progress: X cancels 88–98% of P₀. That test
  used the wrong quantity and says nothing about progress.
- The window noise cost validates once the momentum correlation is modelled. The closed-loop window factor G predicts
  ½ΣK within 0.86–0.94× of the measured value at step 7500 (Part B).
- The one-step progress π is no substitute for T1. The measured mean gradient at a state is mostly the displacement of
  the noise floor, so π measures mostly the restoring gradient, not drift (Part B).
- The lag of the measured top modes behind their minima is within noise and at most 6e-5 nats, so it cannot supply a.

All code and outputs are in `results/gap_model/`. Re-run with:
`python inputs.py; python floor_model.py [--rho r]; python gap_model.py; python modenoise/analyze.py; python modenoise/lag.py`
(CPU, under a minute).

## Symbols

| symbol | meaning |
|---|---|
| η(t) | 1 − t/9000, the lr as a fraction of its peak |
| M | P^{1/2} G P^{1/2}: the noise-averaged mean map of the step (ε folded into P), with G the token-mean Gauss–Newton on 32 held-out sequences (`lora_playground/precond_sharpness.py:_measure_mean`) |
| z_k, θ_k | eigenvalues and Ritz values of M, with z_k = η λ_k |
| z_c | 13.57, the momentum edge at β = 0.9 |
| ρ | clip ratio: z is capped at ρ·z_c in the linear recursion |
| c | P-weighted noise scale, tr(P Cov_step)/tr(P G); Cov_step is the covariance of one B16 optimizer-step gradient |
| n_k | v_kᵀ P^{1/2} Cov_step P^{1/2} v_k, the noise variance along mode v_k |
| c_k | n_k / θ_k, the per-mode noise ratio |
| s_k, ℓ_k | s_k = v_kᵀ P^{1/2} ḡ, and the lag loss ℓ_k = s_k²/(2θ_k) |
| ν | 0.0706, the Nesterov noise factor Σ a_k² |
| F(t) | Σ_k ½ λ_k Var y_k, the fluctuation energy of the per-mode recursion |
| T1, T3, T4 | terms of the 40-step three-term split (`results/decay_split/split.py`): first order at the window mean 40⟨g(w̄),Δ̄⟩, noise curvature, and restoring |
| P₀, X | T1 = P₀ + X, with P₀ = Σ_t⟨g(w₀),Δ_t⟩ the progress at the window start w₀ and X = Σ_t⟨g(w̄)−g(w₀),Δ_t⟩ the curvature part (`results/decay_split/t1_relabel.log`) |

## Units of the mean-map measurements

Every mean-map unit used here ran with LORA_SHARP_BSEQ = 16 slots. A B16 step averages D = 3.85 × 16 = 61.6 held-out
documents (`results/trace_reconcile/doc_count_check.json`; library fix 857adf11). The deterministic-equivalent gain is
homogeneous of degree −½ in the noise. `inputs.py` therefore applies these factors:
- z, θ and the trace ×√D = 1.962;
- c ÷D;
- n_k × √D/D, because u = P^{1/2}g scales as D^{1/4} and Cov_step = Cov_doc/(16D).

After correction:
- c = 5.4–5.8e-5, flat from step 500 to 8500;
- tr M = 7906 / 8466 at step 2000 (cand / ℓ=1), against floor_test's c = 5.32e-5 and tr(HP) = 7742 / 8308;
- so the two estimators agree to 2–5%.

The correction leaves two quantities unchanged:
- the injection, since c z² and n θ are each invariant;
- the per-mode ratio c_k / c, since n_k and c were measured with the same b_seq.

What it changes is how close the top modes sit to the edge. The top z doubles:
- at step 500: 33.7 / 32.3 (cand / ℓ=1);
- at step 2000: 22.1 / 28.5;
- at step 4500: 11.2 / 18.7.
- All of these are against z_c = 13.57, so above the linear edge at 500 and 2000 for both arms, and at 4500 for ℓ=1.

## Part A: finite-time fluctuation floor

**Model** (`floor_model.py`). Each mode follows the exact Nesterov recursion of `optimal_metric.md` (8): state
(y, m), ε_t = η_t, λ_t = z_t/η_t, Var ξ = c λ. It is integrated from step 0 to 9000.
- The recursion's self-check reproduces f(z) to 1e-6.
- The top 20 and the Hutchinson trace are measured at 500, 2000, 4500, 6000, 7500 and 8500. They come from the
  eos_probe `_r`/`_h` units plus four new `_h` units at 500 and 2000 (`results/gap_model/eos_h/`).
- λ is linear in t between states and held outside them.
- The default clip is ρ = 0.95; 0.90 and 0.98 are in `floor_model_rho*.log`.

**Bulk families** (`spectrum.py`; ranks 21 to D = 1.80e8):
- pl_cont: a power law continuous at z_20, with its exponent set by the trace (α ≈ 0.86);
- pl_fit: a power law fitted to the top 20 (α ≈ 0.44–0.49), cut off where the trace is reached (N ≈ 1e4);
- flat: the residual trace spread evenly over all D modes;
- conc: the residual trace on N = R/z_20 modes at z_20 (N ≈ 1.2e3).

**Noise sources:**
- c from the mean map, which equals floor_test to 5% after correction;
- c calibrated uniformly to the measured injection;
- the measured per-mode c_k on the top 20, with the random-vector c on the bulk (mn_rand).

**Table A1.** F at step 2000 in nats, cand / ℓ=1, at ρ = 0.95. F is the finite-time energy; F_st = (c/4) tr is the
stationary floor; win is the model's L(w_last) − L(w̄) over 40 steps. The measured bounds are
F ≥ win_meas = 3.36e-3 / 4.57e-3 (`results/m0_jitter`) and F ≤ 0.07, the loss remaining after step 2000.

| noise | bulk | F | win |
|---|---|---|---|
| mean-map c (F_st = 0.109 / 0.116) | flat | 0.030 / 0.034 | 6.3e-3 / 7.4e-3 |
| mean-map c | pl_cont | 0.070 / 0.076 | 2.1e-2 / 2.4e-2 |
| mean-map c | pl_fit | 0.075 / 0.085 | 7.4e-2 / 8.4e-2 |
| mean-map c | conc | 0.061 / 0.069 | 6.0e-2 / 6.7e-2 |
| calibrated uniform c | pl_cont / pl_fit / flat / conc (cand) | 2.9e-3 / 0.7e-3 / 2.5e-3 / 0.1e-3 | 0.7e-3 / 0.7e-3 / 0.3e-3 / 0.1e-3 |
| measured c_k + random-vector bulk | flat | 0.026 / 0.034 | 1.6e-3 / 1.6e-3 |
| same | pl_cont | 0.068 / 0.084 | 1.7e-2 / 2.1e-2 |
| same | conc | 0.059 / 0.076 | 5.8e-2 / 7.4e-2 |

- No variant matches the measured 40-step window excess within 2× on both arms: every value is either above 6e-3 or
  below 1.6e-3.
- The flat bulk with a single c comes closest (1.9× and 1.6×). Its excess sits in the top 20, whose noise is measured
  to be ~10× lower (Table A3).
- With the measured top-mode noise, the flat bulk gives 1.6e-3, which is 2–3× below the bound.

**Table A0.** Per-step noise injection ½E[ξᵀHξ], ×1e-5. The measured value is T3/40. The model value is ½ν c Σ z²
for the top 20 with the single c; the flat bulk adds nothing. This table does not depend on the units correction.

| arm | step 250 meas / model | 4500 meas / model | 7500 meas / model |
|---|---|---|---|
| cand | 64.5 / 557 | 3.59 / 191 | 0.37 / 37.0 |
| ℓ=1 | 74.6 / 594 | 4.44 / 245 | 0.46 / 45.0 |

- With measured n_k, the top-20 injection ½ν Σ n_k θ_k is 4.3e-4 (cand) and 7.9e-4 (ℓ=1) at step 4500. That is 12× and
  18× the total measured value.
- The measured injection falls 170× from step 250 to 7500; the model's falls 15×.

**Table A3. Per-mode noise against curvature** (`modenoise/`, steps 2000 and 4500 of both arms; one 20-step
continuation per state).
- Method: 40 Ritz pairs of M, with Lanczos residual bounds, and 20 Rademacher vectors. The noise is the projections of
  P^{1/2} times 128 per-document held-out gradients.
- Columns: the median of c_k/c_rand over the Ritz pairs in a θ band, θ corrected. c_rand = mean n / mean Rayleigh over
  the random vectors, 5.8–6.6e-5 after correction. "conv" counts pairs with relative residual below 0.05.

| state | θ ≥ 6 | 2 ≤ θ < 6 | 0.6 ≤ θ < 2 | θ < 0.6 |
|---|---|---|---|---|
| cand 2000 | 0.13 (14 of 20 conv) | 0.82 | 2.7 | 2.7 |
| cand 4500 | 0.065 (12 of 14) | 0.32 | 1.5 | 7.9 |
| ℓ=1 2000 | 0.13 (15 of 21) | 0.60 | 3.5 | 1.8 |
| ℓ=1 4500 | 0.095 (16 of 16) | 0.48 | 1.9 | 6.9 |

- C = cH fails per mode. On the converged top modes the noise is 8–15× below c·θ. Across the Ritz range, n_k is
  roughly flat in θ: the preconditioner nearly whitens the noise there.
- The random-vector mean lies about 100× below one power law through the Ritz pairs, so no single n(θ) covers top and
  bulk.
- Unconverged Ritz values down to −0.17 appear (M is PSD), so the lowest band is indicative only.
- Full covariance against the Kronecker model: tr(P Cov) = 0.468 against 0.441 (cand 2000), within 6%.

**Table A2. ΔF = F(ℓ=1) − F(cand)** fitted as a_F + b_F η over the eval steps 4000–9000, ×1e-3, with a_F / b_F per
cell. Target: a = −0.98, b = +5.66. ρ is the clip ratio.

| noise, ρ | pl_cont | pl_fit | flat | conc |
|---|---|---|---|---|
| mean-map c, 0.90 | +2.06 / +1.88 | +0.37 / +4.12 | +4.26 / −1.47 | −0.02 / +3.17 |
| mean-map c, 0.95 | +1.78 / +3.65 | +0.09 / +5.88 | +3.99 / +0.30 | −0.30 / +4.94 |
| mean-map c, 0.98 | +1.02 / +8.54 | −0.68 / +10.78 | +3.22 / +5.20 | −1.06 / +9.84 |
| calibrated uniform c, 0.95 | +0.05 / +0.04 | −0.02 / +0.06 | +0.36 / −0.01 | −0.00 / +0.01 |
| measured c_k + random bulk, 0.95 | +2.19 / +2.28 | −0.25 / −1.84 | +7.54 / −0.14 | −0.41 / −1.11 |

- **Numeric passes:** conc at every ρ (b_F 3.2–9.8, a_F −0.02 to −1.06) and pl_fit at ρ = 0.98. The floor_test noise
  gives the same within 0.6e-3.
- **Why they do not count:**
  - their b comes from the top modes, which sit above or at the edge, so the clip sets their energy;
  - their window excess is 15–22× the measurement;
  - their injection is at least 50× the measured T3/40 at step 4500;
  - with the measured top-mode noise, the same bulks give b_F = −1.1 and −1.8, the wrong sign.
- **Sensitivity to the bulk:** the bulk family changes b_F by up to 6e-3 at fixed ρ. ρ changes it by up to 6e-3 at
  fixed bulk.

## Part B: progress term

**Table B1.** Realized 40-step window terms, ×1e-3, at each arm's own state, cand / ℓ=1
(`results/decay_split`, `results/step_decomp`). Steps 250 and 4500 ran on Blackwell, 7500 on L40S. Pairs within a
state are matched; comparisons across states cross hardware.

| step | η | T1 | T1 ratio | T2_sh | T3 + T4 | dL |
|---|---|---|---|---|---|---|
| 250 | 0.97 | −5.48 / −3.19 | 0.58 | −1.01 / −1.19 | −4.21 / −3.84 | −7.96 / −5.13 |
| 4500 | 0.50 | −0.658 / −0.271 | 0.41 | −0.011 / −0.021 | −0.680 / −0.810 | −1.067 / −0.806 |
| 7500 | 0.17 | −0.192 / −0.176 | 0.92 | +0.007 / +0.008 | −0.081 / −0.100 | −0.225 / −0.237 |

**Table B2.** Per-step ℓ=1 − cand differences, ×1e-6 per step, against the eval-gap slope.
- slope_fwd: the gap change over [s, s+250] divided by 250.
- slope_ctr: the gap change over [s−250, s+250] divided by 500.
- The gap jitters by ±0.3e-3 between evals, so a 250-step slope carries an uncertainty of about ±1.7e-6.

| step | ΔT1/40 | Δ(T1+T4)/40 | ΔdL/40 | slope_fwd | slope_ctr |
|---|---|---|---|---|---|
| 250 | +57.4 | −33.6 | +70.8 | +14.2 | — |
| 4500 | +9.7 | −2.0 | +6.5 | −0.0 | −0.9 |
| 7500 | +0.4 | −1.0 | −0.3 | −0.8 | −0.2 |

- T1 + T4 has the wrong sign at step 250. At 4500 and 7500 it agrees with the slope within the slope's uncertainty.
- T1 alone fails at 250 and 4500.
- T1 is not signal progress. It splits as P₀ + X, and X cancels 88–98% of P₀ in every window, so T1 is a small
  difference of large terms. Table B2 therefore tests the wrong quantity.
- Unlike the T1 ratio, the P₀ ratio (ℓ=1 over cand) is above one at all three states (`polar_step_flow.md` §5h
  item 13).
- At each arm's own state the one-step model's ratios match the realized P₀ and T3 ratios within one SE at step 4500
  (`polar_step_flow.md` §5h item 18).
- In absolute size the model's progress is 0.65–0.67 of P₀/40, through a momentum-delayed restoring term.
- The pooled stationary floor of the displacement gradient accounts for the measured ‖ḡ‖² at every scored state, with
  nothing fitted. Floor over measured lies between 0.96 and 1.50.
- Both π and P₀ are therefore mostly restoring, not drift (`polar_step_flow.md` §5h item 24).
- Per-step (π, N) scores rank the candidate above polon-like at every scored state, against the training order
  (`polar_step_flow.md` §5h item 23), so integrating π would not test a ranking either.

**Window noise cost with momentum correlation** (`polar_step_flow.md` §5h item 19). The closed-loop window factor
G(z, W) of the EMA-Nesterov step comes from a Lyapunov solve, matches Monte Carlo, and prices the cross terms of the
window's second-order cost.
- With the polar step's measured injection, the predicted ½ΣK at step 7500 is 0.86–0.94× the measured value.
- The linear form's injection is 2.1–2.3× the polar step's there. The T3 of Table A0 sums per-step terms without the
  cross terms.
- The signal part of the window is over-predicted 4.6–5.0× at step 7500. There the signal is about 1e-3 of the noise
  in the metric, so that test is inconclusive.

**Table L1. Lag of the top modes behind their minima** (`modenoise/lag.py`).
- Columns: Σℓ_k sums the noise-debiased s_k²/(2θ_k) over the converged pairs among the top 20. Debiasing subtracts
  the variance of the 128-document mean; no split-half estimate is possible, because the per-document projections
  were not saved. "raw" is without debiasing. |s|/SE is the median signal-to-noise of s_k.
- ℓ_k is invariant under the units correction.

| step | cand Σℓ (raw) | ℓ=1 Σℓ (raw) | median \|s\|/SE |
|---|---|---|---|
| 2000 | 4.3e-6 (4.3e-5), 14 modes | 2.1e-5 (6.1e-5), 15 modes | 0.9–1.0 |
| 4500 | 4.3e-6 (4.2e-5), 13 modes | 2.0e-5 (7.0e-5), 17 modes | 1.0–1.1 |

- The signal along the top modes is at the noise level.
- The lag loss is at most 7e-5 nats even before debiasing, against |a| = 1e-3.
- The bending-valley hypothesis predicted Σℓ larger for the candidate. That prediction has no support, and on these
  modes the lag cannot produce a. The modes beyond the top 20 are not covered.

## Part C: end-to-end

Prediction: gap(t) = Σ_{s<t} (π_l1 − π_cand) + ΔF(t), with π the per-step progress interpolated between states
(`gap_model.py`; Table C1 in `gap_model.log`).
- **π = T1/40:** the cumulative term reaches +98e-3 at step 2000 and +173e-3 at 9000, against a measured gap of +4.7e-3
  and −0.7e-3. T1 is not signal progress (Part B), so this arm of the test is void, not a refutation of progress
  integration.
- **π = 0:** a and b are those of Table A2.
- **Which term carries what:** b·η is carried only by near-edge top-mode energy under an assumed clip and a refuted
  noise level. With measured noise, nothing carries b. Negative a appears only together with the concentrated or
  pl_fit bulk; it is not a separate mechanism.

## Assumption ledger

| item | status |
|---|---|
| top-20 z_k and tr M at six states, both arms | measured; corrected ×1.962 for documents per step |
| c (5.4–5.8e-5, flat in time) | measured; agrees with floor_test after correction; 1/c is 0.74–0.82 × the supervised tokens per step (`polar_step_flow.md` §5h item 21) |
| per-mode n_k and s_k at 2000 and 4500 | measured (Tables A3, L1); 128 documents, so the sampling error of each n_k is about 13% |
| C = cH with one c | refuted per mode (Table A3) |
| linear recursion with the mean-map gain sets the noise energy along mode k | refuted: the top-20 injection is 12–18× the measured T3/40 even with measured n_k |
| energy of modes above the linear edge | assumed through the clip ρ; b depends on it (Table A2) |
| bulk spectrum shape | assumed: four families; the result depends on the choice |
| mode identity by rank across states, λ linear in t between states, held before 500 | assumed |
| T3/40 as the per-step injection | derived for the per-step part; the window's cross terms are priced by the closed-loop G, which matches at step 7500 (Part B) |
| T1/40 as the progress rate | wrong quantity: T1 = P₀ + X with X cancelling 88–98% of P₀ (Part B) |
| one-step model ratios at each arm's own state | measured at step 4500: progress and noise ratios within one SE of the realized P₀ and T3 ratios |
| one-step π as signal progress | refuted: the mean gradient is mostly noise-floor displacement (Part B) |
| per-step (π, N) scores rank rules | refuted: they fail the ordering gate at every scored state (Part B) |
| one seed per arm; eval-gap slopes ±1.7e-6 per step | measured |

## Open

The progress integration of Part C has no signal-progress quantity to integrate. T1 is mostly cancelled curvature,
and the own-state π and P₀ are mostly restoring (Part B). The drift part of the mean gradient is not separated at any
state. The test of a model-based ranking is the final-loss evaluator (`results/finalloss_eval/`, in progress).

The injection the model puts on the top modes of M is an order of magnitude above what the realized steps carry. The
measurement that discriminates is a projection of saved steps on the top modes. It overlaps the flip-flop test at step
2000 (`results/flipflop/`), which is running, and is pending there.
