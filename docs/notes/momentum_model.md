# Momentum model for the d-side metric oracle: signal + noise vs pure noise

Thread note for `docs/notes/dside_metric_oracle.md`: the momentum M fed to the oracle's step-error computation was
modelled as pure noise, M = G T̃^{1/2}. This note derives the momentum the optimizer actually forms, measures its
signal on real momenta, and checks whether the signal changes the candidate errors or ranking.
Code: `lora_playground/momentum_model.py` (tests `tests/test_momentum_model.py`), driver `scripts/diag/momentum_signal.py`.

## Symbols

- r = 256 rank, d the preconditioned side's width; every factor quantity is r × d (B side transposed).
- g_s (r × d): the factor gradient the optimizer sees at step s (accumulated over the B16 step batch).
- ḡ = E g_s: the mean gradient at the checkpoint; ε_s = g_s − ḡ, rows iid N(0, Σ), independent over s (assumed).
- T = E[g_sᵀ g_s]/r = ḡᵀḡ/r + Σ (d × d): the truth's metric (`head_block_score.truth`, undamped).
- T̃ = c_a T + c_b I: the damped reference (c_a, c_b fitted so polon's diagonal is D = c_a q + c_b).
- β = β₁ = 0.9. G (r × d) iid N(0, 1).
- ρ_g = ‖ḡ‖²/(r tr Σ): per-step signal-to-noise ratio. ρ_M = a²‖ḡ‖²/(b² r tr Σ): the same for M = a ḡ + b G Σ^{1/2}.

## Derived: the vector the step consumes

Optimizer (`lora_playground/optim.py`, `CurvatureWhitenLoRA._cw_apply_grouped`, inherited by `LowRankCurvatureWhitenLoRA`):

- stored momentum (optim.py:4078 fp32 store; 4081–4083 with `--cw_momentum_dtype bf16`, the run's setting):
  m_t = β m_{t−1} + (1 − β) g_t.
- `--cw_nesterov` lookahead, what the step consumes (optim.py:4402–4406, no bias correction):
  m̂_t = β m_t + (1 − β) g_t = β² m_{t−1} + (1 − β²) g_t.
- without `--cw_nesterov`: m_t/(1 − β^t) (optim.py:4408).

From m_0 = 0 under the iid model, each is a ḡ + b G Σ^{1/2} in law, with (`momentum_model.ema_coeffs`):

| vector | a(t) | b²(t) | stationary b² at β = 0.9 | ρ_M/ρ_g = a²/b² |
|---|---|---|---|---|
| m_t (stored) | 1 − β^t | (1 − β)(1 − β^{2t})/(1 + β) | 0.0526 | 19.0 |
| m̂_t (consumed) | 1 − β^{t+1} | (1 − β²)² + (1 − β)²β⁴(1 − β^{2(t−1)})/(1 − β²) | 0.0706 | 14.2 |
| m_t/(1 − β^t) | 1 | (1 − β)(1 − β^{2t})/((1 + β)(1 − β^t)²) | 0.0526 | 19.0 |

At step 5500 or 8000, β^t ≈ 0: the stationary column applies. The step is scale-free (msign, merged size rule), so
only ρ_M matters. Predictions used below (ratio of expectations, `cos2_pred`, `span_frac_pred`):

- level: E‖M‖² = a²‖ḡ‖² + b² r tr Σ;
- signal share: cos²(M, ḡ) ≈ (a²‖ḡ‖⁴ + b² tr(ḡΣḡᵀ)) / (‖ḡ‖²(a²‖ḡ‖² + b² r tr Σ)) ≈ ρ_M/(1 + ρ_M);
- share in the row space of ḡ (projector P): (a²‖ḡP‖² + b² r tr(PΣ)) / (a²‖ḡ‖² + b² r tr Σ).

Separating signal from noise in the truth (`split_signal_noise`): the two truth passes give independent estimates
G_1, G_2 of ḡ (each the mean of N = 192 step-batch gradients), so ‖ḡ‖² = ⟨G_1, G_2⟩ (unbiased), r tr Σ = r tr T − ‖ḡ‖²,
Σ = T − ḡᵀḡ/r. Measured cos²(M, ḡ) uses ⟨M, G_1⟩⟨M, G_2⟩/(‖M‖²⟨G_1, G_2⟩); the signal coefficient α(M) = ⟨M, Ḡ⟩/‖ḡ‖²
(Ḡ = (G_1 + G_2)/2) estimates a directly (model: α = 1 for m_t and g_t).

## Derived: the small-r surrogate with a mean term

With msign acting as a scalar, the T̃-weighted error of a metric Q̂ for momenta with E[MᵀM] = C is, as a ratio of
expectations (`surrogate_jt_signal`),

J_T,w(C) = 1 − tr(Q̂⁻¹C) / √(tr(Q̂⁻¹T̃Q̂⁻¹C) · tr(T̃⁻¹C)) = 1 − tr(ÂĈ) / √(tr(Â²Ĉ) · tr Ĉ),

Â = T̃^{1/2}Q̂⁻¹T̃^{1/2}, Ĉ = T̃^{−1/2}CT̃^{−1/2}. Pure noise C = rT̃ gives Ĉ ∝ I and the known J_T,w = 1 − mean(c)/rms(c),
c = eig(Â). With signal, C = a²ḡᵀḡ + b²rΣ: J is 1 − (Ĉ-weighted mean)/(Ĉ-weighted rms) of Â, so Q̂ is judged mostly
on the directions Ĉ weights. The signal adds a rank-≤r spike along the columns of T̃^{−1/2}ḡᵀ with weight ρ_M/(1 + ρ_M)
of tr Ĉ; it favours a Q̂ whose Â is flat on that span, i.e. Q̂⁻¹ḡᵀ ∝ T̃⁻¹ḡᵀ, which a rank-k correction with k ≥ r can
meet exactly (a momentum-aware metric). With ρ_M ≪ 1 the spike's weight is small and the noise-only J dominates.

## Measured (B16 polon run, layers 3 and 11, 28 module sides; medians over sides)

Data: `/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/`. Step 8000: stored momenta m_t every 10 steps, offsets 10–200
(`moms8000_every10_live.pt`), truth `acc8000_p{1,2}.pt`. Step 5500: m_t every step, offsets 1–20 (`moms5500_every1.pt`),
truth `acc5500_p{1,2}.pt`; consecutive m_t give the real per-step gradient g_t = (m_t − βm_{t−1})/(1 − β) and the real
consumed vector m̂_t = (1 + β)m_t − βm_{t−1}. Commands (local GPU, float32; summaries in
`results/oracle_window/summary_momentum_signal_step{8000,5500}.txt`):

```
python scripts/diag/momentum_signal.py --moms <dir>/moms8000_every10_live.pt --acc <dir>/acc8000_p1.pt,<dir>/acc8000_p2.pt \
    --layer {3,11} --out results/oracle_window/momentum_signal_step8000_L{3,11}.json
    # L3 down_proj sides in momentum_signal_step8000_L3_down.json (--only 3.down_proj.A,3.down_proj.B)
python scripts/diag/momentum_signal.py --moms <dir>/moms5500_every1.pt --acc <dir>/acc5500_p1.pt,<dir>/acc5500_p2.pt \
    --every1 --layer {3,11} --out results/oracle_window/momentum_signal_step5500_L{3,11}.json
python scripts/diag/momentum_signal.py --summarize <the json files of one step>
```

### Signal share: the iid model over-predicts it 5–10×

Columns: ρ_g per-step SNR; pred / meas cos²(m_t, ḡ) (model: stationary EMA, a = 1); a_meas = window mean of α(m_t);
level = mean ‖m_t‖² / (a²‖ḡ‖² + b² r tr Σ).

| step | ρ_g (range) | ρ_M = 19 ρ_g | cos² pred | cos² meas (meas/pred range) | a_meas (range) | level |
|---|---|---|---|---|---|---|
| 8000 | 0.0042 (0.0015–0.035) | 0.080 | 0.075 | 0.0073 (0.07–0.20) | 0.21 (0.13–0.35) | 0.996 |
| 5500 | 0.0070 (0.0034–0.037) | 0.133 | 0.118 | 0.021 (0.07–0.25) | 0.38 (0.23–0.44) | 0.92 |

Step 5500, per-step and consumed vectors: ‖g_t‖²/(r tr T) = 1.04 (the truth's T is calibrated against the optimizer's
real gradients to 4 %); cos²(g_t, ḡ) 0.0045 vs predicted ρ_g/(1 + ρ_g) = 0.0074; m̂_t level 0.95, cos² 0.016 vs 0.091.
Share in the row space of ḡ: measured 0.63 vs predicted 0.64 (8000), but pure noise alone gives 0.63: the statistic is
noise-dominated and does not discriminate.

Where the signal goes (median α over sides by offset; model: α = 1 throughout):

- per-step gradient after step 5500, offsets 1–20: 0.83 0.93 0.87 0.96 1.09 0.73 0.85 0.83 0.72 0.92 | 0.65 0.73 0.67
  0.62 0.15 0.31 0.36 0.47 −0.01 0.11;
- stored momentum after 5500, offsets 1–20: −0.03 0.06 0.14 0.23 0.31 0.34 0.39 0.44 0.46 0.50 | 0.52 … 0.37;
- stored momentum after 8000, offsets 10–200: 0.72 0.63 0.40 0.30 0.28 … 0.16.

Reading (measured, mechanism partly inferred): the noise part of the model is right (level ratios 0.92–1.04), the signal
part is not. The checkpoint's mean gradient ḡ is followed by the per-step gradients for ~10–15 steps and then decorrelates;
the momentum at the checkpoint itself has α ≈ 0 (its history is orthogonal to the current ḡ), and α(m_t) then builds up as
0.85(1 − β^t) would (0.55 predicted at t = 10, 0.50 measured) before ḡ moves on. So ḡ has a correlation time comparable to
the EMA horizon 1/(1 − β) = 10 steps, and the momentum's effective signal coefficient is a_eff ≈ 0.2–0.4, not 1. The
cause of the drift (parameter motion, or oscillation along sharp directions) is not established here.

### Candidate errors: every momentum model reproduces the real ones; the signal changes nothing

Candidates as in `dside_metric_oracle.md` (built per side on the real momenta, z grids selected per geometry), each scored
on every momentum arm. Columns: Spearman over the 8 candidates of the arm's errors vs the real momenta's (median, min over
sides); mean |Δ| and mean Δ of the error per candidate (arm − real); sides whose best candidate equals the real best.

| step | arm | Fro: ρ (min) | Fro: mean abs Δ | Fro: mean Δ | T̃: ρ (min) | T̃: mean abs Δ | T̃: mean Δ | best matches (Fro / T̃) |
|---|---|---|---|---|---|---|---|---|
| 8000 | G T̃^{1/2} (crude) | 1.00 (0.93) | 0.0034 | −0.0018 | 1.00 (0.90) | 0.0029 | +0.0002 | 25 / 25 |
| 8000 | G Σ^{1/2} (noise only) | 1.00 (0.86) | 0.0014 | +0.0004 | 1.00 (0.98) | 0.0036 | −0.0036 | 27 / 25 |
| 8000 | ḡ + b_ema G Σ^{1/2} | 1.00 (0.86) | 0.0014 | +0.0007 | 1.00 (0.98) | 0.0039 | −0.0039 | 26 / 25 |
| 8000 | ḡ + b_nest G Σ^{1/2} | 1.00 (0.86) | 0.0014 | +0.0006 | 1.00 (0.98) | 0.0039 | −0.0039 | 27 / 26 |
| 8000 | a_meas ḡ + b_ema G Σ^{1/2} | 1.00 (0.86) | 0.0013 | +0.0004 | 1.00 (0.98) | 0.0036 | −0.0036 | 26 / 26 |
| 5500 | real m̂_t (consumed) | 1.00 (0.98) | 0.0001 | −0.0001 | 1.00 (0.98) | 0.0001 | −0.0000 | 27 / 24 |
| 5500 | G T̃^{1/2} (crude) | 1.00 (0.90) | 0.0040 | −0.0024 | 1.00 (0.90) | 0.0029 | +0.0009 | 25 / 26 |
| 5500 | G Σ^{1/2} (noise only) | 1.00 (0.98) | 0.0014 | +0.0005 | 1.00 (0.98) | 0.0026 | −0.0024 | 26 / 27 |
| 5500 | ḡ + b_ema G Σ^{1/2} | 1.00 (0.98) | 0.0017 | +0.0013 | 1.00 (0.98) | 0.0038 | −0.0038 | 25 / 25 |
| 5500 | ḡ + b_nest G Σ^{1/2} | 1.00 (0.98) | 0.0014 | +0.0011 | 1.00 (0.98) | 0.0035 | −0.0035 | 25 / 26 |
| 5500 | a_meas ḡ + b_ema G Σ^{1/2} | 1.00 (0.98) | 0.0014 | +0.0006 | 1.00 (0.98) | 0.0027 | −0.0026 | 27 / 27 |

Findings:

1. All synthetic arms reproduce the real ranking (median Spearman 1.00) and level (|Δ| ≤ 0.004 against errors of
   0.19–0.54). Adding the signal, at the model's a = 1 or the measured a_meas, changes neither: the signal is
   ≤ 12 % of the momentum's energy by the model and ~1–2 % in fact.
2. The only visible difference is damping: G T̃^{1/2} (damped, the crude model) is off by ~0.003 more under Frobenius than
   undamped G Σ^{1/2}; under T̃ geometry the two are equally close with opposite signs.
3. The signal does not change the best candidate. Median errors per candidate are identical to 0.003 across arms; best
   under T̃ is eigtop_zgrid on 20–21 of 28 sides for real and every synthetic arm; under Frobenius polon_zj / eigkl split
   the sides alike.
4. The offline analysis feeds the stored m_t, the step consumes m̂_t: at step 5500 the real m̂_t gives the same candidate
   errors as m_t to 0.0001, so the substitution does not affect `dside_metric_oracle.md`'s results.
5. Surrogates: the signal-aware J_T,w(C) ranks the candidates slightly worse than the noise-only J_T,w against the real
   T̃-weighted error (median Spearman 0.93–0.95 vs 0.976), as expected when the model's signal (a = 1) overstates the real one.

Conclusion: for the d-side metric question the crude model M = G T̃^{1/2} (or G Σ^{1/2}) is adequate; the momentum's mean
term is too small, and too short-lived, to change any candidate error or ranking. A momentum-aware metric (task 4's
favoured Q̂) has nothing durable to fit: the mean-gradient direction decorrelates within ~15 steps, inside a 200-step
refresh window.
