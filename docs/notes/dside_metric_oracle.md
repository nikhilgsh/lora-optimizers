# How close is polon's d-side metric to the best diagonal + rank-k metric?

Thread note: question, formulation, results with the command and commit behind each, open items.

## Question

Polon preconditions a LoRA factor's momentum M (r × d) on the d side with Q̂ = D^{1/2}(I + U(K−I)Uᵀ)D^{1/2}
(D diagonal, U d × k orthonormal, K > 0, k = 256) and steps Δ(M; Q̂) = msign(M Q̂^{-1/2}) Q̂^{-1/2}. Training improves from
k = 256 to 512 and toward the dense metric, so the target is the dense step Δ(M; T), T the true metric (one-sided
gradient second moment, damped as polon's diagonal). Question: at k = 256, under polon's constraints (metric independent
of the current momentum, held fixed over the 200-step refresh window), what is the best achievable step error, and how
far is polon from it?

## Formulation

- Symbols: T (d × d) true metric, damped; M = G T^{1/2} with G r × d iid N(0, 1) (momentum-free model);
  A = T^{1/2} Q̂^{-1} T^{1/2}, c = eig(A) = eig(Q̂^{-1} T). Then Δ(M; Q̂) = (G A Gᵀ)^{-1/2} G A T^{-1/2}.
- Class 𝒞_k = {D^{1/2}(I + U(K−I)Uᵀ)D^{1/2}} = all PD diagonal + symmetric rank-≤k matrices; closed under inversion.
- Problem: min over Q̂ ∈ 𝒞_k of J(Q̂) = E_G[1 − cos(Δ(GT^{1/2}; Q̂), Δ(GT^{1/2}; T))].
- Geometry: with T ≈ Gauss-Newton, the loss-relevant cosine is T-weighted (<X, Y>_T = tr(X T Yᵀ)): the quadratic-model
  loss decrease of a direction at its best scale, relative to the Newton direction, is cos²_H. Frobenius cosine was used
  first; both are reported.
- Small-r surrogates (msign acting as a scalar): Frobenius J_w = 1 − cos_T(Q̂^{-1}, T^{-1});
  T-weighted J_T,w = 1 − mean(c)/rms(c). Finite r/d: deterministic equivalent in `docs/notes/polar_deteq.md`
  (`lora_playground/polar_deteq.py`; matches Monte Carlo to 0.0025; J_w overstates J by 9–39 % at r/d = 0.125 and
  1.6–2.5× at 0.5).
- Damping and estimation: T + δI is linear shrinkage; with T estimated from n_eff draws the noise-optimal δ should come
  out of min over δ, Q̂ of E[J]. Not yet run.

## Setup of the measurements

B16 polon run (resid8 storage, WSD50), checkpoint at step 8000 (a refresh step, so polon's U, K are constant over the
window; verified: every side's U changes only at offset 200). Momenta every 10 steps over steps 8010–8200 (20 per side),
layers 3 and 11, all 14 module sides each. Truth: two disjoint 192-draw passes (`head_block_score.py`). Data:
`/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/{moms8000_every10_live.pt, acc8000_p1.pt, acc8000_p2.pt}`.
Code: `lora_playground/metric_oracle.py` (tests `tests/test_metric_oracle.py`, 27 synthetic tests incl. a mutation audit),
drivers `scripts/diag/oracle_window.py`, `scripts/diag/surrogate_check.py`.

## Results so far (step-8000 window, 28 sides, Frobenius error unless noted; medians)

| metric | Frobenius J | T-weighted J |
|---|---|---|
| diag | 0.359 | 0.538 |
| polon | 0.260 | 0.214 |
| polon + scalar leftover level z = (d − ΣK)/(d − k) | 0.246 | 0.219 |
| polon + per-coordinate leftover level z_j | 0.231 | 0.205 |
| exact eigenpairs, KL-selected / largest λ | 0.255 / 0.262 | 0.266 / 0.214 |
| exact largest λ + best scalar level | 0.238 | 0.199 |
| Q-only oracle (fresh synthetic momenta, free diagonal; Frobenius objective) | 0.147 | — |
| hindsight oracle (fitted in-sample to the window's momenta) | 0.136 | — |

Source: `results/oracle_window/v2_step8000_L{3,11}.json` (commit 41fa1e87), `results/oracle_window/surrogate_step8000_L{3,11}.json` (a4e38247).

Findings:
1. Momentum knowledge adds little: hindsight oracle is 0.011 below the Q-only oracle; the synthetic model M = G T^{1/2}
   transfers to real momenta.
2. Under Frobenius error polon misses a median third of the reachable gain (h = (polon − oracle)/(diag − oracle) = 0.33),
   concentrated on attention sides (q_B, o_A, v_A, k_B). On k_B (d = 512) exact KL eigenpairs are near-exact (0.04)
   while polon ≈ diag: the useful directions there have λ ≪ 1 (true metric far below D), which a Nyström sketch of T
   does not resolve.
3. The leftover level matters: every un-kept direction is filled at 1 (D's value), but the leftover spectrum of
   D^{-1/2} T D^{-1/2} sits near 0.3. Per-coordinate refill (= the factor-analysis stationarity condition
   Ψ = diag(T − ΛΛᵀ)) helps on most sides but is unstable as a one-shot refit (L3 gate_A, up_A: 0.77, 0.73, worse than diag).
4. The two geometries rank candidates differently (median Spearman 0.62). Under T-weighting polon ≈ exact largest-λ
   eigenpairs, KL selection loses, and the best structured candidate is largest-λ + scalar level (16 of 28 sides).
   Each closed-form surrogate ranks candidates like its own measured error (median Spearman 0.95 Frobenius, 0.98 T).
5. The first-design oracles (fixed train/test momenta) overfit (train 0.19 vs test 0.25); replaced by the in-sample
   hindsight and fresh-sample Q-only oracles.

6. Cross-fit (everything fitted or selected on truth pass 1, scored against pass 2; Frobenius): the headroom survives.
   Medians: diag 0.367, polon 0.263, Q-only oracle 0.160, hindsight 0.151; h(polon) = 0.27. Dense noise floor (pass-1
   dense metric scored against pass 2) 0.026 median, but 0.08-0.10 on the 8192-wide sides, where the oracle's gain over
   polon is within the floor. Source `results/oracle_window/cross_step8000_L{3,11}.json` (72f50950).
7. Freeze ablations of the cross-fit Q-only oracle (inits = the two best structured candidates, which use the truth):
   refitting only the diagonal gets about half the gain on attention sides; U, K with D fixed gets most of it; the full
   fit is best. L11 o_A: diag-only 0.251, U,K fixed-D 0.164, full 0.153 (polon 0.332). Source `ablate_step8000.json`.

8. T-weighted geometry, cross-fit (`results/oracle_window/geomT_step8000_L{3,11}.json`): medians diag 0.543, polon 0.217,
   exact largest-λ + best level 0.200, Q-only oracle 0.167, hindsight 0.161, dense floor 0.027. Polon misses a median
   h = 0.08 of the reachable gain (MLP and o sides 0.03-0.14); the headroom is on k_B (h 0.46 / 0.37; largest-λ + level
   reaches 0.086 / 0.059 vs polon 0.196 / 0.122), v_B (0.24 / 0.20), q_B (0.22 / 0.18), v_A (0.17 / 0.12).
9. Damping: a dense estimate from n ≈ d rows needs δ ≈ 0.3 (polon's δ 0.004-0.05), but adding damping to polon's own
   metric gains nothing (`polon_damp_step8000.json`): the rank-256 truncation already regularizes. Level-1 theory
   (`lora_playground/noise_deteq.py`, `docs/notes/noise_deteq.md`, fbae7116) predicts the dense-estimate δ* (0.28 vs
   toy 0.3 on L3 q_A).

10. Whitening order (MN-Muon whitens each gradient before the momentum EMA; polon accumulates then whitens): identical
    for a fixed metric; around the step-8200 refresh the two steps differ by 1 - cos = 0.0025 median, 0.0087 max at the
    first post-refresh step, ~0 after 20 steps (`scripts/diag/whiten_order.py`, `whiten_order_step8200.json`). Closed.

11. Sketch vs truncation as the regularizer (Monte Carlo, n iid Gaussian rows, no EMA; `scripts/diag/sketch_toy.py`,
    `results/oracle_window/sketch_toy_step8000.json`, T-weighted): diagonal + Nyström (ℓ = 272) + KL pick of k is flat in δ
    (best δ ≈ 0 on 4/5 sides) — the sketch only resolves the top of the sample spectrum, so it never selects noise; exact
    KL truncation is not flat and is worse than dense at small n, δ (the KL score picks the noisy bottom of the sample
    spectrum). The sketch's price: a plateau (0.32-0.38 at n = 16d vs 0.28 for exact truncation; k_proj.B 0.20 vs 0.06).

12. Sketch as implicit ridge (random-feature-regression deterministic equivalents, arXiv 2405.15699, Definition 1
    eq. 18, n → ∞): ν with Tr(R(R+ν)^{-1}) = ℓ = 272, in units of the mean eigenvalue of T: ν/δ_polon = 13 on L3 k_proj.B,
    180-290 on 2048-wide q_A/o_A, 350-5500 on 8192-wide sides — explicit damping is negligible against the sketch's
    implicit ridge except on k_proj.B, the one side whose toy Nyström curve prefers δ ≈ 0.03-0.3.

13. The diagonal gap is a factor-analysis effect. Minimizing the exact fixed-D bound over D (`scripts/diag/spectral_bound_D.py`,
    `spectral_bound_D_step8000.json`) on 3/11 q_B, v_A: L(D_polon) 0.211/0.122/0.157/0.185 -> L(D*) 0.126/0.073/0.099/0.167;
    D* moves from polon's D toward Ψ (log-ratio correlation 0.73-0.95). The iterated FA diagonal D <- diag(T̃ - ΛΛᵀ),
    ΛΛᵀ = D^1/2 V_k diag(λ_k - 1)₊ V_kᵀ D^1/2 (top-k of D^-1/2 T̃ D^-1/2; `scripts/diag/fa_diag_iter.py`) converges in 2-3
    iterations, lowers the bound on 16/22 sides (≤ 2048 wide), worse on none, and reaches 0.134/0.074/0.104/0.169 on the four.
    Measured, cross-fit (fitted on truth pass 1, scored on pass 2, real window momenta; `scripts/diag/fa_diag_measured.py`,
    `fa_diag_measured_L{3,11}.json`): exact top-k + fill at 1, median 0.217 at D_polon -> 0.148 at D_FA (better on 20/22,
    worse on none; polon 0.208); k_B 0.196/0.122 -> 0.022/0.014, v_A 0.156/0.199 -> 0.066/0.149, q_B 0.228/0.175 ->
    0.145/0.115, about the measured free-diagonal oracle. With D_FA the pass-1-selected fill level is z = 1 on every side:
    fill-at-1 (P3) is the self-consistent choice for the FA diagonal; polon's D = diag(T̃) double-counts the rank-k part.
    Oracle refit started from D_FA + exact top-k (`scripts/diag/fa_oracle_refit.py`, `fa_oracle_refit_g*.json`, same
    protocol as oracle_q): median 0.143, equal to the old oracle (0.143; FA's wins over it were ≤ 0.004), FA point 0.006
    above it (max 0.009). FA closes (0.208 − 0.148)/(0.208 − 0.143) ≈ 92% of polon's median gap to the oracle.
    Estimator level: Ψ = D − diag(polon's own ΛΛᵀ) on the saved real metric, median 0.208 → 0.173
    (`scripts/diag/fa_polon_real.py`); FA inside the warm-sketch simulator (`lora_playground/warm_sketch.py`, `fa=True`)
    better on 9/12 sides (3.k_B 0.192 → 0.045, 3.v_A 0.161 → 0.081), worse on both 8192-wide sides tried.

14. What the diagonal should optimize, and where it matters for the loss.

    **Objective for D.** Fix D and correct with the exact top-k eigenvectors of C = D^-1/2 T̃ D^-1/2 at free gains
    (lowering-only). Let λ₁ ≥ … ≥ λ_d be the eigenvalues of C, and S₁, S₂ the sum and the sum of squares of the d − k
    smallest. The small-r surrogate then has the closed form

        z* = S₂ / S₁,        (1 − J_w*)² = (k + S₁² / S₂) / d,

    where z* is the best level for the corrected directions (the fill).
    - Choosing D therefore means maximizing S₁²/S₂, i.e. making the leftover eigenvalues as equal as possible.
    - z* is a weighted mean of the leftover eigenvalues, so z* ≤ λ_{k+1} ≤ λ_i for every selected i: with exact
      eigenvalues the top-k correction only lowers eigenvalues.
    - The general family, which also raises bottom eigenvalues, does better on k_B and v_B (the exact bound in Stage 2
      selects negative corrections there). It is not used here.

    **Finite r leaves the optimum in place.** Descending the exact r = 256 deterministic equivalent J_r over D
    (`lora_playground/polar_deteq.py: polar_deteq_T_torch`, tested against numpy and finite differences;
    `scripts/diag/dgrad_finite_r.py`, `dgrad_finite_r.json`), started from the surrogate's fixed point D_fp:

    | side | r/d | J_r at polon's D | J_r at D_fp | finite-r optimum from D_fp |
    |---|---|---|---|---|
    | 3.k_B | 1/2 | 0.076 | 0.0071 | 0.0060 |
    | 11.k_B | 1/2 | 0.054 | 0.0051 | 0.0043 |
    | 3.q_B | 1/8 | 0.202 | 0.1172 | 0.1158 |

    On 22 sides the surrogate's change from polon's D to the FA diagonal tracks the finite-r change (correlation 0.99,
    `fa_diag_iter_L*.json`).

    **FA fails on the 8192-wide sides.** The excess of T̃ over its diagonal has rank far above k there, so FA's premise
    fails (measured J_T: `fa_diag_measured_wide*.json`, `fa_diag_insample_wide*.json`, `fa_kp1_*.json`):

    | quantity on 3.up_B (C at polon's D) | value |
    |---|---|
    | eigenvalues of C above 1 | 22% |
    | λ_{k+1} | 4.15 |
    | J_T, top-k at polon's D | 0.313 |
    | J_T, top-k at the FA diagonal | 0.348 |

    - Subtracting only the excess over λ_{k+1} ("kplus1"): median J_T 0.167 over 28 sides, against 0.173 for FA.
    - kplus1 still leaves the wide sides 0.008–0.015 above top-k at polon's D.

    **Update rules for D.** With H = Σ_{i>k} λ_i u_i u_iᵀ the leftover part of C, define per coordinate j

        h_j = H_jj,    q_j = (H²)_jj,    ℓ_j = Σ_{i≤k} u_ij²,

    where ℓ_j is the leverage of coordinate j in the top-k subspace. The gradient of f = log S₂ − 2 log S₁ in x = log D is
    2(h/S₁ − q/S₂). Each rule below is D_j ← D_j μ_j, and each is stationary exactly where q_j = z* h_j:

    | rule | multiplier μ_j | descent guarantee |
    |---|---|---|
    | raw fixed point | q_j / (z* h_j) | direction only |
    | majorize-minimize (MM) | (q_j + z*² ℓ_j) / (z* (h_j + z* ℓ_j)) | every step, any SPD T, exact moments |
    | MM over-relaxed, α ∈ (1, 2) | MM step lengthened in w = D_old/D_new | every step, smaller guaranteed decrease |

    - MM minimizes a separable quadratic upper bound on min_s ‖I − s A‖_F², obtained from 2 w_i w_j ≤ w_i² + w_j²,
      which touches the objective at the current D.
    - Its multiplier averages the raw one and 1 with weights h_j and z* ℓ_j, so it damps the step on coordinates the
      rank-k part covers.
    - Over-relaxation keeps the guarantee for any α < 2, but α > 1 only helps where the bound is loose, which depends on
      T. α = 1.8 was picked from these sides and is rejected. α = 1 maximizes the guaranteed decrease and is kept.

    Model error L after 6 iterations with exact T̃ (`scripts/diag/dgrad_fixedpoint.py`, `dgrad_fixedpoint_*.json`,
    `dgrad_mm_*.json`, `dgrad_mm18_narrow.json`; D* from 40 Adam steps through eigvalsh, `spectral_bound_D.py`):

    | side | polon's D | raw | MM | MM α = 1.8 | FA | D* |
    |---|---|---|---|---|---|---|
    | 3.q_B | 0.211 | 0.129 | 0.136 | 0.131 | 0.134 | |
    | 3.v_A | 0.122 | 0.074 | 0.075 | 0.074 | 0.074 | |
    | 11.q_B | 0.158 | 0.100 | 0.104 | 0.100 | 0.104 | |
    | 3.k_B | 0.087 | 0.012 | 0.026 | 0.019 | 0.013 | |
    | 3.gate_A | 0.210 | 0.204 | 0.205 | 0.204 | 0.205 | |
    | 3.up_B | 0.290 | 0.272 | 0.272 | | 0.324 | 0.272 |

    - Every rule decreased L at every iteration on every side.
    - On narrow sides the iterations reach the FA level, and on 3.up_B they reach D*.
    - D* raises D where the rank-k part lives: its shift from polon's D correlates +0.79 with ℓ and −0.60 with FA's shift.

    **Loss.** Long-run noisy quadratic (`docs/notes/longrun_quadratic.md`, `--cands fa_top,kp1_top,dstar_top`): excess
    loss after 1000 steps over the starting loss L₀, each metric at its own tuned lr, exact top-k at each diagonal:

    | side | top-k at polon's D | polon | FA | kplus1 | D* | dense |
    |---|---|---|---|---|---|---|
    | 3.q_B | 0.477 | 0.473 | 0.389 | 0.391 | | 0.340 |
    | 3.v_A | 0.379 | 0.372 | 0.310 | 0.307 | | 0.289 |
    | 3.k_B | 0.446 | 0.437 | 0.313 | 0.313 | | 0.314 |
    | 11.q_A | 0.522 | 0.518 | 0.488 | 0.490 | | 0.380 |
    | 3.o_B | 0.432 | 0.427 | 0.431 | 0.429 | | 0.376 |
    | 3.up_B | 0.574 | 0.576 | 0.576 | 0.573 | 0.587 | 0.453 |

    - Narrow sides: the better diagonal lowers the loss wherever it lowered J_T, recovering 24–100% of the gap to dense.
    - 3.up_B: every diagonal lands within 0.003 L₀ except D*, which is worse despite a lower measured J_T (fit partly
      in-sample). The gap to dense there comes from the rank limit, not the diagonal.

    **How far the surrogate predicts the measured error.** On 22 sides, from polon's D to the FA diagonal:
    - the surrogate change and the measured cross-fit change correlate at 0.90;
    - their signs agree on all 8 sides where the surrogate predicts a change of at least 0.015, and are unreliable below
      0.01;
    - the finite-r result rules out r/d as the cause, which leaves the non-Gaussian real momenta.

15. One MM step per refresh inside polon's sketch diverges in the simulator.

    **Setup.** `WarmSketchSim(dmm=True)` (`lora_playground/warm_sketch.py: mm_diag_multiplier`, test in
    `tests/test_warm_sketch.py`; `scripts/diag/warm_sketch.py --dmm --only_dmm --n_refresh 20`,
    `results/warm_sketch/dmm_*.json`), per refresh:
    - q from the 64 fresh probe columns on the frozen U_prev, HG = P(Y_G − Y_U U_prevᵀ G);
    - one MM step, multiplier clamped to [1/8, 8];
    - U refit with the Nyström fill (diag T / D − diag N)₊.

    J_T in the simulator:

    | side | polon (simulated) | best refresh | refresh 20 | z* at refresh 20 |
    |---|---|---|---|---|
    | 3.q_B | 0.226 | 0.218 | 0.392 | 11.7 |
    | 3.v_A | 0.160 | 0.145 | 0.423 | 41 |
    | 11.q_B | 0.165 | 0.163 | 0.345 | 6.0 |
    | 3.k_B | 0.192 | 0.104 | 0.339 | 2.7 |
    | 3.up_B | 0.301 | 0.319 | 0.427 | 2.8 |

    **Observations.**
    - The error falls for about 10 refreshes, then rises past polon's.
    - The step does not shrink: the standard deviation of log μ stays near 0.3, where exact-T iterations shrink to 0.
    - z* drifts far above its exact-T values near 1, and the clamp binds on 3–8% of coordinates.

    **Cause unknown.** Candidates:
    - probe noise in q (64 columns);
    - sampling noise of the window's curvature estimate, which biases q upward by about T_jj tr T / n. This bias is
      0.3–2.9% at the truth's 384 draws (`dgrad_fixedpoint_*.json`), but polon's window has far fewer.

    The run is also confounded: it kept polon's KL selection and gains K = λ, where the design uses largest-λ selection
    and K = λ / z*. Discriminating test: the same run with q computed exactly from the simulator's window matrix, top-k
    selection and K = λ / z*. Stable means probe noise; still diverging means window noise.

## Damping (current handling)

The reference is T̃ = ca T + cb I with (ca, cb) fitted so polon's diagonal satisfies D = ca q + cb (fit error ~1e-7): the
target is damped exactly as polon damps its own diagonal, so damping is held at polon's level, not varied or optimized.

## Order of work

No training run for a design change until: (1) every premise below has a status; (2) the analytic prediction for the
change exists; (3) that prediction is confirmed on the real checkpoints (real momenta, real gradient statistics, truth).

## Assumptions ledger

Status: derived / measured (with source) / assumed (untested) / inherited (in polon, no recorded rationale).

| # | premise | status |
|---|---|---|
| A1 | the dense step msign(M T^{-1/2}) T^{-1/2} is the target | supported: loss improves k = 256 → 512; in the long-run noisy-quadratic model (polon's momentum, unit-Frobenius steps, lr tuned per metric; `docs/notes/longrun_quadratic.md`) the dense metric has the lowest excess loss on 5/5 sides at 200 and 1000 steps (lead over polon 0.05-0.14 of L₀ at 1000, growing); the one-sided dense optimizer itself never trained |
| A2 | post-multiplying by Q̂^{-1/2} after msign beats using msign(M Q̂^{-1/2}) directly | user's prior results |
| A3 | T = uncentered one-sided gradient second moment, damped as polon's D | by construction; centering assumed negligible (MN-Muon paper finds small effect) |
| A4 | step quality = cosine to the dense step (direction only) | assumed: the merged Frobenius size rule taken as metric-independent |
| A5 | the loss-relevant geometry is T-weighted (T ≈ Gauss-Newton) | measured: one-step held-out loss probe (mean-gradient direction, α 0.3-300, all optima interior): best-step loss decrease ranks the 9 candidates like the T-weighted error (Spearman 0.98; 0.96 without diag/dense) and not like Frobenius (0.63; 0.21); `loss_probe_step8000_widegrid.json` |
| A6 | momentum ≈ G T^{1/2} (zero-mean Gaussian around T) | measured: oracle fitted on it transfers (0.147 vs 0.136); real signal share 5-10x below the iid signal+noise model (ḡ decorrelates over ~10-15 steps); adding the signal changes no candidate's error or ranking (Spearman 1.00, mean |Δ| ≤ 0.004; `docs/notes/momentum_model.md`) |
| A7 | the 384-draw truth stands in for the population T | measured: cross-fit floor 0.027 T-weighted, 0.09-0.10 on 8192-wide sides |
| A8 | T fixed over the 200-step window (only momenta move) | assumed |
| A9 | sides scored independently, summarized by medians (A/B coupling of the factor update ignored) | per-side weighting measured: scoring each side's contribution to ΔW = BΔA + ΔBA (r-side weight BᵀB / AAᵀ, or curvature-weighted BᵀT_out B / A T_in Aᵀ) instead of the factor update leaves the candidate ranking unchanged (Spearman median 1.00, min 0.90) and errors within 0.008, although those weights are far from isotropic (effective rank 29-240 of 256); `merged_space_step8000.json`. A/B coupling through the shared merged scale: untested |
| A10 | estimation model: iid Gaussian rows, n_eff from diagonal noise | assumed; δ* predictions match the real-momentum toy in 48/48 cells; n_eff estimate crude |
| A11 | conclusions transfer beyond layers 3, 11 and steps 5500, 8000 | assumed |
| P1 | rank cap k ≤ d/2 | removed (e86bacc4): k = min(lowrank_rank, d − p), so only the probe width bounds it; no-op at k = 256 on Llama-3.2-1B widths |
| P2 | KL selection score λ − 1 − log λ | inherited; equals largest-λ on most sides; with noisy estimates it selects noise (sketch toy); the reduction (result 14) prescribes largest-λ |
| P3 | leftover directions filled at 1 (D's value) | derived: the best fill is z* = S₂/S₁ (result 14), which is 1 at the FA fixed point (result 13); with D = diag(T̃) inherited; worth ≤ 0.002 at finite r/d in T geometry |
| P4 | sketch width ℓ = k + 16 | inherited; sets the implicit ridge (RF-regression deteq) |
| P5 | refresh every 200 steps, EMA β = 0.99, damping δ | inherited; δ irrelevant while the implicit ridge dominates (ν/δ ≥ 13) |

## Stage 2: analytic predictions (open)

Done (`lora_playground/trunc_deteq.py`, `docs/notes/trunc_deteq.md`, d2ece99e; small r, isotropic diagonal; MC ≤ 0.0026):
- KL selection on a noisy estimate picks the null space (n < d) or the Marchenko–Pastur bottom edge (n ≥ d): exact KL
  truncation blows up below δ_c and loses to dense at n ≤ d; top-k selection is flat in δ at every n (bears on P2).
- Nyström: Q̂^{-1} = (I − P + P R̂^{-1} P)/c, P onto range(R̂Ω); implicit ridge ν₂ on R̂², tr R̂²(R̂²+ν₂)^{-1} = ℓ; directions
  with ρ ≪ √ν₂ are never sketched (√ν₂/δ_polon = 15 on k_B, 95-1900 elsewhere). One-shot sketch floor (n → ∞): 0.31 vs
  0.18 for exact top-k.
- Filler z ≈ 0.5c helps top-k on a power-law spectrum (J_T 0.245 → 0.222 at γ = 1).
New premise (A12): the toy and this theory use a ONE-SHOT Gaussian probe; polon re-seeds its probe as [U | fresh
Gaussian] each refresh (warm start ≈ subspace iteration across refreshes). Measured polon (0.217 median, T-weighted) is far
below the one-shot toy (0.32-0.38), so the one-shot floor does not describe polon. Next analytic piece: the warm-started
sketch's steady state vs exact top-k at polon's n_eff. Also open: finite r, the real diagonal.
A12 settled (`docs/notes/warm_sketch.md`, `results/warm_sketch/`): the warm-started recursion, simulated at the
measured n_eff on the real truth, reaches exact top-k of the population (−0.004 to +0.020), and it reproduces polon's
measured error per side (within 0.012 in the same geometry, 0.016 of geomT) and polon's subspace. Estimator levers
(p, selection, cadence) move the error by ≤ 0.016, except a full probe on k_B (0.19 → 0.08). k = 512 on 8192-wide sides
gives −0.05.

- Truncation / Nyström from a noisy estimate (subagent; RF-regression deterministic equivalents for the sketch):
  predicted T-weighted error vs (n, ℓ, k, δ); must reproduce sketch_toy (δ-flat Nyström, noisy exact truncation).
- With it: the predicted gain of each inherited choice P1-P5 at polon's measured n_eff, per side.

Exact per-diagonal bound (`scripts/diag/spectral_bound.py`, `results/oracle_window/spectral_bound_step8000.json`):
J_T depends only on the spectrum a of A = T̃^{1/2} Q̂^{-1} T̃^{1/2}; Q̂^{-1} = D^{-1} + E with rank E ≤ k and inertia (p, q)
gives b_{i+q} ≤ a_i ≤ b_{i-p} (b = eig of T̃^{1/2} D^{-1} T̃^{1/2}); every such spectrum is reachable (synthetic check,
residual ≤ 6e-5), so L(D) = min over p and boxes of J_T(a) is the exact best error for diagonal D (small-r: clip to one
level, quasi-concave ⇒ global; finite r evaluated at that spectrum). Medians: polon 0.217 (formula = measured), L(D_polon)
0.194, measured oracle (free D) 0.167. Shortfall J(polon) − J*: estimation ≈ 0.01 (warm sketch), structure
J(polon) − L(D_polon) ≈ 0.023 (optimum = largest-λ eigenpairs + one filler level except on k_B / v_B, where it needs
negative corrections), diagonal L(D_polon) − J* ≈ 0.027 (q_B 0.04-0.06, v_A 0.03-0.05; ≈ 0 on 8192-wide and MLP sides).

Criterion check (`scripts/diag/loss_closeness.py`, `results/oracle_window/loss_closeness_L{3,11}.json`): the greedy
one-step loss criterion J_loss (merged-rule unit step, each metric at its own best lr) disagrees with J_cos (median
Spearman 0.48 model momenta, 0.24 real) and has polon beating the dense metric on many sides (v_B −0.66) — the
one-step criterion over-penalizes the noise part of the step. Arbiter (long-run quadratic model, 5 sides): median Spearman with
the tuned long-run ranking at 1000 steps J_cos 0.79, J_loss 0.55 (model momenta) / −0.05 (real); at 200 steps J_loss is
better (0.95 vs 0.69). J_cos is the proxy for the horizon that matters; one-step J_loss is not used further.

## Design status

Candidate change to polon's d-side metric, one rule for every layer and module:
1. Learn D: once per refresh, one MM step D_j ← D_j μ_j (result 14) from q, h, ℓ estimated from the sketch. The relative
   multiplier is stored as a d-vector on top of the live diagonal.
2. Select the k Ritz pairs with the largest λ (not the KL score), and set the gains to K = λ / z*.
3. Fill the Nyström residual with (diag T / D − diag N)₊ instead of (1 − diag N)₊.

**Justification.**
- Independent of this checkpoint: the reduction and MM's descent guarantee (result 14).
- From this checkpoint only: the size of the gain, its transfer to the long-run loss on the attention sides, and its
  absence on the 8192-wide sides.

**Not yet working.** Item 1 diverges in the simulator (result 15). The fallback is the FA estimator inside the same sketch
(result 13):
- stable, and better on 9 of 12 sides;
- worse in J_T on the 8192-wide sides, where the long-run loss is insensitive to the diagonal.

**Constants picked from this workload or inherited without a reason.**
- the multiplier clamp [1/8, 8] (arbitrary);
- the 64 probe columns (polon's p);
- one step per refresh, every 200 steps (polon's cadence).

## Next steps

1. Discriminate result 15's divergence: exact q from the simulator's window matrix vs the probe estimate, with top-k
   selection and K = λ / z*.
2. If probe noise: shrink each coordinate's log-step by its standard error, computed from the spread over the probe
   columns (replaces the clamp). If window noise: the cross estimate from two half-window accumulators.
3. A second checkpoint or a second workload before any training run (A8, A11).
4. Older items still open: damping δ*(n_eff) from synthetic draws (`docs/notes/noise_deteq.md`); T ≈ Gauss-Newton at
   this checkpoint (prior evidence says yes, not re-measured).

Judging the theory: by whether it predicts the downstream step error and the long-run loss, not by testing the Gaussian
ansatz itself.
