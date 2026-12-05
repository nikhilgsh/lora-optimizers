# Predictions for the one-step θ* (written before any θ* was computed on real T)

Model: D(θ) = (tr P̂T)² / tr(P̂TP̂T), P̂ = (T̂+θI)⁻¹, H ∝ T, g ~ N(0,T); Wishart deterministic equivalent gives
θ* ≈ γ⟨t⁻¹⟩/Var(t⁻¹) when κ* ≪ t_min (linear in γ), and a sub-linear (γ^{1/4}) law in a two-level spike+bulk model
when the bulk is noise dominated.

(a) magnitude in [0.028, 0.1125]·τ̄ at d = 2048: predicted FAIL, below the basin (θ*/τ̄ ~ 0.01): the one-step
    objective pays a bias Var(1/t) that is large for T's tiny bottom eigenvalues, pushing θ* down.
(b) θ*/τ̄ increases with d: predicted PASS (γ = d/n_eff grows with d at similar r_eff).
(c) θ* decreases with n_eff (r_eff ×8): predicted PASS, by less than 8× (sub-linear in γ).
(d) θ* within 2× of γτ̄ per side: predicted FAIL on most sides (spectrum-dependent prefactor, sub-linear exponent).

# Linear-shrinkage block (written before computing; added on coordinator request)

T̃(β) = βT̂ + (1-β)τ̄I, reported as θ/τ̄ = (1-β)/β. Truth T̄, noise ±aD at the EMA n_eff (and n_eff×8 for (c)).
- L1 Frobenius E‖T̃-T‖²_F (Ledoit-Wolf): θ/τ̄ = N/S with N = E‖E‖²_F, S = ‖T-τ̄I‖²_F. Prediction: median ≈ 0.0016
  (theta_rmt P1). (a) FAIL (far below), (b) FAIL (theta_rmt medians 0.013/0.0012/0.014 by d, not monotone),
  (c) PASS (N ∝ 1/n, exactly 8×), (d) FAIL.
- L2 Frobenius on the bulk subspace (complement of T's top-k eigvecs; k = #{t_i > τ̄}, sensitivity k ∈ {16,64,256}):
  θ/τ̄ = N_b/S_b. If the bulk is small next to τ̄, S_b ≈ τ̄²(d-k) and N_b ≈ N, so θ ≈ N/(τ̄ tr T) = R3 ≈ γτ̄.
  Prediction: (a) PASS, (b) PASS, (c) PASS (exactly 8×), (d) PASS on most sides; the median ratio θ/(γτ̄) below 1
  because N_b < N (part of the noise lives in the top-k block).
- L3 Stein loss tr(T̃⁻¹T) - ln det(T̃⁻¹T) - d, β by direct minimization over the two noise draws.
  Coordinator's frozen prediction: median θ/τ̄ within 2× of γτ̄. My prediction: Stein's tr(T̃⁻¹T) term is
  unbounded where noise pushes an eigenvalue of T̂ below T's, so it asks for more ridge than the one-step objective;
  (a) PASS, (b) PASS, (c) PASS (θ decreasing, roughly ∝ γ), (d) median within 2×: PASS, with side-to-side spread
  smaller than the one-step θ*'s.
- Low-rank premise: fraction of tr T in the top 1/10/64/256 eigenvalues; prediction top-64 holds > 80% at d = 2048.

# Leakage block (written before computing; coordinator follow-up)

Split E = T̂ - T̄ (= ±aD) in T̄'s eigenbasis at k = k_flat = #{t > τ̄} and k = 64.
1. Noise shares of ‖E‖²_F: coordinator's prediction "spike-bulk (both off-diagonal blocks) > 50%". Mine: spike-spike
   dominates at k = k_flat (Wishart Var E_ij ∝ t_i t_j + δ_ij t_i², and k_flat holds most of tr T); spike-bulk second;
   bulk-bulk < 10%. At k = 64, spike-bulk is larger but still below spike-spike on the d = 2048 median side.
2. Leakage L = Σ_{s≤k} ‖P_b û_s‖² and c_leak = Σ_s t̂_s ‖P_b û_s‖² / tr(P_b T̄ P_b). Prediction: c_leak is O(1) or above
   (the leaked spike mass is comparable to the whole bulk trace), largest at d = 8192.
3. Bulk-inverse ridge θ*_b (absolute and relative/whitened). Coordinator's frozen prediction: median within 2× of
   γτ̄; kill if it lands near Stein (≤ 0.01 at d = 2048). Mine: the relative version is the bulk analogue of (2)/Stein,
   so it lands ≤ 0.01 at d = 2048 (kill fires); the absolute version is dominated by the smallest t_i (1/t_i² weight)
   and lands lower still. (b) increases with d; (c) decreases at 8·n_eff; (d) fails on most sides.
