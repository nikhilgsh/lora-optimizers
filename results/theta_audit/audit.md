# Audit of the d-side rule and its damping θ (`results/metric_score_full/derivation.md`)

Audited file: `.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full/derivation.md`, read together with
its code (`lora_playground/window_noise.py`, `lora_playground/metric_score_full.py` `gdamp_side` / `ladder_side`,
`scripts/diag/score_metric.py` lines 195–300) and `lora_playground/optim.py` `merged_fro_step` (1561–1620).
Independent checks: `results/theta_audit/checks.py` → `checks.log` (CPU, numpy, imports `window_noise` from the
worktree).

Symbols as in the derivation: per side, direction e_j of T; gain y_j (step −y_j g_j); s_j² signal power, n_j noise
variance, σ_j = s_j²/n_j the SNR; h_j curvature; z_j = y_j h_j; ν = ρ₀(0) = 0.0706; μ the norm multiplier.
New: G̃(z) := G + ½zG′; κ_j := marginal noise curvature per unit noise (defined in F2); τ′ := remaining-schedule
integral Σ_{s>t} η_s/η_t; ℓ := lora_plus; ξ_j := A–B cross coefficient of the merged norm (F3).

## Ranked findings

**F1. The window objective has no noise term at stationarity.** The rule maximizes progress − ½y²nhG, but §2 of the
same note derives (and `checks.log` B confirms to 2e-14) Rr(z) = ½zWG(z): the restoring credit of the same window
equals the noise cost for every z. Net window noise loss change is 0 for any y. A consistent stationary-window
objective therefore gives y_j = s_j²/(μ(νn_j + s_j²)) = σ_j/(μ(ν+σ_j)), with no curvature and no θ. The noise
term exists only in an objective that charges injection without crediting restoring, which is the final-loss one
(§4, J_fin). Corrected per-mode cost (J_fin, slow modes injecting with the momentum's unit DC gain, energy decay as
in §4):

  N_j(y) = ½ y² n_j h_j Ĝ e^{−z_j τ′},  z_j = y h_j,  Ĝ = G(0, ∞) = 1,

  ∂N_j/∂y = y n_j h_j Ĝ (1 − ½ z_j τ′) e^{−z_j τ′}.

Two regimes follow. For z_j τ′ ≪ 1 the rule is the derivation's damped inverse with G₀ → 1 (not G(0,40) = 0.771;
W = 40 is a measurement window, so it should not enter θ). For z_j τ′ ≥ 2 the marginal cost is ≤ 0 and the gain
sits at the plateau y_j = σ_j/(μ(ν+σ_j)) = A/θ, up to the stability edge. With τ′ in the thousands of steps, the
damped-inverse regime covers only z ≲ 1e-3.

**F2. Whole-network cost replaces h_j with a row marginal. It reduces to h_j/(1 − χ) only for constant χ_j.** The
cost is N = ½ Ĝ yᵀ(H∘C)y over all sides (one-step form; prior audit C3). Its gradient gives the exact per-side
KKT, as a fixed point:

  y_j = s_j² / (n_j κ_j + μ b_j),   n_j κ_j := Ĝ [(H∘C) y]_j / y_j = Ĝ n_j h_j / (1 − χ_j),

  χ_j := 1 − H_jj C_jj y_j / [(H∘C)y]_j  (row j's off-diagonal share of its marginal cost).

Here h_j n_j means the diagonal element H_jj C_jj of the whole-network forms in the side's basis. The measured
χ = 0.93 is a cost share, the y_j[(H∘C)y]_j-weighted mean of χ_j. One 1/(1 − χ) is exact only if χ_j is constant.
For one coherent whole-network mode, H = D + vvᵀ with C = cH, the marginal is c(h_j² y_j + v_j² Φ) with
Φ = Σ_k v_k² y_k. The cross-pair part is then a numerator tax, not a curvature rescale:

  y_j = (s_j² − Ĝ c v_j² Φ) / (Ĝ n_j h_j + μ b_j).

Hence χ_j = φΦ/(h_j y_j + φΦ) when v_j² = φh_j. It is largest on low-z rows and smallest on stiff rows. A global
1/(1 − χ) overcharges stiff directions and undercharges the bulk. In the toy (`checks.log` D), the per-row χ_j rule
reproduces the exact optimum. The global-χ rule misses gains by 56% even at χ = 0.12, and once the tax exceeds the
signal the unconstrained gains turn negative (row χ_j > 1). The nonnegative optimum is then the copositive problem
of prior audit C4, outside the damped-inverse family. Under proportional loading (v_j² = φh_j), A3 and flat σ, the
form y = A_eff/(n_j + θ) survives with A_eff = (σ − ĜφΦ/r)rc/Ĝ reduced (the tax Ĝcv_j²Φ = n_j·ĜφΦ/r is ∝ n_j under A3). θ = μ(ν+σ)rc/Ĝ keeps its form, but the
norm then forces a smaller μ, and so a smaller θ.

Two more points:
- In the fast regime the coherent amplification cancels: ½ε²σ_i²λ_iG(ελ_i) → ½εσ_i²·lim zG for z ≳ 0.3 (zG ≈
  0.012–0.026, `checks.log` A), which does not depend on λ_i. So 1/(1 − χ) applies only to slow whole-network modes.
- Double counting. `ladder_side` already uses c_eff = Σ‖Δu_j‖²n_j/r ÷ GN_full(Δ_cand(ζ₀)) (score_metric.py:244).
  That calibration divides by the whole-network GN, so it already contains a global (1 − χ). The logs give c_eff =
  6.8e-7 – 9.1e-7, against the c = 5.6e-5 that §3 of the note quotes, a ratio of 60–80. That is 4–6× more than
  1/(1 − 0.93) = 14. The rest is unreconciled; `c_reconcile.py` has no output yet. Applying h/(1 − χ) on top of
  c_eff would count χ twice. The calibration also uses a single noise draw ζ₀.

**F3. The merged-Frobenius constraint is not a fixed per-side norm.** With factor_norm "fro",
‖ΔA‖ = s, ‖ΔB‖ = ℓs and s = lr/‖B dA + dB A‖ (optim.py 1561–1570). s depends on both shapes. The real constraints
are M² := ‖BΔA + ΔB A‖² = lr² and ‖ΔB‖² = ℓ²‖ΔA‖². With g_j ∈ R^r the A-gradient column along e_j and a_j = A e_j,
define:
- β_j := E[g_jᵀBᵀBg_j] = tr(BᵀB C_j) + ḡ_jᵀBᵀBḡ_j,
- ξ_j := E[(Bg_j)ᵀ ΔB a_j].

The A-side KKT is then

  y_j = (s_j² − μ_M ξ_j) / (n_j κ_j + μ_M β_j + μ_R ℓ² b_j).

This reduces to the derivation's form only if (i) β_j ∝ b_j, meaning every direction's gradient, signal included,
has the same r-profile (Kronecker), and (ii) ξ_j = 0. Neither holds by construction:
- ξ_j is positive, not zero-mean. Both factors see the same batch (G_A = BᵀG, G_B = GAᵀ), and ⟨BBᵀζ, ζAᵀA⟩ is a
  PSD form in ζ. Under pure noise with identity metrics, the cross term is +8% of ‖BdA‖² + ‖dBA‖² on 100% of draws
  (`checks.log` E).
- ξ_j concentrates on directions with large (AᵀA)_jj, i.e. A's row space. It acts as an extra gain tax there.
- (i) is known to fail on v_proj (prior audit, item 14).
- Its size is measurable at no cost: merged_fro_step already forms BᵀdB and dA Aᵀ.
- When the floor branch is active the constraint is a different, non-smooth one. At B = 0 only the ratio constraint
  remains.

**F4. The KKT drops ∂G/∂y.** z_j = y_j h_j, so ∂(½y²nhG(z))/∂y = y n h G̃, with G̃ = G + ½zG′. G̃/G is
0.94 / 0.83 / 0.49 / 0.45 / 0.38 at z = 0.01 / 0.03 / 0.1 / 0.3 / 1 (`checks.log` A). The G̃ fixed point matches the
exact optimum, while the frozen-G fixed point is off by 2–5% in y with a negligible objective loss (`checks.log` C).
So this is small if G is evaluated at the self-consistent z. The code does not do that: `gdamp_side` evaluates G at
the candidate's z (metric_score_full.py:283–285), and that error is unmeasured. Above z ≈ 0.3, zG → k ≈ 0.016, and
the rule's own high-z limit is y_j → (σ − k)/(μ(ν+σ)) ≈ A/θ.

**F5. R2's A/(2θ) and its z ≥ 0.3 threshold contradict the model.** By F1 (J_fin) and F4 (window), stiff
directions plateau at ≈ A/θ. Under J_fin the switch is at z τ′ ≈ 2, not at z = 0.3. "A/(2θ)" is R1's gain at
n_j = θ, a constant with no derivation.

**F6. A non-flat SNR changes the family more than θ does.** Without A3 or flat σ, the rule is

  y_j = σ_j / (κ_j + μ(ν + σ_j)).

The damping is per direction, θ_j = μ(ν + σ_j) in curvature units, and σ_j multiplies the numerator. With σ ≈ 2 on
the top whole-network modes and ≈ 0 on random directions, the factor σ_j/(ν+σ_j) spans 0.97 to ≪ 1. That
reweighting dominates any choice of θ. R3 multiplies R1 by σ_j/σ_pool but keeps the flat-σ θ. The θ_j should
change as well.

**F7. A3 is refuted per mode, so "inverse in n_j" is the wrong variable.** h_j = n_j/(rc) is wrong by 8–15× on
the top modes (gap_model, Table A3). The defensible variable is the measured κ_j, the split-half row estimator
[(H∘C)y]_j/(y_j C_jj), which prior audit C3 shows is correct even where A6 fails. A damped inverse in n_j holds only
where κ_j ∝ n_j.

**F8. The deployed step is not linear.** A1 assumes a linear step, but the step is msign/polar. Prior audit (Lin):
the deployed gain is Γ(Y)∘Y, with deterministic-equivalent damping 0.40–0.76 on high-noise directions. The polar
map already shrinks high-n gains, so the optimal Y must invert Γ. A θ derived for a linear step is therefore
mis-scaled under the polar step in a direction the note does not state.

## Units (Q5)

[g] = loss/[w], n_j and s_j² are in [g²], y in [w]/[g], h in loss/[w²]. From h = n/(rc), c is in loss. μ comes from
μ·y²b, so it is in loss/[w²]. Then θ = μ(ν+σ)rc/G₀ is in loss²/[w²] = [g²], the same units as n_j. The formula is
consistent.

The conventions are not. In `ladder_side`, n_j is on the raw T and c_eff is calibrated from those same n_j, so it
is self-consistent by construction. `gdamp_side` uses Dinv-whitened n_j with the gap_model c = 5.6e-5, about 75×
the ladder's c_eff, so its h and z are on a different scale from the ladder's. θ also depends on lr through μ (the
norm equation below), so it is per pair and changes over training as s_p = lr/M changes. Measured θ = 0.92·tr T/d
at s4500, which is 141× polon's 1e-4·max diag.

## Assumptions ledger

| item | status | note |
|---|---|---|
| EMA-Nesterov, ν = 0.0706, G(z,W) | derived; checked | `window_noise.py`; the budget uses open-loop ν, while closed-loop ρ_z(0) < ν (minor) |
| objective = window progress − window noise cost | inconsistent | F1: at stationarity the restoring credit cancels the cost exactly |
| stationarity at window start | contradicted | the slow modes, which carry G's cross terms, are the non-stationary ones (ledger of the note) |
| W = 40 entering G₀ = 0.771 | inherited without rationale | a measurement window; J_fin gives Ĝ = 1 |
| constraint = fixed per-side Σy²(νn + s²) | derived only under Kronecker and ξ = 0 | F3: two multipliers, B-weighted β_j, positive cross term ξ_j |
| A1 linear step | contradicted | F8: Γ(Y) damping 0.40–0.76 |
| A2 noise dominates the step norm | contradicted on top modes | SNR 1.2–2.3 there |
| A3 Cov = cH per mode, c = 5.6e-5 | refuted per mode (8–15×); text c ≠ code c_eff (60–80×) | F2, F7 |
| per-side h_j | contradicted | χ = 0.93; correct object is the row marginal κ_j (F2) |
| flat σ | contradicted | F6 |
| constant G₀ | contradicted for the window objective; approximately justified under J_fin | under J_fin only z τ′ ≲ 1 modes pay, and G ≈ Ĝ there (F1) |
| G frozen in the KKT | approximation | F4: 2–5% in y self-consistent; at the candidate's z, unmeasured |
| (Pers) persistent signal, no signal-curvature term | assumed | the 40-step signal curvature was measured ≈ 0 (prior audit item 9); a constant forcing along a direction with h_j would be consumed, so it needs a moving valley |
| R2 A/(2θ), z_stiff = 0.3; clip 0.97 z_c; SNR significance 2·(√2/n + 2/n) | inherited without rationale | F5; the 2/n term of the SE is unexplained |
| e^{−z(T−t)} survival under linear decay | derived | energy decay with ∫η = (T−t)/2 |
| 6-node Gauss quadrature | approximation | stated in the note |

## Consistency pass (Q4)

The following pairs of assumptions are mutually inconsistent.
- Stationarity at the window start with slow modes that never equilibrate. G's cross terms come from exactly the
  modes that stationarity misdescribes, and stationarity is what makes the window noise change 0 (F1).
- Constant G₀ with a window objective. G varies 50× over z, and the window cost matters at every z.
- A2 (noise-dominated norm) with SNR ≈ 2 on the top modes, which are the ones θ acts on.
- Using c_eff (whole-network-calibrated) and a separate cross-pair correction.

Constants without rationale: W = 40 inside θ, A/(2θ), z_stiff = 0.3, the SE formula. Each is either replaced by a
derived quantity above (Ĝ = 1, plateau A/θ at z τ′ ≈ 2) or needs a stated source.

## Corrected θ

Tiers, from most general:
1. **Exact (fixed point):** y_j = (s_j² − μ_M ξ_j)/(∂N/∂y_j ÷ y_j + μ_M β_j + μ_R ℓ² b_j), with N the J_fin
   whole-network noise cost.
2. **Kronecker, ξ = 0, J_fin slow regime:** y_j = σ_j/(κ_j + μ(ν+σ_j)), with κ_j measured (F2, F7).
   θ_j = μ(ν + σ_j).
3. **Adding A3 with c_eff and flat σ:**

   y_j = A/(n_j + θ),  A = σ r c_eff/Ĝ,  θ = μ(ν+σ) r c_eff/Ĝ,  Ĝ = 1.

   Here c_eff is the whole-network-calibrated c, with no further 1/(1 − χ). θ is fixed by the norm:

   A²(ν+σ) Σ_j mult_j n_j/(n_j + θ)² = s_p²,

   so θ falls as lr rises and becomes negative when the pure inverse is under budget. Directions with z_j τ′ ≳ 2
   take y = A/θ.

## Verdict

"Damped inverse with a derivable θ" is supported only as the slow-mode, Kronecker, flat-SNR, A3 limit of a
correctly posed final-loss objective. It is not supported as derived.
- The note's window objective has zero net noise cost at its own stationarity assumption (F1).
- Its constraint omits the merged rule's B-weighting and its positive A–B cross term (F3).
- Its per-side h_j cannot carry the χ = 0.93 cross-pair cost as a curvature rescale, because that cost enters as a
  row-dependent numerator tax (F2).
- Its R2 cap contradicts its own high-z limit (F5).

What survives is the algebraic form within its limit: θ = μ(ν+σ)rc_eff/Ĝ, units of n_j, set by the norm equation,
with Ĝ = 1 rather than G(0,40). Two qualifications: c_eff already contains the cross-pair factor, and the inverse
variable should be the measured row marginal κ_j, not n_j. Given the measured contradictions, the most defensible
rule is y_j = σ_j/(κ_j + μ(ν+σ_j)) with a plateau at σ_j/(μ(ν+σ_j)) for z_j τ′ ≳ 2. Its SNR factor and its
per-direction damping move gains more than any single θ does. A single θ is a heuristic scale, and the
θ×{¼…4} sensitivity scores are the right way to treat it until κ_j and ξ_j are measured.
