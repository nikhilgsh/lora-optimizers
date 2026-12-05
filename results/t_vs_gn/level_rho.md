# Does pinning the level move msign's row ratios? (mechanism (b) of the level)

**Verdict: no.** At the candidate's own lr-0.12 states (steps 250, 500; 38 sides), no row direction is in msign's
orthogonalizing regime at either level. So msign acts as a linear r-side whitener `(τ C_r)^-1/2`, and the level cannot act
through it. Pinning ℓ := 1 does raise the steady-state ratio J (Prop. 5 of `docs/notes/polar_step_flow.md`), on 38/38
sides at step 500. In the linear regime that gain comes from the d-side gain split, mechanism (a), not from msign.

Setup: `level_rho.py` (docstring). Y_own is the candidate's applied metric `Dinv (P + U diag(ℓ/K) Uᵀ) Dinv`;
Y_pin is the same with ℓ := 1, the only change. The signal S² = sym(Ḡ₁ Y Ḡ₂ᵀ) is split-half over shares
`bar<step>_s1` / `_s2` (50 B16 batches each, true targets). The noise floor is τ = ν tr(Y C_d).

Columns:
- ℓ_own: the candidate's tracked level.
- ρ_k: eigenvalues of (τC_r)^-1/2 S² (τC_r)^-1/2 (row signal over noise floor; > 1 means msign orthogonalizes that row);
  median over rows, then median [min, max] over sides.
- frac ρ>1: fraction of the r = 256 rows above 1.
- bulk τ / bulk S²: share of τ, and of tr S², carried by the complement of the span.
- J: Prop. 5's progress-over-fluctuation ratio, higher is better.

| step | ℓ_own | level | ρ_k median | ρ_k max | frac ρ>1 | bulk τ | bulk S² | J |
|---|---|---|---|---|---|---|---|---|
| 250 | 0.86 [0.45, 3.71] | own | 0.035 | 0.56 [0.26, 1.02] | 0 [0, 0.004] | 0.79 | 0.67 | 0.00546 |
| 250 | | pinned | 0.035 | 0.57 [0.26, 1.02] | 0 [0, 0.004] | 0.75 | 0.63 | 0.00551 |
| 500 | 0.43 [0.28, 0.78] | own | 0.028 | 0.44 [0.22, 1.08] | 0 [0, 0.004] | 0.86 | 0.78 | 0.00446 |
| 500 | | pinned | 0.029 | 0.46 [0.22, 1.08] | 0 [0, 0.004] | 0.71 | 0.57 | 0.00473 |

Paired J ratio pinned/own: median 1.014 [0.825, 1.069] with 24/38 sides > 1 at step 250; median 1.046
[1.002, 1.088] with 38/38 sides > 1 at step 500.

Readings:
1. ρ_k ≪ 1 for almost every row at both levels (at most 1 row in 256 on 1–2 sides exceeds 1). The premise of (b), rows
   crossing the msign saturation threshold, fails.
2. Pinning moves the bulk shares of τ and of the signal together (step 500: 0.86 → 0.71 and 0.78 → 0.57), so ρ_k is
   nearly unchanged. The signal is not concentrated on the span; the bulk carries 57–78% of it.
3. The span's share of the signal exceeds its share of the noise (step 500, own: 0.22 vs 0.14), i.e. the span has the
   higher signal-to-noise per unit of metric weight. Shifting weight onto it (pinning) raises J. That is a d-side
   reweighting by signal-to-noise, which a fit of the second moment T = ḠᵀḠ + C_d does not target, because T is
   noise-dominated.

Not covered: J's split-half error (the comparison is paired on the same data); whether J's ranking matches tuned loss
(assumption (A7-tot)); polon's Nyström (U, K) as opposed to the candidate's tracker state.

Commands:
`OMP_NUM_THREADS=4 python -u results/t_vs_gn/level_rho.py {250,500} results/t_vs_gn/level_rho_{250,500}.json`
(log: `level_rho_{250,500}.log`).
