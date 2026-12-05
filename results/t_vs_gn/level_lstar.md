# The level that maximizes J and the level that minimizes L*_T (candidate's own states, step 500)

Family: Y(t) = Dinv (P + t U K⁻¹ Uᵀ) Dinv, with t the deployed level (t = ℓ_own is the candidate, t = 1 is polon's pin,
larger t gives the span more weight against the bulk). States are the candidate's own lr-0.12 checkpoint at step 500,
38 sides. The signal is split-half over shares `bar500_s1` / `_s2`.

**J (Prop. 5), `level_jcurve.py`.** In the linear regime (ρ_k ≪ 1, `level_rho.md`), J ≈ (a_b + t a_s)/(τ_b + t τ_s), a
ratio of two linear functions of t, so it is monotone in t. It rises on all 38 sides, so its maximizer is t → ∞ (no
bulk gain): degenerate, as Prop. 5 states. Span signal-to-noise / bulk signal-to-noise is 1.1–2.3.

**L*_T (§5b, Prop. 7, per-factor tuned ε), `level_lstar.py`.** It has an interior optimum that moves with the horizon
T. The table uses only the sides where every cell keeps ε λ_max ≤ 0.1 (the stability condition (A6)); the stability
violations are spread evenly over t (about 1/3 of sides at every t).

Columns:
- T: horizon in steps, with Ḡ, P, H held fixed (A9).
- sides: the number of stability-clean sides.
- L*(1)/L*(ℓ_own): median ratio of the tuned loss changes. Both are negative, so > 1 means the pin gives the larger
  decrease.
- pin better: sides with ratio > 1.
- argmin t: where L*_T is lowest on the grid {0.1, 0.3, ℓ_own, 1, 3, 10, 100}, as a count of sides.

| T | sides | L*(1)/L*(ℓ_own) | pin better | argmin t |
|---|---|---|---|---|
| 200 | 25 | 1.059 | 21/25 | 1: 21, ℓ_own: 4 |
| 600 | 24 | 0.960 | 2/24 | ℓ_own: 20, 1: 2, 0.3: 2 |
| 5000 | 19 | 0.966 | 0/19 | 0.3: 15, ℓ_own: 4 |

All 38 sides give the same pattern (T = 200: pin better on 30/38; T = 600: 2/38; T = 5000: 0/38).

Readings:
1. Under the fixed-quadratic model, the pin wins at short horizons and the candidate's PPCA level wins at T = 600. Longer
   horizons prefer less contrast than ℓ_own, i.e. more bulk gain. The second-moment fit level sits near L*'s optimum at T = 600.
2. That is the opposite of the training pattern. In training, polon trails early (B128 polon − candidate +11×10⁻³ at
   step 125) and leads at the end (B16 step 9000: −0.0014).
3. So neither J nor L*_T, both of which hold the curvature H fixed, accounts for polon's late win. What remains is
   outside the fixed-quadratic model: the curvature changing under the level (Prop. 14's sharpness penalty), or the
   lr decay at the end of the schedule.

Not covered: the shared-lr model-level L* (per-factor ε here); step 250; a finer t grid between 0.3 and 3.

Commands (local A6000, fp64):
`OMP_NUM_THREADS=4 python -u results/t_vs_gn/level_jcurve.py 500 results/t_vs_gn/level_jcurve_500.json`;
`OMP_NUM_THREADS=4 python -u results/t_vs_gn/level_lstar.py 500 results/t_vs_gn/level_lstar_500.json`.
