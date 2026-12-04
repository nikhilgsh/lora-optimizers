# polon with a factor-analysis tail: `--lowrank_damping_ref mean --lowrank_damping c --lowrank_fa_tail`

The implementation and the full rule are in `lora_playground/optim.py`, in the block comment above
`LowRankCurvatureWhitenLoRA._fa_init`. Tests: `tests/test_polon_fa_tail.py`. Smoke: `smoke/`.

## Symbols (per pair, per side; d = side width; all diagonals in units of max q)

- T (d × d): the EMA second moment of the sketch rows. q = diag T for `precond=one-sided`. x = q / max q.
- θ = c · mean x: the damping. The target is Σ* = T + θI, as in polon-θ (`results/polon_theta/DESIGN.md`).
- Ψ (d): the diagonal tail. Its floor is θ.
- U (d × k), κ (k): the head. κ is signed: the KL rule λ − 1 − log λ keeps κ < 1 directions too.

## One refresh = one alternation step, warm-started

1. Whitener. Ψ_o is the live tail, max(x + θ − h, θ), where h comes from the previous refresh. Before the first
   refresh Ψ_o = x + θ. The sketch is re-based from Dw to Ψ_o, the way polon re-bases to raw q.
2. Head. This is polon's refresh of Ψ_o^-½ Σ* Ψ_o^-½. Take the Rayleigh-Ritz matrix of the sketched
   Ψ_o^-½ T Ψ_o^-½ (diagonal fill at x / Ψ_o) and add θ Qgᵀ Ψ_o⁻¹ Qg, the exact projection of the damping into the
   sketch's l-dimensional span. Then run the eigh, keep k by KL mass, and keep the signed core.
3. Tail. h = Ψ_o ∘ Σ_j U_·j² (κ_j − 1), and Ψ = max(x + θ − h, θ).
4. Deploy. Σ̂ = Ψ + Ψ_o^½ U (κ − I) Uᵀ Ψ_o^½ = Ψ^½ (I + V(κ − I)Vᵀ) Ψ^½, with V = (Ψ_o/Ψ)^½ U. V is
   re-orthonormalised using k × k eighs only and stored as U', K'. Dw ← Ψ · max q.
5. θ guard. K'_j ≥ θ u'_jᵀ Ψ⁻¹ u'_j, i.e. Σ̂ ≥ θ along each deployed head direction Ψ^-½ u'_j. Without it, κ < 1
   heads applied against the deflated Ψ give λ_min(Σ̂) < 0 at the first refreshes (test
   `test_theta_guard_keeps_the_deployed_metric_pd_where_the_unguarded_rule_breaks_it`). The guard works per
   direction, not globally. In that test the guarded λ_min(Σ̂)/θ is 0.89, not ≥ 1. Making Σ̂ ⪰ θI exact would need
   θ as an additive ridge over an undamped FA model (the polon-θ closed form on Ψ − θ).
6. Live step. Ψ_t = max(x_t + θ − h, θ), with θ and h frozen at the refresh. So Ψ_t ≥ θ always.
7. Re-seeded sketch. The refresh's own PSD estimate of the sketched T in the new coordinates:
   E^½ [Qg Kt Qgᵀ + P⊥ Diag(x/Ψ_o) P⊥] E^½ [U' | G]. Polon re-seeds with R̂; in the FA coordinates that, minus θΨ⁻¹,
   can be indefinite.

Serialized pair-state keys: `lrfah_<side>` (h, d) and `lrfat_<side>` (θ; NaN before the member's first refresh).
A checkpoint with these keys is refused without `--lowrank_fa_tail`. A polon-θ or `lambda_max` checkpoint is refused
by an FA run, through the existing `lrlde_` / `lrF` checks.

## Fixed point (test 2)

Take T = s(Ψ0 + LLᵀ) with rank L = k. Then Σ* is an exact rank-k factor model with tail Ψ0/τ + θ. The dense float64
alternation reaches that tail to 1e-10. The optimizer's refresh on the exact full-rank sketch (l = d) matches one dense
step from the same Ψ_o to < 2e-3 relative (< 3e-2 in the first 3 steps, while S still has λ ≈ 0.04). It ends at the
known tail to < 1e-3, and its applied metric and step operator match Σ*/τ and its inverse to 1e-3 and 2e-3. Steps
whose square Rademacher probe has cond > 2e3 are not compared. Their fp32 Nyström step returns a spurious negative λ
(polon's own failure mode), and the next steps return to the reference.
