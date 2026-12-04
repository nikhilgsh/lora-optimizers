# polon with mean-referenced damping: the rank-k estimate of the dense mean-mode metric

Line numbers refer to `lora_playground/optim.py` at the commit that adds this file.

## Symbols (per pair, per side; d = side width)

- Z (r × d): one step's sketch rows, Z_A = g_A/√r, Z_B = g_Bᵀ/√r (one-sided precond, :11732).
- T = EMA[ZᵀZ] (d × d): the second moment. Polon never forms it; the dense reference stores it as `Td` (:11751).
- q (d): the Q / P EMA. For one-sided precond, q = diag T (same rows, same decay; :5057 vs :11751, stride 1).
- x = q / max q, τ = max q.
- δ = `precond_delta` (1e-4 in production).

## What polon's sketch approximates, and where δ enters (default, `lowrank_damping_ref=max`)

1. Whitener. The sketch rows are scaled by Dw^-1/2 before they enter Ny (`Zw = Z * Dw.rsqrt()`, :11775). Dw is the **raw, undamped** q from the member's last refresh: `Dw_new = raw.clamp_min(floor)` (:12290), with floor = 1e-12 · max (:12186). At each refresh the sketch is re-based to the current raw q (`sc = sqrt(Dw / raw)`, :12195).
2. Target. The sketch therefore approximates R = Dw^-1/2 T Dw^-1/2. This matrix has unit diagonal and contains **no δ**. The refresh takes a rank-l Nyström of R (shift ν = 1e-6‖Y‖, :12142) and fills the diagonal back to 1 (:12266). It then keeps the k Ritz pairs with the largest KL mass λ − 1 − log λ (:12283), with K clamped at 1e-8 (:12277). The result is R̂ = I + U(K − I)Uᵀ.
3. δ. δ enters only through the **live diagonal** D_t = x_t + δ: `_rdinv` variant "A" (:2772), called by `_rdinv_side` (:10361). The step applies S = D_t^-1/2 R̂^-1/2 (`_lowrank_isqrt`, :11667). The metric is Q̂ = D_t^1/2 R̂ D_t^1/2.

At a refresh, with D_t = x + δ and R̂ = R, the metric is

    Q̂_polon = (T/τ) ∘ [ √((x_i + δ)(x_j + δ) / (x_i x_j)) ]_ij .

## How the dense mean mode differs (:6431–6440, :10353)

    δ_eff = c · mean(diag T) / max(diag T),    D_r = diag T/τ + δ_eff,
    C = D_r^-1/2 (T/τ + δ_eff I) D_r^-1/2,      Q̂_dense = D_t^1/2 C D_t^1/2,  D_t = x_t + δ_eff,

so at a refresh Q̂_dense = T/τ + δ_eff I = (T + θI)/τ, with θ = c · tr(T)/d.

| | polon (default) | dense, mean mode |
|---|---|---|
| whitener of the estimated matrix | Dw = raw q (no damping) | D_r = diag T/τ + δ_eff (damped) |
| estimated matrix | R = Dw^-1/2 T Dw^-1/2 (unit diagonal, undamped correlation) | C (unit diagonal, damped correlation) |
| how damping enters | multiplicatively: each row and column of T/τ is scaled by (1 + δ/x_i)^1/2 | additively: + δ_eff I |
| damping size | δ = 1e-4, relative to max q | δ_eff = c · mean q / max q, per member, frozen at the refresh |

The diagonals of the two metrics agree (x + damping). The off-diagonals do not: polon keeps R's full correlation even in coordinates where x ≪ δ, while the dense metric shrinks the correlation by √(x_i x_j / ((x_i + δ)(x_j + δ))). The two therefore differ even at matched δ, and even with an exact R̂ (control test: rel. Frobenius gap > 1e-2 on the same T).

## The variant (`--lowrank_damping_ref mean --lowrank_damping c`)

The class already has the additive closed form, `lowrank_floor_ref="lambda_max"` (class docstring, "Damping floor"):

    M' = M0 + cI,  M0 = D0^1/2 R̂ D0^1/2,  D0 = Dw / max Dw,
    E = D0/(D0 + c),  U' = E^1/2 U T,  K'.

This is exact because Dc^1/2 (I − E) Dc^1/2 = cI. The variant reuses that form and replaces c = δ · λ_max(M0) with

    c = δ_eff = lowrank_damping · mean(D0)      (`_lf_refit`, :10429; no power iteration).

It is set per member at each of its refreshes, from the same q the whitener uses, and stored as pair-state key `lrlde_<side>`. The step's E^1/2 reads the stored value (:11556), and so does the live D_t = x_t + δ_eff (`_rdinv_side`, :10380). Before a member's first refresh, D_t uses the live c · mean q / max q, as the dense mean mode does.

At R̂ = R the metric at a refresh is M0 + δ_eff I = (T + θI)/τ, which is the dense mean-mode metric at the same c. The variant is carried internally as floor ref `"damp_mean"` (:5744). As a result, every guard that requires `lowrank_floor_ref='diag_max'` refuses it, just as it refuses `lambda_max`.

## What keeps "dense − this variant" from being exactly "rank k + sketching"

1. q vs diag T. The whitener and δ_eff come from q. The dense mode uses diag Td. Both are EMAs of the same rows at the same decay. They differ only in initialisation (q starts at the metric-init value, Td at 0) and in fp32 accumulation order.
2. The sketch's own pipeline is part of "sketching". This includes:
   - the Nyström shift ν;
   - the int8 U and bf16 Ny of `lowrank_state=compact`;
   - KL-mass selection;
   - the K clamp at 1e-8, against the dense λ(C) clamp at δ_eff/(1 + δ_eff);
   - the diagonal fill to 1, which keeps the off-span part of R̂ at I instead of R's residual.

   On an exact T with a full probe (k = d − 2, fp32 state), the damping algebra matches to < 1e-6 given R̂. The fp32 Nyström leaves R̂ about 2e-4 from R, so the end-to-end operator matches the dense one to about 1.2e-4 (tests/test_polon_theta.py).
3. Refit numerics. U', K' come from k × k eighs in fp32 with TF32 off. E^1/2 U is re-orthonormalised, and directions with E-Gram eigenvalue < 1e-6 · max are dropped (`_lf_refit`).
4. The r side is unchanged. It keeps polon's δ in its Gram-NS inverse roots, as in the dense mode.
