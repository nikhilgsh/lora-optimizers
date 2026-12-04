# Dense-exact FA-tail alternation on captured T: is the floor failure in the algorithm or in the sketch?

Rule under test: `lora_playground/optim.py`, block comment above `LowRankCurvatureWhitenLoRA._fa_init`
(polon `--lowrank_fa_tail`). Script: `dense_alt.py`. Inputs: `/mnt/ceph/users/nghosh/estimator_fa_T/step{281_n256,562,844}/`
(`results/estimator_fa/gpu_capture.py` format; T = B128 second moment via `estimator_fa.t_at_batch`, halves averaged).

## Symbols (per side; d = side width; diagonals in units of max diag T)

- T (d × d) the captured B128 gradient-row second moment, x = diag T / max diag T, T_r = T / max diag T.
- θ = c · mean x, c = 0.1. Σ* = T_r + θ I.
- Ψ_o (d) the whitener: x + θ at alternation 1, then max(x + θ − h_prev, θ).
- S = Ψ_o^-½ Σ* Ψ_o^-½ = Σ_j κ_j u_j u_jᵀ (exact eigh, all d pairs). Head K = the k = 256 pairs of largest
  KL mass κ − 1 − log κ (signed κ, no diagonal fill). U = [u_j]_{j∈K}.
- g_i = Σ_{j∈K} U_ij² (κ_j − 1); h = Ψ_o ∘ g; raw tail r = x + θ − h; Ψ = max(r, θ).
- m = min_i r_i / θ (the unfloored margin; pass ≥ −0.25). Floored fraction f = mean_i [r_i ≤ θ].

## PREDICTION (written before any number was computed)

### Hypotheses

- H1 (algorithm): S − I is indefinite; the KL top-k drops a bulk of κ < 1 directions, so h overshoots
  diag(Σ* − Ψ_o) = Ψ_o ∘ diag(S − I) and r goes negative; worse as d − k grows.
- H2 (sketch/EMA path): the head is fitted to a matrix R̂ whose diagonal exceeds the live (x + θ)/Ψ_o that the tail
  formula subtracts from. Two concrete routes: (H2a) the θ term enters as the span projection Qgᵀ θΨ_o⁻¹ Qg,
  whose diagonal Σ_m P_im² θ/Ψ_o,m can exceed θ/Ψ_o,i on large-Ψ_o coordinates; (H2b) the sketched T (EMA of
  re-based sketch rows) and the q EMA (x) disagree.

### Derivation (why H1 cannot produce r < 0 in the exact algorithm)

If T ⪰ 0 then S ≻ 0, every κ_j > 0, and for ANY subset K of its eigenpairs Σ_{j∈K} κ_j u_j u_jᵀ ⪯ S. The (i, i)
entry gives Σ_K κ_j U_ij² ≤ S_ii = (x_i + θ)/Ψ_o,i. Hence

  r_i = x_i + θ − Ψ_o,i Σ_K U_ij² (κ_j − 1) ≥ Ψ_o,i Σ_K U_ij² ≥ 0.

This holds for every Ψ_o > 0, every selection rule (KL, top-λ, any subset), every T ⪰ 0, so also for a drifting T
as long as the head and x come from the SAME T. The dropped κ < 1 bulk does make g exceed the truncated diag(S − I)
on coordinates the head covers, but by at most S_ii − Σ_K U_ij², never past S_ii. Therefore:

- P1. Exact dense, fixed T, PSD T: m ≥ 0 at every alternation, every d, every member. Floored fraction f can be
  large (coordinates whose head weight Ψ_o,i Σ_K U_ij² < θ, i.e. barely in the head's span): predicted f rising with
  d − k (d = 8192: f ≳ 0.3), and stable after 2–3 alternations. H1 is killed if P1 holds.
- P2. Drifting T (281 → 562 → 844, x and head both from the current step, Ψ_o carried): m ≥ 0 by the same bound.
- P3. If the captured T is indefinite (the unbiased M̂ term in `t_at_batch` can be), some κ < 0 can break the bound;
  any negative m there is an artefact of the capture estimator, not of the rule. The primary run uses T projected
  onto the PSD cone; the raw T is run as a second arm.
- P4 (H2a, discriminating arm "span"): head from the Ritz pairs of P(Ψ_o^-½ T_r Ψ_o^-½ + θΨ_o⁻¹)P, P the exact
  top-(k + 64) eigenspace of Ψ_o^-½ T_r Ψ_o^-½ (production's structure with a noiseless sketch). The bound no longer
  holds for the θ part. Prediction: m < 0, most negative at d = 8192 (largest ratio max Ψ_o / θ), order of the
  production −13.8 or larger in magnitude.
- P5 (H2b, discriminating arm "split"): head from half-1 T, x from half-2 T (an estimate of the head matrix that
  disagrees with the live diagonal, as a stale/noisy sketch EMA would). Prediction: m < 0 with magnitude
  ≈ max_i Ψ_o,i (R̂_ii − (x_i + θ)/Ψ_o,i)/θ.

Kill conditions: H1 dead if P1 holds (m ≥ 0 everywhere in the exact arm). H2a supported if "span" goes below
−0.25 at refresh 1; H2b supported if "split" does. If neither goes negative, the failure is in a path not modelled
here (re-seeding, Nyström fp32 core, θ guard feedback) and both are refuted.

## Results

Commands (local RTX A6000, float32; selftest float64):
`python results/polon_fa_tail_dense/dense_alt.py selftest` (synthetic rank-k factor model: tail error 1.8e-14 after
300 alternations), `python results/polon_fa_tail_dense/dense_alt.py <d> results/polon_fa_tail_dense/d<d>.json` for
d ∈ {512, 2048, 8192}, `python results/polon_fa_tail_dense/summarize.py d512.json d2048.json d8192.json` → `table.md`
(full per-alternation table). Members: layers 5 and 11; d = 512: 4 sides, 2048: 18, 8192: 6. Fixed T = step 562
(n = 512 B16 batches per half, halves averaged); drift = steps 281 → 562 → 844 → 844 → 844 → 844.
Captured T is PSD to within λ_min/λ_max ≥ 3.6e-12, so exact (PSD-projected) and raw agree to 3 digits.

Columns: m = min_i r_i/θ per member (median, min over members); f = floored fraction; max g/S_ii = max over members
and coordinates of g_i/S_ii (r_i < 0 iff this exceeds 1); min dropped = min over members and coordinates of the
dropped part Σ_{j∉K} U_ij²(κ_j − 1).

| d | arm | m med (alt 1 / 2 / 6) | m min over all alts | f max over all alts | max g/S_ii over alts | min dropped |
|---|---|---|---|---|---|---|
| 512 | exact | +2.14 / +2.02 / +1.83 | +1.07 | 0 | 0.50 | −0.34 |
| 512 | drift | +2.56 / +2.38 / +2.05 | +1.07 | 0 | 0.52 | −0.34 |
| 512 | span | +1.94 / +1.78 / +1.69 | +1.07 | 0 | 0.99 | −0.94 |
| 512 | split | +2.13 / +2.00 / +1.82 | +0.83 | 0.004 | 0.80 | −0.39 |
| 2048 | exact | +1.55 / +1.36 / +1.26 | +1.00 | 0 | 0.89 | −0.75 |
| 2048 | drift | +1.47 / +1.34 / +1.26 | +1.00 | 0.0005 | 0.92 | −0.76 |
| 2048 | span | +1.42 / +1.26 / +1.13 | +1.00 | 0 | 0.999 | −0.99 |
| 2048 | split | +1.52 / +1.31 / +1.23 | +0.68 | 0.005 | 0.96 | −0.76 |
| 8192 | exact | +1.60 / +1.59 / +1.59 | +1.05 | 0 | 0.985 | −0.95 |
| 8192 | drift | +1.56 / +1.59 / +1.61 | +1.05 | 0 | 0.989 | −0.98 |
| 8192 | span | +1.60 / +1.60 / +1.60 | +1.05 | 0 | 0.998 | −0.99 |
| 8192 | split | +1.59 / +1.59 / +1.32 | −0.14 (alt 6) | 0.0001 | 1.000 | −1.07 |

Production for comparison (B128 smoke, refresh 1, d = 8192): m median −13.8.

### Verdict against the prediction

- H1 is dead. The exact dense alternation never goes below m = +1.00 at any d, any alternation, fixed or drifting
  T (P1, P2 hold). The dropped κ < 1 bulk is real (min dropped ≈ −0.95 at d = 8192, and g reaches 0.985 S_ii), but
  the PSD bound Σ_K κ_j U_ij² ≤ S_ii caps the overshoot below S_ii, as derived.
- P1's floored-fraction part was wrong: f ≈ 0, not ≳ 0.3. The coordinate that sets m is a near-zero-x coordinate
  outside the head span, where r ≈ θ (m ≈ 1).
- P4 (H2a, θ projected into a noiseless top-(k + 64) span) is refuted as a sufficient cause: m ≥ +1.00 everywhere;
  the span arm only pushes max g/S_ii to 0.998.
- P5 (H2b, head matrix and live x from disjoint halves) breaks the bound (slack down to −34θ at d = 8192) but drives
  m negative only once, to −0.14 at d = 8192 alternation 6. This shows that a disagreement between the head
  matrix's diagonal and the live x is the only route to r < 0. Half-split noise at n = 512 is far too small to reach
  −13.8.
- So the failure is in the optimizer's sketch/EMA path. Its fitted head matrix R̂ must have Ψ_o,i R̂_ii − (x_i + θ)
  ≈ 14θ ≈ 1.4 · mean x on the worst coordinate. Not modelled here, so still open: the EMA'd and re-based sketch
  against the live q EMA, the fp32 Nyström core, the re-seeded sketch (step 7), and θ-guard feedback. Discriminating
  measurement for the smoke: at each refresh, log max_i Ψ_o,i (Σ_K κ_j U_ij² − cdiag_i − θ/Ψ_o,i)/θ, split into its
  Nyström-T part (diag Qg core Qgᵀ vs cdiag = x/Ψ_o; it must be ≤ 0 if the sketch and q are consistent) and its θ part.
