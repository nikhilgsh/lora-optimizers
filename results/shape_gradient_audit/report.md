# Audit of docs/plans/shape_gradient_experiment.md (design as of its first draft)

Independent audit agent; report relayed verbatim in substance (the agent's own write was blocked by a harness rule).
Code citations are optim.py / train.py at HEAD 4fa6745a.

Symbols: θ̃ damping in polon units (polon floor δ = 1e-4); σ_run = same-recipe numerical spread of L9000;
σ_diff = √2 σ_run; s = per-pair merged-Frobenius scale; ρ = Σs/Ση over a refresh window.

| # | severity | finding | fix |
|---|---|---|---|
| 1 | high | Per-side step norm is not fixed: `merged_fro_step` (optim.py:1620–1694) fixes ‖scale(B dA + dB A)‖_F = lr; ‖ΔA‖ = ‖ΔB‖ = s depends on shape via dA's row Gram and the A–B cross term | restate §2; test 2 asserts the merged norm; report each arm's ρ |
| 2 | high | (T̂+θI)^-p not buildable as specified: raw factor (9806–9813, `_dmp_factor` 10068–10102) exact only at p = 1; `--lowrank_dside_power` only {1, 0.5}, refused under damping (9875), not a true matrix power (11493–11495) | exact power via d×d eigh at refresh (measurement tool), or define the factored family and rewrite D_p's reading |
| 3 | high | κ = 0.15 under-powered: pooled σ_run ≈ 3.5e-4 (3 cross-commit polon runs at lr 0.12; 14 b16 wsd50 variants) → σ_diff ≈ 4.9e-4, 2σ ≈ 1.0e-3, min detectable |D_p| ≈ 3.3e-3/unit p; analogue (power 0.5 vs 1, 1125 steps, b128) ≈ 1e-3 → predicted L(1.15)−L(0.85) ≈ 6e-4, below threshold | p ∈ {0.5, 1, 1.5}, quadratic fit; write predicted ΔL first |
| 4 | high | One rerun is not a noise floor (half-normal draw; ~20% below 0.25σ) | use pooled σ_run from the 17 runs on disk; drop the rerun arm; report Δ/σ_diff |
| 5 | high | Decision table overclaims: "both zero ⇒ stationary" can't separate min/max/flat — needs curvature C = L₊+L₋−2L_base, minimum only if C > 2√6 σ_run; "insensitive" compares untuned m arms to the tuned base (one-sided bound only); scope limits (PPCA vs Nyström, raw vs whitened, per-side θ allocation, θ(t), seed, horizon) | rewrite table |
| 6 | high | Premise conflict: handoff and memory name the candidate as damping on the cand/oi PPCA tracker and call polon+damping "not θ evidence"; HEAD supports raw placement with `--lowrank_track oi` (9884–9888, `_dmp_sync_oi` 10028–10049), exact every step. "Measurement replaces derivation" conflicts with the user's standard: m arms serve the insensitivity deliverable; p arms can only falsify or bound, not justify. Prior data predicts flat: raw θ̃ 3δ→30δ +8.9e-4 (0.34402→0.34491), whitened −5.0e-4 | move to the oi tracker; reframe as falsification + insensitivity; write the prediction |
| 7 | medium | θ₀ depends on the arms: boundary rule (1800–1806) uses S = ρΣη; θ₀ ∝ 1/η, ρ moves with shape (~4%), realized m = m·ρ_base/ρ_m; code N_tok = running mean of loss-bearing tokens (23,434/step) → deployed θ₀ ≈ 1.4× Table 8 | compute D_m per realized Δln θ̃ from logged `damped_theta`; correct D_p for induced θ shift |
| 8 | medium | Envelope argument holds only at the exact optimum: polon bracket (0.07/0.12/0.19) gives a ≈ 1.0e-2 per (ln η)², vertex ≈ 0.112; bias 4aΔs₀ ≈ 2.7e-3·s₀ (1.6σ_diff at s₀ = 0.3); no damped-base bracket on disk | bracket arms required (0.08, 0.18); recentre if |Δ| > 0.1 |
| 9 | medium | δ floor stays inside T̂ (`_rdinv_side` 10243–10246), θ̃ added on top (10076): m→0 tends to polon; m = 1/10 partly measures δ; between refreshes damping is θ̃·D_t/D_r (9813), exact on oi; Λ_max ~600–2100 at m = 10 | effective per-side floor incl. δ, or m⁻ = 1/3; smoke prints Λ_max |
| 10 | medium | Perturbation sizes mismatched: κ = 0.15 ≈ 0.6 nats of head/bulk gain ratio, m = 10 ≈ 2.3 nats | κ ≈ 0.5 |
| 11 | medium | Cross-check B can't deliver: moment-bound spread of L(9000) 1e-2–6e-2 ≫ 1e-3; uses θ = 0 checkpoints; P_jj undefined; it is a surrogate the user asked not to build | drop, or require a resolved nonzero prediction |
| 12 | low | Cost wrong: 23,456 loss-bearing tokens/step, not 32,768; measured 1.538 (polon) / 1.593 (raw) s/step train-only, 1.691 wall-inclusive (theta_sweep sacct); registry 1.606 valid; raw placement +2 ms/step | ~4.3 h/run; 6 runs ≈ 25 GPU-h, 8 ≈ 34 |
| 13 | low | Reuse: 174 catalogued polon-family runs, none damped; damped runs only under results/theta_sweep (fixed θ̃ 3δ, 30δ, raw/whitened) and results/damped_smoke (250 steps); no base arm, no damped lr bracket, no exact same-seed polon rerun | arms: base, lr {0.08, 0.18}, p {0.5, 1.5} exact, m {1/3, 10}; no rerun |
| 14 | low | τ undefined in §3; T̂ is polon's metric (δ included), not the second moment; new flags don't exist; schedule must be stated | fix text |
