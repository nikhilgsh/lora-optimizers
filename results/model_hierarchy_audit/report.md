# Audit of docs/notes/model_hierarchy.md (worktree agent-a2c9ec3a53be86c32, HEAD b862fc69)

Independent audit agent; findings relayed in substance (the agent's own write was blocked). All five scripts reproduce
byte-identically on CPU.

| # | sev | finding | fix |
|---|---|---|---|
| F1 | high | Slow-regime (5)–(6) = schedule-summed myopic objective (L ≈ ½trΣ̄ − S tr(Σ̄K) + (c₁/2N)trK²; ε→S, ε²→c₁); drops noise drain and signal consumption (need 2Sμ ≳ 1); contradicts §2 M1 "Φ not a limit"; does not close shape_audit gap (a) | relabel "first order in 2Sμ = summed myopic"; withdraw gap-(a) claim |
| F2 | high | (6) is y ∝ SNR_j/(τ_j+θ_s), SNR_j = (a_jᵀr̄)²/τ_j (undefined in note); damped inverse only for flat SNR (β = 0); β = 1 gives τ/(τ+θ); at tuned lr θ_s ≈ 0 → y ∝ τ^(β−1) | define SNR_j; state shape as SNR_j/(τ_j+θ_s) |
| F3 | high | θ* table, z_θ ≈ 2–4.5, "θ* ≈ 0 if β ≤ 0.5" from the own-side surrogate (flatness.py: Prop 4, π = 0, no cross-side, Init signal), refuted per M4 and y_theta_derivation.md; extended β scan (τ_j = 1/j, d = 2048): θ* at grid floor for β = 0; L(θ=0) − L* = 4–6u (β 0.18), 12–23u (0.3), 54–139u (0.5), 274–364u (0.75); claim holds β ≤ 0.3 only; measured β depends on definition: net 0.18, raw 0.38, bands 0.4–0.7; Init vs persistent signal unreconciled | label as surrogate; state β tested; justify raw vs net |
| F4 | med | (5) confirmed to O(z_max): rel err ≈ 0.55 z_max (2.7e-3 at z_max 0.0047 → 0.81 at 1.33); only the signal Lyapunov term tested; toys put signal in T (violates (6)'s Fisher-T premise) | add toy with T := H/N |
| F5 | med | M5 error vs reducible loss 1.7e-2 (not 1.8e-4); M3 momentum 1.9–5.8% of progress (not 0.5–1.1%); M1 fair baseline Σ_t −Φ(ε_t): +5.4e-4 / +7.3e-3 vs parent −5.5e-4 / −5.9e-3 (sign survives, 20× is artifact) | quote vs reducible loss |
| F6 | med | (7) correct in the parent (C2 −1.5e-7, +3.6e-6); real merged_fro_step normalizes per step and per pair (A,B tied; s depends on d-side shape); (P) is mean-field; (7) fixes only the ρ²-weighted mean of λ_s (toy θ_s of both signs) | ledger: per-step/per-pair assumed; state (7) at joint optimum |
| F7 | med | §4 misreports: tuned cases interior (lr/cap 0.059, 0.109), λ < 0 occurs; damped fit wins also at tuned interior (rmslog 0.094–0.126 vs 0.157–0.217); fit ranges 0.051–0.354 vs 0.268–1.235; script computes rule (13) (θ₁₃/θ* 0.15–0.25 → (15) ≈ 2.2–3.7× below); repair_z columns mixed | correct text |
| F8 | low–med | ledger: frozen J/H contradicted (≈ half of directions z ≥ 0.33); Fisher-T premise violated by toys; per-side expected norm assumed; (E) used in a weaker form than defined | update ledger |
| F9 | low | real citations verified in main checkout; no σ_AdamW for gaps; cited files missing from worktree / untracked on branch | fix provenance |

Survives: (G) and the limit map as algebra; M2, M4; (5) to first order in z_max; (7) within the parent; raw placement of θ.
Decisive open premise: the per-direction SNR profile and the signal model.
