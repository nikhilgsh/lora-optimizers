# Schedule-Free + Polyak: a central-flow view

Local copy of the user's note (2026-11-22), pasted into the Claude Code session that produced
docs/notes/precond_structure.md. Original: a claude.ai chat artifact titled "Polyak step size and SCF".

## Summary of claims (verbatim structure condensed)

- **Setup.** ScheduleFree+ with an SGD base: y_t = β x_t + (1−β) z_t, z_{t+1} = z_t − α_t g_B(y_t), x_{t+1} = (1−c) x_t + c z_{t+1}.
  Polyak step α_t = warmup_t · max(0, F_t + I_t)/ê_t, F_t = f_B(y_t) (f* = 0), I_t = β⟨g_B(y_t), z_t − x_t⟩, ê_t = EMA of ‖g‖².
- **SF view.** y takes SGD steps of size η_y = (1−β)γ plus a drift from the average; y jiggles like SGD at η_y, z jiggles 1/(1−β) more,
  x's gap decays O(1/(B(1−β)t)). Speed is set by γ; temperature τ_y = (1−β)γ/B and stability by (1−β)γ. Raising β cools y without slowing the river.
- **Polyak balance (★).** γ‖∇L(ȳ)‖² + ((3−β)/(2(1−β)))⟨G, Σ_y⟩ = N₀: the current loss is split between signal and jiggle; Polyak acts as a thermostat
  that runs the jiggle energy at a fixed fraction of the loss.
- **Consequences.** Step settles strictly inside the edge of stability; γ ∝ B below B_noise and flat above (τ_y independent of B);
  gap_y = ((1−β)/(3−β))·N₀ in the noise-dominated regime; Polyak induces a log-trace curvature penalty ε_β N₀ ∇log tr G.
- **Why Polyak needs SF.** Without averaging, f* = 0 leaves the shipped iterate at gap L/3; with SF, the shipped gap is O(1/t) independent of γ.
- **I_t mostly measures jiggle** (E[I_t] has a β/(1−β)·A jiggle term that cancels ~48% of the restoring force at β = 0.9). Proposed fix: drop I_t,
  set temperature by an explicit multiplier m = 4ρ/((1−β)(1+ρ)); m = 2/(2−β) reproduces SF+'s late operating point with ~2× lower step-size CV.
- **Checks.** Toy valley and linear regression: central flow and (★) match ensembles of 200–2000 runs within a few percent.
- **Caveats.** SGD base only (frozen preconditioner P: ‖∇L‖² → ∇LᵀP⁻¹∇L); needs timescale separation (1−β)²γλt ≫ 1; deterministic-step
  assumption; optimal temperature ρ unknown; no network validation yet.
