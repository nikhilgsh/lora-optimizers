# Frozen prediction: is d-side damping a per-pair learning-rate correction?

Claim under test (first-order derivation, `results/model_hierarchy_audit/report.md` F1, F6): the damping θ_s = 2λ_s/(N c₁)
is set by the step-size price λ_s = −∂L_T/∂ρ_s, so extra damping helps only when the step is too small and hurts when
it is too large. Arm: polon + `--damped_placement raw --damped_theta_rule fixed --damped_theta_value 3e-3` (θ̃ = 30δ),
`results/theta_sweep/run_cell.sh`, seed 0, 9000 steps; control: polon at the same lr, same command without damping.

ΔL(η) = L₉₀₀₀(damped, η) − L₉₀₀₀(polon, η), nats, lower = damping helps. σ_diff ≈ 4.9e-4 (pooled σ_run 3.5e-4, √2).

| lr η | polon L₉₀₀₀ (runs on disk) | ΔL | predicted sign |
|---|---|---|---|
| 0.07 (below the tuned lr ≈ 0.11) | 0.34622, 0.34626 | new | negative |
| 0.12 (tuned) | 0.34405–0.34538 (4 runs) | +8.9e-4 vs 0.34402 (on disk) | ≈ 0 |
| 0.19 (above) | 0.34680, 0.34689 | new | positive |

Verdicts:
- Supported: ΔL(0.19) − ΔL(0.07) > 2σ_diff ≈ 1.0e-3, with ΔL(0.07) < 0.
- Refuted: ΔL(0.07) and ΔL(0.19) of the same sign, each beyond 2σ_diff, and within 2σ_diff of each other (damping
  acts the same at every lr: a curvature effect, not an lr correction).
- Inconclusive: every |ΔL| < 2σ_diff. No derived effect size exists, so this outcome is possible.

Status: cancelled at step ~2500 (job 7603010), superseded by the dense head-to-head `results/dense_h2h/` (θ×¼, ×4 arms around θ = 0.45·tr(T̂)/d). No verdict.
