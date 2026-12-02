# θ model: pre-registered held-out checks

The θ model (noise loss with the cross-fit power-law bulk, resolved top-20 nodes, head signal) is frozen at one commit
before any check below is scored. All checks are scored together in one pass. A fail is recorded as "model not
predictive"; no check is re-run after a model change, and no training run is created to serve as a check.

## Frozen inputs

- Model code: `results/theta_ladder_xf/` and `results/bulk_spread/` at the commit recorded in the scoring log.
- Bulk shape: power law fitted to cross-fit (τ, μ₂, μ₃) on each run's own checkpoint; no refit to any outcome below.
- Signal: head term with cross-fit b, m from `results/head_xf/`.

## Held-out targets (all on disk; none was used to build or fit the model)

The outcomes were seen in this project but were not inputs to the model; this is stated, not hidden.

| check | prediction | measured | source |
|---|---|---|---|
| H1: ℓ=1 arm, δ = 1e-4 added vs not | ΔL(t) at 2000, 4500, 7000, 9000 | trails 1–2e-3 until ~7000, +9e-5 at 9000 | `results/polon_ablate/run2.out`, `results/long_pair/lin_cand_l1_lr0.12.out` |
| H2: ℓ=1 vs polon | ΔL at 9000 | +8.9e-4 (0.34478 vs 0.34389) | same, `results/polon_ablate/run0.out` |
| H3: candidate vs polon | sign of ΔL at 9000 | candidate behind by +0.9 to +1.4e-3 | `results/long_pair/`, `results/polon_seed1/` |

## Pass rule

Each check passes if every predicted value lies within max(7e-4, 0.3·|prediction|) of the measured value and the sign
at step 9000 matches (H3: sign only). The model is validated only if all three pass. Then the θ training run gets its
own frozen prediction of L_θ(t) − L_polon(t) at 2000, 4500, 7000, 9000 under the same rule.

## Addendum before scoring

Recorded before any check was scored (`results/theta_holdout/scoring.log`, model files frozen by sha256 there).
- H2 is computed as the ℓ=1 arm's model loss at its own s4500 state minus polon's at the matched polon_seed1 s4500
  state, at t = 9000, unpaired.
- H3 is NOT computable as registered: its signal term needs polon's rule at the candidate state, and the available
  stand-in (polon4) differs from polon's own rule by more than the term itself (`results/matched_states/README.md`).
  H3 is reported for information only and does not enter the verdict. The verdict needs H1 and H2.
- The polon reference state is the matched lr-0.12/Nesterov polon_seed1 s4500, not the lr-0.19 state.
- The spectrum is held at s4500 for all predicted steps.
