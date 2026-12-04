# Handoff: structured estimator of the dense d-side target

Settled results: `docs/notes/theta_handoff.md`, section "Dense target and structured estimators". Below: live state,
approvals and what decides the next step; edit an item the turn it lands.

## Goal

The goal, as the user framed it:
1. Find the target d-side metric, (T + θI)⁻¹ with θ = c·tr T/d.
2. Convert that dense target into a structured estimator: a rank-k head plus a diagonal, O(dk + d). Polon is one
   candidate.

The user wants a principled recipe for step 2, not a ranking of ad hoc estimators. For θ, an approximate rule of
thumb is enough. Never sweep polon's δ, and never argue backward from polon winning.

## Where it stands

- **Dense target:** c ≈ 0.1 is best and loss is flat for c in 0.03–0.11. Treat c as a hyperparameter.
- **Offline selection does not work yet.** No static score built from T at step 562 orders the trained arms. Every
  such score ranks polon behind dense c = 1.8. These scores use a fresh T, while training applies a metric up to 200
  steps old (`lowrank_refresh_every`). Dense and polon refresh on the same schedule, `_due` at `optim.py:11974`.
- **Best structured estimator offline:** factor analysis with the tail Ψ floored at θ (FA + θ). Most of its gain over
  polon comes from θ. The two damping rules tried for a structured estimator, frequent-directions add-back and the
  FOAM threshold, are both killed.
- **Built:** `--lowrank_fa_tail` (FA tail plus a rank-k head, one alternation per refresh), merged at c527b3a4. Design
  is in `results/polon_fa_tail/DESIGN.md`. A diagonal double-count bug is fixed and its regression test is in
  `tests/test_polon_fa_tail.py`.
  - Known gap: the θ guard keeps each head direction ≥ θ, but the whole metric's smallest eigenvalue can be about
    0.89·θ.

## In flight

| item | where to read it | decides |
|---|---|---|
| FA-tail smoke at production batch (B128, refresh every 20, 80 steps, FA tail only) | `results/polon_fa_tail/` (smoke output and floor table), allocation `fa_b128` | Pass: the median unfloored tail (x + θ − h)/θ stays ≥ ~0 and the floored fraction stops growing over refreshes 3→4. Pass means the training run below is submitted. |
| Training launcher (staged, not submitted) | `results/polon_fa_tail/` (sbatch, `run_cell.sh`, `PREDICTION.md`) | — |
| Stale-metric calibration gate: metrics from step 281 scored against step 562, plus a SOAP-style arm (stale eigenbasis, live eigenvalues) | `results/estimator_fa/PREDICTION.md` (section "stale-metric gate"), `score_stale.py`, data in `/mnt/ceph/users/nghosh/estimator_fa_T/`; CPU allocation `efa_cpu2` | If stale metrics order the arms, offline scores can screen estimators. If not, only training ranks them. |
| γ run: dense with θ = tr T/n_eff, which grows with d | `logs/dense_h2h_bracket_llama32_openmath_r256_b128/run_info/logs/log_4.out`; prediction in `results/dense_h2h/PREDICTION_gamma.md` | Within 3e-4 of 0.34310: d-scaling does not matter. Below 0.34280: θ should grow with d. |

Check with `squeue -u $USER`. Each allocation is cancelled through `slurm_cancel_pending/<name>.txt` with
`job: <id>` lines.

## Approved by the user, not yet executed

The user approved submitting this 2-cell training run, on the condition that the B128 smoke above passes:

| setting | value |
|---|---|
| cell 1 | polon + FA tail + θ, c = 0.1 (mean reference) |
| cell 2 | polon + θ, c = 0.1 |
| shared | from scratch, B128 WSD50, 1125 steps, lr 0.2, seed 0, `--lowrank_refresh_every 200`, polon one-sided k256 |
| comparands | dense c = 0.1125: 0.34310; polon: 0.34578; same-seed spread 1.1e-4 |

Cell 2 separates the gain from θ from the gain from refitting the tail. If the smoke fails, do not submit. Debug the
floor first, and any new launcher needs fresh approval.

## Next decisions

1. When the training run finishes: if FA + θ approaches 0.34310, the recipe becomes "FA tail + θ at c ≈ 0.1". Record
   whether the gain comes from θ (cell 2 ≈ cell 1) or from the tail refit.
2. When the stale gate lands: if staleness explains the offline failure, also test a SOAP-style live spectrum in
   training. That is polon's existing `--lowrank_live_spectrum` (`train.py:1532`), which was off in every compared run.
3. When the γ run lands: fill in the d-scaling line in `theta_handoff.md`.

## Open, unexplained

- In the k × c sweep, the damping a structured estimator needs rises at intermediate k (FA at d = 2048: 0.12 at k = 64,
  0.27 at k = 512) and returns to c_t only near k = d. It rests on a 64-batch T and is uncalibrated.
- In the FOAM rule at d = 512, the bisection hits the high edge for k ≥ 128 but not for k = 64.
- The step error grows with d at fixed k = 256: median cosine to the dense step is about 0.74 at d = 8192.
