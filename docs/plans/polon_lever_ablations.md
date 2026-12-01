# Polon lever ablations: predictions recorded before the runs

Recorded 2026-11-30, before any of the runs below reached step 9000.

## Runs

All runs: Llama-3.2-1B, OpenMathInstruct-2, r256, B16, 9000 steps, linear decay from step 0, seed 0. Each copies its
reference's resolved command and changes one flag.

- Reference polon: `logs/mfro_lowrank_lin0_onesided_k256_llama32_openmath_r256_b16/run_info/logs/log_0.out`, final
  eval 0.34405, commit 542474e9.
- Reference ℓ=1 arm: `results/long_pair/lin_cand_l1_lr0.12.out`, final eval 0.34478.
- Same-seed reruns of the long-pair arms differ by $3\times10^{-5}$ (candidate) and $1.2\times10^{-4}$ ($\ell=1$) at
  step 9000; no multi-seed spread exists at this cell.

## Basis for the predictions

The scorer (`lora_playground/metric_score.py`, polon-lever variants in `results/polon_levers/`, first 2–3 samples per
state) gives, relative to the ℓ=1 metric at steps 2000 and 4500: $\delta=10^{-4}$ raises the noise curvature cost
$N$ by 12–15% and one-step progress $\pi$ by 6%; a U,K basis 250 steps stale raises $N$ by 11% and $\pi$ by 5%.

Per-step terms do not integrate to the final gap (`docs/notes/gap_model.md`). The only bridge is the ℓ=1-vs-candidate
pair: ℓ=1 pays 1.16–1.24× the noise cost and 0.41–0.92× the window progress, and finishes $6.8\times10^{-4}$ ahead. The
predictions assume, by analogy and not derivation, that a lever raising both $N$ and $\pi$ acts like that move.

## Predictions

Each row gives the run, the predicted final eval loss at step 9000 (lower is better), and the credence in the
predicted direction.

| run | change | prediction | credence |
|---|---|---|---|
| 0 | polon at HEAD | 0.34405 within $1.2\times10^{-4}$ | high, unless code drift since 542474e9 changed polon |
| 1 | polon, `--precond_delta 1e-8` | worse than run 0 by a few $\times10^{-4}$ | ~55% |
| 2 | ℓ=1 arm, `--precond_delta 1e-4` | better than 0.34478 by a few $\times10^{-4}$ | ~55% |
| 3 | polon, sketch refresh every 25 steps | worse than run 0 | ~50% |

## Reading the outcome

- Runs 1–3 all as predicted: "raising both noise cost and progress pays at the end" holds as a directional rule.
- Runs 1–3 mixed: per-step terms carry no directional information about final loss; levers are ranked by training
  only.
- Run 0 misses 0.34405 by more than the same-seed spread: code drift contributes to polon's edge, and runs 1 and 3 are
  compared against run 0, not the reference log.

## Outcomes (step 9000, one seed)

Each row gives the run, its final eval loss, the difference from its reference (positive = worse), and whether the
recorded prediction held. Reference for runs 1 and 3 is run 0; for run 2, the ℓ=1 arm (0.34478). The only measured
spread is the same-seed rerun spread of about 1.2e-4 at step 9000 (ℓ=1 arm).

| run | final eval | vs reference | prediction | held? |
|---|---|---|---|---|
| 0 polon at HEAD | 0.34389 | −1.6e-4 vs 0.34405 | 0.34405 within 1.2e-4 | marginal (1.3× the spread) |
| 1 polon, δ = 1e-8 | 0.34492 | +1.03e-3 | worse by a few e-4 | yes, larger than predicted |
| 2 ℓ=1, δ = 1e-4 | 0.34487 | +9e-5 | better by a few e-4 | no: within the spread |
| 3 polon, refresh every 25 | 0.34453 | +6.4e-4 | worse | yes |

Run 1 (δ = 1e-8) LEADS run 0 by 1–2.8e-3 eval loss from step 250 to ~5750, crosses near step 6000 and ends 1.03e-3
behind. Run 2 (δ = 1e-4 added to ℓ=1) trails its reference by 1–2e-3 until ~step 7000 and ends 9e-5 behind. In both arms
δ = 1e-4 costs loss mid-run and pays only in the low-lr tail (`results/delta_checks/gap_traj.txt`). Seed spread at this
cell is unmeasured; the only spread on disk is same-seed GPU nondeterminism (3e-5 to 1.2e-4). Logs:
`results/polon_ablate/run{0..3}.out`.
