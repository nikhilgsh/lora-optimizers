# polon δ ablation: gap trajectory and noise check (partial)

Cell: Llama-3.2-1B, OpenMathInstruct-2, r256, B16, 9000 steps, linear decay, seed 0. CPU reads of logs only.

## 1. Gap trajectory (done)

Script `gap_traj.py`, output `gap_traj.txt`. The only config difference in each pair is the named flag; `resume_from`
also differs. Δ = alt − ref, positive = alt worse. Δtrain = mean of the paired train-loss difference over a step window.

| pair | Δeval at 1000 / 3500 / 6000 / 9000 | Δtrain over (0,2k] / (2k,4.5k] / (4.5k,7k] / (7k,9k] |
|---|---|---|
| run1 δ=1e-8 − run0 polon | −1.2e-3 / −2.8e-3 / +1e-4 / +1.03e-3 | −1.70e-3 / −1.79e-3 / −0.63e-3 / +0.32e-3 |
| run2 ℓ=1 δ=1e-4 − ℓ=1 ref | +2.0e-3 / +1.6e-3 / +1.0e-3 / +0.9e-4 | +1.60e-3 / +1.59e-3 / +0.63e-3 / −0.16e-3 |
| run3 refresh 25 − run0 | −1.4e-3 / −0.6e-4 / +0.9e-3 / +6.4e-4 | −3.9e-3 / +0.31e-3 / +0.47e-3 / +0.37e-3 |

- Removing δ (run1) is **ahead** by 1–2.8e-3 for steps 250–5750. The sign flips near step 6000, and the +1.03e-3
  deficit opens only in the last ~3000 steps of the decay.
- Adding δ to ℓ=1 (run2) is the mirror image: it trails by 1–2e-3 until step ~7000 and recovers to +9e-5 at the end.
- So δ = 1e-4 costs loss for most of the run and pays only in the low-lr tail, consistently in both arms.
- `docs/plans/polon_lever_ablations.md` says "runs 1 and 2 both trail their reference mid-run and recover late".
  For run1 this is wrong: run1 *leads* mid-run and falls behind late.
- Paired train-loss window means have sem ≈ 4e-5, so each window's sign is resolved within this pair. That sem
  measures batch-to-batch noise along one shared data order, not seed noise.

## 2. Seed spread (NOT done)

- The `rebuttal-lin0-seeds` worktree's HEAD (ff5892e3) adds params for lin0 AdamW lr 3e-4 seeds 1 and 2. The seed-0 run
  is group `rebuttal_lin0_adamw_llama32_openmath_r256` task_1. I did not check whether seeds 1 and 2 ran.
- `seed_and_delta_pairs.py` is unfinished. `load_records` returns `RunRecord` and `MergedRunLineage` objects, and
  linear runs show `lr_scheduler_type=None` in the effective config. The script must read the raw config through each
  lineage's segments; it currently fails with an AttributeError.
- Only noise figure available: same-seed reruns differ by 3e-5 (candidate) and 1.2e-4 (ℓ=1) at step 9000
  (plans doc). That is GPU nondeterminism, not seed σ.
- Missing: σ from `paper/paper_plots.ipynb` SIGMA. That σ is for AdamW; a polon-cell σ does not exist.

## 3. Other δ pairs (NOT done)

The same unfinished script was meant to find these. The only δ pairs known are run1 and run2 above. Their effects
have the same sign: δ = 1e-4 is better than 1e-8 at step 9000 by 1.03e-3 (polon) and 0.9e-4 (ℓ=1).
