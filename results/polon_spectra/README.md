# polon per-side spectra (fx format)

`fx_s{4000,4500}_polon.pt` hold polon's per-side raw-T statistics in the format of the cand arm's
`fx_s*_cand.pt` (worktree `agent-aa1141f5a2cd097b3`, `results/metric_score_full/`). The θ model's δ-ablation
sign check can then run on polon's own spectra.

## Contents (same keys as `fx_s4500_cand.pt`)

- `side_stats["raw"][(pair, side)]`: τ_j (all d − 1 eigendirections of the raw side second moment T from the 48
  B16 noise gradients), n_j, s2_j, `n_bulk`, `s2_bulk`, `wD`, `d`, `trace`, `diag_max`, `n_samples` = 48, `s_p`, `r`,
  `c_eff`, `z_R1`, `polon4_stats`, and `y[R]` (rule R's applied-metric gain along each u_j, plus the bulk).
- `cbar_all[(R, "linR")]`, `prog_raw`, `prog_u`, `samples`; `nl[R]["P"]` for R in polon, polon_d8, I.
- `meta`: the same fields as cand's, plus `meta["polon"]` with the provenance and caveat below.

## Rules

| R | metric |
|---|---|
| `polon` (also stored as `cand`) | polon's applied d-side metric from its own state: Dinv = `_rdinv(q)` at δ = 1e-4, U = dequantized `lrUq`/`lrUs`, λ = `lrK` (level 1) |
| `polon_d8` | the same U and K with Dinv at δ = 1e-8 (the δ-removal counterfactual) |
| `I` | identity d-side metric |
| `polon4` | polon-like rule rebuilt from the noise batches' T at δ = 1e-4 (the cand file's rule of that name) |
| `R1p` | the derived-θ damped PPCA (its `rule_info` carries `theta_raw`) |

`y["cand"]` equals `y["polon"]`: the pipeline always builds a base rule named `cand`, and here it is polon's own
metric. For `results/link_L2/extract.py`, the arm name parsed from `s4500_polon` is `polon`, and both
`y["polon"]` and `cbar_all[("polon", "linR")]` exist.

## Caveat: run settings

The only polon run with mid-training checkpoints is `ema_polon_lin0_k256_llama32_openmath_r256_b16/task_2`.
It used lr 1.9e-1 and `--no-cw_nesterov`, so ν = (1 − β₁)²/(1 − β₁²) = 0.0526 and the edge sits at 2/ν = 38.
The cand arm used lr 0.12 with Nesterov, ν = 0.0706.

- τ, n, s2, y and c̄ do not depend on ν.
- The R1p θ, `z_R1` and the nl π/N use the pipeline's Nesterov ν (0.0706) and its window filter, not this run's.
  `meta["nu"]` is the pipeline value. `meta["polon"]["nu_run"]` is the run's value.

No polon checkpoint at lr 0.12 with Nesterov exists under `/mnt/ceph/users/nghosh/lora_ckpt` (maxdepth 3) beyond the
step-50 smokes in `polon_ablate/smoke_run{0,3}`.

## Provenance

- Code: the worktree's `scripts/diag/score_metric.py full` at commit `a67471bd` plus its uncommitted diff, saved
  here as `worktree_score_metric.diff`. It is driven by `extract_polon.py`, which adds the three polon adapters
  described in its docstring. `run_unit.sh` is the launcher.
- Args: as the cand fx units, with `--n_noise 48 --n_samples 2 --n_batches 5 --nl_samples 10`.
  The 48 noise batches are used twice: pass 0 for the side moments and pass 1 for the scorer.
- `LORA_SHARP_BSEQ=61.6` (3.85 docs × 16 slots) is set and recorded. The fx pipeline does not read it: the noise
  unit is the B16 gradient of seed-3 batch b, the same as cand.
- Schedule: polon's `linear` schedule is mapped to hold_power with hold_frac 0 and decay_power 1. An assert checks
  η = 1 − t/9000 at the checkpoint step.
- Dequantization check: max |UᵀU − I| = 9.3e-4 on side (0, A).
- Hardware: RTX PRO 6000 Blackwell, Slurm job 7584433.
