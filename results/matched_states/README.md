# θ ladder and cand swap on matched states (model: noise + head signal), one probe

This directory evaluates the θ model at the matched rerun state `polon_seed1/polon/ckpt_step4500` (lr 0.12, Nesterov,
ν = 0.0706, seed 0) and at the cand state `sharpen_decay/lin_cand_lr0.12/keep/ckpt_step4500`. Every number below comes
from one Rademacher probe (seed 1000), which every metric at a state shares. Probe-to-probe spread from
`results/m_spectrum/` is ≤ 6e-4 on L and about 2e-4 on paired differences, so seeds 1001 and 1002 were dropped.

## Quantities

| symbol | meaning |
|---|---|
| θ/θ_polon | d-side damping of rung `th<θ>`: D^-1/2 = rdinv(q, θ) with polon's rank-k X (U, K) held fixed; θ_polon = δ = 1e-4 |
| ΔL_noise | final-loss (T = 9000) noise term minus the reference metric's, from the cross-fit SLQ rule (k = 64, 20 Lanczos steps) and the exact EMA-Nesterov recursion over the linear schedule, spectrum held at the state |
| lo / hi | the part of ΔL_noise from rule nodes with z = zfac·λ < 1 (the lumped bulk node, weight 1.000 of D in every rule) / from resolved nodes z ≥ 1 |
| ΔL_sig | head-signal term: the remaining head reservoir at T (`results/delta_traj/traj.py` signal model, per-module b and m from `results/head_xf/`, the state's own y[R] and τ from `fx_s4500_polon.pt`), with m pooled / m median |
| total | ΔL_noise + ΔL_sig (m pooled) |

## θ ladder at polon s4500 (reference: polon, θ/θ_polon = 1)

| θ/θ_polon | ΔL_noise | lo | hi | ΔL_sig (pooled / median) | total |
|---|---|---|---|---|---|
| 1e-4 | −3.59e-3 | −3.61e-3 | +2.3e-5 | +1.42e-3 / +1.57e-3 | −2.17e-3 |
| 1e-2 | −2.92e-3 | −2.86e-3 | −6.1e-5 | +2.8e-4 / +2.9e-4 | −2.64e-3 |
| 1 | 0 (L_noise = 3.62e-2) | 0 | 0 | 0 | 0 |
| 1e2 | +1.31e-2 | +1.31e-2 | +5.6e-5 | −1.42e-3 / −1.45e-3 | +1.17e-2 |
| 1e4 | +2.87e-2 | +2.87e-2 | +4.4e-5 | −2.04e-3 / −2.07e-3 | +2.67e-2 |

- The model's argmin is θ/θ_polon = 1e-2, with a predicted gain of 2.6e-3 over polon (about 4× the same-seed spread of
  ~7e-4 at step 9000). The minimum is shallow between 1e-4 and 1e-2 and is not bracketed between rungs.
- Every rung's ΔL_noise sits in the lumped z < 1 node; the resolved nodes contribute |ΔL| ≤ 6e-5. The lumped node is
  the frozen-bulk artifact of `results/late_deficit/lump.log`: one node at mean z 0.56–0.86 that the model treats as
  never annealing. The ladder's noise side is therefore not a resolved prediction. Without the lumped node, the model's
  difference between rungs is the signal term alone, and that term favours larger θ (+1.4e-3 at 1e-4, −2.0e-3 at 1e4).
- The head signal inputs (b, m) are per-module values measured at the mismatched lr-0.19 polon state; the y and τ are
  this state's.

## cand vs polon at the cand state (reference: polon's rule at that state)

cand's metric is its oi-tracker state (oiU, oiK, oil), which a polon checkpoint does not hold, so the swap runs only at
the cand state. `polonrule` = rdinv(q, 1e-4) with the Nyström sketch's (U, K), captured with the tracker switched off
(max |U_sketch − U_tracked| = 0.27 on side A).

| metric | L_noise | ΔL_noise | lo | hi | ΔL_sig (pooled / median) | total |
|---|---|---|---|---|---|---|
| polonrule | 5.44e-2 | 0 | 0 | 0 | 0 | 0 |
| cand (own) | 3.25e-2 | −2.19e-2 | −2.17e-2 | −1.7e-4 | +1.86e-3 / +2.27e-3 | −2.00e-2 |

- Measured: cand finishes at 0.34546 (`results/long_pair/lin_cand_lr0.12.out`), polon at 0.34456 (rerun,
  `results/polon_seed1/ref.out`) and 0.34405 (original). cand is therefore behind by +0.9e-3 to +1.4e-3. The model gives
  −2.0e-2: the wrong sign and about 20× too large, again carried by the lumped node.
- The signal column uses the fx rule `polon4` as polon's proxy (the cand fx file has no sketch rule). At the matched
  polon state, polon4 leaves 5.3e-3 more head reservoir than polon's own rule (2.42e-3 vs 7.77e-3, m pooled), so
  the proxy's error is larger than the signal term itself and the cand ΔL_sig is not reliable.

## Held and dropped units

- The step-7000 SLQ units (5 rungs × 3 seeds) were held, pending a resolved bulk from `results/bulk_spread/`. Their
  `claims/slq_polon_7000_*` dirs carry `HELD_for_bulk_spread`; delete those dirs and run `queue.sh <gpu>` to release
  them. `fx_s7000_polon.pt` (spectra and y for all rungs plus polon4) is already extracted.
- Seeds 1001 and 1002 were dropped (`DROPPED_seeds_not_needed` claims). One finished seed-1001 file sits in `extra_seeds/`.
- `eff_gain_{polon,d8}_s2000.json` come from an abandoned side task (`eff_gain_hook.py`, `run_gain.sh`); it moved to
  another agent.

## Files

- `mspec_ladder.py`: `results/m_spectrum/mspec_wrap.py` with metrics `th<θ>`, `own` and `polonrule`; the run's own
  ν is asserted (MS_NU_EXPECT).
- `run_slq.sh <gpu> <arm> <step> <metric> <seed>`: one SLQ unit.
- `extract_ladder.py`, `run_fx.sh`: the fx spectra, with the ladder rules added to `results/polon_spectra/extract_polon.py`.
- `queue.sh`, `tasks.txt`, `claims/`: the per-GPU task queue.
- `ladder.py`: writes `ladder.json` (all tables above, including the lo/hi split); run as `OMP_NUM_THREADS=4 python ladder.py`.
- `logs/`: the per-unit `.out`/`.err` files and `fx_s*_polon.log`.
- Hardware: RTX PRO 6000 Blackwell, Slurm job 7589560. Product time 38 s, 26.5 min per probe, peak 52 GB.
