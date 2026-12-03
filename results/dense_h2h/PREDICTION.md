# dense_h2h: frozen prediction

Written before any production cell ran. Do not edit after submission.

## Setting

Llama-3.2-1B, OpenMath packed_v1.1, LoRA r256 all-linear, B128 (bs 4 × accum 32), WSD50 (`hold_power`, hold 0.5,
decay power 1), 1125 steps, seed 0, from scratch. Each arm is polon's command plus `--lowrank_dense_ref
--lowrank_dense_damping_ref mean --lowrank_dense_damping c --lowrank_dense_power p`
(`results/dense_h2h/run_cell.sh`).

Applied d-side metric per side, with Td the dense fp32 EMA of the sketch's rows, τ = max diag Td, refreshed every
200 steps:

- θ = c · tr(Td) / d, δ_eff = θ / τ (one value per side per refresh, used in C and in D_t);
- C = D_r^-1/2 (Td/τ + δ_eff I) D_r^-1/2, D_r = diag(Td)/τ + δ_eff; D_t = q/max q + δ_eff (live diagonal);
- step S = D_t^-1/2 C^-p/2, so S Sᵀ = D_t^-1/2 C^-p D_t^-1/2.

Polon partner per lr (same command without the dense flags, from scratch, commit c0dab2b9, logs
`logs/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/run_info/logs/log_{0,1,2}.out`):

| lr | polon final eval loss |
|---|---|
| 0.14 | 0.34691 |
| 0.20 | 0.34578 (best) |
| 0.28 | 0.34743 |

Tolerance ε = 1.8e-4 = 2 × the same-seed spread (as briefed; the four same-seed 526db29c step-562 branch reruns
of polon at lr 0.2 span 0.34574–0.34585, range 1.1e-4).

## Arms

| arm | c | p | lr |
|---|---|---|---|
| A | 0.45 | 1 | 0.14, 0.20, 0.28 |
| B | 0.1125 (θ × 1/4) | 1 | 0.20 |
| C | 1.8 (θ × 4) | 1 | 0.20 |
| D | 0.45 | 0.5 | 0.14, 0.20, 0.28 |

## Predictions

1. A at its best lr is within ε of polon at polon's best lr (0.34578), or better: A_best ≤ 0.34596.
2. B and C (lr 0.20) are each within 1e-3 of A at lr 0.20.
3. D is worse than A: D_best > A_best.

## Kill condition

A_best > 0.34578 + 1e-3 = 0.34678 (A worse than polon by more than 1e-3).
