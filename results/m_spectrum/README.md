# Cross-fit spectrum of M and the noise loss tr f(M) at polon s4500

This directory measures the whole-network preconditioned curvature M = Y^1/2 G Y^1/2 and the noise loss of
`docs/notes/theta_derivation.md` Prop. 1. The state is the polon checkpoint
`ema_polon_lin0_k256_llama32_openmath_r256_b16/task_2/ckpt_step4500` (lr 0.19, linear schedule, `--no-cw_nesterov`).

## What is measured

| symbol | meaning |
|---|---|
| Y | precond_sharpness's mean map P_eff = s Kᵀ Wop K at the captured step-4501 state, with ν = 0.0526 and b_seq = 61.6 |
| K | the d-side metric: `polon` (the optimizer's own D^-1/2 and rank-k X), `polon_d8` (the same X, D^-1/2 = rdinv(q, 1e-8)) or `I` (K = I) |
| s | polon: fitted to the realized step; counterfactual metrics: merged-Frobenius rule at each pair's own effective lr (lr_pair / lr_now = 1.0000 ± 2e-4) |
| G | exact token-mean Gauss-Newton on held-out contexts; A = [0, k), B = [k, 2k) |
| λ, z | λ is a per-step eigenvalue; z = 2μS = λ · zfac, with zfac = 2Σ_t η(t)/η_now = 18002 |
| L_noise | (c₁/S²)/(8 N_tok) Σ_nodes D·w·z²φ(z), with c₁/S² = 1.48e-4 and N_tok = 23456 |

Mean-map noise uses documents [256, 384), disjoint from every GN set.

The cross-fit rule works as follows. Lanczos on M_A starts from a Rademacher vector and stores its basis Q. The rule is
T_B = Qᵀ M_B Q: its nodes are eig(T_B) and its weights are the squared first components. f is applied exactly at the
nodes. The same probe seed and the same contexts are used for every metric, so differences between metrics are paired.

## Key numbers (k = 64, 20 Lanczos steps, seeds 1000-1004; `slq_trf.py 64`, `slq_rescale.py 64`)

Per-metric L_noise (± is SE over probes) and the trace tr M_B:

| metric | L_noise | tr M_B |
|---|---|---|
| polon | 6.29e-2 ± 5.0e-4 | 8.68e3 |
| polon_d8 | 5.66e-2 ± 5.5e-4 | 8.10e3 |
| I | 1.552e-1 ± 9.3e-4 | 1.75e4 |

Paired differences (± is SE of the per-seed differences):

| difference | as run | relative to polon | seed 1000, 20 steps | seed 1000, 40 steps |
|---|---|---|---|---|
| polon_d8 − polon | −6.29e-3 ± 1.6e-4 | −10.0% | −6.85e-3 | −6.79e-3 |
| I − polon | +9.23e-2 ± 1.0e-3 | +147% | +9.30e-2 | +9.22e-2 |

S/ν rescale on the saved rules (spectrum held fixed, z → c·z):

| case | c | ΔL(d8 − polon) | ΔL(I − polon) |
|---|---|---|---|
| as run | 1 | −6.29e-3 (−10.0%) | +9.23e-2 (+147%) |
| lr 0.12, ν 0.0526 | 0.632 | −3.26e-3 (−10.9%) | +5.39e-2 (+180%) |
| lr 0.12, ν 0.0706 | 0.545 | −2.58e-3 (−11.1%) | +4.41e-2 (+190%) |

The ν factor (0.0526/0.0706)^1/2 assumes the mean map's degree −1/2 homogeneity in the noise. That holds only when
the noise dominates. A mean-map rebuild at ν = 0.0706 was not run.

## polon at k = 32, 64 and 128 (20 Lanczos steps)

| k | probes | L_noise | tr M_B | L / tr M_B | in-sample top z | largest cross-fit z in the top 10 |
|---|---|---|---|---|---|---|
| 32 | 3 | 5.28e-2 ± 6.8e-4 | 7.72e3 | 6.8e-6 | 5.2e5 | 192 |
| 64 | 5 | 6.29e-2 ± 5.0e-4 | 8.68e3 | 7.2e-6 | 5.0e5 | 720 |
| 128 | 1 | 5.66e-2 | 8.17e3 | 6.9e-6 | 2.5e5 | 902 |

- L_noise follows the B set's trace. L / tr M_B agrees across k within about 6%.
- The in-sample tops are artifacts: 70–15,000× above their cross-fit Rayleigh quotients.
- The in-sample rule gives L_noise 4–9× lower than cross-fit, because the in-sample spikes saturate f.
- About 3% of tr M sits at z > 1.

## Cross-check moments (`mom64_*.json`, 10 probes per metric, stopped early)

These use four disjoint 64-context GN sets, so each moment is unbiased for the population. m_j estimates tr M^j:

| metric | m1 = tr M | m2 = tr M² | in-sample tr M_A² / m2 |
|---|---|---|---|
| polon | 7.92e3 | 57 | about 150× |
| polon_d8 | 7.35e3 | 47 | about 150× |
| I | 1.60e4 | 1.6e3 | about 29× |

Higher moments were dropped as too noisy.

## Files

- `mspec_wrap.py`: the train_lora.py hook. Lanczos mode is the default; `MS_MODE=moments` gives the moments.
- `run_unit.sh <tag> <gpu> <k> <metric> <probes>`: the launcher, with environment variables MS_SEED, MS_ITERS and MS_MODE.
- `launch_*.sh`: the fan-out scripts.
- `k{K}_{metric}[_s{seed}].json`: per-probe tridiagonal, T_B, Ritz values (in-sample and cross-fit) and Hutchinson traces.
  `k32_polon.json` and `k64_polon.json` hold seed 1000 at 40 steps. `k64_polon_p1.json` holds seed 1001.
  `k32_polon_p12.json` holds seeds 1001 and 1002.
- `slq_trf.py <k>` writes `slq_trf_k{K}.json` with the per-metric and paired L_noise and the 20-vs-40 check.
- `slq_rescale.py <k>` writes `slq_rescale_k64.json` with the S/ν rescale.
- `moments_trf.py` is superseded. Its LP bounds are not part of the result.
- `logs/`: stdout and stderr for each unit. The `MS [` lines carry the timing, checks and TOP10 tables.

## Checks the hook logs

- The captured D^-1/2 equals rdinv(q, 1e-4) exactly.
- The fitted polon s_pair agrees between A and B to within 4e-5.
- T_B asymmetry is ≤ 3e-3.
- One 32-context product takes 19 s on an RTX PRO 6000 Blackwell.

## `# SPLIT:` convention

Every script carries a `# SPLIT:` line naming the selection sample and the disjoint evaluation sample:
- Lanczos and Ritz selection use GN contexts A = [0, k).
- Rayleigh quotients and the T_B rule use B = [k, 2k).
- The moments use A, B, C and D at 64 contexts each.
- Mean-map noise uses [256, 384).
- Analysis scripts that only read cross-fit outputs state `# SPLIT: n/a <reason>`.
