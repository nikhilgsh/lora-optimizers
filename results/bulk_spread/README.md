# How the bulk of M is spread at polon s4500, and the late δ deficit

This directory tests whether the bulk of the preconditioned curvature M (`results/m_spectrum`) anneals during the
linear-decay tail. If it does, the noise difference between δ = 1e-8 (`polon_d8`) and polon shrinks between 5000 and
9000 steps, as the measured late deficit requires. The state, metrics, mean map, GN contexts and z units are those of
`results/m_spectrum/README.md`: zfac = 18002, D = 1.80e8, and the as-run c = 1.

**Result.** The bulk is not lumped at z ≈ 0.8. Three cross-fit moments show that its trace sits at low z, while μ2 and
μ3 are carried by a thin high-z tail. A power-law bulk that matches all three moments has these properties:
- it matches both arms' tail drops to within about 75%;
- it gives a paired d8 − polon retained fraction of 0.66;
- it gives dD(5000) = −1.7e-3, inside the measured −1.0 to −2.0e-3.

A lump-plus-spikes bulk matches the same three moments, but it misses both arms' tail drops by about 6x. The moments
alone do not fix the shape; the tail drop is what excludes lump-plus-spikes.

## Definitions

| symbol | meaning |
|---|---|
| Q | 20-step Lanczos Krylov basis of M_A, A = GN contexts [0, 64), start seed 1000 (the span of A's top-20 Ritz vectors) |
| P | I − QQᵀ, the complement of Q |
| B, C, D | GN contexts [64,128), [128,192), [192,256); disjoint from A and from each other |
| τ | bulk trace tr(P M P) |
| μ2, μ3 | cross-fit bulk moments tr(P M_C P M_D P) and tr(P M_B P M_C P M_D P); unbiased given Q |
| r_eff | τ² / μ2, the participation ratio of the bulk |
| z2, z3 | zfac·μ2/τ and zfac·μ3/μ2: the second- and third-moment-weighted mean bulk z |
| e_z(t) | per-eigenvalue noise of the traj.py EMA-Nesterov recursion (β = 0.9, η_t = 1 − t/9000); L_n(t) = Σ count·e_z(t)/N_tok |
| retained | L_n(9000)/L_n(5000); for the pair, ΔL_n(9000)/ΔL_n(5000) with Δ = d8 − polon |
| D(t), dD(t) | tail drop L(t) − L(9000); dD = D_d8 − D_polon. Measured values come from `results/late_deficit/tail.log` |

## 1. Bulk trace and second moment (`b64_*.json`, `analyze.py`; 8 paired probes, seeds 3000–3007)

Probes are u = Pz. μ2 here uses sets B and C, so this table is a different estimate of μ2 from the one in section 2.

| metric | τ | μ2 (B,C) | r_eff/D | z2 |
|---|---|---|---|---|
| polon | 8.52e3 | 67.2 ± 5.6 | 6.0e-3 ± 0.5e-3 | 142 ± 12 |
| polon_d8 | 7.96e3 | 55.9 ± 4.7 | 6.3e-3 ± 0.5e-3 | 126 ± 10 |
| I | 1.69e4 | 1653 ± 81 | 9.6e-4 | 1761 ± 86 |

- The in-sample μ2 (B with itself) is 127x the cross-fit value.
- Paired d8/polon ratios: τ 0.934, μ2 0.831 ± 0.010.
- Log: `logs/analyze_n8.log`.

## 2. Third moment (`m3_*.json`, `m3fit.py`; 8 paired probes, seeds 5000–5007; sets B, C, D)

| metric | τ | μ2 | μ3 | z2 | z3 |
|---|---|---|---|---|---|
| polon | 8.09e3 | 57.3 ± 3.4 | 10.8 ± 1.4 | 128 ± 7 | 3385 ± 437 |
| polon_d8 | 7.56e3 | 47.1 ± 3.0 | 7.3 ± 0.8 | 112 ± 7 | 2795 ± 385 |

- Paired d8/polon ratios: τ 0.934, μ2 0.821 ± 0.018, μ3 0.678 ± 0.032.
- z3 ≈ 26 z2, so μ2 and μ3 sit on a thin high-z tail.

## 3. Bulk shapes that match (τ, μ2, μ3) exactly, and their annealing (`m3fit.py`, `logs/m3fit.log`)

- **lump + spikes**: D − r eigenvalues at z_lo and r eigenvalues at z_hi.
- **power law**: density n(λ) ∝ λ^−a on [z0, z1].

D_n + D_s(5000) is the model's tail drop: noise plus the head-reservoir signal of `results/late_deficit/tail.py`.

| arm | shape | parameters | retained | D_n + D_s(5000) | measured D(5000) |
|---|---|---|---|---|---|
| polon | lump + spikes | z_lo 0.78; r 1593 at z_hi 3405 | 0.94 | 4.8e-3 | 3.13e-2 / 3.05e-2 |
| polon | power law | a 2.33, z 0.21–8445 | 0.67 | 2.32e-2 | 3.13e-2 / 3.05e-2 |
| polon_d8 | lump + spikes | z_lo 0.72; r 1917 at z_hi 2812 | 0.94 | 4.5e-3 | 2.93e-2 / 2.94e-2 |
| polon_d8 | power law | a 2.33, z 0.19–6946 | 0.68 | 2.15e-2 | 2.93e-2 / 2.94e-2 |

Paired d8 − polon dD(t), including the signal term. The last row is the measured seed 0 / seed 1 value.

| shape | Δ retained | 2000 | 3500 | 5000 | 6000 | 7000 | 8000 |
|---|---|---|---|---|---|---|---|
| lump + spikes | 0.93 | +1.6e-3 | +0.2e-3 | −0.3e-3 | −0.3e-3 | −0.2e-3 | −0.1e-3 |
| power law | 0.66 | −2.2e-3 | −2.2e-3 | −1.7e-3 | −1.2e-3 | −0.7e-3 | −0.3e-3 |
| measured | | −3.2 / −1.4e-3 | −3.9 / −2.0e-3 | −2.0 / −1.0e-3 | −0.9 / −1.0e-3 | −0.9 / −0.9e-3 | −0.4 / −0.3e-3 |

## 4. Methods that failed to resolve the density

**Deflated Lanczos on P M_A P** (`d40_*.json`, `d40s1_*.json`, `conv_dens.py`; 40 steps; start seeds 4000 and 4001).
- At 20, 30 and 40 steps, the cross-fit rule (T_B = Vᵀ M_B V) still puts all 1.803e8 counts on one node at z ≈ 0.8.
- Its second moment is 3.0–3.3% of the measured μ2.
- Likely reason: the Krylov space follows A's in-sample spikes. In-sample Ritz values reach z ≈ 3e5, against a cross-fit z of about 100.
- Log: `logs/conv_k40.log`.

**Symmetrized cross-fit Lanczos on S = ½(PM_AP·PM_BP + PM_BP·PM_AP)** (`s30_*.json`, `conv_s.py`; stopped at step 10).
- Σn·node reproduces μ2 (66.4 against 67), but only because u0ᵀ S u0 is the cross-fit μ2 by construction.
- Σn·sqrt(node) is 7.1e5 against τ = 8.5e3, and 6.8e5 of the weight sits on negative nodes.
- S carries a zero-mean but large indefinite cross-noise part, so its eigenvalues are not λ².
- Log: `logs/conv_s.log`.

## Caveats

- The power law is one three-parameter family. Three moments plus two tail drops favour it over lump-plus-spikes, but a direct measurement of the density does not exist.
- The power law's top z (8445) is close to the recursion's stability range; the grid is capped at 1.6e4, and every e_z is asserted finite.
- The model's tail drop (2.2–2.3e-2) is 0.74x the measured total. The rest is unassigned: possibly signal beyond the head reservoir, but this is not measured.
- Moments use 8 probes. z3 carries a 13% SE, which propagates into the fitted exponent a.

## Files

- `bspread_wrap.py`: the train_lora.py hook, a copy of `m_spectrum/mspec_wrap.py`. Its modes are `MS_MODE=bulk`, `dlanczos` (with `MS_DUMP`), `slanczos` and `m3`.
- `run_unit.sh <tag> <gpu> <k> <metric> <probes>`: the per-unit launcher. `launch*.sh` are the fan-outs.
- `analyze.py`: section 1 and the two-moment gamma / two-point shapes. Run it with `BS_NMAX=8` for the final table.
- `m3fit.py`: sections 2 and 3.
- `conv_dens.py`, `analyze_dens.py`, `conv_s.py`: section 4.
- `b64_polon.json` holds 11 probes; the reported table uses the 8 paired with d8 and I.

## `# SPLIT:` convention

- Q is selected on A.
- Every reported moment uses sets disjoint from A: B, C, and B, C, D.
- The deflated-Lanczos rule selects on A and is evaluated on B.
- The mean-map noise documents are [256, 384).
