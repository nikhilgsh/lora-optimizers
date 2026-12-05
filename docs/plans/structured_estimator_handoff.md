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
  such score ranks polon behind dense c = 1.8. Staleness is not the cause: metrics built at step 281 and scored
  against step 562 give the same Kendall τ (0.6 KLf, 0.8 KLr) as fresh ones, with or without live eigenvalues, and
  polon stays worst of 5 arms (`results/estimator_fa/PREDICTION.md`, "Outcome: stale-metric gate"; attention sides
  d ≤ 2048 only, MLP d = 8192 not run). Only training ranks estimators.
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
| Compact-state FA defect: the bf16 sketch store disagrees with q by 10–30% at top-x coordinates from refresh 1 on GPU (B128 smoke fails, fp32 passes) | `results/polon_fa_tail/lowbit/` (CPU emulation; real-row winner: fp32 until refresh 1, then resid8) | Whether the probe regeneration or int8 U in compact state, not bf16 rounding, causes the refresh-1 mismatch |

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

1. Refresh-200 FA cells landed (fp32 state, c = 0.1, lr 0.2, B128, 1125 steps, code 0fe82525; final eval):
   FA + θ 0.34651, polon + θ 0.34575; comparands dense c = 0.1125 0.34310, polon θ = 0 compact 0.34578;
   same-seed spread 1.1e-4. FA + θ is 7.6e-4 behind polon + θ, and θ gives polon nothing at refresh 200. Both trail
   dense by 2.7–3.4e-3. Confounded by the refresh-200 schedule (FA head absent for steps 1–200 and guard-dominated
   for 201–400, per the final audit); the refresh-20 cells decide whether the FA tail itself loses.
   Refresh-20 cells landed (same configs, only `--lowrank_refresh_every 20`; final eval): dense c = 0.1125 0.34295,
   polon + θ 0.34547, FA + θ 0.34580. Refresh 20 vs 200: dense −1.5e-4, polon + θ −2.8e-4, FA + θ −7.1e-4.
   At refresh 20, FA + θ trails polon + θ by 3.3e-4 (it led by 1.2e-3 at step 750). Both still trail dense by
   2.5–2.9e-3, so neither the tail model nor staleness accounts for the structured-vs-dense gap.
   cand + θ landed (fp32 U, live θ, c = 0.1, head tracked every step, refresh 200, rtxblackwell, code 3e42ef2c):
   final 0.34504, the best structured estimator so far: −4.3e-4 vs polon + θ refresh 20, −7.6e-4 vs FA + θ
   refresh 20, +1.9e-3 vs dense. Its offline step error against dense was 1.1–2.4× FA + θ's, so offline step error
   again failed to order trained arms.
   cand + θ bracket (same code 3e42ef2c, B128, 1125 steps, final eval): at lr 0.2, c = 0 0.34563, c = 0.03 0.34499,
   c = 0.1 0.34504, c = 0.3 0.34546; at c = 0.1, lr 0.14 0.34552, lr 0.28 0.34677. Both optima interior: lr 0.2,
   c flat over 0.03–0.1 (as dense); θ is worth ~6e-4 over c = 0. Bracketed vs polon (0.34578): −7.9e-4.
   int8 tracked U (`--lowrank_track_u_dtype int8`, else identical to the c = 0.1 cell, commit 2c9071f4): final 0.34503
   vs fp32 U 0.34504 (Δ −1.3e-5, same seed; same-seed spread 1.1e-4 at step 1125), so int8 U costs nothing measurable.
   cand + γ (`--damped_theta_rule trace`, θ = κ·tr T/24079 per side, lr 0.2, B128, code f11b2cc1; final eval): κ 0.5
   0.34516, κ 1 0.34527, κ 2 0.34555, vs cand's best constant c = 0.03 0.34499. The frozen kill (κ 1 > 0.34521) fired:
   γ does not beat the constant on cand (+2.8e-4, 2.5× the same-seed spread), and κ's optimum is at or below the 0.5
   edge (unbracketed). Dense γ's −6.3e-4 win does not transfer to cand at this lr.
3. cand + θ at B16 (linear decay, 9000 steps, group cand_theta_b16_llama32_openmath_r256_b16, code d90464b0, knobs of
   the B16 cand θ = 0 run lin_cand_pm_lr0.12 = 0.34508; final eval). lr 0.04 / 0.07 / 0.12 / 0.19:
   c 0.03: — / 0.34583 / 0.34457 / —; c 0.1: 0.35130 / 0.34453 / 0.34411 / 0.34882; c 0.3: 0.34985 / 0.34428 / 0.34468 /
   0.35008; c 1: — / 0.34492 / 0.34599 / —(running out); c 3: — / 0.34614 / 0.34781 / crashed (oi Gram not PD, step ~3100).
   Best c 0.1, lr 0.12 = 0.34411, bracketed on both axes (c 0.03 and 0.3; lr 0.07 and 0.19). vs θ = 0 −9.7e-4; vs polon
   B16 best ~0.3442 about −1e-4 (no B16 spread measured); vs DiMuon 0.34751. WSD50 control (c 0.3, lr 0.12) 0.34978
   vs linear 0.34468: linear is the right B16 schedule.
2. γ run landed (dense θ = tr T/n_eff, θ/τ̄ = d/n_eff: 0.021 / 0.085 / 0.34 at d = 512 / 2048 / 8192): final 0.34247
   vs constant c = 0.1125's 0.34310 (Δ = −6.3e-4, same lr 0.2, seed 0, B128, 1125 steps, refresh 200; commits
   e5759e47 vs e6c8132f). Past the frozen "γ beats the best constant" threshold (< 0.34280); the prediction (within 3e-4)
   missed. One seed. lr bracket (same commit, rtxblackwell): lr 0.1 0.34639, lr 0.2 0.34247, lr 0.4 0.35016, so lr 0.2 is
   interior and γ's gain over the lr-bracketed constant (best 0.34310 at lr 0.2) stands at −6.3e-4. Next: fill the d-scaling line in `theta_handoff.md` and consider θ growing with d
   (θ/τ̄ ∝ d) for the structured estimators.

## Open, unexplained

- In the k × c sweep, the damping a structured estimator needs rises at intermediate k (FA at d = 2048: 0.12 at k = 64,
  0.27 at k = 512) and returns to c_t only near k = d. At k = d (d = 512) both FA + θ and the emulator give c_e* = c_t
  exactly, so θ units are consistent and the rise comes from head truncation. It rests on a 64-batch T.
- In the FOAM rule at d = 512, the bisection hits the high edge for k ≥ 128 but not for k = 64.
- The step error grows with d at fixed k = 256: median cosine to the dense step is about 0.74 at d = 8192.
