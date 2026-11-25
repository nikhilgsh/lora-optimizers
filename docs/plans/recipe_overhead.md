# polon optimizer overhead (kl-lowrank-polar-lora vs DiMuon)

"polon" = PoLoRA + Nyström d-side preconditioner + merged Frobenius rule + identity r-side (one-sided); every other
flag below is implementation. Target: per-step optimizer cost at small batch (B1, B16) on RTX PRO 6000 Blackwell,
against DiMuon and against the bandwidth floor. Earlier fixes: `overhead_fixes_HANDOFF.md`.

## Scorecard (2026-11-24)

Optimizer GPU ms per step. Profile = full-model kernel time (`scripts/bench/profile_recipe_vs_dimuon.py`); harness =
optimizer-only (`scripts/bench/optim_step_fast.py`, reads ~1-1.5 ms above profile; compare arms only within one
request). Floor = bytes a step must move / ~1.5 TB/s + r x r iteration + refresh (polon: grads 4 B, params 8, momentum
8, Ny 10 (fp32), U 2 per LoRA parameter, ~3 reads of `a` per genuine GEMM dependency; DiMuon: grads, params, bf16
momentum, msign).

| | session start | production, torch 2.7 (profile v8, B16) | best torch 2.13 stack (harness) | floor | production / floor |
|---|---|---|---|---|---|
| polon (step + refresh amortized) | 34.2 + 3.8 | 24.2 + 1.1 | **≈15.8** + 1.1 (all options + `--cw_mfro_s_every 8`; 17.36 without s reuse; 18.50 previous stack; same request) | ~12-13 (TF32 GEMMs), ~8-10 (all fp16) | ~1.3x / ~1.8x |
| DiMuon | 21.1 | 11.55 | **6.11** (v2 + CUDA graph + fp16 head/tail; 6.49 without) | ~4-6 | ~1.0-1.5x |

Production polon flags (launcher defaults since f57266da): `--lowrank_refresh_core ns --lowrank_state fp32`
(refresh 0.23 vs 0.77 s on real state; 1000 B1 steps / 5 refreshes, loss within 0.007 of eigh), plus `--cw_fold_apply
--cw_stacked_state --cw_mfro_gram_resync 100 --cw_lowp_gemms fold_fp16 --cw_step_fuse u16,mfro`.

Levers since 2026-11-23 (harness ms unless noted; all default off):

| lever | flag | result | status |
|---|---|---|---|
| ns refresh core + fp32 state | launcher defaults | refresh 0.77 -> 0.23 s; fp32 state +0.4-1.1 ms/step | production |
| persistent fp16 U | `cw_step_fuse u16` | -0.3; bitwise | merged |
| W from msign's output, Grams from W | `cw_step_fuse mfro` | -0.6..0.9 (2.7), -2.4 (2.13) | merged |
| fused sketch (Z never formed) | `cw_lowp_gemms sketch_fused` | sketch 3.87 -> 3.07 (bf16 Ny), 6.34 -> 3.54 (fp32 Ny) microbench; -0.6 in step | merged (needs Triton >= 3.5) |
| batched sketch | `sketch_batched` | slower than fused (3.98 / 4.04 ms) | kept off |
| fp16 r x r msign, M in the R² epilogue | `msign_precision fp16k` | DiMuon 13.7 -> 11.5 (2.13); polon 25.14 -> 23.74, with fold_2pass 24.40 -> 23.31 (same request) after removing Inductor's duplicate writes of operands passed to several user-kernel slots (one-element placeholders, `_scast`, r x r restart on the Ys path); error vs fp64 2.9e-3 = TF32 path | merged |
| merged-rule Grams W Wᵀ, W Fᵀ in one kernel | `cw_step_fuse mgram` | Gram kernels 2.12 -> 1.78 ms; step -0.29 mean of 6 paired requests (noise ±0.4) | merged |
| diagonal statistics inside the sketch kernels (raw g) | — | 25.8 vs 25.0 (sketch loses L2 locality) | dropped |
| mgram split over d (fills the 188 SMs; deterministic slice-order sum) | `cw_step_fuse mgram_split` | pass1 4.99 -> 4.65; step 21.8 -> 21.5 (same request, 2 runs/arm); updates 3.7e-4 rel vs 6.8e-4 1-ulp floor | merged |
| CUDA-graph replay of the steady-state step (steps were already one graph under reduce-overhead; idle was host work before the launch: guards, 672 per-view `select`s, lr `fill_`) | `--optim_cuda_graph` (+ cached view pointers, lr refill only on change, also in base) | polon 21.08 -> 20.00, DiMuon fused 7.94 -> 7.31 (same request); idle 1.35 -> 0.34, 0.57 -> 0.1; bitwise equal to ungraphed over 25 steps incl. refreshes and resyncs (`--graph_exact`) | merged |
| W never formed (merged-rule Grams from pass-1 algebra) | — | needs D-weighted products X D² Xᵀ, X D² U, Uᵀ D² U (per step), X D Fᵀ, Uᵀ D Fᵀ: +3.5 ms of GEMMs to remove ≤2.9; W Wᵀ max err 7.4e-3 vs 3.7e-3 | rejected (predicted +0.6 ms) |
| merged-rule Grams in pass 2's epilogue | — | r x r partials can't stay on chip at r=256: ≥3x W in partial traffic vs the 1x re-read (which costs only 0.12 ms) | rejected |
| fused fold expansion | `cw_lowp_gemms fold_fused` | 3.27 -> 1.71 ms microbench | merged; superseded by fold_2pass |
| z-free Gram, r x r restart | `fold_zfree,fold_rrestart` | restart Gram err 1e-5, no indefinite; slower alone | merged |
| two-pass fold (z, y never written) | `fold_2pass` | -0.6..1.5 vs base; ckpt-562 max err 4.1e-3 (prod 6.3e-3); B1 420-step loss = base | merged |
| DiMuon fused step: momentum + both conditioner energies in one read (energies carried to the next step), ‖d‖ from r x r, output + scaling + update in one kernel, one msign call over all groups, 64-row Gram tiles | `--dimuon_fused_step` (needs stacked state, gram, fp16k) | 11.0 -> 8.6 (same request); GPU 10-step diff 6.6e-4 vs the unfused step's own 7.6e-4 sensitivity | merged |
| sketch reads the raw grads (clip coefficient on the small W), wide projection tiles (each g tile read once), Q/P column sums from the projection | `cw_step_fuse sketch_g,sketch_wide,sketch_sq` | 24.65 -> 23.29 (same request); Ny bitwise at clip 1, 5e-4 rel (TF32) when clipping | merged |
| bf16 momentum | `cw_momentum_dtype bf16` | loss unchanged, no speed gain (fp32 momentum still materialized) | kept off |
| fp16 sketch, constant / per-pair scale | `sketch_fp16c` | crashed the step-400 refresh at B1 | unsafe, never use |
| mfro_fp16c, symmetric Triton GEMM, L2 chunking, overlap with backward, sketch/msign overlap | — | slower or <=10% | dropped |

Toolchain: Triton GEMMs need torch >= 2.9 / Triton >= 3.5 (Triton 3.3's tl.dot fails on sm_120); env `bw-torch28`
(torch 2.13, Triton 3.7). torch 2.13 reductions are slower than 2.7 (polon 1.9 -> 5.6 ms); Inductor
`coordinate_descent_tuning` recovers half and brings 2.13 level with 2.7 for polon. Timing infra: warm workers
(`scripts/bench/optq.sh <env> <id> -- <args>`, `scripts/bench/workers/`), requests use `--fullgraph` so a graph break
fails loudly (a closure graph break made the step partly eager after the fold_zfree merge; fixed 5dc89ded).

Full-model profile v9 (torch 2.13 + coordinate-descent tuning, optimizer GPU ms/step; `results/timing/profile_v9/`,
`python scripts/bench/profile_recipe_vs_dimuon.py analyze --out_dir results/timing/profile_v9/<arm> --only <cell>`;
DiMuon's compiled step is attributed to `unattributed(pre_opt)`, not `optimizer.step`). Predates fp16k-in-polon,
sketch_g/wide/sq, mgram and `--dimuon_fused_step`.

| arm | B1 | B16 | B16 train loss |
|---|---|---|---|
| polon, production flags | 23.77 | 23.93 | 0.66866 |
| polon, fold_2pass + sketch_fused | 22.41 | 22.89 | 0.66867 |
| DiMuon, fp32 msign | 11.79 | 11.86 | 0.68558 |
| DiMuon, fp16k | 9.61 | 9.73 | 0.68553 |

Full stack (`results/timing/worker/full_stack_2.jsonl`): polon `--cw_lowp_gemms fold_fp16,sketch_fused,fold_zfree,fold_rrestart,fold_2pass
--cw_step_fuse u16,mfro,mgram,sketch_g,sketch_wide,sketch_sq --msign_precision fp16k` (+ ns/fp32 state flags); DiMuon
`--dimuon_msign gram --muon_ns_steps 8 --msign_precision fp16k --dimuon_stacked_state --dimuon_fused_step`. Remaining
polon kernel time: fold pass1 (8) + mgram pass1 (8) 5.0, pass2 2.2, r x r msign 2.0, sketch 3.5, fp16 cast of `a`
(amax + cast) 2.6, updates ~1.4; GPU idle between launches 2.1 (DiMuon 1.4). The harness's grad fill (~1.2 ms of DtoD
copies) lies outside the timed window.

Plan: two passes per side, each large object read ~twice (≈10 KB per d-column per side vs ≈20 KB today; ≈7.2 GB/step
over Llama-3.2-1B's ~0.70 M d-columns, ≈4.8 ms at 1.5 TB/s, + r x r ≈2 + refresh ≈1.1 ≈ 8 ms). Symbols per factor:
a (r x d) whitened momentum, U (d x k) Nyström basis, R̂⁻¹ = I + U C₂ Uᵀ, y = a R̂⁻¹, Q the msign polynomial, W = Q y.
- pass 1: read G, M, U, A; write M (bf16); `a` formed in registers; outputs a aᵀ, P = aU, a Aᵀ, AU, sketch projection.
- r x r: msign Q; merged rule from W Wᵀ = Q(a aᵀ + P(2C₂ + C₂ UᵀU C₂)Pᵀ)Qᵀ, W Aᵀ = Q(a Aᵀ + P C₂ (AU)ᵀ) -> s.
- pass 2: read M, U, A, G, Ny; write A ← A − s′ Q(a + P C₂ Uᵀ) and Ny ← β Ny + gᵀY. W and `a` are never stored.
Correction (measured, `scripts/bench/wgram_micro.py`): at r = 256 the r x d x r Grams are COMPUTE-bound in TF32
(~80 TFLOP/s achieved), not bandwidth-bound: re-reading W costs 0.12 ms of mgram's 1.9. W = (Q/s_a)(X + V Uᵀ) diag(D)
with D the unwhiten diagonal, so the W-free merged rule adds GEMMs and loses. The floor is per kernel max(bytes /
1.5 TB/s, flops / GEMM rate); polon runs ~15 r²d-flop GEMMs per d-column per side (fold pass 1, P C₂ Uᵀ, Q y, mgram,
sketch project + accumulate) ≈ 6.9e11 flop/step ≈ 8.7 ms at 80 TFLOP/s. Removing passes that carry no GEMM (`a`
materialization and amax, separate momentum and update kernels) still pays; removing a re-read that feeds a GEMM
does not.
DiMuon analogue: never store inner = L m R (formed in registers in the Gram and output kernels).

polon vs DiMuon gap (~8 ms kernel time): sketch 3.5, merged-rule Grams 2.2-2.5, refresh 1.1 (polon only), plus the
d-side U products in pass 1 / pass 2 (+2-3 over DiMuon's matching kernels). All TF32 GEMMs, compute-bound at r = 256.
Lever order (agreed 2026-11-24): (1) fp16 operands for mgram (A1) and pass 2's output product at d <= 4096 (A2);
(2) sketch every s steps with the `sum` protocol, decided by offline closure then one training check (B);
(3) merged-rule s / Grams recomputed every m steps, offline drift check first (C1). Held: sketching `a` instead of g
(D2). Ruled out: Grams on a column subsample (C2, noise in s), k < r (D3).

DiMuon v2 (`--dimuon_fused_v2`, fb856211): two passes over the r x d objects, inner never stored: 8.72 -> 7.63 ms (same
request; kernel time 7.36 -> 6.33); 30-step lockstep max rel 7.0e-4 vs v1 (1-ulp floor 5.5e-4), as close to fp32 msign
as fp16k. polon `fold_x1` (row max of a from pass 1's diagonal tiles; no amax pass, a stored once): 22.9 -> 22.0 ms;
merged 731a745a: full stack (+ mgram_split, --optim_cuda_graph) 19.45 -> 18.57 ms (same request,
`results/timing/acast/x1b_time.jsonl`); fp16 a and stored max|a| within 1 fp32 ulp of the previous path.

Scorecard (harness, CUDA graph): polon 18.6 + 1.1 refresh; DiMuon v2 + graph 6.37 (first joint timing).

Codex-audit cuts (b50c26d8, each opt-in; `results/timing/h2cuts/`): `cw_step_fuse fcore` (fold core 2C + C UᵀU C cached
between refreshes; bitwise on CPU incl. resume, not bitwise on GPU compiled), `cw_lowp_gemms restart_h2` /
`--dimuon_fused_h2 restart_h2,norm_h2` (fp16 head+tail in place of TF32x3 where one operand is exactly fp16; kernel
error vs fp64 2.6e-7 vs 2.1e-7). Same request: polon 18.83 -> 18.09, DiMuon 6.37 -> 5.89; --compare 30 under the
1-ulp floor; --graph_exact bitwise.
P1 (sketch's g·U from pass 1's a·U via the momentum recurrence): rejected. The fold whitens by the damped per-step
(Q_t / max Q_t + δ)^-1/2, the sketch by the undamped Dw frozen at refresh; their per-element ratio can't pass through
U (mismatch 6.9e-3 median, 0.31 max on ckpt_step1125, before rounding).

In progress: A1/A2 (fp16 mgram, pass-2 output product); B + P2/P3 (sketch stride, core-only sketch, oversample);
C1 build (s reuse every m steps); sketch A/B prep (base / --lowrank_oversample 16 / sketch stride 2).

fp16 merged-rule Grams + pass 2 (2b661d9a, opt-in `cw_step_fuse mgram16,mgram16w,pass2_fp16x2`): on fold_x1 base,
same request 18.39 -> 17.83 ms (Gram pair 1.59 -> 1.29, pass 2 2.31 -> 1.58); lockstep step 10 5.5e-4 (1-ulp floor
6.8e-4); graphed bitwise; `results/timing/mgram16_pass2_fp16.txt`. mgram16 alone gives nothing (fp32 operand reads).
Sketch protocols on a polon stream (`results/kron_headroom/sketch_stride_polon_b128_step562.json`): `sum` = stride;
core-only rejected (−0.031 closure, 11/84 indefinite); p = 16 free (worst side up).

Final combined timing (`results/timing/worker/final_stack_1.jsonl`, one request, 48 steps, CUDA graph):
polon all options = `--cw_lowp_gemms ...,fold_x1,restart_h2 --cw_step_fuse ...,fcore,mgram16,mgram16w,pass2_fp16x2`:
17.36 ms; + `--cw_mfro_s_every 8`: median 15.63 (reuse steps; recompute steps ~17.4, mean ≈ 15.8); previous stack
18.50. DiMuon `--dimuon_fused_v2 --optim_cuda_graph`: 6.49; + `--dimuon_fused_h2 restart_h2,norm_h2`: 6.11.

msign iterations (`--muon_ns_steps`, Polar Express horizon-aware coefficients): offline on ckpts 112 / 562
(`scripts/diag/msign_steps.py`, `results/timing/msign_steps.jsonl`), full-step min per-pair cosine vs the exact-polar
step: 5 steps 0.9956 (9% error, σ of msign down to 0.87), 6 steps 0.9999985, 8 steps 0.9999991; fp16k error is the same
at 6 and 8. Timing (`results/timing/worker/ns6_1.jsonl`, same request, all options + s every 8): 6 steps 16.38 vs 8
steps 16.95 ms median (−0.57; recompute steps −0.58). This worker's absolute numbers sit ~1.3 ms above
final_stack_1's; compare within a request. Not yet in a training run.

Sketch A/B in training (group `sketch_ab_polon_wsd50_k256_s562_llama32_openmath_r256_b128`, commit 526db29c): the
production polon b128 WSD50 lr 0.2 run resumed at step 562 on its replayed data stream, steps 563–1125 (refreshes 600,
800, 1000), compiled step, one seed. Eval loss minus base (base 0.38551 / 0.37236 / 0.36018 / 0.35080 / 0.34577):

| step | `--lowrank_oversample 16` | `--lowrank_sketch_stride 2` | parent run (eager step) |
|---|---|---|---|
| 625 | −0.00002 | −0.00008 | −0.00009 |
| 750 | +0.00004 | +0.00002 | −0.00004 |
| 875 | −0.00001 | +0.00009 | −0.00002 |
| 1000 | −0.00008 | −0.00001 | −0.00002 |
| 1125 | −0.00003 | +0.00008 | +0.00001 |

Every gap ≤ 0.0001, a quarter of the 3-seed spread 0.0004 and the size of the compiled-vs-eager reproduction gap.

Timing with 6-step msign (`results/timing/worker/sk_combo_1.jsonl`, one request, all options + s every 8): base
16.34, `--lowrank_sketch_stride 2` 13.43 (reuse steps 13.20; recompute steps 17.41 always sketch, 8 being even),
`--lowrank_oversample 16` 18.31 (slower: the fused sketch kernels are tuned for width 320; not a speed lever), both
13.53. Stride 2 + s reuse under `--optim_cuda_graph`: 3 graphs (reuse/sketch-on, reuse/sketch-off, recompute), 20
replayed steps bitwise equal to the ungraphed steps (`results/timing/worker/gx_s2_1.jsonl`). Candidate config
`--lowrank_sketch_stride 2 --muon_ns_steps 6`: −3.5 ms vs the 8-step base in one worker (≈ 12.1 ms projected onto
final_stack_1's 15.63); 6-step msign has no training run yet.

Measured in one request (`results/timing/worker/final_stack_2.jsonl`, 48 steps, CUDA graph; the mean column there
includes graph captures, read the medians): polon all options + s every 8 at 8-step msign 16.87 → + `--muon_ns_steps 6
--lowrank_sketch_stride 2` 13.43 (reuse steps 13.19, recompute 17.39; step-weighted ≈ 13.7). DiMuon all options at gram
msign 8 / 6 / 5 steps: 5.93 / 5.39 / 5.22 (DiMuon's production launcher runs the vendored 5-step msign). Gap at equal
6-step msign: 13.43 − 5.39 = 8.0 ms. DiMuon's 6-step gram msign is already trained: group
`dimuon_msign_gram_wsd25_llama32_openmath_r256_b128` (gram, 6 steps, fp16, lr 0.007, seed 0) ends at eval 0.34897 vs
the vendored 5-step run at the same lr (`bsz_dimuon_wsd25_...`) 0.34910 (Δ −0.00013 at step 1125).

Row-sampled sketch (`scripts/diag/sketch_stride.py --rows`, arm `fp32_r<m>`: m of the 256 rows per sketching step,
scaled by √(256/m); `results/kron_headroom/sketch_rowsample_polon_b128_step562.json`, layer 7, 14 sides, k = 256),
closure minus every-step full sketch, median / worst side: 64 rows −0.011 / −0.078, 32 rows −0.026 / −0.179; stride 2
−0.008 / −0.024, stride 4 −0.024 / −0.099, stride 8 −0.048 / −0.231. Per unit of sketch arithmetic rows beat stride,
but rows cut only the Zw reads and flops; the sketch kernels' bytes are dominated by Ny (d × 320 fp32, read and written
per sketching step) and Ω, which stride skips and rows do not. Rejected: no time saving over stride 2 to buy with a
3× worse worst side (64 rows).

Stride 2 + 6-step msign in training (group `s2ns6_polon_wsd50_k256_s562_llama32_openmath_r256_b128`, the sketch A/B's
branch at step 562): eval minus the sketch A/B base at 625 / 750 / 875 / 1000 / 1125: −0.00004, +0.00006, +0.00001,
+0.00006, +0.00008 (final 0.34585 vs 0.34577). Adopted as the launcher default (0904c765: positional 56
`lowrank_sketch_stride` = 2, `msign_iters` = 6).

## Measured state (2026-11-23, earlier rounds)

GPU ms of `optimizer.step`, steps 8–14, `scripts/bench/profile_recipe_vs_dimuon.py` (production argv,
`--step_compile --step_compile_mode reduce-overhead`). Only runs with a finite train loss count.

| arm | B1 | B16 |
|---|---|---|
| DiMuon as tuned (vendored fp16 msign, 5 steps) | 21.1 | — |
| recipe, default flags | 32.8 | 32.7 |
| + `--cw_fold_apply` | 31.7 | 32.3 |
| + `--cw_mfro_gram_resync 100` | 31.1 | running |
| + `--cw_stacked_state` | **26.4** | running |
| + `--msign_precision fp16` | 26.8 (no gain: dropped) | running |

Sources: `results/timing/profile_v2/driver.log` (one `ARM ... opt_ms= train_loss= n_non_finite_grads=` line per
run; every arm above has a finite loss and 0 non-finite grads), DiMuon from `results/timing/profile_b1/dimuon_b16`.
Timings in `results/timing/profile_levers` for fold arms are invalid (those runs trained to NaN).

Matched arms (same msign routine and settings: `msign_gram_shared`, 8 steps, fp32/TF32; same gather-free layout),
`results/timing/profile_v2/*_dm_*`. DiMuon's compiled step has no `optimizer.step` profiler range, so its number
is the `unattributed(pre_opt)` region, which also holds the trainer's grad clip (≈1.4 ms; the recipe's clip sits in
a separate region): DiMuon optimizer-only ≈ 13.0 ms at B1.

| DiMuon arm | B1 | B16 |
|---|---|---|
| as tuned (vendored fp16 msign, 5 steps) | 21.1 | 21.3 |
| `--dimuon_msign gram --muon_ns_steps 8 --msign_precision fp32` | 19.4 | 19.5 |
| + `--dimuon_stacked_state` | **14.4** | **14.5** |

Matched recipe − DiMuon (optimizer only): 26.4 − ~13.0 ≈ 13.4 ms at B1.

Since then (both optimizers, trainer side): global norms on the stacked buffers (412c7876; 1.04 ms, already at the
bandwidth floor of reading every param and grad once), the clip reuses that grad norm (13c4b3bb), and the clip's
multiply is fused into the optimizer's grad read via `grad_scale_buf` (bc9b5605). Recipe only:
`--cw_lowp_gemms sketch_fp16c` (fp16 sketch GEMMs, constant 2^-4 prescale): optimizer 27.0 → 26.0 ms at B1 and
27.2 → 26.0 at B16, per-pair equivalence on ckpt-562 unchanged (`results/timing/perf_equiv/fp16c.log`).
Final matched profile (`~/.tmp_scripts/opt_timing/prof_v4.sh` → `results/timing/profile_v4`, every run finite):

| GPU ms per step | recipe B1 | recipe B16 | DiMuon B1 | DiMuon B16 |
|---|---|---|---|---|
| optimizer (DiMuon: incl. the now-fused clip) | 25.8 | 25.9 | 13.0 | 13.2 |
| trainer clip region | 0.0 | — | (inside the row above) | — |

Recipe flags: `--cw_fold_apply --cw_mfro_gram_resync 100 --cw_stacked_state --cw_lowp_gemms sketch_fp16c`.
DiMuon flags: `--dimuon_msign gram --muon_ns_steps 8 --msign_precision fp32 --dimuon_stacked_state`.
Start → now, B1 optimizer + clip: recipe ≈34.2 → 25.8, DiMuon 21.1 → 13.0. Matched gap 12.8 ms (the d-side metric).
All flags default off; launchers unchanged.

**Matched comparison.** The recipe and DiMuon now call one msign routine (`msign_gram_shared`; DiMuon via
`--dimuon_msign gram`), and DiMuon has the same gather-free layout (`--dimuon_stacked_state`). The recipe −
DiMuon gap is quoted only between arms with the same msign settings and the same layout:
`~/.tmp_scripts/opt_timing/prof_dimuon.sh` (DiMuon as tuned, with the recipe's msign settings, and that plus
stacked state; B1 and B16).

Profile v6 (`~/.tmp_scripts/opt_timing/prof_v6.sh` → `results/timing/profile_v6`, Blackwell, B1, every sequential run
finite; optimizer-region GPU ms per step from the trace):

| arm | B1 |
|---|---|
| recipe, v4 flags + msign norm from the Gram trace (a3d198bd) | 25.6 (v4: 25.8) |
| + `fold_fp16` (fixed, 74f77c6a) | **24.0** |
| + `mfro_fp16c` | 24.6 (slower than without: dropped) |
| DiMuon matched + msign norm from the Gram trace | 12.6 (v4: 13.0) |

The msign change saves less than estimated on the recipe: under the fold, the 1/‖Z‖ division was already fused into the
kernel that forms z = a + E, so no separate pass disappeared (DiMuon had a real copy: −0.4 ms).
Equivalence on ckpt-562 vs the TF32-off reference (`results/timing/perf_equiv/fold16.log`): worst-pair relative error
6.3e-3 at step 1 and 1.5e-2 after a refresh with `fold_fp16`, vs 5.6e-3 / 1.5e-2 without and 2.1e-3 / 1.4e-2 for the
TF32 reference step.

Optimizer overlapped with backward (timing-only ceiling, `LORA_OVERLAP_BENCH=1`: the whole step on a side stream during
the last backward), recipe B1: step span 138.8 → 166.3 ms (slower); the optimizer's kernels take 53 ms on the side
stream vs ~24 ms alone. Backward already occupies the GPU at B1, so overlapping the update with backward is not pursued
(the DiMuon overlap arm failed: its in-place update trips autograd's version check during backward; not fixed).

Profile v7 (`results/timing/profile_v7`, Blackwell, every run finite), optimizer GPU ms per step:

| arm | B1 | B16 |
|---|---|---|
| recipe: fold, running Grams, stacked, `sketch_fp16c` (per-pair scale, f1bad49e), `fold_fp16` | 24.3 | 24.0 |
| DiMuon matched, `live` mask dropped and ‖d‖ reduced from the polar factor (bc3ad4cf, c5a2cb9d) | **11.4** | **11.5** |

`sketch_fp16c` with its original constant 2^-4 prescale lost the sketch increment to fp16 subnormals at B1 (max|Zw|
5e-4..5e-3 over the first 200 steps, median ~1e-6; `LORA_ZW_STATS=1`, `results/timing/zw_stats`) and the eigh refresh
at step 200 then failed ("Nyström core not positive definite"). With the per-pair scale from last step's max|Zw| it
passes the step-200 refresh and tracks the TF32 sketch's loss (steps 240-260 within 0.008,
`results/timing/refresh200`); the scale costs ~0.25 ms.

Measured and dropped: the sketch on a second stream during msign's r x r iterations (one CUDA graph, Blackwell: 1.55
ms slower than serial, `results/timing/sketch_msign_overlap.txt`); a Triton symmetric-output batched GEMM for the
r x r iterations (A6000: 347 us vs cuBLAS 264 us while computing 3/4 of the tiles, larger error).

Iteration harness: `scripts/bench/optim_step_fast.py` (production argv, no model, compiled step, CUDA events) served
by an `ml_utils.worker` warm worker; 10-60 s per arm. It reads ~1.5 ms above the full profile's kernel-time sum and
varies ~0.7 ms between requests, so compared arms go in one request. Low-rank state fp32 vs compact: +0.37 ms/step.

Nyström refresh, real step-1125 state, production entry point (`scripts/bench/refresh_core_timing.py`, B1,
Blackwell, unprofiled forced refresh): eigh core 0.76-0.78 s, `ns` core 0.23 s (`results/timing/refresh_core_v2`,
`_v3`): -2.65 ms/step amortized at refresh every 200. `ns` needs fp32 state (bf16 Ny makes its core indefinite; a
compact-state `ns` refresh crashed on synthetic state, and resuming a compact checkpoint into fp32 state is not valid).
fp32 state drew the refresh's probe columns on the CPU (~260 ms per refresh); now on device (9f7ea1b4). fp32 state
costs +0.4-1.1 ms per step (harness; between-request noise ~0.7 ms). `ns` + fp32 passed B1's step-200 refresh once
(`results/timing/refresh200_ns`). `--step_compile_mode max-autotune`: no gain (recipe 25.5 vs 25.3, DiMuon 12.6 vs 12.5
ms, harness): the remaining elementwise / reduction passes need hand-fused kernels.

## Levers (all behind flags, default off)

| lever | flag | correctness | expected saving | status |
|---|---|---|---|---|
| fold: one R̂^-1 apply instead of R̂^-1/2 before and after msign (msign is Gram-form, q(z zᵀ) z) | `--cw_fold_apply` | exact algebra: TF32-off per-pair cosine 1.0000000 vs the reference on ckpt-562 (`results/timing/perf_equiv/fold_vs_exact.log`) | measured −1.1 ms B1 (d-space restart puts 2 GEMMs back) | done; calls `msign_gram_shared(..., Ys=)` |
| running BᵀB, AAᵀ in `merged_fro_step` | `--cw_mfro_gram_resync N` | step 1 bitwise, ≤ 2e-6 after a refresh (`results/timing/perf_equiv/levers.log`) | measured −0.6 ms B1 | done |
| stacked state: factors, grads, momentum as views into one buffer per shape group | `--cw_stacked_state` (recipe), `--dimuon_stacked_state` (DiMuon whole step) | bitwise vs unstacked on CPU (real autograd, accumulation, resume / state reload, fullgraph) | measured −4.7 ms B1 (recipe) | done |
| fp16 msign iterations | `--msign_precision fp16` | CPU close to fp32 | measured +0.4 ms B1 (casts cost what the r x r GEMMs save at r = 256) | dropped |
| fp16 d-side GEMMs | `--cw_lowp_gemms *_fp16` | passes ckpt-562 | none: the per-pair max-scale and cast passes cost more than the GEMMs save (B1 27.4 → 30.9 ms, on a NaN fold run) | replace by scales folded into the producing kernel (below) |
| bf16 GEMMs | — | — | cuBLAS and cuBLASLt pick a 32 x 32 WMMA kernel for bf16 on this card: slower than TF32 | dropped (`~/.tmp_scripts/opt_timing/blaslt.log`) |
| one read of U for the momentum and gradient projections | — | — | ≤ 0.15 ms; a cat makes it slower (`results/timing/dside_traffic_bench.txt`) | dropped |
| sketch every 2nd step | — | offline closure 0.688 → 0.684 | ~1.4 ms + elementwise | parked until the exact levers are measured |

Merged-rule s, cheaper forms (2026-11-24; offline on the fresh trajectory, wsd50 b128 ckpt_step844, steps 845-1015, all
112 pairs, eager base flags; `LORA_DUMP_MFRO_S=<jsonl>` on the production argv, `~/.tmp_scripts/slag/analyze.py`).
r = s_used / s_fresh; the realized merged-update size error equals |r - 1| (same unit directions); floor never hit, 0 flips.
| form | median abs log r | p99 | max |
|---|---|---|---|
| reuse s (lr fresh), m = 2 / 4 / 8 | 0.03% / 0.03% / 0.04% | 0.29% / 0.32% / 0.35% | 0.9% / 1.2% / 1.3% |
| lagged BᵀB, AAᵀ only, m = 8 | 0.01% | 0.07% | 0.09% (saves nothing: running Grams already r x r) |
| diagonal rule (Grams' diagonals; error from t3: t1, t2 diag within 1% p99) | 4.2% | 9.0% | 9.2% |
| Hutchinson, one draw, p = 4 / 8 / 16 probes | 1.5% / 1.1% / 0.8% | 6.9% / 5.0% / 3.5% | 28% / 16% / 9% |
Verdict: reuse of s for m ≤ 8 is ~10x inside 2% median / 10% p99 (skips the four W-side r x d x r Grams; needs ‖W_A‖, ‖W_B‖); diagonal rule fails the median.

`--cw_mfro_s_every m` (built 2026-11-24): Grams + s on t % m == 0; between, -(s/lr · lr_t / ‖W‖) W, one norm reduction;
two CUDA graphs keyed on the host-side reuse flag; running BᵀB, AAᵀ not advanced on reuse steps (exact resync every 100).
Harness, one request (`results/timing/worker/mfro_s_every.jsonl`, full stack + graph), phase medians ms: base 18.45 / 18.70
(first / repeat arm); m = 2, 4, 8 recompute 18.65 / 18.68 / 18.71, reuse 17.11 / 17.12 / 17.13 -> -1.3..1.6 per reuse step,
amortized ≈ -0.8 (m=2), -1.2 (m=4), -1.4 (m=8). Real trajectory (ckpt_step844, 48 eager steps, no resync in the window,
`LORA_DUMP_MFRO_S`): s used vs fresh, median / p99 abs log: m=4 0.13% / 0.41%, m=8 0.16% / 0.47% (mostly the running-Gram
lag: recompute steps alone 0.11% / 0.40%). m = 1 bitwise (tests/test_fold_mfro_state.py).

## Findings that constrain the design

- **TF32 everywhere in the compiled step.** Inductor's extern mm reads the global `allow_tf32` at replay, so the
  `allow_tf32 = False` guards inside `_polar_express_gram_multi` and the fold do not reach the compiled step: every
  GEMM there is TF32 (0 full-fp32 kernels in the base trace). The eager step does run them in fp32. Production
  msign is therefore TF32, and eager equivalence runs measure a slightly different msign.
- **Fold NaN.** Eager fold: finite. Eager fold with its TF32 guard removed: NaN at step 2. Compiled with and
  without CUDA graphs: NaN at step 3. So the cause is TF32 inside the fold's polar. Gram as y aᵀ (two different
  matrices): not PSD under TF32 (synthetic test `test_fold_gram_is_psd_under_tf32_like_rounding`); fixed, still
  NaN. Restart Gram formed in r space as Q R_b Qᵀ: re-formed in d space as (Q z)(Q z)ᵀ (4dfed55d), the compiled
  real-model B1 run is finite for 30 steps, fold alone and all levers, and tracks the base loss step by step
  (steps 1–8 within 0.002; `~/.tmp_scripts/opt_timing/fold_real/`).
- **fp16 range** (ckpt-562, `results/timing/perf_equiv/operand_ranges.log`): Zw, A, B fit fp16 unscaled; dA, dB
  fit after a constant x256; the fold input a (gradient scale, max 1e-3–6e-3) is 95–99% subnormal and needs a
  per-pair scale. msign is invariant to a's scale, so the scale can be last step's amax, multiplied into the
  kernel that already forms a.
- **Trainer `global_norms`**: 1.04 ms/step on a finite run (both arms); a NaN run takes the per-tensor
  non-finite count path (5.1 ms).

## Open

1. Done: finite and on the base loss trace for 30 steps at the production refresh cadence, and for 40 steps with
   `--lowrank_refresh_every 10` (all levers vs base within 0.006 per step; `~/.tmp_scripts/opt_timing/fold_real/`).
2. Done: re-profiles v2–v4 with the loss check.
3. Remaining recipe levers: fp16 fold apply with a stale per-pair amax scale (est. ~1 ms); `mfro_fp16` with a
   constant scale (est. ~0.5 ms); sketch every 2nd step (lossy, needs approval).
5. Production adoption: add the flags above to the launchers (not done).
4. `ns` refresh core: Kfull indefinite at the first refresh (min eigenvalue −0.5 to −4.1 vs max 30–264, 5 members,
   `/mnt/ceph/users/nghosh/nsdbg/all_b1`); `pd()` shifts it by ~+4 I; the crash ("non-finite core") reproduces on
   the A6000 at B1 (nondeterministically). Not TF32: with the refresh in full fp32 (`LORA_REFRESH_NOTF32=1`) Kfull is
   still indefinite. Lead: the sketch is not R Ω for a PSD R — Bm = Ωᵀ Y is 1.4–1.65% asymmetric in every step-200
   batch with negative eigenvalues exactly on the indefinite members (`nsdbg/big200`), matching the predicted
   steady-state noise of the bf16-stored Ny EMA, 2^-9 / sqrt(1 - β²) ≈ 1.4% (β = 0.99). Running: the same with
   `--lowrank_state fp32` (prediction: asymmetry ~1e-6, Kfull PD).
