# Diag + low-rank PoLoRA: finding the Pareto-optimal implementation

## Answer (Llama-3.2-1B, OpenMathInstruct-2, r = 256; single seed; see the evidence below)

**Implementation (the code defaults):** `kl-lowrank-polar-lora` with k = r, refresh every 200
steps, `--lowrank_state compact`. Per side Q̂ = D^1/2 (I + U (K - I) Uᵀ) D^1/2 with D PoLoRA's
live diagonal, U (d x k) and diagonal K from a whitened, re-seeded Nyström sketch with l = k + 64
probes, applied in factored form (O(r d k) per step, nothing d x d); K frozen between refreshes.
Compact state: U int8 with 64-row block scales, the sketch bf16, the probe columns regenerated
from a seed. State ≈ (3.06 k + 128)/r bytes per LoRA parameter on top of PoLoRA's fp32
momentum, so at k = r the whole optimizer state is ≈ AdamW's.

Wall-clock speedup vs AdamW = step speedup (9000 steps, best lr) x AdamW s/step / arm s/step,
step times from one H100 PCIe job (`results/bench/lowrank_h100_v4`, steps 100-300, production
flags; `scripts/diag/wall_speedups.py`):

| arm | step speedup | s/step vs AdamW | wall speedup | peak GPU memory |
|---|---|---|---|---|
| AdamW (lr 1e-4) | 1.00x | — | 1.00x | 25.88 GiB |
| diagonal PoLoRA | 1.70x | +6.1% | 1.60x | 25.35 GiB |
| k = 64, refresh 200, compact | 1.88x (refresh-50 fp32 run) | +8.4% | 1.74x | 25.57 GiB |
| **k = 256 = r, refresh 200, compact** | **2.08x at lr 3e-2** (2.04x at 1e-2) | **+9.9% (v5)** | **1.89x** | **25.95 GiB** |
| k = 256, refresh 200, fp32 state | 2.04x | +8.8% | 1.87x | 27.03 GiB |
| k = 512 = 2r, refresh 200, compact | 2.12x at 3e-2 (2.06x at 1e-2, 1.04x at 1e-1) | +10.1% (v5) | 1.92x | 26.45 GiB |
| k = 1024 = 4r, refresh 200, compact | 2.23x at 3e-2 (2.05x at 1e-2) | +12.5% (v6) | **1.98x** | 27.46 GiB |
| k = 2048 = 8r, refresh 200, compact | 2.26x at 3e-2 | +16.7% (v7, H100 95 GB) | 1.94x | 37.84 GiB |
| dense P, Q on sides <= 2048 | 2.15x (lr 3e-2 only) | +40.0% | 1.54x | 29.91 GiB |

Other step speedups (no H100 timing): k = 32 1.83x, k = 128 1.96x (refresh 50); k = 256 refresh
50 2.07x at lr 3e-2 (bracketed); oracle rank-256 (dense storage) 2.09x; dense P, Q 2.66x (ceiling,
quadratic state). Compact vs fp32 state at k = 256: final eval 0.3584 vs 0.3589, same 2.04x.

So k = r compact at lr 3e-2 is AdamW-sized in memory, 2.08x in steps and 1.89x in wall clock over
AdamW (1.18x over diagonal PoLoRA); k trades memory for speed below it. At matched lr 3e-2 the wall-clock
speedup keeps rising with k: 1.89x (k = r) -> 1.92x (2r) -> 1.98x (4r), with total optimizer state
≈ 0.95x -> 1.3x -> 2.1x AdamW's (peak GPU memory 25.95 -> 26.45 -> 27.46 GiB vs AdamW 25.88). Each
point is Pareto-optimal (more memory, more speed). k is a training-time-only knob: the rank-k
state is discarded after training and the trained adapter is the same rank-r LoRA at every k, so
spending training memory up to full fine-tuning's (~9-10 GiB of AdamW state here) keeps all of
LoRA's inference benefits. k = r is the AdamW-memory point and the
default, k = 4r the fastest measured. Single seed; the k = r -> 2r step is ~1 sigma of AdamW's
seed spread, the r -> 4r step (final 0.3579 -> 0.3556) ~1.4 sigma. On sides narrower than 2k, k
is capped at half the width, so k = 1024 is full-rank-half on the 2048 sides (256 on the 512 ones).
k = 1024 = 4r: 2.05x at lr 1e-2, 2.23x at lr 3e-2; H100 v6 (`results/bench/lowrank_h100_v6`,
AdamW 1.366 s/step in that job): 1.538 s/step (+12.5%), 1.98x wall. The A6000-based estimate
(~1.91x) was wrong on both inputs: the per-step cost was lower and the step speedup higher.
   k = 2048 = 8r (changes only the 8192 sides; the 2048 sides are capped at 1024): 2.26x in steps
   at lr 3e-2, final 0.3556 (= k = 1024's); H100 v7 (95 GB variant; AdamW 0.993 s/step in that
   job): +16.7% per step, 1.94x wall, 37.84 GiB peak (the refresh workspace on the 8192 sides).
   **Dominated by k = 1024** (slower wall clock, 10 GiB more peak): the wall-clock frontier ends
   at k = 1024. Step speedup still creeps up (2.23x -> 2.26x) while the per-step cost rises faster. The dense-narrow hybrid
loses on wall clock. k = 2r gains a little more in steps (2.12x at lr 3e-2, final 0.3561), but
k = 256 refresh 200 was only run at 1e-2; the matched k = 256 compact lr 3e-2 run, the k = 512
lr 1e-1 bracket are running (multiqueue/lowrank_frontier). H100 v5 benchmark
(`results/bench/lowrank_h100_v5`, one job): AdamW 1.389 s/step, k = 256 compact 1.527 (+9.9%,
1.85x wall), k = 512 compact 1.529 (+10.1%, 1.92x wall at its lr 3e-2); doubling k costs 0.2
points of step time and 0.5 GiB of peak memory. k = 512 lr bracket: at step 8250, 1e-2 0.3609,
3e-2 0.3591, 1e-1 0.3849, so 3e-2 is its best; at matched lr 3e-2, k = 256 compact is 0.3609.
k = 1024 = 4r (k capped at d/2: 1024 on the 2048 and 8192 sides, 256 on the 512 sides;
≈ 16.7 bytes/parameter total, ≈ 2.1x AdamW) at lr 1e-2 / 3e-2 queued (multiqueue/lowrank_k1024);
30-step smoke: finite, 20.8 GB peak at batch 1.

## Next (user-endorsed; adaptive per-side rank judged speculative and not pursued)

0. **Decayed-schedule step gain of k = r over diagonal, lr bracketed for every arm: g ≈ 1.06.**
   Final 9000-step eval loss by peak lr (k = 256 compact refresh 200; diagonal = kl-diag-polar-lora):
   | schedule | arm | 3e-2 | 5.5e-2 | 1e-1 |
   |---|---|---|---|---|
   | cosine | k = 256 | 0.3519 | 0.3483 | 0.3508 |
   | cosine | diagonal (same-commit control at 5.5e-2: 0.3505) | 0.3529 | 0.3496 | 0.3539 |
   | linear to 0 | k = 256 | 0.3496 | 0.3455 | 0.3471 |
   | linear to 0 | diagonal (`rebuttal_lin0_*`) | 0.3505 | 0.3477 | 0.3500 |
   k = 256 at 7500 steps, lr 5.5e-2: cosine 0.3548, linear 0.3518. Interpolating 7500 -> 9000, k = 256 reaches
   diagonal's 9000-step loss at ≈8500 steps under both schedules: g ≈ 1.06 (linear 1.06-1.09 allowing the
   +0.0009 commit offset seen in the cosine control). Constant lr gave 1.21. Raising k = 256's peak lr to 1e-1
   does not help. P = Q = I (--cw_no_diag_curv), cosine: 0.3564 / 0.3542 / 0.3564 at 1e-2 / 1.7e-2 / 3e-2, so the
   diagonal metric is worth ≈0.004 (≈1.1x steps) over no metric under cosine; DiMuon (0.3498) captures it.

   **Why the gain shrinks under decay.** Each arm restarts from the step-2000 checkpoint of its constant-lr run
   and trains 8000 more sequences at three batch sizes, with the lr tuned per batch (`results/river_probe/cbs/`,
   `scripts/diag/cbs_k256_diag_worker.sh`). Eval loss of diagonal minus that of k = 256:
   | batch (sequences) | 16 | 64 | 256 |
   |---|---|---|---|
   | both at lr 3e-2 | 0.0139 | 0.0070 | 0.0056 |
   | each at its best lr | ≤ 0.0049 | ≤ 0.0049 | 0.0056 |
   At the two smaller batches both arms' best lr is the lowest tested, so those entries are upper bounds. Most of
   the constant-lr gain therefore removes loss added by gradient noise, which a larger batch, a lower lr or lr decay
   also removes, and about 0.002 survives linear decay. Richer metrics are not pursued further, since DiMuon with
   whitening shows the same pattern (`docs/notes/critical_batch_dimuon.md`).

1. Express k as k / r (state ≈ Adam x (1/2 + k/(4r)) if only U in bf16 persists) and test a fixed
   k / r across LoRA ranks and model widths for a consistent wall-clock gain over diagonal.
2. Slow U: refresh every 500 steps. Refresh 200 already matches 50. Offline, a 50-step Nyström
   window built from zero kept only 62-83% of the oracle closure, so a windowed sketch must be
   tested in training before it replaces the continuous one.
3. Store less — **done (94e289f)**: U, K, the sketch and the diagonal are one stacked tensor per
   (shape group, side) with pair_state views (the per-step stacking cache duplicated U); only the
   random probe columns G (d x p) are stored and the probe [U | G] is never materialized; U starts
   random orthonormal with K = 1 (R̂ = I, the diagonal step; a full-rank probe from step 1);
   `--lowrank_stagger S` refreshes pairs in S phases. Checkpoints from before the change resume
   (their stored probe is used until the pair's next refresh): an A/B resume of the k = 32 step-8500
   checkpoint, old vs new code, 60 steps across a refresh, matched train loss within 8e-5.
   Optimizer-only peak, A6000 (`scripts/bench/optim_step_time.py`): k = 256 9.1 -> 7.7 GiB,
   k = 64 7.1 -> 6.7 GiB (diagonal 6.0), i.e. extra state 3.1 -> 1.7 GiB and 1.1 -> 0.7 GiB;
   stagger 5 cuts the k = 256 refresh spike from ~3.6 s to ~1.1 s at the same mean. bf16 U/Ny not
   done (the EMA sketch needs fp32; bf16 U would need mixed-precision application).
   H100 end-to-end numbers after the change: `slurm_pending/bench_lowrank_h100_v2.sbatch`.
4. Kernel work (grouped GEMMs, fused diagonal scalings).
5. Current-sample innovation (b5b024c, `--lowrank_innovation current|previous`, `--lowrank_rank 0`
   for a diagonal history): the step's metric is β Q̂_{t-1} + (1-β) X_tᵀX_t with X_t = C_B^-1/2 g_A/√r,
   no extra persistent state. Prior: small gain — with β = 0.99 the newest sample is 1% of the EMA
   mass, it is built from the gradient it preconditions (msign(X Q̃^-1/2) keeps X's singular vectors,
   so the effect is a reweighting of the current row span), and freshness has not mattered
   (live K = frozen K; refresh 200 ≥ 50). Plan: k = 0 + current at lr 3e-3 / 1e-2 / 3e-2 against
   diagonal 1.70×, and k = 0 + previous at 1e-2 (separates self-damping from correlation).
   Rank-k history + innovation only if k = 0 + current approaches k = 32's 1.83×.
   Optimizer-only A6000 bench: diagonal 0.230 s/step, + innovation 0.466 (eigh: 1.43, 80% eigh;
   now Gram NS + Cholesky + a λ_max power iteration), k = 256 0.298. The metric is normalized by
   λ_max of the SUM and damped relative to it (f03b021); damping at the history's scale made C
   indefinite at step 1 (history ~1e-12). 60-step smokes at lr 1e-2, eval at 20/40/60: current
   0.6845/0.6833/0.6844, previous 0.6754/0.6774/0.6800, diagonal 0.6809/0.6816/0.6850.
   **Dropped before running (user decision, 2026-09-28):** low expected effect, and the four
   9000-step cells would compete in the queue with the compact run and the H100 benchmark.
   The implementation stays (flag off by default).
6. Low-bit U. Extra state at k = 256 is three fp32 tensors (Σ d = 704,512): U 0.67 GiB, the
   sketch Ny (d x 320) 0.84 GiB, probe columns G (d x 64) 0.17 GiB; total 1.68 GiB (measured
   +1.7). G is deterministic in (pair, side, refresh step) and can be regenerated instead of
   stored. U at 8 bits saves 0.50 GiB, at 4 bits 0.59. Ny is an EMA and is the largest item.
   Offline (`scripts/diag/quantize_lowrank_u.py`, k = 256 step-9000 checkpoint, 12 pairs x 2
   sides; `results/kron_headroom/quantize_u_k256_step9000.json`): relative error of the d-side
   direction vs fp32 U, median (max): bf16 0.16% (0.29%), int8 with 64-row block scales 0.59%
   (0.99%), fp8 e4m3 per-column 2.5% (4.5%), int4 64-row blocks 10.6% (17.5%). Scale reference:
   dropping the rank-k part entirely moves it 55% (79%). Re-orthonormalizing V (VᵀV)^-1/2 changes
   each by < 7% of its value, so quantization error here is not loss of orthogonality.
   **Built: `--lowrank_state compact`** (c95ac32 + bf16 sketch): int8 U with 64-row block scales,
   G regenerated per step from a per-pair CUDA generator (seed = pair, side, last refresh step),
   Ny stored bf16 (updates formed in fp32, rounded once); transients capped at one shape group.
   Optimizer-only A6000 bench (`scripts/bench/optim_step_time.py`, same toy LoRA model, persistent
   = allocated after a step): AdamW 3.36 GiB, diagonal PoLoRA 2.81, k = 256 fp32 state 4.49,
   k = 256 compact 3.41 (i.e. +0.60 over diagonal, +0.05 over AdamW); step 0.297 -> 0.315 s.
   60-step production-chain smoke (k = 256, refresh 20, lr 1e-2): eval 0.6810/0.6583 at steps
   20/40 vs fp32 state 0.6812/0.6582. 9000-step A/B vs k256_ref200 (2.04x): job 7128550.
7. Sketch update stride and bf16 Ny, offline (`scripts/diag/sketch_stride.py`, one refresh-200
   cycle on the recorded stream, layer 7, 14 sides; `results/kron_headroom/sketch_stride_step8000.json`).
   Median closure at k = 256 (oracle 0.750): stride 1 fp32 0.688, bf16 round-to-nearest 0.684,
   bf16 stochastic 0.685; stride 2 0.684; stride 4 0.672 (gate_B 0.347 -> 0.309); stride 8
   0.656 (worst side negative). At k = 64 stride 4 costs 0.004. The 512-wide v_B at k = 256 is
   the known weak side in every arm (0.256 at stride 1). So bf16 Ny is free (no stochastic
   rounding needed); stride 2 is near-free; stride 4 would need a training check at k = 256.
   2026-11-24, polon stream (production b128 one-sided k256, resumed at step 562, steps 563-862, layer 7;
   cold-start exact EMA, reseed 100, one 200-step cycle; `results/kron_headroom/sketch_stride_polon_b128_step562.json`;
   per pair `scripts/diag/sketch_stride.py --stream_dir /mnt/ceph/users/nghosh/lora_query_dump/stream_polon_llama32_openmath_r256_b128_step562_L7
   --n_steps 300 --reseed 100 --pairs <i> --strides 1,2,4,8,16 --alt_strides 1,2,4 --stores fp32,sum,core,fp32_p32,fp32_p16
   --ps 32,16 --no_tails --ks 64,256`, then `--merge`). Median closure / worst side, k = 256 (oracle 0.731):

   | arm | s = 1 | 2 | 4 | 8 | 16 |
   |---|---|---|---|---|---|
   | stride (fp32) | 0.623 / 0.232 | 0.612 / 0.210 | 0.599 / 0.133 | 0.581 / 0.004 | 0.548 / −0.252 |
   | sum | 0.623 / 0.232 | 0.615 / 0.156 | 0.600 / 0.027 | 0.580 / −0.142 | 0.540 / −0.250 |
   | core (k x k core + Gaussian block) | 0.592 / 0.148 | 0.585 / 0.133 | 0.579 / 0.073 | | |
   | p = 32 | 0.622 / 0.288 | 0.611 / 0.271 | 0.599 / 0.241 | | |
   | p = 16 | 0.622 / 0.288 | 0.611 / 0.271 | 0.599 / 0.241 | | |

   Worst side is v_B (d = 512) for stride / sum / core, gate_B for p = 32 / 16 (v_B rises 0.232 -> 0.343 -> 0.398
   as p drops 64 -> 32 -> 16; other sides move < 0.002). k = 64 (oracle 0.466): stride and sum both 0.467 / 0.465
   / 0.463 / 0.458 at s = 1 / 2 / 4 / 8, 0.409 vs 0.415 at s = 16; core 0.453 at s = 1, 2, 4; p = 32 / 16 equal fp32.
   So "sum" does not make larger strides cheaper (equal median, worse worst side at s = 2-8); core costs 0.03
   at k = 256 (its ΩᵀY is not PSD: the pseudo-inverse fallback ran on 11 of its 84 (side, k, s) fits); p = 16 is free.
8. Hybrid (dense P, Q on sides <= 2048, rank-k on the 8192 sides): the trained dense-narrow arm
   (`kron_rotdiag_llama32_openmath_r256_9k_narrow_lr3e-2`, lr 3e-2 only) is 2.15x, i.e. 47% of
   the diagonal (1.70x) to dense (2.66x) speedup gap, vs 2.07x for rank-256 everywhere
   (`scripts/diag/rotdiag_speedups.py`). Its H100 step time is in the v4 benchmark
   <= 2048), which is also the first overhead-vs-AdamW measurement.
9. **Wall-clock speedup vs AdamW** (`scripts/diag/wall_speedups.py <bench dir>` = step speedup
   x AdamW s/step / arm s/step, both step times from one benchmark job, steps 100-300;
   `leaderboard.wall_speedup_from_frac`, `timing.steady_state_s_per_step`). Provisional, L40S
   (eval partition, node shared with a training job; `results/bench/lowrank_l40s_v4`):

   | arm | s/step | vs AdamW | step speedup | wall speedup |
   |---|---|---|---|---|
   | AdamW | 2.182 | — | 1.00x | 1.00x |
   | diagonal PoLoRA | 2.310 | +5.9% | 1.70x | 1.61x |
   | k = 64 refresh 200 compact | 2.358 | +8.1% | 1.88x (from k = 64 refresh 50 fp32) | 1.74x |
   | k = 256 refresh 200 fp32 | 2.375 | +8.9% | 2.04x | 1.87x |
   | k = 256 refresh 200 compact | 2.378 | +9.0% | (run in progress) | — |
   | dense P, Q on sides <= 2048 | 2.639 | +21.0% | 2.15x (lr 3e-2 only) | 1.78x |

   **H100 PCIe** (target hardware, `results/bench/lowrank_h100_v4`, job 7129209): AdamW 1.385
   s/step; diagonal 1.470 (+6.1%, 1.60x wall); k = 64 refresh 200 compact 1.502 (+8.4%, 1.74x
   wall, step speedup from its refresh-50 fp32 run); k = 256 refresh 200 fp32 1.507 (+8.8%,
   1.87x wall); k = 256 refresh 200 compact 1.519 (+9.7%; step speedup from its run in
   progress). Peak memory: AdamW 25.88 GiB, diagonal 25.35, k = 256 compact 25.95, k = 256 fp32
   27.03, dense <= 2048 29.91. Dense P, Q on sides <= 2048: 1.939 s/step (+40.0%), so 1.54x wall
   -- below diagonal PoLoRA (1.60x) on H100, although it is 2.15x in steps. The low-rank arms
   are within ~1 point of the L40S; the dense arm's cost is hardware-dependent (+21% on L40S).
      Memory per LoRA parameter (compact state): AdamW 8 bytes; diagonal PoLoRA ~4; the rank-k
   part adds ~(3.06 k + 128)/r (int8 U 1.06 k, bf16 sketch 2 (k + 64), per unit side width),
   so **k = r gives total state ~7.6 bytes/parameter, about AdamW's** -- now the default
   (fa73c93: `--lowrank_rank` defaults to `--lora_r`, `--lowrank_refresh_every` to 200).
   k = 512 = 2r (~10.6 bytes/parameter, 1.3x AdamW) at lr 1e-2 / 3e-2 is running to locate the
   frontier past AdamW-sized state (jobs 7131059, 7131061; eval L40S).
      The hybrid's extra step speedup does not pay for its step time: 1.78x wall vs 1.87x for
   rank-256 everywhere. H100 numbers (target hardware) replace these when
   `results/bench/lowrank_h100_v4` lands.

Goal: the implementation of PoLoRA with a diagonal + rank-k metric (in place of
the diagonal P, Q) that is Pareto-optimal in **performance** (speedup vs AdamW)
and **overhead** (persistent optimizer state, refresh workspace, step time).
Dense P, Q is the oracle ceiling, not a candidate (quadratic state).

Workload for every number below unless stated: Llama-3.2-1B, OpenMathInstruct-2,
r = 256, global batch 16, 9000 steps, `packed_v1.1`. Speedup = 1 / `reach_fraction`
of AdamW's final loss 0.3835 (AdamW lr 1e-4), via `lora_playground.leaderboard`.
Offline numbers: the dense lr 1e-2 run's metric (checkpoint step 7000 or 8000, or the
300-step stream recording from step 8001, layer 7); "closed" = 1 - KL(Q‖Q̂)/KL(Q‖diag Q).

## Candidate space

| axis | values |
|---|---|
| rank k | 32, 64, 128, 256 |
| estimator of the rank-k part | dense EMA (oracle), frequent directions (FD) with ℓ rows, Nyström, block-PAST subspace tracker |
| refresh | every 50 steps (current oracle arms) or every 500 with the metric frozen in between |
| refresh mode | continuous estimator, or a ~50-step window seeded from the previous rank-k factors |

The truncation is the same in every arm: the KL-selected diag + rank-k of the
estimate (`RotatedCurvatureWhitenLoRA._truncate_diag_lowrank`), with the exact
diagonal EMA.

## Overhead model (Llama-3.2-1B)

Σ side widths over all 112 LoRA pairs = 704,512 (per layer: A sides 6×2048 + 8192,
B sides 2048+512+512+2048+8192+8192+2048). r = 256 LoRA parameters = 180 M.

| component | numbers | vs LoRA params |
|---|---|---|
| diagonal PoLoRA metric | 0.7 M | ≈ 0 |
| rank-k factors (persistent) | k × 0.70 M: k=64 → 45 M, k=256 → 180 M | 0.25× / 1× |
| FD sketch, ℓ = 4k | 4 × the rank-k factors | 1× / 4× |
| block-PAST tracker, l = k (+p) | ≈ the rank-k factors | 0.25× / 1× |

If the estimator only runs during a refresh window, its workspace is temporary and
the persistent state is the rank-k factors alone.

## Evidence so far

### Training (9000 steps)

| arm | best lr so far | speedup | final loss | bracketed? |
|---|---|---|---|---|
| diagonal PoLoRA | 1e-2 | 1.70× | 0.3656 | yes |
| oracle diag + rank-64, refresh 50 | 1e-2 | 1.95× | 0.3604 | no (3e-3, 3e-2 queued) |
| oracle diag + rank-256, refresh 50 | 1e-2 | 2.09× | 0.3573 | no (3e-3, 3e-2 queued) |
| dense P, Q (oracle ceiling), refresh 50 | 3e-2 | 2.66× | 0.3517 | 1e-1 extension running |

Source: `python scripts/diag/rotdiag_speedups.py` (the canonical loader, `leaderboard.reach_fraction`).

### Offline: estimator fidelity (k = 256, layer 7, stream recording)

| estimator | state | closed, as % of the oracle's | λmax vs oracle |
|---|---|---|---|
| FD, ℓ = 2k | 2dk | 58–100% (worst: gate/up B 8192, o/down B) | inflated (e.g. down_A 9.5 vs 6.4) |
| FD, ℓ = 4k | 4dk | ≥ 90% on 12 of 14 sides; gate_B 72%, up_B 90% | ≈ oracle |
| FD, whitened samples | same | never better than raw | worse on k_B |
| Nyström, ℓ = k + 64, warm, continuous, raw | 2ℓd | ≈ oracle on 2048 sides; gate_B 81%; λmax up to 5.5 vs 3.4 (q_B) | slightly inflated |
| **Nyström, ℓ = k + 64, warm, continuous, whitened** | 2ℓd | **≥ 95% on 12 of 14 sides** | ≈ oracle |
| Nyström, cold (Gaussian probe) | 2ℓd | 78–90% on 2048 sides | — |
| Nyström, 50-step window from zero | temporary | 62–83% (window too short) | — |
| every Nyström variant on the 512-wide k_B / v_B at k = 256 | | k_B 92%, **v_B 29%** (the KL-selected directions include small eigenvalues a top-eigenspace sketch cannot see; FD matched only because 4k rows > d) | |
| block-PAST tracker, l = k (+64) | ≈ dk | 55–83%; **λmax 30–215** vs 3–4 | dropped |
| KL-objective Grassmann tracker, U ← orth(U + η(I-UUᵀ)RU(I-T⁻¹)) | ≈ dk | **worse than diagonal** at every η tried (per-step 0.03/0.1/0.3, per-50-step 0.3/1.0): closed -0.5 to -20; λmax 14-1563 | dropped: the (I - T⁻¹) term chases noisy small projected eigenvalues |
| same, U frozen for the 300 steps (K = UᵀRU live) | ≈ dk | 57-86% on 2048 sides | a stale rank-k subspace loses, unlike the stale dense basis |
| **Nyström re-seeded every 50 steps, whitened** (what training executes) | 2ℓd | ≈ continuous Nyström: ≥ 94% on 12 of 14 sides (q_A 0.77 vs 0.77, gate_B 0.34 vs 0.36); 512-wide v_B at k = 256: -0.35 | ≈ oracle |

Sources: `results/kron_headroom/sketch_lowrank_variants_step8000.log`,
`nystrom_lowrank_step8000.log`, `subspace_track_step8000.log` (9 of 14 sides; stopped once
decisive), `kl_track_step8000.log`, `nystrom_reseed_step8000.log`.
Rule that follows: probe width ℓ = min(k + p, d); a side with k ≥ d/2 keeps its exact
dense EMA (at d = 512 that is 0.26 M numbers).

### Ruled out (not diag + low rank; kept for the record)

Sparse inverse Cholesky (hidden sides need m = 16 blocks ≈ 23% of d² to tie
rank-256; reordering by `bisect_perm` changes closure by ≤ 0.02),
sums of Kronecker products (K = 16 closes ≤ 0.12), Monarch / Kronecker rotations,
online trackers of Q⁻¹Mᵀ, top-k head + msign tail (worse than diagonal in training).
Sources: `results/kron_headroom/{sparse_kron_screen,sparse_ic_bisect,structured_rotation,action_replay}_*`.

### Training smokes (production data, Llama-3.2-1B, r = 256, k = 256, micro-batch 1, 60 steps, refresh 20, A6000)

| arm | eval loss at steps 20 / 40 / 60 | peak memory |
|---|---|---|
| oracle (dense EMA) | 0.6809 / 0.6589 / 0.6469 | 42.0 GB |
| FD, 1024 rows + exact diagonal | 0.6808 / 0.6569 / 0.6459 | 30.1 GB |
| whitened Nyström, 320 columns | 0.6807 / 0.6590 / 0.6484 | 29.1 GB |
| **kl-lowrank-polar-lora** k = 256, p = 64 (efficient implementation) | 0.6809 / 0.6584 / 0.6501 | 15.9 GB |
| kl-diag-polar-lora (reference) | 0.6809 / 0.6816 / 0.6850 | 12.7 GB |
| kl-lowrank-polar-lora k = 256, live spectrum | 0.6812 / 0.6582 / 0.6500 | — |

Correctness only (local card, 60 steps); not a performance number. Indicative overhead on the
A6000 at micro-batch 1: kl-lowrank-polar-lora k = 256 runs at 1.3-1.4k tok/s against
kl-diag-polar-lora's 2.1k, i.e. about +0.5 s of optimizer time per step, a cost that does not
scale with batch; the H100 benchmark at the production batch (`slurm_pending/bench_lowrank_h100.sbatch`,
results in `results/bench/lowrank_h100/`) is the number to quote.

### Final 9000-step results so far (`python scripts/diag/rotdiag_speedups.py`)

Speedup vs AdamW (final loss), single seed; σ ≈ 0.0017 at 9000 steps.

| arm | lr 3e-3 | lr 1e-2 | lr 3e-2 |
|---|---|---|---|
| diagonal PoLoRA | 1.47× (0.3732) | **1.70× (0.3656)** | 1.28× (0.3784) |
| oracle rank-64 (harness) | running | 1.95× (0.3604) | running |
| oracle rank-256 (harness) | running | 2.09× (0.3573) | running |
| dense P, Q (harness) | — (0.3839) | 2.08× (0.3568) | **2.66× (0.3517)** |
| kl-lowrank-polar-lora k = 64 | 1.14× (0.3787) | **1.88× (0.3620)** | 1.81× (0.3627) |
| kl-lowrank-polar-lora k = 64, live spectrum | — | **1.88× (0.3614)** | — |
| kl-lowrank-polar-lora k = 256 | 1.14× (0.3790) | 2.01× (0.3589) | **2.07× (0.3582)** |

- kl-lowrank-polar-lora k = 256 reaches 2.07× (lr 3e-2) against the oracle rank-256's 2.09× at
  lr 1e-2 (the oracle's 3e-2 point is still running): the efficient implementation keeps
  essentially all of the oracle rank-256 gain at its best lr.
- k = 256 is bracketed on 3e-3 but not above: 3e-2 beats 1e-2 by 0.0007 (0.4σ), so its best lr
  may be ≥ 3e-2; a 1e-1 point is needed.
- k = 64 is bracketed at 1e-2 (1.88×); the live spectrum at 1e-2 gives the same 1.88×.

### Interim training read (PROVISIONAL: step-matched, runs still in flight, single seed)

Eval loss, lr 1e-2 unless noted; regenerate with the loader query behind
`scripts/diag/rotdiag_speedups.py` (widen its ARMS to kl-lowrank-polar-lora).

| arm | step 2500 | step 4000 |
|---|---|---|
| diagonal PoLoRA | 0.4105 | 0.3936 |
| kl-lowrank-polar-lora k = 64 | 0.4061 | 0.3898 |
| oracle rank-64 (harness) | 0.4048 | 0.3885 |
| kl-lowrank-polar-lora k = 256 | 0.4043 | — |
| oracle rank-256 (harness) | 0.4023 | 0.3858 |
| dense P, Q, lr 3e-2 (ceiling) | 0.3951 | 0.3782 |

- kl-lowrank-polar-lora keeps ≈ 75-77% of the oracle rank-k gain over diagonal at both steps.
- lr brackets so far point to 1e-2 as interior for oracle rank-64 / rank-256 and kl-lowrank k = 64
  (3e-3 clearly worse; 3e-2 behind by 0.001-0.007); dense is bracketed (1e-1 worse than 3e-2).

### Run incidents (what they cost, what fixed them)

- kl-lowrank-polar-lora could not resume from a checkpoint (U grew from d x 0 to d x k at the first
  refresh; load restores by copy_). Hit k32, k128, k256_ref200 and k64 lr 1e-2 at a requeue; fixed
  in a9ffb08 (fixed-shape U, K; regression test in tests/test_checkpoint.py). All four resume from
  their ceph checkpoints; no steps lost.
- The kl-rotdiag harness (dense d x d state) exceeds 160 GB of host memory at steps 4500-6000
  (seff: 163 GB of 160 GB; the step shows OUT_OF_MEMORY while the job reports COMPLETED). The
  oracle rank-k bracket runs are resubmitted at 300 GB host memory from their checkpoints
  (`slurm_pending/*_mem300.sbatch`). kl-lowrank-polar-lora is unaffected.

## Open questions, in order

1. **Oracle ceiling of rank-k after lr tuning.** Jobs: rank-256 3e-3 (7122128),
   rank-256 3e-2 (7122144), rank-64 3e-3 (7122130), rank-64 3e-2 (7122146).
2. **Best estimator offline**: FD 4k vs Nyström vs block-PAST at k = 64, 256.
3. **Estimator in training**: each estimator's arm vs the oracle arm at the same k and
   lr 1e-2, 9000 steps: `9kp_fd4k_k64`, `9kp_fd4k_k256` (submitted), `9kp_nysw_k64`,
   `9kp_nysw_k256` (submitted). Flags: `--basis_sketch_rows` (FD) and
   `--basis_nystrom_cols` + `--basis_nystrom_whiten`; both are tested equal to the dense
   EMA at full size.
4. **Refresh cadence and window**: does refresh 500 + frozen metric + a 50-step
   estimator window match refresh 50 for rank-k (it did for dense: 0.4054 vs 0.4054
   at step 2000)?
5. **Efficient implementation in training**: `lowrank_llama32_openmath_r256_9k_k{64,256}`
   (kl-lowrank-polar-lora, lr 1e-2, refresh 50, 9000 steps), submitted; plus lr brackets
   `..._k64_br`, `..._k256_br` (3e-3, 3e-2), the k curve `..._k32`, `..._k128`, the refresh-cost
   arm `..._k256_ref200`, and the live-spectrum arms `..._k64_live`, `..._k256_live`
   (K = diag(UᵀRU) kept live between refreshes, aimed at the ≈ 25% gap to the oracle).
6. **k curve**: 32, 64, 128, 256 with the chosen estimator, each lr-bracketed.
7. **Step time** on the production GPUs (H100 / Blackwell) for each Pareto point,
   diagnostics off.

## The efficient implementation

`kl-lowrank-polar-lora` (`LowRankCurvatureWhitenLoRA`, commit c4eaee2): the metric per side is
Q̂ = D^1/2 (I + U (K - I) Uᵀ) D^1/2 with D PoLoRA's live damped diagonal and U (d x k), K
(diagonal, k) from the whitened re-seeded Nyström sketch, refreshed every
`--lowrank_refresh_every` steps. Applied through three hooks in PoLoRA's product step
(Grams, whitening, un-whitening): O(r d k) per step, nothing d x d. Unit tests
(`tests/test_lowrank_curvature_whiten.py`) check the Grams and the direction against dense
references and equality with kl-diag-polar-lora before the first refresh.
The harness arms (`kl-rotdiag-polar-lora`) remain the performance reference; they cannot
measure overhead, since they store and apply the metric as a dense d x d rotation and run
two d x d eigendecompositions per side per refresh.

Persistent state per side: U (dk) + K (k) + probe Om and sketch Ny (2 d l, l = k + p) +
Dw (d). Wrapper: `scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh`.

Exact overhead on Llama-3.2-1B (r = 256, p = 64; k capped at d/2 per side), computed from the
implementation (sketch feed 2 r d l + metric application ≈ 5 r d k flops per side per step):

| k | state (numbers) | vs LoRA params (180 M) | fp32 | extra optimizer flops / step | same state without storing Om |
|---|---|---|---|---|---|
| 32 | 159 M | 0.88× | 0.59 GiB | 0.06 TFLOP | 92 M |
| 64 | 227 M | 1.26× | 0.85 GiB | 0.10 TFLOP | 137 M |
| 128 | 362 M | 2.01× | 1.35 GiB | 0.18 TFLOP | 227 M |
| 256 | 633 M | 3.51× | 2.36 GiB | 0.35 TFLOP | 407 M |

Optimizer-only step time (`scripts/bench/optim_step_time.py`: the 112 Llama-3.2-1B pairs at
r = 256 on the GPU, random gradients, no model; A6000, a hotspot tool, not a production number),
after the batched Gram-based refresh (af70f46):

| optimizer | per-step median | refresh | mean incl. refresh every 50 | peak |
|---|---|---|---|---|
| kl-diag-polar-lora | 0.226 s | — | 0.227 s | 6.0 GiB |
| kl-lowrank-polar-lora k = 64 | 0.257 s | ≈ 1.0 s | 0.278 s | 7.1 GiB |
| kl-lowrank-polar-lora k = 256 | 0.270 s | 1.3 s | 0.331 s | 9.1 GiB |

**End-to-end step time on H100 (PCIe)**, production flags (batch 4 x 4, seq 2048, --compile,
diagnostics off), steady state = Δtrain_elapsed_sec / Δsteps between the evals at steps 200 and 300
(includes the refresh every 50 steps). Source: `results/bench/lowrank_h100/*.log`, job 7122967,
`slurm_pending/bench_lowrank_h100.sbatch`.

| optimizer | s/step | tok/s | step-time overhead vs diagonal | peak memory | eval loss at step 300 |
|---|---|---|---|---|---|
| kl-diag-polar-lora | 1.483 | 22,099 | — | 25.3 GiB | 0.4924 |
| kl-lowrank-polar-lora k = 64 | 1.526 | 21,472 | +2.9% | 26.3 GiB (+1.0) | 0.4867 |
| kl-lowrank-polar-lora k = 256 | 1.546 | 21,191 | +4.2% | 28.3 GiB (+3.0) | 0.4852 |
| kl-rotdiag harness, oracle rank-256 (dense d x d storage) | 3.700 | 8,857 | +150% | 53.9 GiB | 0.4838 |

The refresh was 5.3 s at k = 256 before af70f46 (60% tall-matrix SVD, 24% Householder QR, replaced
by l x l Gram eigendecompositions and Cholesky-QR; identical result).

The model's forward + backward at the production batch is ≈ 244 TFLOP per step, so the extra
arithmetic is < 0.15%; a measured slowdown is implementation overhead (per-pair loops, small
GEMMs, Cholesky factorizations). Om is redundant state: its first k columns are U and the rest
is regenerable from the seed, so a production version stores only U, K, Ny and the diagonals.

## Decisions

- Dense P, Q is the oracle, not the product (2026-09-27).
- Whitening the sketch input: dropped (never better offline).
- FD ℓ = 2k: too lossy; ℓ = 4k is the FD default if FD is chosen.
- Block-PAST: dropped (λmax 10-60x the oracle's).
- KL-objective Grassmann tracker: dropped (worse than diagonal at every step size tried).
- A rank-k subspace must be re-estimated continuously: frozen for 300 steps it keeps 57-86%
  of the oracle's closure, and a 50-step Nyström window from zero keeps 62-83%.
- Estimator: whitened Nyström at ℓ = k + 64, re-seeded every refresh (one third of FD-4k's
  state at k = 256, same fidelity offline). The 512-wide sides at k = 256 are the known weak
  spot: the offline truncation there picks directions outside the sketch;
  kl-lowrank-polar-lora selects only within the sketch's span and caps k at d/2 (unverified
  on those sides until the training arms report).
