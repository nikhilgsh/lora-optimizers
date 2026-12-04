# Predictions (written before the runs they cover)

Metric: per-side min over coordinates of the unfloored margin (x + θ - h)/θ, refreshes 1-4 (every 20 steps).

## d = 8192, arms a-f (written after the d=2048 table, before the d=8192 table)
- fp32: >= +1 at all refreshes.
- (a) bf16 RN: collapses from refresh 2-3, more negative than at 2048 (x/θ is about 3.4x larger): min << -100 by refresh 3.
- (b) bf16 SR: collapses too (2048 already showed that noise, not only bias, is amplified); about as bad as (a).
- (c) resid8: >= +0.5 at all refreshes.
- (d) resid4 RN: catastrophic from refresh 1.
- (e) resid4 SR: negative early, more negative than at 2048; improves as U aligns, still < 0 at refresh 4.
- (f) bf16 + guard: >= +0.5.

## Arms g, h, i (and the controls cq, eq) at d = 2048 and 8192: compact state, int8-dequantized U' as the step reads it,
## the optimizer's own `_ny_set` / `_ny_ema` / `_ny_get` (resid stores), SR patched into `_q8` for the 7-level residual only.
- cq (resid8, int8 U'): same as (c) within ~0.1; the C/R split is exact for any U, so U's int8 error should not matter.
- eq (resid4 SR, int8 U', no warmup): same as (e).
- (g) resid4 SR + warmup refreshes (1, 2, 4, 8, 16, then every 20): better than eq at the step-20 refresh because U is aligned,
  but SR noise times x/θ remains: min about -1 to 0 at 2048 and < 0 at 8192.
- (h) resid4 SR + guard: >= +0.5 at both d (the guard clips the over-estimates that the noise creates).
- (i) resid8 + guard, int8 U': >= +0.8 at both d.

## Arm (j): residual-diagonal tail Ψ = max(ẑ + θ, θ), ẑ = z / max q (written before any (j) run)
z (fp32 d-vector per side) = EMA_cb over steps of Σ_rows (Ψ^1/2 (I - U'U'ᵀ) Ψ^-1/2 g_row)², i.e. the rows' residual off
the DEPLOYED head span (U' in Ψ coordinates), mapped back to raw units. Staleness: accepted (z is not reset at a refresh;
z is projected off the head deployed while each row arrived). Before the first refresh U' = the random init U0.
Metric (the margin is ≥ 1 by construction for (j), so it is not informative): ρ_i = diag(Σ̂)_i / (x_i + θ), with
diag(Σ̂) = Ψ ∘ (1 + Σ_j U'_ij² (K'_j - 1)) from the stored U', K', Dw.
- (j) fp32: ρ > 1 at head coordinates at refresh 1 (double counting: z is projected off a random head, so ẑ ≈ x, and the
  new head adds on top), up to ~2; at refreshes 2-4 the median ρ is within ~10% of 1 and max ρ falls toward ~1.3.
- (j) with bf16 RN, resid8, resid4: Ψ never below θ and no collapse; ρ within a few % of (j) fp32 at each refresh
  (no x - h cancellation). Remaining sensitivity enters only through the head (K', U').

## Arms k, l, k+l (unguarded; compact state, int8 U', optimizer's own _ny_set/_ny_ema) — written before running
Block check: within a 64-row block of the residual R = Ny - U'C (Dw coordinates), max row-amplitude / median row-amplitude:
predicted median over blocks ~5-20x at refresh 2+ (rows with x/θ-scale whitened mass set the block step).
- (k) dense bf16 RN in interval 1, resid after refresh 1:
  resid8: margin >= 0 at 2048, about 0 to slightly negative at 8192; step error ~ (a)'s ~0.2-0.3.
  resid4+SR: negative at 8192 (min ~ -10), better than eq; step error > 0.4.
- (l) per-row residual scales (d fp32 scales per side), resid from step 1:
  resid8: healthy at 2048, mildly negative at 8192 at refresh 1 only; resid4+SR: still negative at 8192.
- (k)+(l): resid8 >= +0.5 at both d with step error within ~1.5x of the fp32 re-draw spread; resid4+SR around 0 at 8192,
  step error ~2-3x the spread.

## Real captured rows (rows562_seed21; B128 steps = means of 8 random B16 batches) — written before running
- (a) bf16 RN: step error at refresh 1 far above synthetic (>= 0.5 at d=8192), since real refresh-1 margins are ~-12 median.
- (k) resid8: refresh 1 = (a) (bf16 interval 1, damaged); refresh 2+ recovers toward (c)'s level once resid8 carries the sketch.
- (c) resid8 from step 1: refresh 1 bad (random U, residual carries the mass), improving later.
- (m) fp32 interval 1 then resid8: refresh 1 = fp32 (error = 0 vs fp32 ref apart from nothing); refresh 2+ within ~1.5-2x of the
  probe re-draw spread; best arm at refreshes 2-4.
- d=512: all arms closer to fp32 than at d=8192.

## Real rows, follow-ups (written before running)
(1) Horizon, d=512, 12 refreshes (rows cycled: 240 steps drawn from 112 B16 batches): (m) drifts slowly and plateaus at
    ~0.05-0.08 median step error, staying well below (a) (~0.15-0.2); (a) stays roughly flat with negative margins.
(2) (n4): fp32 dense to an early refresh at step 4, then resid8. U' from 4 steps is less aligned, so the residual carries
    more mass in the next interval: step error between (m) and (c), ~0.05-0.1 at refreshes 1-4 (scored at steps 20..80).
    (n1): refresh at step 1 from that step's rows alone (the fp32 sketch can be formed on the fly, no persistent buffer),
    then resid8: worse than n4, ~0.1. Peak state: n4 holds an fp32 d×l buffer for 4 steps (same peak bytes as (m),
    shorter); n1 needs no persistent fp32 buffer (peak = resid8 + one step's transient).

## End-to-end real optimizer, compact vs fp32 state, nonstationary grads (written before running)
Prediction (low confidence): reading the code, the observe probe (`lr[side][0]`, `_G`) and the refresh probe (`_U(s)`,
`_G`) come from the same dequantize / regenerate functions, so no probe mismatch. If compact gives r > 1 at refresh 1 it
will bisect to (i) bf16 Ny, amplified by the nonstationary scale; (ii) U precision and (iii) the probe source will not
matter. fp32 state: r <= 1 + 1e-3.

## Arm (o): resid8 from step 1 with the split basis tracked by block power steps in interval 1 (written before running)
Implementation note: the sketch's probe must stay fixed within an interval (Ny = R Ω for one Ω), so (o) tracks the SPLIT
basis V only (V <- orth(Ny[:, :k]) every s steps, store re-split onto V); the probe stays [U0 | G], and U0 is regenerable
from its seed, so V can live in the int8 U slot (no extra state). Changing the probe itself mid-interval would make Ny
mix two probes, so the Nyström would be wrong.
- Real step-562 rows (stationary resamples): (o1) and (o4) within 1.5x of (m) on step error at refreshes 1-4, margins as
  fp32; the 12-refresh horizon tracks (m).
- e2e strong moving head: (o1) ≈ (m); (o4) slightly worse.
- Re-quantization error after 20 re-splits: ~1e-2 relative to the exact fp32 sketch (vs ~3e-3 for bf16 dense).
- Overlap ‖VᵀQ‖²/k of V at step 20 with the refresh-1 head (raw coordinates): >= 0.9.
- (n1)/(n4) question: on stationary real rows the step-4 sketch head overlaps the step-20 head at >= 0.8, so the head is
  determined early enough; (n4) failed because its split basis was frozen at step 4 while the sketch's own range kept
  sharpening (tracking fixes it), not because early rows carry no information about the head.
- Cost: one re-split = 2 d k l (projection) + 2 d k l (reconstruction) + QR 2 d k²; at d=8192, k=256, l=320 about 3.8 GFLOP,
  comparable to one sketch increment at r=256 (2·2·r·d·l ≈ 2.7 GFLOP); s=4 adds ~35%, interval 1 only.

## (n4-Dw1) and the (m) drift split (written before running)
- n4: refresh at step 4 (Dw -> Ψ·qmax, probe -> [U'_4|G], re-seed), then resid8 on U'. n4dw1: the same step-4 head, but
  Dw stays 1, the probe stays [U0|G] and no re-seed; the dense step-4 sketch is split onto V = orth(Ψ_4^1/2 U'_4) (the
  head in raw coordinates) and resid8 runs on that frozen V to step 20. Prediction: n4dw1 << n4 on real d=512 (close to
  o4, ~0.1), i.e. the Ψ re-base is what hurt; on the synthetic moving head n4dw1 stays poor (frozen V can't follow).
- (m) at refresh 8, head part (Ψ_fp32 + head_m) vs tail part (Ψ_m + head_fp32): the head part carries most of the error
  (the int8 residual's error enters through the Nyström head; the tail is a diagonal fit, robust).
