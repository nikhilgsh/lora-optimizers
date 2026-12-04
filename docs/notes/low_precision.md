# Low-precision state of the optimizer families

This note lists, for each optimizer family in `lora_playground/optim.py`, every persistent state tensor, the precision
knobs that exist for it, what has been measured about each low-precision option, and the known failure modes.

It serves one design target: 4-bit storage for the large states (d × k, d × l, r × d, d × d) and fp32 only for the
small ones (d, k², k·l). The closing table gives, per state tensor, the lowest precision with evidence that it is safe.

## Conventions

- **Sizes are per side of one LoRA pair**, with these symbols:

  | symbol | meaning | value used for bytes |
  |---|---|---|
  | d | side width (d_in on the A side, d_out on the B side) | 512, 2048, 8192 |
  | k | rank of the low-rank d-side part | 256 |
  | p | probe oversample | 64 |
  | l = k + p | sketch width | 320 |
  | r | LoRA rank | 256 |

  Every Llama-3.2-1B width is a multiple of 64, so block-scale counts are d/64.
- **Bytes** are shape × element size at the allocation line cited.
- **pair_state keys.** The polon store holds one stacked tensor per (shape group, side), and `pair_state[i]` holds views
  named `lr<name>_<side>`, e.g. `lrUq_A` (`optim.py:6089-6092`).
- **Evidence levels** in the closing table: *offline* (a recorded gradient stream, one refresh cycle), *CPU emulation*
  (the optimizer's own code on CPU, synthetic or captured rows), *GPU smoke* (≤ 80 training steps), *training*
  (≥ 1000 steps).

Three accuracy metrics recur:

- **closure** c = 1 − KL(fit) / KL(diagonal fit), the KL divergence of the KL-selected diagonal + rank-k fit from the
  true EMA at the scored step, relative to the diagonal fit's (`scripts/diag/sketch_stride.py` docstring). Higher is
  better, and the oracle (exact EMA) sets the ceiling.
- **FA margin** m_i = (x_i + θ − h_i) / θ, defined in Section 2.
- **step error** e = ‖Σ̂⁻¹G − Σ_ref⁻¹G‖_F / ‖Σ_ref⁻¹G‖_F on fresh gradient rows G, with Σ_ref the fp32 arm's metric
  (`results/polon_fa_tail/lowbit/step_err_real.py`).

## 1. polon sketch store (`kl-lowrank-polar-lora`, `LowRankCurvatureWhitenLoRA`)

Per side the d-side metric is D^½ (I + U(K − I)Uᵀ) D^½. U (d × k) and K (k) are refit at each refresh from the
Nyström sketch Ny = R [U | G], the EMA of the whitened second moment applied to the probe [U | G]
(`optim.py:5640-5667`).

### State

Allocation: `optim.py:6020-6049`. Default `--lowrank_state compact`.

| tensor | key | shape | dtype | d = 512 | d = 2048 | d = 8192 |
|---|---|---|---|---|---|---|
| U codes, compact | `lrUq` | d × k | int8 | 128 KiB | 512 KiB | 2 MiB |
| U codes, `--lowrank_u_bits 4` | `lrUq` | (d/2) × k | uint8 | 64 KiB | 256 KiB | 1 MiB |
| U block scales, compact | `lrUs` | (d/64) × k | fp32 | 8 KiB | 32 KiB | 128 KiB |
| U, fp32 state | `lrU` | d × k | fp32 | 512 KiB | 2 MiB | 8 MiB |
| sketch Ny, compact | `lrNy` | d × l | bf16 | 320 KiB | 1.25 MiB | 5 MiB |
| sketch Ny, fp32 state | `lrNy` | d × l | fp32 | 640 KiB | 2.5 MiB | 10 MiB |
| sketch residual, resid8 / resid4 | `lrNyq` | d × l | int8 | 160 KiB | 640 KiB | 2.5 MiB |
| residual block scales | `lrNys` | (d/64) × l | fp32 | 10 KiB | 40 KiB | 160 KiB |
| sketch core C = UᵀNy | `lrNyc` | k × l | fp32 | 320 KiB | 320 KiB | 320 KiB |
| probe columns G, fp32 state only | `lrG` | d × p | fp32 | 128 KiB | 512 KiB | 2 MiB |
| spectrum K | `lrK` | k | fp32 | 1 KiB | 1 KiB | 1 KiB |
| whitening diagonal Dw | `lrDw` | d | fp32 | 2 KiB | 8 KiB | 32 KiB |
| refresh step, count | `lrgstep`, `lrnref` | 1 | int64 | 8 B | 8 B | 8 B |
| k × k cores, `ns` refresh only | `lrKc`, `lrKh` | k × k | fp32 | 256 KiB | 256 KiB | 256 KiB |
| fp16 copy of U, `--cw_step_fuse u16` | store key `Uh` | d × k | fp16 | 256 KiB | 1 MiB | 4 MiB |

Totals per side from the rows above:

| storage | d = 512 | d = 2048 | d = 8192 |
|---|---|---|---|
| compact (int8 U, bf16 Ny) | 459 KiB | 1.79 MiB | 7.16 MiB |
| compact + resid8 | 629 KiB | 1.52 MiB | 5.13 MiB |
| compact + `--lowrank_u_bits 4` + resid8 | 565 KiB | 1.27 MiB | 4.13 MiB |
| fp32 state | 1.25 MiB | 5.01 MiB | 20.03 MiB |

The fp32 core `lrNyc` does not shrink with d, so resid8 costs more than a bf16 Ny at d = 512.

Whole-model optimizer state measured on Llama-3.2-1B at r = 256 with p = 16 (`total_mb` in each file; each `+` row adds
its flags to the first row):

| configuration | MB | file |
|---|---|---|
| compact, bf16 momentum | 1212.8 | `results/timing/optstate_bytes/bf16p16.json` |
| + Rademacher probe, `--lowrank_u_bits 4` | 972.1 | `results/timing/optstate_bytes/bf16p16_rad_u4.json` |
| + Rademacher probe, `--lowrank_ny_store resid8` | 786.3 | `results/timing/optstate_bytes/nr_r8nohb.json` |

### Precision knobs

| flag | choices (default) | what it stores | defined | applied |
|---|---|---|---|---|
| `--lowrank_state` | fp32, compact (compact) | compact: U int8 with 64-row absmax scales, Ny bf16 (updates formed in fp32, rounded once), G regenerated from (pair, side, refresh step) | `train.py:1535` | `optim.py:5979-5982`, `6036-6049` |
| `--lowrank_u_bits` | 8, 4 (8) | 4: 16-level linear-2 map ±(j/7)², two codes per byte, one Björck step V ← 1.5V − 0.5V(VᵀV) per dequantization; compact only | `train.py:1519` | `optim.py:5755-5758`, `11518-11546` |
| `--lowrank_ny_store` | dense, resid8, resid4 (dense) | fp32 core C = UᵀNy plus residual Ny − UC in int8 blocks; resid4 rounds the residual to 7 levels per sign but still holds it in int8 (no packing); compact only | `train.py:1522` | `optim.py:5764-5778`, `6029-6034`, `9337-9374` |
| `--lowrank_probe` | gauss, rademacher (gauss) | rademacher: ±1/√d columns from an integer hash, formed in the step | `train.py:1515` | `optim.py:11588` |
| `--cw_step_fuse u16` | part of a comma list (off) | adds the fp16 copy `Uh` of U | `train.py:1857` | `optim.py:9264-9274` |
| `--cw_lowp_gemms sketch`, `sketch_fp16`, `sketch_fp16c` | parts (none) | GEMM operands of the sketch increment, not storage | `train.py:1837` | `optim.py:5788-5830` |

`--lowrank_refresh_core ns` requires `--lowrank_state fp32` (`train.py:2563-2567`).

### Measured

Offline closure on the production B128 polon stream resumed at step 562:

- one layer (7), all of its 14 sides; k as in the conventions; p from each file's `args.p` (64); sketch stride 2;
- each row is `summary.s2_<arm>_256` in `results/kron_headroom/<file>`.


| storage arm | median c | min c | file |
|---|---|---|---|
| oracle, exact EMA | 0.7313 | 0.3172 | `sketch_quant_polon_b128_step562_p16.json` |
| fp32 | 0.6111 | 0.2708 | `sketch_quant_polon_b128_step562_p16.json` |
| Ny bf16, round to nearest | 0.6109 | 0.2708 | `sketch_quant_polon_b128_step562_p16.json` |
| Ny bf16, stochastic rounding | 0.6112 | 0.2708 | `sketch_quant_polon_b128_step562_p16.json` |
| Ny int8 whole, round to nearest | 0.6095 | 0.2703 | `sketch_raw8_polon_b128_step562_p16.json` |
| Ny fp8 e4m3, round to nearest | 0.5683 | 0.2648 | `sketch_quant_polon_b128_step562_p16.json` |
| Ny fp8 e4m3, stochastic rounding | 0.5473 | 0.2365 | `sketch_quant_polon_b128_step562_p16.json` |
| Ny residual fp8, round to nearest | 0.6110 | 0.2697 | `sketch_mixp_polon_b128_step562_p16.json` |
| U int8 | 0.6105 | 0.2708 | `sketch_quant_polon_b128_step562_p16.json` |
| U int8 + resid8 (the shipped resid8) | 0.6091 | 0.2708 | `sketch_q8resid8_polon_b128_step562_p16.json` |
| U int8 + resid4, round to nearest | 0.5987 | 0.2465 | `sketch_q8resid4_polon_b128_step562_p16.json` |
| U int8 + resid4, stochastic rounding | 0.5896 | 0.2207 | `sketch_q8resid4_polon_b128_step562_p16.json` |
| U 4-bit, 15 linear levels | 0.5981 | 0.2643 | `sketch_quant_polon_b128_step562_p16.json` |
| U 4-bit linear-2 (`--lowrank_u_bits 4`) | 0.5995 | 0.2658 | `sketch_q4l2_polon_b128_step562_p16.json` |
| U nf4 | 0.6014 | 0.2668 | `sketch_qfmt_polon_b128_step562_p16.json` |
| U nvfp4 (e2m1, 16-row blocks) | 0.6012 | 0.2674 | `sketch_qfmt_polon_b128_step562_p16.json` |
| U linear-2 + resid8 | 0.5938 | 0.2556 | `sketch_q4l2resid8_s0_polon_b128_step562_p16.json` |
| U linear-2 + resid4 | 0.5345 | 0.1793 | `sketch_q4l2resid4_polon_b128_step562_p16.json` |
| Rademacher G | 0.6110 | 0.2708 | `sketch_rad_polon_b128_step562_p16.json` |

Median closure lost against fp32, from the table:

| storage change | loss |
|---|---|
| any bf16 or int8 arm, or the fp8 residual | ≤ 0.002 |
| 4-bit U (any format) | ≈ 0.011 |
| 4-bit residual on top of int8 U | ≈ 0.012 |
| fp8 storage of the whole Ny | ≈ 0.043 |

Other measurements:

| quantity | value | source |
|---|---|---|
| U direction error vs fp32 U, bf16 (median over 24 sides) | 0.16% | `results/kron_headroom/quantize_u_k256_step9000.json`, via `docs/plans/diag_lowrank_polora.md:129-134` |
| same, int8 with 64-row block scales | 0.59% | same |
| same, fp8 e4m3 per column | 2.5% | same |
| same, int4 with 64-row block scales | 10.6% | same |
| same, the rank-k part dropped (scale reference) | 55% | same |
| compact vs fp32 state, 60-step smoke, eval at step 40 | 0.6583 vs 0.6582 | `docs/plans/diag_lowrank_polora.md:139-141` (no results path recorded there) |
| compact vs fp32 state, step time | +0.37 ms/step for fp32 | `docs/plans/recipe_overhead.md:271` |

Trained at 4 bits (B16, WSD50, k = 256, lr 0.08, 9000 steps; final eval loss from the last `eval` event of each
`logs/<group>_polon_wsd50_k256_llama32_openmath_r256_b16/run_info/logs/log_<i>.out`):

| group / log | seed | U bits | sketch store | probe | eval loss @ 9000 |
|---|---|---|---|---|---|
| b16s1 / log_0 | 1 | 8 | dense (bf16) | gauss | 0.34490 |
| b16s1 / log_1 | 1 | 4 | resid4 | rademacher | 0.34476 |
| b16r4 / log_0 | 0 | 8 | resid4 | rademacher | 0.34453 |
| b16r4 / log_1 | 0 | 4 | resid8 | rademacher | 0.34474 |
| b16r4 / log_2 | 0 | 4 | resid4 | rademacher | 0.34382 |
| b16u4 / log_0 | 0 | 4 | dense (bf16) | rademacher | 0.34429 |

Full 4-bit polon (4-bit U + resid4 sketch) matches the 8-bit / bf16 arms: every difference is ≤ 7e-4, within polon's
commit-to-commit spread of 6.7e-4 at this protocol (`docs/notes/theta_handoff.md`, Working candidate). Plain polon has
no tail refit, so no x/θ cancellation amplifies storage error. Untested: a paired resid8-vs-dense training comparison.

### Failure modes

- **bf16 Ny makes the `ns` refresh core indefinite.**
  - Mechanism: the stored EMA re-rounds every step, so its steady-state relative noise is one rounding times the
    amplification 1/√(1 − β²), which is ≈ 7.1 at β = 0.99:

      ε_EMA ≈ 2⁻⁹ / √(1 − β²) ≈ 1.4%.

  - Measured: Bm = ΩᵀNy is 1.4–1.65% asymmetric in every step-200 batch, with negative eigenvalues exactly on the
    indefinite members (`docs/plans/recipe_overhead.md:340-347`; data `/mnt/ceph/users/nghosh/nsdbg/big200`).
  - Guard: `train.py:2563-2567` refuses `ns` with compact state. The default `eigh` core trains on bf16 Ny.
- **fp16 sketch GEMMs with a constant prescale underflow.**
  - Mechanism: with the original 2⁻⁴ prescale the increments fell into fp16 subnormals at B1 (median |Zw| ~1e-6).
  - Effect: the step-200 refresh failed with "Nyström core not positive definite" (`docs/plans/recipe_overhead.md:259-262`,
    `results/timing/zw_stats`).
  - The lever table marks `sketch_fp16c` "unsafe, never use" after a step-400 refresh crash
    (`docs/plans/recipe_overhead.md:46`).
- **4-bit U without the Björck step** leaves I + U(K − 1)Uᵀ indefinite (`scripts/diag/sketch_stride.py` docstring),
  so the step at `optim.py:11534-11540` is required, not optional.
- **The FA tail amplifies every Ny error by x_i/θ** (Section 2). Polon's own closure does not see it: bf16 Ny is
  within 0.0002 of fp32 above.

## 2. FA tail (`--lowrank_fa_tail`)

Symbols, per side (`results/polon_fa_tail/DESIGN.md`, `optim.py:10564`):

- x = q / max q (d), the diagonal EMA in max-q units;
- θ = c · mean x, the damping, with c the coefficient `--lowrank_damping`;
- h (d), the head's diagonal h_i = Ψ_o,i Σ_j U_ij² (κ_j − 1), with Ψ_o the whitener and (U, κ) the head;
- Ψ = max(x + θ − h, θ), the tail.

The unfloored margin is

  m_i = (x_i + θ − h_i) / θ.

The floor binds where m_i < 1, and the head's diagonal exceeds the target's (h_i > x_i + θ) where m_i < 0.

### State

The FA tail reads and writes all of Section 1's store and adds two fp32 tensors per member (`optim.py:10519`,
`10558-10559`). A checkpoint carrying them is refused without the flag.

| tensor | key | shape | dtype | d = 512 | d = 2048 | d = 8192 |
|---|---|---|---|---|---|---|
| head diagonal h | `lrfah` | d | fp32 | 2 KiB | 8 KiB | 32 KiB |
| damping θ (NaN before the first refresh) | `lrfat` | 1 | fp32 | 4 B | 4 B | 4 B |

Precision knobs: none of its own. It inherits `--lowrank_state`, `--lowrank_ny_store` and `--lowrank_u_bits`.

### Why the tail needs an accurate h

On a coordinate the head fully explains, h_i ≈ x_i. A relative error ε_i in h_i moves the margin by

  Δm_i = −ε_i · x_i / θ,

so the amplification is A_i = x_i / θ and the margin stays ≥ 0 only while ε_i ≲ θ / x_i. Its largest value,
A_max = max x / θ = 1 / (c · mean x), is logged as `x_over_theta`:

| rows | side | A_max | source |
|---|---|---|---|
| real, B128 means | v_proj B, d = 512 | 39–45 | `/mnt/ceph/users/nghosh/polon_fa_lowbit/real/log_fp32_*v_proj_B.jsonl` |
| real, B128 means | k_proj B, d = 512 | 304–621 | `/mnt/ceph/users/nghosh/polon_fa_lowbit/real/log_fp32_*k_proj_B.jsonl` |
| real, B128 means | down_proj A, d = 8192 | 5380–6445 | `/mnt/ceph/users/nghosh/polon_fa_lowbit/real/log_fp32_*down_proj_A.jsonl` |
| synthetic | d = 2048 | 1906–2059 | `/mnt/ceph/users/nghosh/polon_fa_lowbit/fac/l_fp32_0.jsonl` |
| synthetic | d = 8192 | 6537–6860 | `/mnt/ceph/users/nghosh/polon_fa_lowbit/fac/l8_fp32_0.jsonl` |

The bf16 storage error ε of Section 1 then predicts |Δm| ≈ A · ε on the d = 8192 rows (A ≈ 6400). This is an
order-of-magnitude estimate from the two formulas, not a fit:

| ε source | ε | predicted \|Δm\| | measured, bf16 arm, real d = 8192 rows |
|---|---|---|---|
| one bf16 rounding | 2⁻⁹ ≈ 2e-3 | ≈ 12 | — |
| bf16 EMA steady state | ≈ 1.4% | ≈ 90 | min margin −93 at refresh 4 |

### Measured

**GPU smokes** through the production chain, k and l as in the conventions, refresh every 20 steps:

- damping coefficient c = 0.1 at B128 and c = 0.0712 at B16;
- each cell gives, over members, the median and the minimum of each member's minimum margin.

| run | state | refresh (step) | d = 512 median / min | d = 2048 median / min | d = 8192 median / min |
|---|---|---|---|---|---|
| B128, Blackwell | fp32 | 1 (20) | 1.31 / 1.11 | 1.69 / 1.01 | 1.40 / 1.03 |
| B128, Blackwell | fp32 | 2 (40) | 1.35 / 1.09 | 1.50 / −0.05 | 1.37 / −3.05 |
| B128, Blackwell | compact | 1 (20) | 1.24 / −4.66 | 1.78 / −302.5 | −11.95 / −7389 |
| B128, Blackwell | compact | 2 (40) | −2.21 / −136.5 | −12.52 / −1087 | −208.9 / −23468 |
| B16, A6000 | compact | 1 (20) | 1.30 / −630.3 | 2.10 / −22.06 | 1.39 / −2306 |
| B16, A6000 | compact | 2 (40) | −174.8 / −4651 | −149.2 / −1539 | −1207 / −23031 |

Sources: the B128 rows are `results/polon_fa_tail/smoke/verdict_b128_fp32.txt` on branch `claude/polon-fa-launch`
(worktree `.claude/worktrees/agent-a8dcf925966684866`; the compact rows are its instrumented job, also in `b128_probe.out`
there). The B16 rows are `results/polon_fa_tail/smoke/verdict.txt` on this branch. That file's `SMOKE_VERDICT: PASS`
checks the loss only, while its margins collapse from refresh 2.

**End-to-end CPU bisect** (`results/polon_fa_tail/lowbit/e2e_compact.py`) runs the real
`LowRankCurvatureWhitenLoRA.step` from identical gradients in fp32 and compact state:

- model: two d × d LoRA modules (LoRA rank 64), nonstationary synthetic gradients, a shared low-rank factor (`FAC=1`);
- the first refresh is scored; r = diag R_low / (x / Ψ_o) is the head's whitened diagonal over its target, and r > 1
  at a coordinate means the head over-explains it;
- re-run for this note with
  `CUDA_VISIBLE_DEVICES= FAC=1 D=<d> [NYF32=1] [UF32=1] python results/polon_fa_tail/lowbit/e2e_compact.py <state>`.

| arm | d = 512 max r | d = 2048 max r |
|---|---|---|
| fp32 state | 0.99949 | 0.99817 |
| compact | 1.01636 | 1.00448 |
| compact, Ny held fp32 (`NYF32=1`) | 0.99949 | 0.99817 |
| compact, U held fp32 (`UF32=1`) | 1.01335 | 1.00563 |

With `FAC=0` (no shared factor) every arm keeps max r below 1. The observe and refresh probes agree exactly in
every arm (`observe_U_vs_store_U_rel_diff` = 0). So bf16 Ny alone produces r > 1, and neither int8 U nor the
regenerated probe does.

**Synthetic CPU arms** (`results/polon_fa_tail/lowbit/fa_arms.py`, `fa_arms2.py`, `fa_arms3.py`):

- data `/mnt/ceph/users/nghosh/polon_fa_lowbit/fac/`: prefix `l_` at d = 2048, `l8_` at d = 8192, `m_` for the
  k and l arms;
- TF32 is emulated on the sketch rows and the refresh products; each cell is the minimum margin over seeds;
- "guard" is a script-only refresh guard that scales rows where diag R_low > x/Ψ_o (`fa_arms.py:58-65`), not in
  `optim.py`.

| arm | storage | d = 2048 refresh 1 / 4 | d = 8192 refresh 1 / 4 |
|---|---|---|---|
| fp32 | fp32 Ny | 1.13 / 0.93 | 1.04 / 1.09 |
| a | bf16 Ny, round to nearest | 1.17 / −26.2 | 1.08 / −40.4 |
| c | resid8 from step 1 | 0.78 / 1.05 | −24.4 / −3.73 |
| cq | resid8 from step 1, int8 U as the step reads it | 0.77 / 1.05 | untested |
| iq | cq + guard | 1.17 / 1.11 | 1.04 / 1.10 |
| h | resid4 with stochastic rounding + guard | 1.03 / 1.03 | 1.02 / 1.01 |
| k8 | bf16 dense in interval 1, then resid8 | 1.17 / 1.11 | 1.08 / 1.09 |
| k4 | bf16 dense in interval 1, then resid4 with stochastic rounding | 1.17 / −34.8 | 1.08 / −2320 |
| l8 | resid8 with per-row scales | 1.11 / 0.92 | 1.05 / 0.21 |
| l4 | resid4 with per-row scales | −1.30 / −246 | untested |
| kl8 | k8 with per-row scales | 1.17 / 0.99 | 1.08 / −13.2 |
| kl4 | k4 with per-row scales | 1.17 / −106 | untested |

Aggregation: `python` over the jsonl files, grouping by (prefix, arm, D, refresh) and taking the min of `min`.

**Real captured rows** (`results/polon_fa_tail/lowbit/fa_real.py`):

- rows `/mnt/ceph/users/nghosh/estimator_fa_T/rows562_seed21/<side>.pt`; one step is the mean of 8 B16 batches;
- sides: at d = 512 the k_proj and v_proj B sides, at d = 8192 the down_proj A sides, each of layers 5 and 11;
- refresh every 20 steps; data `/mnt/ceph/users/nghosh/polon_fa_lowbit/real/`.

Arms:

- (a) bf16 Ny throughout.
- (c8) resid8 from step 1.
- (k8) bf16 dense Ny in the first interval, resid8 after refresh 1.
- (m8) fp32 dense Ny in the first interval, resid8 after refresh 1.
- (n4) fp32 dense Ny up to an extra refresh at step 4, resid8 after it.
- (n1) a refresh at step 1 from that step's rows alone, resid8 after it.

Minimum margin over sides, refresh 1 (step 20) / refresh 4 (step 80):

| arm | d = 512 | d = 8192 |
|---|---|---|
| fp32 | 1.15 / 1.09 | 1.63 / 1.57 |
| (a) | −7.86 / −24.7 | 1.62 / −92.7 |
| (c8) | 0.71 / 1.09 | −10.9 / −4e-5 |
| (k8) | −24.0 / −24.2 | 1.63 / 1.57 |
| (m8) | 1.15 / 1.09 | 1.63 / 1.57 |
| (n4) | 1.10 / 1.02 | 1.56 / 1.57 |
| (n1) | 1.12 / 1.03 | 1.55 / 1.56 |

Step error, median over sides, refresh 1 / refresh 4, from
`python results/polon_fa_tail/lowbit/step_err_real.py /mnt/ceph/users/nghosh/polon_fa_lowbit/real` (re-run for this
note). The "probe re-draw" row is a second fp32 run with a different Nyström probe:

| arm | d = 512 | d = 8192 |
|---|---|---|
| fp32 probe re-draw | 0.538 / 0.312 | 0.354 / 0.276 |
| (a) | 0.127 / 0.159 | 0.022 / 0.042 |
| (k8) | 0.137 / 0.122 | 0.024 / 0.026 |
| (m8) | 0.015 / 0.041 | 0.008 / 0.010 |
| (c8) | 0.280 / 0.171 | 0.338 / 0.203 |
| (n4) | 0.447 / 0.299 | 0.362 / 0.246 |
| (n1) | 0.459 / 0.318 | 0.419 / 0.277 |

Twelve refreshes at d = 512 (`.../polon_fa_lowbit/real12/`,
`python results/polon_fa_tail/lowbit/step_err_real.py /mnt/ceph/users/nghosh/polon_fa_lowbit/real12 20,40,80,120,160,200,240`):

| arm | step error at refresh 1 / 6 / 12 (median) | min margin over 12 refreshes |
|---|---|---|
| (a) | 0.127 / 0.192 / 0.244 | −43.8 |
| (m8) | 0.015 / 0.091 / 0.161 | 0.847 |

Reading:

- The margin is the sensitive check. The probe re-draw dominates the step error on fresh rows at every refresh, so
  the step error cannot rank arms whose error sits below that spread.
- Example: (a) at d = 8192 has a step error of 0.042 while a few coordinates (at most 0.024%) carry margins down to −93.
- (n1) and (n4) refit from fewer steps, so their first fit differs from the fp32 run's before storage enters, and
  their step error is at the probe re-draw level.
- (m8) is the only arm with fp32-level margins at both widths and step error an order of magnitude below the probe
  spread. Its step error keeps rising over 12 refreshes.
- Missed predictions (`results/polon_fa_tail/lowbit/PREDICTIONS.md`):

  | prediction | predicted | measured |
  |---|---|---|
  | (a) step error, d = 8192, refresh 1 | ≥ 0.5 | 0.022 |
  | (m8) step error over 12 refreshes, d = 512 | plateau at 0.05–0.08 | 0.161 at refresh 12, still rising |

Open: on GPU the compact B128 smoke collapses at d = 8192 from refresh 1, while the CPU bf16 emulation on real
d = 8192 rows keeps refresh 1 positive (both in the tables above). The GPU run also has TF32 everywhere, int8 U and the
regenerated probe, and the CPU bisect clears the last two only at d ≤ 2048. The gap is unexplained.

### Failure modes

- **bf16 Ny**: the relative error in h is amplified by A_i = x_i/θ (largest value in the A_max table). It breaks the
  tail on GPU from refresh 1, and in CPU emulation on real rows from refresh 1 at d = 512 and refresh 3 at d = 8192.
- **resid8 from step 1** (c, c8): before the first refresh U is the random initial basis, so the int8 residual
  carries the whole sketch and its block rounding enters h at the same amplification. It fails at d = 8192 on the
  first refresh and recovers as U aligns.
- **4-bit residual**: every unguarded resid4 arm (k4, l4, kl4) collapses by refresh 4.
- **θ guard works per direction** (fp32 too, not a precision effect): it keeps each deployed head direction ≥ θ, but
  the whole metric's smallest eigenvalue can reach 0.89 θ (`results/polon_fa_tail/DESIGN.md`, step 5).

## 3. oi tracker, rule "cand" (`--lowrank_track oi`)

The tracker replaces the sketch refresh by a per-update rule on (U, K, ℓ), with ℓ the complement level
(`optim.py:7480-7500`). The "cand" rule is `--lowrank_track_floor --lowrank_track_rebase` with polon's diagonal D (the
Q / P EMAs of Section 5); the "phi" rule replaces rebase by `--lowrank_track_diag`, which tracks its own diagonal.

### State

Allocation is at `optim.py:7805-7832`, with keys `lroiU_<side>` and so on. The Section 1 store stays allocated. Under
`--lowrank_track_start first` the update never reads it: `--lowrank_ny_store` and `--lowrank_u_bits` are bitwise dead
there (`results/impl_audit/findings.txt`, config audit).

| tensor | key | shape | dtype | d = 512 | d = 2048 | d = 8192 |
|---|---|---|---|---|---|---|
| tracked U, fp32 (default) | `oiU` | d × k | fp32 | 512 KiB | 2 MiB | 8 MiB |
| tracked U, bf16 | `oiU` | d × k | bf16 | 256 KiB | 1 MiB | 4 MiB |
| tracked U codes, int8 | `oiUc` | d × k | int8 | 128 KiB | 512 KiB | 2 MiB |
| tracked U codes, int4sr | `oiUc` | (d/2) × k | int8, two codes per byte | 64 KiB | 256 KiB | 1 MiB |
| code block scales (int8, int4sr) | `oiUs` | (d/64) × k | fp32 | 8 KiB | 32 KiB | 128 KiB |
| weights K | `oiK` | k | fp32 | 1 KiB | 1 KiB | 1 KiB |
| level ℓ, on-flag | `oil`, `oion` | 1 | fp32 | 4 B | 4 B | 4 B |
| previous D^-½, cand (rebase) | `oiW` | d | fp32 | 2 KiB | 8 KiB | 32 KiB |
| own diagonal and its raw EMA, phi only | `oiD`, `oim` | d | fp32 | 2 KiB | 8 KiB | 32 KiB |

`--lowrank_track_shadow` duplicates the rule's keys under an `sh` prefix.

### Precision knobs

| flag | choices (default) | what it does | defined | applied |
|---|---|---|---|---|
| `--lowrank_track_u_dtype` | fp32, bf16, int8, int4sr (fp32) | storage of tracked U. Reads dequantize to fp32, the update runs in fp32 and is rounded once on store. int8: absmax/127 per 64-row block, round to nearest. int4sr: absmax/7, 15 levels, stochastic rounding seeded by (step, store) | `train.py:1389` | `optim.py:7641-7642`, `8020-8052` |
| `--lowrank_track_cand_u_dtype` | "", fp32, bf16 ("") | diagnostic: the cand stores' U dtype in a mixed-rule run | `train.py:1428` | `optim.py:7716-7717` |

### Measured

Toy, 100 tracked updates of the phi rule on a spiked covariance, versus the fp32-stored run
(`python -m pytest tests/test_lowrank_track_orth_quant.py::test_u_dtype_quality_table -s`; the test asserts finiteness
only):

| U storage | min cos vs fp32, side A / B | max ‖UᵀU − I‖, side A / B | K relative error, side A / B |
|---|---|---|---|
| bf16 | 0.99987 / 0.99987 | 9.9e-4 / 1.1e-3 | 6.0e-4 / 8.1e-4 |
| int8 | 0.99926 / 0.99879 | 2.4e-3 / 2.7e-3 | 1.3e-3 / 1.8e-3 |
| int4sr | 0.754 / 0.814 | 3.1e-2 / 2.3e-2 | 0.140 / 0.174 |

Training of the phi rule (`--lowrank_track_diag --lowrank_track_floor --lowrank_track_start first`):

- Llama-3.2-1B at the conventions' r, B16, lr 0.08, resid8 sketch storage and bf16 momentum in every run;
- logs `/mnt/home/nghosh/lora/results/dmm_short/set_phi32.out`, `set_phi.out`, `set_phi_i8.out`, `set_phi_i4.out`
  (local, excluded from git).


| U storage | eval loss at step 1000 |
|---|---|
| fp32 | 0.4458 |
| bf16 | 0.4459 |
| int8 | 0.4453 |
| int4sr | 0.4519 |

The same-seed rerun spread on this setup is 0.0001–0.0004 per eval (`docs/notes/dside_session_handoff.md:99`).
bf16 and int8 therefore match fp32, while int4sr costs 15 to 60 times that spread.

Untested: any U dtype other than fp32 on the cand rule (the config of `set_cand.out` has no `lowrank_track_u_dtype`
key, so its U was fp32), and any precision below fp32 for K, ℓ, D, W.

### Failure modes

Both are predicted in the code comment (`optim.py:7487-7497`):

- **Round to nearest stalls the basis.** One update moves an entry by about ρ = 0.01 of its size, about half an int8
  step for a typical entry, so most increments round away. Not observed in loss: int8 matches fp32 at step 1000.
- **Stochastic rounding accumulates.** Each update adds fresh rounding noise, held back only by the rule's pull at rate
  ρ, so the stationary error is about 1/√ρ ≈ 10 times one rounding's.
  - Observed on the toy: int4sr's span drifts to cos 0.75 (table above).
  - Observed in training: the loss at step 1000 is 0.0061 worse than fp32's.

## 4. Dense reference (`--lowrank_dense_ref`)

A diagnostic that applies the dense d-side metric in place of the diagonal + rank-k part (`train.py:1336-1341`).

| tensor | key | shape | dtype | d = 512 | d = 2048 | d = 8192 |
|---|---|---|---|---|---|---|
| dense EMA T | `lrTd` | d × d | fp32 | 1 MiB | 16 MiB | 256 MiB |
| C^-½ − I | `lrTh` | d × d | fp32 | 1 MiB | 16 MiB | 256 MiB |
| "holds data" flag | `lrtdok` | 1 | int64 | 8 B | 8 B | 8 B |
| δ_eff, `--lowrank_dense_damping_ref mean` | `lrdde` | 1 | fp32 | 4 B | 4 B | 4 B |

Allocation `optim.py:6068-6075` (`DENSE_STATE`, `optim.py:6355`). It also keeps the whole Section 1 store.
There is no precision knob (fp32 is fixed), and nothing has been measured at lower precision. It serves as the fp32 reference for the
polon-θ and FA comparisons, so it has never been run below fp32.

## 5. Curvature-whiten base (`CurvatureWhitenLoRA`; polon's step, `kl-diag-polar-lora`)

| tensor | key | shape | dtype | d = 512 | d = 2048 | d = 8192 |
|---|---|---|---|---|---|---|
| momentum | `m_A` / `m_B` | r × d | fp32 (`--cw_momentum_dtype bf16`: bf16) | 512 KiB (256) | 2 MiB (1) | 8 MiB (4) |
| d-side diagonal EMA | `Q` (A side) / `P` (B side) | d | fp32 | 2 KiB | 8 KiB | 32 KiB |
| r-side factor or C_B / C_A buffer | `P_A` / `Q_B` | r × r | fp32 | 256 KiB | 256 KiB | 256 KiB |
| r-side eigenbasis | `U_A` / `U_B` | r × r | fp32 | 256 KiB | 256 KiB | 256 KiB |
| gradient mean, `--cw_center_stats` | `gmean_A` / `gmean_B` | r × d | fp32 | 512 KiB | 2 MiB | 8 MiB |

Allocation `optim.py:2595-2640`. Under `--precond one-sided` with `precond_method` other than eigh, the r × r slots
are shared identities (one tensor per shape, `optim.py:2595-2603`; `results/timing/optstate_bytes/bf16p16_rad_u4.json` shows one `P_A`).

| flag | choices (default) | what it does | defined | applied |
|---|---|---|---|---|
| `--cw_momentum_dtype` | fp32, bf16 (fp32) | momentum storage, `LowRankCurvatureWhitenLoRA` only; formed in fp32, used unrounded, stored rounded | `train.py:1850` | `optim.py:6109-6118`, `4232-4243` |
| `--msign_precision` | fp32, fp16, bf16, fp16k (fp32) | GEMM operands of the Gram-space msign, fp32 accumulation; not storage | `train.py:1825` | `optim.py:2306-2318`, `3852` |
| `--cw_lowp_gemms` | parts (none) | bf16 / fp16 GEMM inputs for the applies, the sketch, the merged-rule Grams and the fold; not storage | `train.py:1837` | `optim.py:5788-5830` |

Measured:

| option | result | source |
|---|---|---|
| bf16 momentum | "loss unchanged, no speed gain" (no run path recorded) | `docs/plans/recipe_overhead.md:45` |
| bf16 momentum, tiny CPU case | changes parameters by 4e-4 | `results/impl_audit/findings.txt`, row `cw_momentum_dtype` |
| fp16k msign, 6 steps | full-step min per-pair cosine vs exact polar 0.9999985 (fp32 operands); "fp16k error is the same at 6 and 8" | `docs/plans/recipe_overhead.md:127-130`, `results/timing/msign_steps.jsonl` |
| `fold_fp16`, worst-pair relative error after a refresh | 1.5e-2, as without it (TF32 reference 1.4e-2) | `docs/plans/recipe_overhead.md:243-245`, `results/timing/perf_equiv/fold16.log` |
| `*_fp16` d-side GEMMs | pass the step-562 equivalence check; slower | `docs/plans/recipe_overhead.md:290` |

Untested: momentum below bf16, any precision below fp32 for Q and P, and a paired fp32-vs-bf16 momentum training run with a
recorded path (the bf16 runs in Section 3 have no fp32-momentum twin).

Failure mode: the fold input a is 95–99% fp16 subnormal without a per-pair scale (`docs/plans/recipe_overhead.md:326-329`,
`results/timing/perf_equiv/operand_ranges.log`); `fold_fp16` therefore scales by last step's max|a|.

## 6. Polar-product and SOAP-polar family (`adam-polar-product-lora`, `AdamSOAPPolarProductLoRA`)

| tensor | key | shape | dtype | d = 512 | d = 2048 | d = 8192 |
|---|---|---|---|---|---|---|
| Adam first moment | `m_A` / `m_B` | r × d | fp32 | 512 KiB | 2 MiB | 8 MiB |
| Adam second moment | `v_A` / `v_B` | r × d | fp32 | 512 KiB | 2 MiB | 8 MiB |
| inverse roots (group_state, not pair_state) | `SA_half_inv` / `SB_half_inv` | r × r | fp32 | 256 KiB | 256 KiB | 256 KiB |
| SOAP covariance | `L_A` / `R_B` | r × r | fp32 | 256 KiB | 256 KiB | 256 KiB |
| SOAP eigenbasis | `Q_A` / `Q_B` | r × r | fp32 | 256 KiB | 256 KiB | 256 KiB |

Allocation: Adam buffers `optim.py:16099-16104`, SOAP `optim.py:19627-19631`.

Precision knob: `--higham_compute_dtype` fp32, fp16 (fp32), `train.py:1600`, applied `optim.py:15735-15742`, `16590`,
`16596`, `17700`, `17706`. It runs the first n − 1 Newton–Schulz iterations of the r × r inverse root in fp16 and
polishes once in fp32; it stores nothing.

Measured (`docs/notes/polar_product/walltime_profile.md:700-760`, `scripts/bench/bench_higham_variants.py`), at
condition number 1e3, relative to fp32 without TF32:

| shape | fp16 + polish error | bf16 + polish error | fp16 kernel speedup |
|---|---|---|---|
| 224 × 256 × 256 | 1e-2 | 8e-2 | 2.16× |
| 112 × 128 × 128 | 1e-2 | 9e-2 | 1.52× |

Untested: Adam moments or SOAP factors below fp32 (no knob exists).

## 7. DiMuon family (`dimuon-*-lora`)

The momentum (r × d per factor) is kept in bf16 and the arithmetic runs in fp32.

- Code: `momentum_dtype=torch.bfloat16`, `state_dtype=torch.float32` (`lora_playground/third_party/dimuon.py:54-66`;
  likewise `dimuon_gram.py:54`, `dimuon_rwhite.py:55`, `dimuon_split.py:132`, `dimuon_white.py:39`).
- Bytes per side: the bf16 momentum row of Section 5.
- No CLI knob; nothing below bf16 has been measured. The bf16 momentum is the vendored recipe's setting, used by every
  DiMuon run.

## 8. Other optimizers (AdamW, LoRA+, the `adam-lin` / `adam-scaled` family, Muon variants, GaLore, the hook family)

None has a precision knob in `train.py`. The project's own Adam-style classes allocate fp32 moments (e.g.
`optim.py:1419`, `12897`); classes built on `torch.optim.AdamW` keep moments in the parameter dtype. Nothing below fp32
has been measured for any of them.

## Summary: lowest precision with evidence that it is safe

"fp32 only" means nothing lower has been tested. "Not established" means a lower precision was measured with a cost or
only offline.

| algorithm | state | lowest safe precision | evidence | path |
|---|---|---|---|---|
| polon | U | int8, 64-row blocks | offline closure −0.0006 vs fp32; GPU smoke; default in training | `results/kron_headroom/sketch_quant_polon_b128_step562_p16.json`; `docs/plans/diag_lowrank_polora.md:139-141` |
| polon | U, 4-bit | 4-bit (`--lowrank_u_bits 4`) | trained 9000 steps, within 7e-4 of 8-bit | `logs/b16{s1,r4,u4}_polon_wsd50_k256_llama32_openmath_r256_b16/` |
| polon (eigh core) | Ny | bf16, or int8 residual + fp32 core (resid8) | offline closure within 0.002 of fp32; bf16 default in training | `results/kron_headroom/sketch_quant_polon_b128_step562_p16.json`, `sketch_q8resid8_polon_b128_step562_p16.json` |
| polon (`ns` core) | Ny | fp32 only | bf16 → indefinite core | `docs/plans/recipe_overhead.md:340-347` |
| polon | Ny, 4-bit residual | resid4 (with 4-bit U) | trained 9000 steps, within 7e-4 of 8-bit | `logs/b16{s1,r4}_polon_wsd50_k256_llama32_openmath_r256_b16/` |
| polon | G | not stored (regenerated) | compact default | `optim.py:6041-6043` |
| polon | K, Dw, Us, Nys, Nyc | fp32 only | — | — |
| FA tail | Ny | fp32 in the first interval, then resid8 (arm m8) | CPU emulation on real rows: fp32-level margins, 4 refreshes at d = 8192, 12 at d = 512 | `results/polon_fa_tail/lowbit/fa_real.py`; `/mnt/ceph/users/nghosh/polon_fa_lowbit/real/`, `real12/` |
| FA tail | Ny, bf16 or resid8 from step 1 | unsafe | GPU smoke and CPU emulation | `results/polon_fa_tail/smoke/verdict.txt`; `verdict_b128_fp32.txt` on `claude/polon-fa-launch` |
| FA tail | U | int8 | CPU bisect: fp32 U does not remove r > 1; cq = c | `results/polon_fa_tail/lowbit/e2e_compact.py`; `/mnt/ceph/users/nghosh/polon_fa_lowbit/fac/l_cq_*.jsonl` |
| FA tail | h, θ | fp32 only | — | — |
| oi, phi rule | tracked U | int8 (bf16 also) | training, 1000 steps, within the same-seed spread | `/mnt/home/nghosh/lora/results/dmm_short/set_phi_i8.out` |
| oi, phi rule | tracked U, int4sr | not established: +0.0061 loss at step 1000 | training | `/mnt/home/nghosh/lora/results/dmm_short/set_phi_i4.out` |
| oi, cand rule | tracked U | fp32 only | — | — |
| oi | K, ℓ, W, D, m | fp32 only | — | — |
| dense reference | Td, Th | fp32 only | — | — |
| curvature-whiten base | momentum | bf16 (unpaired: no fp32 twin with a recorded path) | training runs use it | `docs/plans/recipe_overhead.md:45` |
| curvature-whiten base | Q, P | fp32 only | — | — |
| curvature-whiten base | r × r slots | fp32 only | — | — |
| polar product / SOAP | Adam m, v; L_A, R_B, Q_A, Q_B | fp32 only | — | — |
| DiMuon | momentum | bf16 | every DiMuon run (vendored default) | `lora_playground/third_party/dimuon.py:54-66` |
| AdamW and the other Adam-style optimizers | moments | fp32 only | — | — |
