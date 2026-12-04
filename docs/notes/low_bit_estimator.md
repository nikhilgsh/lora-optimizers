# Low-bit state for structured estimators of Σ* = T + θI

Question: which structured estimator of the dense d-side target tolerates low-bit storage of its large state? The
target is fp4 for the O(dk) / O(dl) tensors, with fp32 kept only for O(d), O(k²) and O(k) tensors.
Prediction: `results/lowbit_estimator/PREDICTION.md`. Measurement: section 6.

## 1. Symbols

Per side of width d, with head rank k = 256, sketch width l = k + p = 320 and c = 0.1:

| symbol | shape | meaning |
|---|---|---|
| Z | r × d | one optimizer step's side rows, g/√r (r = 256) |
| T | d × d | E[ZᵀZ], the side's gradient second moment (EMA, cb = 0.99) |
| q | d | diag T (pair_state Q / P); x = q / max q |
| θ | scalar | c · mean x (raw: c · tr T / d) |
| ε_X | scalar | relative storage error of tensor X: rms of (stored − exact) / rms of exact, per column for U |
| ρ, β | scalars | 1 − cb = 0.01, cb |
| λ_i, μ_j | scalars | eigenvalues of T in the head (i ≤ k) and the bulk (j > k) |

FA + θ (`--lowrank_fa_tail`, `_fa_tail` in `lora_playground/optim.py`), in units of max q:

  Σ̂_FA = Ψ + Ψ_o^½ U(κ − I)Uᵀ Ψ_o^½,  h = Ψ_o ∘ Σ_j U_·j²(κ_j − 1),  Ψ = max(x + θ − h, θ).

Here Ψ_o (d) is the previous tail and the whitener, U (d × k) and κ (k) are the Nyström head of the sketch Ny (d × l), and h
(d) is the head's diagonal.

cand + θ (`--lowrank_track oi`, start first, floor, rebase, plus the raw damped placement):

  Σ̂_c = D^½ N D^½ + θ I,  N = U K Uᵀ + ℓ(I − UUᵀ) = ℓ I + U(K − ℓ)Uᵀ  (the second form holds for orthonormal U).

Here D (d) is polon's diagonal q/max q + δ, U (d × k) is the tracked basis, K (k) the head weights, and ℓ (scalar) the
pooled level. The deployed form is the one the code uses for a stored, non-orthonormal U: `_dmp_factor` factors
D^½(I + U(K/ℓ − 1)Uᵀ)D^½ + θ̃I with θ̃ = θ/(ℓ·max T). The floor keeps K ≥ ℓ, so the deployed matrix is PSD for any U.

Polon (reference): Σ̂_P = Dw^½(I + U(K − 1)Uᵀ)Dw^½ with Dw = x. Its head is fitted to Ny, the diagonal is filled
(Diag(res)) and there is no tail refit.

## 2. Error model per format

U columns are unit vectors with entries of size about σ = 1/√d. Per-64-row-block absmax is about 2.5σ.

| format | per-entry error | ε_U per write |
|---|---|---|
| bf16 (RN) | uniform within ½ ulp, ulp ≈ 2^-7..2^-8 of the entry | ≈ 1.6e-3 |
| int8 (RN, absmax/127 per block) | uniform, rms (2.5σ/127)/√12 | ≈ 5.7e-3 |
| int4sr (SR, absmax/7 per block) | zero mean, var ≈ s²/6, s = 2.5σ/7 | ≈ 0.15 |

The component of a column error outside span(U) is a rotation of size φ₁ = ε_U √((d − k)/d).

## 3. The two ways a state error reaches the step

Write Y = Σ⁻¹ and Ŷg − Yg ≈ −Y δΣ Y g, with g ~ N(0, T).

**(a) Head rotation, common to every estimator.** Rotate head direction v_i by φ toward a bulk direction w:

  δΣ = φ(λ_i − μ)(v_i wᵀ + w v_iᵀ),
  E‖δY g‖² = φ²(λ_i − μ)²(λ_i + μ) / ((λ_i + θ)(μ + θ))²,
  E‖Y g‖² = Σ_j λ_j/(λ_j + θ)².

Over all k head columns with w uniform in the bulk, the relative step error is A_rot · φ, where

  A_rot² = Σ_{i≤k} avg_{j>k} (λ_i − μ_j)²(λ_i + μ_j)/((λ_i + θ)(μ_j + θ))² / Σ_j λ_j/(λ_j + θ)².

In the strong-head limit A_rot² ≈ (head energy)/(bulk energy), and θ only lowers it. A_rot does not contain x_i/θ.
On the real rows (`results/lowbit_estimator/spectrum_stats.jsonl`) A_rot = 1.7–5.6 at d = 512 and 8.3 at d = 8192.
This bound is for the estimator's head matching T's. A weaker fitted head (K/ℓ near 1) is less sensitive, because the
factor (λ_i − μ) shrinks.

**(b) Diagonal cancellation, FA only.** FA's tail is a difference of two O(x) quantities, x + θ − h, whose result is
O(θ) on coordinates the head explains (h_i ≈ x_i). An error δh_i = ε_h h_i ≈ ε_h x_i in the head diagonal gives

  δΨ_i/Ψ_i = −ε_h x_i/Ψ_i ≈ −ε_h x_i/θ.

In Ψ-whitened coordinates, Σ̂ is I + W(κ − I)Wᵀ, and e_i is not in the head span. So the bulk part of the step on
coordinate i, g_i^⊥/Ψ_i, carries a relative error ε_h x_i/(θ − ε_h x_i). It blows up, or hits the floor, once
ε_h x_i ≳ θ. This is the known result, re-derived: FA's error is ε·x_i/θ on coordinates the head fully explains.

FA's tail stays self-consistent: diag Σ̂_FA = Ψ + h = x + θ exactly on unfloored coordinates, whatever h is. The
error therefore sits in the split between tail and head, not in the diagonal sum. That is why diagonal checks pass while
the step degrades.

## 4. Per estimator

### FA + θ

- Sketch Ny (d × l), at the refresh: ε_Ny → ε_h ≈ ε_Ny.
  - Tail: δΨ/Ψ = ε x_i/θ.
  - Diagonal sum: 0 (unfloored); ≤ ε (floored).
  - Step: ε x_i/θ.
- Deployed U' (d × k), stored after h is fixed: a rotation, step error A_rot ε. The diagonal-sum error is
  ε x_i/(x_i + θ) ≤ ε, because h stays fp32 and only the deployed head moves.
- K' (k), Dw = Ψ·max q (d), h (d), q (d): each O(ε) if rounded, but they are O(d) or O(k) and kept fp32.
- **Must be fp32: the sketch Ny**, or any store whose error stays below θ/x_max = 1/(x_max/θ). Measured x_max/θ is
  40–660 (d = 512) and 5400–6500 (d = 8192), so ε ≲ 1e-4, below bf16 (≈ 2e-3). U' can be int8.
  - Note: this split puts the low-bit damage in the sketch. The end-to-end bisect
    (`results/polon_fa_tail/lowbit/`) located the GPU failure in compact bf16 Ny.

### Polon (Nyström head, no tail refit)

There is no subtraction: Ny → (U, K) errors are rotation and eigenvalue errors, so the step error is A_rot ε, with no
x/θ factor. The diagonal Dw = x and its fill are fp32 O(d).

### cand + θ

The deployed matrix uses no difference of large numbers. The bulk is ℓ D_j + θ, from a pooled trace, not x − h.

- **U (d × k) in the metric.**
  - The bulk ℓI is exact in N = ℓI + U(K − ℓ)Uᵀ. A column error changes only the head term: a rotation (step A_rot φ)
    and a norm change (head weight relative 2(u_i·e_i), step ≤ 2ε).
  - Diagonal: δN_jj = 2Σ_i(K_i − ℓ)U_ji E_ji, so δN_jj/N_jj ≤ 2ε, and diag Σ̂_c has relative error ≤ 2ε·D_jN_jj/(D_jN_jj + θ).
- **U → ℓ through the update.** Substituting K⁺ into the code's ℓ⁺ (`_oi_observe`):

    ℓ⁺ = β ℓ + ρ (‖Z̃‖² − ‖Z̃Ũ‖_F²)/(d − k),

  the residual energy off the stored basis. With Ũ = Q + E (Q orthonormal, E the write error) and C = E[Z̃ᵀZ̃] in
  whitened coordinates,

    E‖Z̃Ũ‖² = tr QᵀCQ + 2 Σ_i K_i (q_i·e_i) + tr EᵀCE.

  - First order: 2Σ_i K_i(q_i·e_i), with q_i·e_i of size ε/√d and random sign. Relative to the bulk trace (d − k)ℓ it is
    ≈ 2ε·R·√(ΣK²)/(ΣK √d) ≤ 2εR/√d, where R = ΣK/((d − k)ℓ) is the head/bulk energy ratio. Under SR it is zero mean and
    averaged over ~1/ρ writes.
  - Second order (systematic, downward): tr EᵀCE ≈ k ε² tr C/d, so δℓ/ℓ ≈ −(k/d)(1 + R) ε².
  - So the hypothesis holds for x/θ: ℓ has no x/θ amplification. The mechanism is more specific than "averaging over
    d − k coordinates". The U error enters ℓ weighted by the head weights K_i, not uniformly. Its first-order term is
    diluted by √d. Its systematic term is second order and scales with (k/d)(1 + R), not with x_i/θ.
  - Measured (k/d)(1 + R) is 2.3–9.2 at d = 512 and 0.07–0.08 at d = 8192. For int4sr (ε² ≈ 0.02) the bias is
    0.05–0.2 of ℓ at d = 512 and negligible at d = 8192.
- **U → K:** K_i⁺ = βK_i + ρ‖Z̃ũ_i‖², so δK_i/K_i ≈ 2(q_i·e_i) + ε² tr C/(d K_i). This is O(ε) first order and
  O(ε²(1 + R)) second order, again with no θ.
- **U write noise accumulates (dynamics, not amplification).** U is the state: the next update starts from the rounded
  U. The model term carries the error and only the data term pulls it back. A rotation decays per update by
  r_i = ρ(1 − ℓ/K_i) ≤ 0.01, so

    φ² ≈ φ₁² (1 − (1 − 2r)ⁿ)/(2r)  →  about 40 φ₁² after n = 80 updates.

  - int4sr: φ ≈ 0.65 (d = 512) to 0.9 (d = 8192), so the head saturates.
  - int8: φ ≈ 0.03; bf16: φ ≈ 0.007–0.01.
  - Round-to-nearest can instead stall: a per-entry increment below half a quantum is lost. That makes the basis lag,
    which the formula does not model.
- **K (k), ℓ (1), D/q (d), rebase W (d), θ̃, and the damped factor Λ^-½ (d) and C (k × k):** each contributes ≤ ε to
  the step: ℓ by ℓD_j/(ℓD_j + θ) ≤ 1 and D by congruence. They are all O(d), O(k²) or O(1), so keep them fp32.

## 5. Amplification and bytes

Amplification (relative error in the deployed quantity per unit relative storage error ε of the tensor):

| estimator | tensor | (i) diagonal | (ii) step Σ̂⁻¹g |
|---|---|---|---|
| FA + θ | sketch Ny (d × l) → h, Ψ | tail Ψ: x_i/θ (sum Ψ + h: 0, floored ≤ 1) | x_i/θ |
| FA + θ | deployed U' (d × k) | x_i/(x_i + θ) ≤ 1 | A_rot √((d−k)/d) |
| FA + θ | K', Ψ/Dw, h, q | ≤ 1 | ≤ 1 |
| polon | Ny, U | ≤ 1 | A_rot √((d−k)/d) |
| cand + θ | U (one write) | ≤ 2 | A_rot √((d−k)/d) |
| cand + θ | U → ℓ (via update) | 2R/√d first order; (k/d)(1 + R)ε second order | ≤ 1 × that |
| cand + θ | U → K | 2 first order (zero mean) | ≤ 1 × that |
| cand + θ | U, accumulated over n updates | — | A_rot √((d−k)/d) · √((1−(1−2r)ⁿ)/(2r)) (≈ 6.3 at n = 80) |
| cand + θ | K, ℓ, D | ≤ 1 | ≤ 1 |

Measured on these rows: x_max/θ = 40–660 (d = 512) and 5400–6500 (d = 8192); A_rot = 1.7–5.6 (d = 512) and 8.3
(d = 8192).

Bytes per side (k = 256, l = 320; int8 / int4 carry one fp32 scale per 64-row block per column, dk/16 bytes):

| estimator | large state (stored format) | must stay fp32 | d = 512 total | d = 8192 total |
|---|---|---|---|---|
| cand + θ, U int4 | U 0.5625 dk | q, W, Λ^-½ (3d), K, ℓ, θ̃ (k + 2), C (k²): 4(3d + k² + k + 2) | 74 KB + 270 KB | 1.18 MB + 361 KB |
| cand + θ, U fp32 | U 4 dk | same | 524 KB + 270 KB | 8.4 MB + 361 KB |
| FA + θ | Ny fp32 4dl, U' int8 1.0625 dk | q, Dw, h (3d), K' (k) | 655 KB + 139 KB + 7 KB | 10.5 MB + 2.2 MB + 99 KB |

- At d = 512, cand's fp32 k × k core C (262 KB) outweighs its int4 U.
- The code also allocates polon's sketch tensors on cand stores, which start "first" never reads. A low-memory build
  can drop them. They are not counted above.

## 6. Measurement (real rows)

Setup:
- Harness: `results/lowbit_estimator/cand_real.py`, run by `run_all.sh`, scored by `score.py`, summarized by
  `summarize.py` into `summary.txt`. Factors are in `/mnt/ceph/users/nghosh/lowbit_estimator/`.
- cand + θ is the real optimizer step on CPU. It uses the existing raw damped placement on the cand tracker:
  `damped_placement="raw"`, `damped_theta_rule="spectral"`, `damped_G = c/√d`, which gives θ₀ = c·tr T/d.
  No emulation-side θ was needed.
- The row stream is identical to `fa_real.py`: the FA + θ fp32 factors on disk saw the same blocks.
- Sides: k_proj_B and v_proj_B of layers 5 and 11 (d = 512, 240 steps), and down_proj_A of layers 5 and 11
  (d = 8192, 80 steps). θ̃ refreshes every 20 steps.
- Score: e = ‖αŶ − Y_ref‖_F/‖Y_ref‖_F on 512 held-out rows, with one α per side.
- Known-answer check: the deployed operator matches an explicit fp64 inverse of D^½(I + U(K/ℓ − 1)Uᵀ)D^½ + θ̃I from
  the saved state to e ≤ 1.3e-6 at every save.

e against fp32 cand + θ (median over sides, max in brackets):

| U dtype | d = 512, step 80 | d = 512, step 240 | d = 8192, step 80 |
|---|---|---|---|
| bf16 | 0.0033 (0.0052) | 0.0097 (0.014) | 0.0060 (0.0066) |
| int8 | 0.011 (0.017) | 0.031 (0.044) | 0.023 (0.025) |
| int4sr | 0.145 (0.27) | 0.37 (0.52) | 0.26 (0.28) |

e against the dense (T_t + θI)⁻¹ (median over sides):

| arm | d = 512, step 80 | d = 512, step 240 | d = 8192, step 80 |
|---|---|---|---|
| cand + θ fp32 | 0.515 | 0.387 | 0.726 |
| cand + θ bf16 | 0.515 | 0.387 | 0.726 |
| cand + θ int8 | 0.515 | 0.390 | 0.726 |
| cand + θ int4sr | 0.536 | 0.532 | 0.755 |
| FA + θ fp32 | 0.317 | 0.287 | 0.681 |
| cand + θ fp32 vs FA + θ fp32 | 0.497 | 0.494 | 0.391 |

For comparison, FA's own low-bit arm on the same rows (`step_err_real.py`, against fp32 FA, no α) gives, for bf16
RN Ny at step 80: 0.16 at d = 512 and 0.042 at d = 8192. FA's fp32 probe re-draw spread is 0.31 and 0.28.

Findings:
1. **No x/θ amplification in cand + θ.**
   - The int8/bf16 error ratio is 3.4 at d = 512 and 3.8 at d = 8192, the ratio of the per-write ε (≈ 3.6).
   - e(8192)/e(512) is 1.8–2.1 at each dtype, while x_max/θ grows about 10× (the predicted 2–4 came from A_rot and
     (d − k)/d).
   - No arm produced a nonpositive level or a nonfinite state.
2. **bf16 and int8 U are free at this horizon.** Against the dense target they move e by ≤ 0.003, which is two orders
   below the estimator's own error.
3. **int4sr fails, through accumulation, not amplification.**
   - The error grows over the run: 0.044 → 0.145 → 0.37 (steps 20, 80, 240, d = 512).
   - Against dense it gives up most of the gain fp32 makes between steps 80 and 240 (0.53 vs 0.39).
   - The level rises 20–38% above fp32 at step 240. Missed head energy lands in the bulk, which outweighs the
     second-order downward term −(k/d)(1 + R)ε².
4. **The magnitudes miss the prediction by 3–15×, in the safe direction.**
   - bf16 and int8 came in 3–15× below the predicted ranges, and int4sr about 2–3× below.
   - A_rot used T's spectrum, but the tracker's head is still weak at these horizons. Start "first" carries the prior
     N₀ = I with weight β^t = 0.45 at step 80; at step 20, K/ℓ ≤ 2 at d = 512. Rotations are cheap while (λ − μ) is small.
   - The error grows roughly linearly in steps, not as √n: 2.9× from step 80 to 240 against the predicted ≤ √3. Over
     this window the growing head strength (K/ℓ_max 8 → 45) and the accumulation cannot be separated. The stationary
     level is not measured.
5. **cand + θ vs FA + θ, both fp32.** FA is closer to dense at every width and step: 0.32 vs 0.52 at d = 512, step 80,
   and 0.68 vs 0.73 at d = 8192. The two steps differ by 0.50 (d = 512) and 0.39 (d = 8192). Part of cand's gap is its
   burn-in, since it improves 0.52 → 0.39 from step 80 to 240. A same-horizon comparison past burn-in is not run.

Open:
- cand's stationary int4sr error, after the head has converged (≫ 240 steps).
- Whether int4 with a larger restoring rate, or periodic fp32 re-orthonormalization from a higher-precision copy,
  keeps φ bounded.
- FA's bf16 damage falls with d (0.16 → 0.04) while x_max/θ rises. FA's real-row damage is therefore not set by
  x_max/θ alone. The share of coordinates near the floor is a candidate; it is not measured here.
