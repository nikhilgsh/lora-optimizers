# Prediction: cand + θ with low-bit U on real rows (written before any arm ran)

Derivation: `docs/notes/low_bit_estimator.md`. Inputs measured on the rows before any arm ran:
`spectrum_stats.py` → `spectrum_stats.jsonl`. Those inputs are x_max/θ = 40–660 (d = 512) and 5400–6500 (d = 8192),
and the rotation factor A_rot = 1.7–5.6 (d = 512) and 8.3 (d = 8192).

Score: e = ‖α Ŷ − Y_ref‖_F / ‖Y_ref‖_F on 512 held-out rows, Ŷ = Σ̂⁻¹G, with one α per side.
Sides: k_proj_B and v_proj_B of layers 5 and 11 (d = 512), down_proj_A of layers 5 and 11 (d = 8192).

Mechanism predicted: U storage error enters cand + θ only as a head rotation φ (no x/θ factor), so e ≈ A_rot·φ.
Per-write column error ε: bf16 ≈ 1.6e-3, int8 ≈ 5.7e-3, int4sr ≈ 0.15.
Rounding of a moving U acts as fresh noise each write; the tracker restores at rate ρ(1 − ℓ/K) ≤ 0.01 per step, so
over 80 steps φ² ≈ 40·ε²·(d − k)/d.

| arm (vs fp32 cand + θ), steps 20–80 | d = 512 | d = 8192 |
|---|---|---|
| bf16 | 0.01–0.04 | 0.03–0.10 |
| int8 | 0.03–0.15 | 0.10–0.30 |
| int4sr | ≥ 0.4 (φ ≈ 0.65, saturated) | ≥ 0.5 (φ ≈ 0.9) |

- No arm collapses: the level ℓ stays > 0 and finite, and there is no FA-style margin blow-up.
- The error ratio int8/bf16 is about 3–4, the ratio of the ε values. It does not track x/θ.
- e(8192)/e(512) is about 2–4 at the same dtype, through A_rot and (d − k)/d, not x/θ (which grows about 10×).
  - If e instead scales with x_max/θ, the derivation is wrong.

Against the dense (T_t + θI)⁻¹, where T_t is the debiased EMA (cb = 0.99) of the same blocks and θ = c·tr T_t/d:

| arm | d = 512 | d = 8192 |
|---|---|---|
| fp32 cand + θ | 0.2–0.4 | 0.5–0.8 |
| FA + θ fp32 (fa_real.py factors) | ≤ cand + θ | ≤ cand + θ |
| bf16 / int8 cand + θ | fp32 + ≤ 0.05 | fp32 + ≤ 0.1 |
| int4sr cand + θ | ≥ fp32 + 0.2 | ≥ fp32 + 0.2 |

- cand + θ vs FA + θ, both fp32: relative difference 0.2–0.5 (d = 512) and 0.4–0.7 (d = 8192).
- 240 steps at d = 512:
  - fp32 cand + θ vs dense improves by 0.05–0.1 from step 80 (U keeps converging).
  - bf16 and int8 vs fp32 grow at most √3× from their step-80 values.
  - int4sr stays saturated.

## Outcome (summary.txt; written after the runs)

| prediction | result | verdict |
|---|---|---|
| no collapse, ℓ > 0 | all arms finite, ℓ > 0 | holds |
| int8/bf16 error ratio 3–4 | 3.4 (d = 512), 3.8 (d = 8192) | holds |
| e(8192)/e(512) 2–4, not x/θ (~10×) | 1.8–2.1 | holds (low edge) |
| bf16 0.01–0.04 / 0.03–0.10 | 0.0033 / 0.0060 | 3–15× lower |
| int8 0.03–0.15 / 0.10–0.30 | 0.011 / 0.023 | 3–13× lower |
| int4sr ≥ 0.4 / ≥ 0.5 | 0.145 / 0.26 at step 80; 0.37 at step 240 (d = 512) | lower; saturating with n |
| fp32 cand vs dense 0.2–0.4 / 0.5–0.8 | 0.515 / 0.726 | d = 512 missed (worse); d = 8192 holds |
| FA ≤ cand vs dense | 0.317 vs 0.515; 0.681 vs 0.726 | holds |
| cand vs FA 0.2–0.5 / 0.4–0.7 | 0.497 / 0.391 | edge / just below |
| 80 → 240: fp32 vs dense improves 0.05–0.1 | 0.128 | slightly more |
| 80 → 240: bf16 and int8 grow ≤ √3 | ×2.9, ×2.75 | missed: about linear growth |

The magnitude miss is attributed to A_rot being computed from T's spectrum, while the tracker's head at these horizons
is weak (prior weight β^t). This attribution is not tested separately.
