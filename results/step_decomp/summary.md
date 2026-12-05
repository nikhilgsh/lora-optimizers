# Per-step loss change of the candidate's step-250 continuations: first order, second order, reference point

**Verdict.** The linear model's over-prediction of progress comes from the missing second-order term along the
step (Q), not from the reference point (R). The trapezoid rule (c), which includes ½ΔᵀHΔ, reproduces the measured
per-step ΔL (correlation 0.993 / 0.995; 40-step sums within 0.3%). First order at the iterate (b) over-predicts the
decrease 4.5× (plain) and 7.2× (ℓ=1). The curvature term along the step cancels 78% / 86% of it: each step goes
1.54× / 1.74× (median) past the line minimum along its own direction, where 2 is the edge of no decrease. Moving the
reference to the smoothed trajectory (d) leaves the sum 2–3× too large and decorrelates it from ΔL.

Data: 40-step continuations from `lin_cand_lr0.12/ckpt250`, plain (`iter250`) and with `--lowrank_track_level_one`
(`iter250_l1`); w = all 112 LoRA pairs flattened (N = 180,355,072); L = B16 loss on the 50 seed-1 batches of the
existing shares (token-weighted L(w̄) 0.4911906 against `bar250_s1`'s 0.4911925). Definitions in `decomp.py`.

Columns (signed changes in L, negative = progress; Δ_t = w_{t+1} − w_t):
- ΔL = L(w_{t+1}) − L(w_t), measured.
- a = ⟨g(w̄), Δ_t⟩, with w̄ the mean of w_1..w_40 (the fixed-reference linear model).
- b = ⟨g(w_t), Δ_t⟩, first order at the iterate.
- c = ⟨(g(w_t) + g(w_{t+1}))/2, Δ_t⟩, the trapezoid rule, exact to second order.
- e = ⟨g(w_{t+1}), Δ_t⟩; c − b = ½ΔᵀHΔ to second order.
- d = mean over |s − t| ≤ 5 of ⟨g(w_s), Δ_t⟩ ≈ ⟨g(w̄_t), Δ_t⟩, the smoothed trajectory. Exact passes at t = 5, 20, 34
  show the window mean overstates it by 4–24%.

Statistics: sum over the 40 steps; corr = per-step correlation with ΔL; fit t=0 / t=39 = ends of the least-squares
line over the window; rms = per-step rms of (column − ΔL).

**Table 1. Plain continuation (`iter250`).**

| col | sum | corr | fit t=0 | fit t=39 | rms(col−ΔL) |
|---|---|---|---|---|---|
| ΔL | −7.96e-3 | 1 | −2.25e-4 | −1.73e-4 | 0 |
| a | −5.48e-3 | −0.08 | +1.56e-3 | −1.83e-3 | 1.03e-3 |
| b | −3.55e-2 | 0.93 | −9.55e-4 | −8.21e-4 | 6.91e-4 |
| c | −7.94e-3 | 0.993 | −2.25e-4 | −1.72e-4 | 1.6e-5 |
| e | +1.96e-2 | 0.94 | +5.05e-4 | +4.77e-4 | 6.92e-4 |
| d | −1.66e-2 | 0.17 | +5.0e-5 | −8.81e-4 | 5.02e-4 |

**Table 2. Continuation with ℓ = 1 (`iter250_l1`).**

| col | sum | corr | fit t=0 | fit t=39 | rms(col−ΔL) |
|---|---|---|---|---|---|
| ΔL | −5.13e-3 | 1 | −1.12e-4 | −1.45e-4 | 0 |
| a | −3.19e-3 | 0.09 | +1.78e-3 | −1.94e-3 | 1.10e-3 |
| b | −3.69e-2 | 0.94 | −9.30e-4 | −9.13e-4 | 7.95e-4 |
| c | −5.13e-3 | 0.995 | −1.10e-4 | −1.47e-4 | 1.5e-5 |
| e | +2.66e-2 | 0.94 | +7.11e-4 | +6.20e-4 | 7.95e-4 |
| d | −1.52e-2 | 0.18 | +2.1e-4 | −9.64e-4 | 5.77e-4 |

Readings:
1. The fixed-w̄ column a has the right 40-step sum within 0.6–0.7× (it telescopes to ⟨g(w̄), w_40 − w_0⟩) but no
   per-step correlation, and it carries the ramp (+1.6e-3 → −1.8e-3) of `polar_step_flow.md` §5h item 3. ΔL, b and c
   do not ramp (slopes below 4e-6 per step).
2. ℓ = 1 takes the same first-order step (Σb −3.69e-2 vs −3.55e-2) but overshoots further along it (1.74× vs 1.54×
   the line minimum), and gains 36% less loss over the 40 steps from the same start.
3. Not re-measured: the 38-side restriction behind §5h item 3's 1.5e-5 (only whole-adapter products were saved).

Commands (allocation 7575426, 2× RTX PRO 6000, ~94 s per gradient pass, 45 passes per unit; cancelled after):
```bash
F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12
CUDA_VISIBLE_DEVICES=0 python -u results/step_decomp/decomp.py --ckpt $F/ckpt250 --iter_dir $F/iter250 --out results/step_decomp/iter250.pt --smooth_exact 5,20,34
CUDA_VISIBLE_DEVICES=1 python -u results/step_decomp/decomp.py --ckpt $F/ckpt250 --iter_dir $F/iter250_l1 --out results/step_decomp/iter250_l1.pt --smooth_exact 5,20,34
python results/step_decomp/decomp.py --analyze results/step_decomp/iter250.pt   # and iter250_l1.pt
```
