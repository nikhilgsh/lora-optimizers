# Long-run noisy quadratic: which d-side metric gives the lowest loss after many steps?

Thread note for `docs/notes/dside_metric_oracle.md`. Two static criteria rank the d-side candidates differently: the
T̃-weighted step error to the dense step (J_cos = J_T of `metric_oracle.cos_err(·, ·, T̃)`) and the greedy one-step
expected loss decrease at each metric's best lr (J_loss, `scripts/diag/loss_closeness.py`). J_loss scores the noise part
of one step as pure loss, which averages out over many steps. Arbiter here: the loss after T steps of polon's optimizer
on a noisy quadratic, each metric at its own tuned lr.
Code: `lora_playground/longrun_quadratic.py` (tests `tests/test_longrun_quadratic.py`), driver
`scripts/diag/longrun_quadratic.py`, results `results/longrun_quadratic/`.

## Model (one module side)

Symbols: r = 256, d the side's width; Y = X − X* (r × d; B side transposed); H, Σ, Q (d × d).

- Loss L(X) = ½ tr(Y H Yᵀ), H = T̃ = c_a T + c_b I (merged truth T of both passes, damped as polon damps its
  diagonal, as in `loss_closeness.py`).
- Start Y₀ = ḡ H⁻¹, so the mean gradient at the start is ḡ.
- Gradient g_t = Y_t H + ε_t, rows of ε_t iid N(0, Σ), independent over t; Σ = T − ḡᵀḡ/r (undamped; no negative
  eigenvalue occurred on the sides run).
- Polon's momentum (optim.py:4090, 4402-4406): m_t = β m_{t−1} + (1 − β) g_t, consumed m̂_t = β m_t + (1 − β) g_t,
  β = 0.9, m_0 = 0.
- Step Δ_t = msign(m̂_t Q^{−1/2}) Q^{−1/2}, Q fixed; u_t = Δ_t/‖Δ_t‖_F; Y_{t+1} = Y_t − lr_t u_t (the merged
  Frobenius rule's unit direction, optim.py:1559, with one scale).
- Schedules: constant lr (one run gives every horizon), and WSD (constant for T/2, then linear to 0 at T).
- Measure: excess loss E[L(X_T)] − L(X*) = E ½ tr(Y_T H Y_Tᵀ), reported as a fraction of L₀ = L(X₀), averaged over 8
  chains, for T ∈ {200, 1000}, each candidate at its best lr.
- Candidates: `metric_oracle.candidate_forms` (diag, polon, eigkl, eigtop, polon_z, polon_zj, polon_zgrid, eigtop_zgrid;
  z grids selected on the window's real momenta, Frobenius, exactly as `loss_closeness.py`) plus dense T̃.
- lr tuning: grid lr/‖Y₀‖_F = 0.0078 · 2^{j/2}, j = −3..3 (centre from a coarse dense pilot), extended by √2 while any
  horizon's best sits on an edge, then refined to 2^{1/8} spacing around each horizon's best. Every reported optimum is
  interior.
- Common random numbers: the noise depends only on (seed, chain, step), so all lrs and candidates of a side see the same
  draws; differences between candidates are paired.
- msign in the loop: coupled Newton-Schulz on the r × r Gram (`msign_ns`, fp32, tol 1e-5; relative error to the
  float64-eigh `metric_oracle.msign` ≤ 2e-5 on test matrices), because batched 256 × 256 eigh costs ~17 ms per matrix on
  the A6000. The static criteria use the exact msign.
- Static criteria recomputed in the driver with the formulas of `loss_closeness.py` (J_T matches its json to 3 decimals;
  J_loss differs slightly through the merged truth and the shrunk ḡ below).

## Assumptions (marked)

- (assumed) One factor side alone: the other factor, the merged A/B coupling of the update size and the r-side metric are
  ignored; the side's share of the merged step is a constant absorbed into lr.
- (assumed) Quadratic loss with Hessian H = T̃ (T ≈ Gauss-Newton), fixed over the run; noise covariance Σ fixed and
  independent of Y; iid noise over steps (the measured mean-gradient drift of `momentum_model.md` is not modelled).
- (assumed) Q fixed over the whole horizon (a refresh window is 200 steps; T = 1000 holds it for five).
- (choice) ḡ = pooled mean of the two truth passes, shrunk so ‖ḡ‖² = ⟨G₁, G₂⟩ (the unbiased estimate,
  `momentum_model.md`); the pooled mean carries pass noise that would raise the per-step SNR ‖ḡ‖²/(r tr Σ) from
  ≈ 0.005 to ≈ 0.0077. With the shrink the simulated SNR is the measured one (table below).
- (derived) A constant lr's trajectory up to step 200 is the same run's first 200 steps, so T = 200 and T = 1000 come
  from one run per lr (const schedule only).

## Results

Step-8000 checkpoint of the B16 polon run, L3 q_proj.B, k_proj.B, v_proj.A, o_proj.B and L11 q_proj.A; constant lr;
8 chains, seed 0. Simulated SNR ‖ḡ‖²/(r tr Σ): 0.0037 (11.q_A), 0.0051 (3.k_B), 0.0143 (3.v_A), 0.0027 (3.o_B),
0.0053 (3.q_B); the pooled-mean ḡ would give 0.0053-0.0169.

Command (local A6000, ~5 min per 2048-wide side per half of the candidates, data load ~3 min):
```
PYTHONPATH=. python scripts/diag/longrun_quadratic.py --sides <L.module.side> --cands diag,polon,eigkl,eigtop,dense
PYTHONPATH=. python scripts/diag/longrun_quadratic.py --sides <L.module.side> --cands polon_z,polon_zj,polon_zgrid,eigtop_zgrid
python scripts/diag/longrun_quadratic.py --summarize results/longrun_quadratic      # summary.json, summary.txt
```

Columns: excess loss at the candidate's tuned lr as a fraction of L₀ (lower is better); best = lowest; ρ = Spearman over
the 8 structured candidates (dense excluded, as in `loss_closeness.py`) between tuned excess and J_cos / J_loss
(synthetic momenta a ḡ + b G Σ^{1/2}) / J_loss (real window momenta, cross-fitted ḡ). The chain-to-chain standard error
of each candidate's paired difference to dense is ≤ 0.0006 L₀ (`summary.txt`): every gap in the tables is resolved by
the simulation (the model's own error is not in this number).

#### const, T = 200

| side | diag | polon | eigkl | eigtop | polon_z | polon_zj | polon_zgrid | eigtop_zgrid | dense | best | ρ(J_cos) | ρ(J_loss syn) | ρ(J_loss real) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11.q_proj.A | 0.891 | 0.814 | 0.836 | 0.815 | 0.820 | 0.818 | 0.819 | 0.819 | 0.745 | dense | 0.69 | 0.98 | 0.74 |
| 3.k_proj.B | 0.786 | 0.749 | 0.706 | 0.758 | 0.740 | 0.696 | 0.726 | 0.720 | 0.694 | dense | 0.93 | 0.95 | -0.33 |
| 3.o_proj.B | 0.799 | 0.758 | 0.779 | 0.771 | 0.765 | 0.764 | 0.762 | 0.783 | 0.743 | dense | 0.31 | 0.98 | 0.93 |
| 3.q_proj.B | 0.844 | 0.768 | 0.783 | 0.777 | 0.787 | 0.757 | 0.769 | 0.781 | 0.713 | dense | 0.64 | 0.90 | 0.71 |
| 3.v_proj.A | 0.790 | 0.696 | 0.712 | 0.700 | 0.738 | 0.713 | 0.700 | 0.698 | 0.653 | dense | 0.69 | 0.90 | 0.38 |

median ρ: J_cos 0.69, J_loss syn 0.95, J_loss real 0.71; dense best on 5/5; all optima interior: True

#### const, T = 1000

| side | diag | polon | eigkl | eigtop | polon_z | polon_zj | polon_zgrid | eigtop_zgrid | dense | best | ρ(J_cos) | ρ(J_loss syn) | ρ(J_loss real) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11.q_proj.A | 0.638 | 0.518 | 0.544 | 0.522 | 0.506 | 0.500 | 0.505 | 0.500 | 0.380 | dense | 0.79 | 0.36 | -0.05 |
| 3.k_proj.B | 0.473 | 0.437 | 0.335 | 0.446 | 0.379 | 0.336 | 0.377 | 0.358 | 0.314 | dense | 0.98 | 0.93 | -0.24 |
| 3.o_proj.B | 0.487 | 0.427 | 0.439 | 0.432 | 0.433 | 0.431 | 0.429 | 0.437 | 0.376 | dense | 0.55 | 0.90 | 0.95 |
| 3.q_proj.B | 0.568 | 0.473 | 0.473 | 0.477 | 0.485 | 0.424 | 0.469 | 0.467 | 0.340 | dense | 0.79 | 0.55 | 0.38 |
| 3.v_proj.A | 0.472 | 0.372 | 0.375 | 0.379 | 0.406 | 0.369 | 0.360 | 0.353 | 0.289 | dense | 0.93 | 0.48 | -0.21 |

median ρ: J_cos 0.79, J_loss syn 0.55, J_loss real -0.05; dense best on 5/5; all optima interior: True

Findings:

1. The dense metric T̃ has the lowest tuned excess loss on 5 of 5 sides at both horizons. At T = 1000 its lead over
   polon is 0.05-0.14 L₀ (0.052 on 3.o_B; 0.124-0.138 on 3.k_B, 3.q_B, 11.q_A); at T = 200 it is 0.014-0.069 L₀.
   J_loss's prediction that polon matches or beats dense (3.o_B: J_loss syn −0.039) does not survive many steps.
2. Which criterion agrees depends on the horizon. At T = 200 J_loss (synthetic) ranks like the simulation (median ρ
   0.95) and J_cos less so (0.69). At T = 1000 J_cos is the better predictor (median 0.79) and J_loss falls (synthetic
   0.55, real −0.05). J_loss on real momenta is the least reliable at both horizons.
3. The disputed pair polon vs eigtop_zgrid (J_cos favours eigtop_zgrid on every side, J_loss syn favours polon on 4/5):
   at T = 200 polon wins on 4/5 sides (all but 3.k_B); at T = 1000 eigtop_zgrid wins on 4/5 (all but 3.o_B). Paired gap
   to dense at T = 1000, polon / eigtop_zgrid: 0.138 / 0.120 (11.q_A), 0.124 / 0.045 (3.k_B), 0.052 / 0.062 (3.o_B),
   0.133 / 0.127 (3.q_B), 0.083 / 0.064 (3.v_A).
4. The dense lead grows with horizon on every side (paired gap at T = 1000 > at T = 200), and so does the spread between
   candidates.
5. At T = 1000 the runs are still progress-limited: the best excess is 0.29-0.38 L₀, not a noise floor; the tuned lr
   falls with T (dense on 3.q_B: lr/‖Y₀‖_F = 0.011 at T = 200, 0.0066 at T = 1000).

Reading (inferred, not separately measured): L₀ = ½ tr(ḡ H⁻¹ ḡᵀ) sits mostly in low-curvature directions of H, and a
metric's long-run value is how fast it moves there; the one-step criterion charges each step's H-weighted noise energy
against a single step's gain, which dominates only when few steps are taken.

## Caveats

- One side alone, quadratic with H = T̃, Σ fixed, iid noise, Q fixed for 1000 steps (assumptions above); the real loss is
  not quadratic over 1000 steps and T drifts.
- L₀ is set by ḡ H⁻¹, so the low-curvature end of T̃ (where the damping c_b acts) holds much of the initial loss; the
  damping was held at polon's own level, not varied.
- Five sides, one checkpoint. Not run: the 8192-wide sides and the sides where J_loss most favours polon over dense
  (3.v_B J_loss syn −0.66, 3.gate_B −0.15).
- Constant lr in the tables; WSD below is the only check of schedule dependence.

## WSD schedule (3.k_proj.B only)

`--schedules wsd` (one run per horizon; `summary.txt`). Tuned excess / L₀, T = 200: dense 0.728, polon_zj 0.727
(paired −0.0009 ± 0.0002: polon_zj ahead by less than 0.1 % of L₀), eigkl 0.739, polon 0.775, diag 0.801;
T = 1000: dense 0.320 best, polon_zj 0.335, eigkl 0.336, polon 0.433, diag 0.441. ρ(J_cos) 0.93 / 0.90,
ρ(J_loss syn) 0.95 / 0.88 at T = 200 / 1000. WSD is worse than constant lr for every candidate at T = 200 and for
dense at T = 1000 (0.320 vs 0.314): in this progress-limited regime decaying the lr costs progress more than it removes
noise. The ranking matches the constant-lr one. 3.q_proj.B WSD was started and stopped (not run).

