# Steady state of polon's warm-started Nyström sketch

Code: `lora_playground/warm_sketch.py` (refresh map, simulator `WarmSketchSim`, linearized theory `stationary_var`),
tests `tests/test_warm_sketch.py`, driver `python scripts/diag/warm_sketch.py --side <L>.<module>.<A|B> --levers --out
results/warm_sketch/<name>.json`, tables `python scripts/diag/warm_sketch_table.py > results/warm_sketch/tables.md`.
Thread: `docs/notes/dside_metric_oracle.md` (premise A12); one-shot theory `docs/notes/trunc_deteq.md`.

## Answers

1. **Polon's warm-started sketch reaches exact top-k of the population, not the one-shot floor.** Averaged over refreshes 6–14
   of the simulation, its T-weighted step error sits between 0.004 below and 0.020 above exact top-k of the population, and 0.05–0.09 below the one-shot sketch of the same
   estimate (k_proj.B excepted, where every top-type metric is near 0.19). It is also 0.005–0.013 *below* exact top-k
   of the noisy full-EMA estimate, because Ritz values on a subspace fixed by earlier windows are not inflated by the
   current window's noise.
2. **The model reproduces polon's measured level on every side** without fitted constants: simulated 0.300 / 0.192 / 0.230 /
   0.226 / 0.303 against polon's real metric 0.288 / 0.194 / 0.225 / 0.222 / 0.302 scored the same way (L11 down_A,
   L3 k_B, q_A, q_B, up_B). It also reproduces the subspace (overlap with the population top-k 0.86–0.91 vs polon's
   0.86–0.93) and the refresh-to-refresh rotation (0.88–0.93 vs polon's 0.91–0.95).
3. **Convergence**: per-refresh contraction c ≈ a + (1 − a)λ_m/λ_i, median 0.16–0.23 over pairs. The error settles
   within 0.005 of steady state in about 5 refreshes (1000 steps) from a random start.
4. **Levers.** Oversampling p, KL vs top-k selection and refresh cadence each move the error by ≤ 0.01 on four of the
   five sides; the estimator is not the bottleneck. Two levers move it:
   - k: going to 512 on the 8192-wide sides takes 0.30 → 0.24–0.25; 384 on k_B takes 0.19 → 0.14.
   - A full probe on k_B (p = 256, ℓ = d): 0.19 → 0.08. It lets the KL rule find the λ < 1 directions, which a sketch that
     emphasizes large eigenvalues never sees.

   The remaining gap to oracle_q on q_B (0.226 vs 0.142) and k_B (0.19 vs 0.024) is structural. Exact top-k of the
   population already sits at 0.207 and 0.196 there.

## Recursion (traced; `lora_playground/optim.py`)

Production flags (`ckpt_step8000/meta.json` command line): `--curvature_beta 0.99 --lowrank_sketch_stride 2
--lowrank_refresh_every 200 --lowrank_oversample 16 --lowrank_probe rademacher --lowrank_ny_store resid8
--precond one-sided`, refresh core default `eigh`, rank k = 256 (capped at d/2).

Symbols (one module side, width d, all d-vectors in coordinates whitened by Dw):
- g (r × d) the factor gradient, Z = g/√r (one-sided, `:8043`), statistic H = ZᵀZ, population T = E[H].
- raw = polon's diagonal EMA (`pair_state["Q"/"P"]`), Dw = raw at the last refresh, Zw = Z Dw^{-1/2} (`:8051`).
- U (d × k, orthonormal), K (k), R̂ = I + U(K − I)Uᵀ; G (d × p) probe columns, Om = [U | G], ℓ = k + p.
- b = β² = 0.9801 per sketch update (stride 2: an update every second step, `:8028-8031`); n_upd = 100 updates per window;
  a = b^{n_upd} = β^{200} = 0.134.

Between refreshes (`:8065`, `_ny_ema` `:8109`): Ny ← b Ny + (1 − b) Zwᵀ(Zw Om). The probe is fixed over the window.

At refresh j + 1 (`_refresh_fit` `:8328-8458`, `_refresh_write` `:8459-8498`), the sketch holds Ny = X Om_j with
$$X_{j+1} = a\,\hat R_j + \sum_{s\in\text{window}} w_s H_s^{(w)},\qquad \textstyle\sum_s w_s = 1-a .$$
So the sketch sees the re-seeded previous estimate R̂_j plus the window's EMA of the moving, noisy statistic. Then:
1. Nyström with shift ν = 1e-6‖Y‖: Yn = Y + ν Om, F = Yn chol(Omᵀ Yn)^{-T} (`:8352-8366`). Basis Uf of range(F) and
   Mf = UfᵀN Uf by Cholesky-QR (`:8375-8380`).
2. Re-base to the current raw: sc = (Dw/raw)^{1/2}, G = sc ⊙ Uf, orthonormalized to Qg (`:8397`, `:8424-8436`).
3. Rayleigh–Ritz with the diagonal fill: res = (1 − diag(Qg core Qgᵀ))₊ and Kfull = core + Qgᵀ diag(res) Qg
   (`:8438-8439`), which makes the metric's diagonal 1 in the new coordinates.
4. Selection: the k eigenpairs of Kfull with the largest λ − 1 − log λ (`:8464`) give U_{j+1}, K_{j+1}; then Dw ← raw (`:8471`, `:8484`).
5. Re-seed: fresh G_{j+1} (Rademacher, seeded by the step, `:8491`), Om_{j+1} = [U_{j+1} | G_{j+1}], and
   Ny = R̂_{j+1} Om_{j+1} (`:8497-8498`).

`refresh` / `reseed` reproduce the optimizer's own forced refresh from its state: R̂ agrees to relative error below 1e-3 (the
optimizer runs in fp32), and the re-seeded Ny agrees to 1e-5 (`test_refresh_and_reseed_match_optimizer`).

## Model

- Population T_pop = s T_truth, with T_truth the merged two-pass truth and s = tr S_ema / tr T_truth (1.06–1.08 on these sides). The
  diagonal is the real, non-isotropic one. (assumed: A7, A8 — T is fixed over the refreshes.)
- Statistic: per sketch update, m Gaussian rows Z ~ N(0, T_pop)/√m. The same draws feed raw (EMA of diag ZᵀZ) and Ny.
  (assumed: A10, with steps independent, so stride 2 halves the samples.)
- m = ν = n_eff(EMA_200)/n_w(β, 200). n_eff comes from the real 200-step every-step EMA of the statistic (`gstats8000.pt`) by
  Wishart Frobenius matching, E‖S − T‖_F² = (tr²T + ‖T‖_F²)/n, with the truth's own noise ‖T1 − T2‖²/4 removed.
  n_w(b, n) = (1 + b)/(1 − b) · (1 − a)/(1 + a) is the window part's effective count. (measured)
- The resulting n_full/d (stride-2 full EMA) is 0.68 (L11 down_A), 1.32 (up_B), 1.70 (q_B), 2.92 (q_A) and 8.9 (k_B).
- Per-step n_eff is flat in the averaging length on k_B, q_B and up_B, but falls with it on q_A (182 → 65 per step from 25 to 200
  steps) and on L11 down_A (153 → 58). On those two sides the gradients are correlated across steps or drift, so the
  iid-steps model is only calibrated at the 200-step horizon. (measured)
- Scoring as geomT: real window momenta (19, r = 256). The reference is the dense step with Tref = ca T_pop + cb I, the
  geometry is T-weighted, and the step diagonal is D = ca raw + cb, with (ca, cb) from polon's D = ca q + cb.
- The refresh runs in fp64, while polon runs fp32 with int8 residual storage. (approximated)

## Theory (linearized; derived at first order in the angle)

Write U_j = V_k + V_⊥Θ_j, where V are the eigenvectors of R = Dw^{-1/2} T Dw^{-1/2} with eigenvalues λ in descending order. Treat
one refresh as one subspace-iteration step of X_{j+1} from U_j, ignoring G, which only helps. For pair (m ∉ top-k, i ∈ top-k):
- X's eigenvalues: μ_i = aK_i + (1 − a)λ_i on V_k and a + (1 − a)λ_m off it.
- X's own top-k tangent: Φ = [a(K_i − 1)θ + (1 − a)n]/(μ_i − μ_m).
- One power step contracts the remaining error by ρ = μ_m/μ_i: θ' = Φ + ρ(θ − Φ).

Together:
$$\theta_{j+1} = c\,\theta_j + \frac{1-a}{\mu_i}\,n_j,\qquad c = \frac{aK_i + (1-a)\lambda_m}{\mu_i},\qquad \mathbb E\,n_{mi}^2 = \frac{\lambda_m\lambda_i}{n_w}.$$
With K_i = λ_i this reduces to c = a + (1 − a)λ_m/λ_i. The stationary variance is
$$\mathrm{Var}\,\theta_{mi} = \frac{(1-a)^2\lambda_m\lambda_i}{n_w\mu_i^2(1-c^2)} = \frac{\rho(1+a)}{n_{\rm full}(1-\rho)(1+c)},\qquad \rho = \lambda_m/\lambda_i,$$
against ρ/(n_full(1 − ρ)²) for exact top-k of the full EMA, n_full = n_w(1 + a)/(1 − a).
- Well-separated pairs (ρ → 0): the two are equal (`test_separated_limit_equals_full_ema`). The re-seeded R̂ carries the
  EMA's memory through the refresh, so the warm sketch is as good as exact eigenpairs of the full EMA.
- Near the boundary (ρ → 1): the warm sketch is slower than the noise, so it averages over 1/(1 − c) refreshes and mixes
  less. Mixing two near-equal eigenvalues costs nothing in the step error anyway.

Checks:
- Measure: commutator ‖[UUᵀ, R]‖²_F/(2k) (0 for any k eigenvectors). Its first-order value is Σθ²(λ_i − λ_m)²/k.
- Theory vs simulation on this measure: within 10% on q_A, q_B, up_B and L11 down_A (0.457 vs 0.448, 0.816 vs 0.778,
  4.09 vs 3.69, 10.3 vs 9.4). On k_B (k = d/2) the theory is 0.011 and the simulation 0.025.
- Step error from theory draws (U sampled from the stationary law, Ritz K): within 0.005 of the simulation on every side.
- Planted toy (`test_theory_matches_simulated_stationary_variance`, p = 0): simulated Σθ² 0.51 vs predicted 0.66.

## Results (step-8000 window, T-weighted 1 − cos, mean over refreshes 6–14 of the simulation)

Column definitions:
- one-shot: polon's refresh (with fill) of the simulated full EMA from a fresh Gaussian ℓ-probe.
- noisy KL-k / top-k: exact eigenpairs of that same estimate.
- warm sim: polon's recursion.
- warm theory: error of draws from the linearized stationary law.
- pop: exact eigenpairs of the population.
- polon (merged truth): polon's real D, U, K scored in this model's geometry.
- polon geomT / oracle_q: the measured cross-fit values (`results/oracle_window/geomT_step8000_L*.json`).

| side | d | n_full/d | one-shot | noisy KL-k | noisy top-k | warm sim | warm theory | pop top-k | pop KL-k | polon (merged truth) | polon geomT | oracle_q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11.down_proj.A | 8192 | 0.68 | 0.389 | 0.707 | 0.313 | 0.300 | 0.297 | 0.280 | 0.298 | 0.288 | 0.294 | 0.283 |
| 3.k_proj.B | 512 | 8.94 | 0.189 | 0.086 | 0.203 | 0.192 | 0.196 | 0.196 | 0.055 | 0.194 | 0.196 | 0.024 |
| 3.q_proj.A | 2048 | 2.92 | 0.303 | 0.350 | 0.241 | 0.230 | 0.235 | 0.222 | 0.284 | 0.225 | 0.228 | 0.190 |
| 3.q_proj.B | 2048 | 1.70 | 0.278 | 0.486 | 0.238 | 0.226 | 0.225 | 0.207 | 0.349 | 0.222 | 0.228 | 0.142 |
| 3.up_proj.B | 8192 | 1.32 | 0.380 | 0.366 | 0.309 | 0.303 | 0.300 | 0.291 | 0.304 | 0.302 | 0.319 | 0.297 |

Subspace and noise checks. Column definitions:
- ov = ‖UᵀV‖²_F/k against the population top-k.
- (p1 vs p2) = the overlap of the two truth passes' top-k, the ceiling set by truth noise.
- real EMA = exact eigenpairs of the real 200-step statistic, the downstream check of n_eff. The model's noisy-estimate
  column is in parentheses; it uses the stride-2 n_full, which is half the real every-step count.

| side | n_eff / step at n = 25/50/100/200 | real EMA top / KL (model noisy top / KL) | ov(pop top-k): sim / polon (p1 vs p2) | ov(polon, KL-k) | refresh-to-refresh ov: sim / theory / polon | commutator: sim / theory | c median, frac c > 0.5 |
|---|---|---|---|---|---|---|---|
| 11.down_proj.A | 153/152/116/58 | 0.290 / 0.317 (0.313 / 0.707) | 0.858 / 0.932 (0.950) | 0.821 | 0.876 / 0.853 / 0.953 | 9.397 / 10.326 | 0.16, 0.02 |
| 3.k_proj.B | 46/43/47/47 | 0.203 / 0.081 (0.203 / 0.086) | 0.856 / 0.857 (0.969) | 0.184 | 0.907 / 0.986 / 0.908 | 0.025 / 0.011 | 0.23, 0.11 |
| 3.q_proj.A | 182/128/107/65 | 0.230 / 0.304 (0.241 / 0.350) | 0.912 / 0.932 (0.949) | 0.257 | 0.933 / 0.947 / 0.948 | 0.448 / 0.457 | 0.19, 0.05 |
| 3.q_proj.B | 42/37/43/36 | 0.228 / 0.380 (0.238 / 0.486) | 0.869 / 0.895 (0.888) | 0.151 | 0.913 / 0.902 / 0.947 | 0.778 / 0.816 | 0.19, 0.08 |
| 3.up_proj.B | 113/114/113/110 | 0.306 / 0.321 (0.309 / 0.366) | 0.870 / 0.880 (0.899) | 0.776 | 0.906 / 0.894 / 0.918 | 3.685 / 4.092 | 0.18, 0.03 |

Reading:
1. Polon vs model. On every side the warm sketch is within 0.012 of polon's real metric scored the same way, and within
   0.016 of the measured geomT value; up_B has the largest gap, model 0.303 vs measured 0.319.
2. Subspace. The simulated subspace overlaps the population top-k about as much as polon's real U does (0.86–0.91 vs
   0.86–0.93).
3. Rotation. The simulated refresh-to-refresh rotation is slightly larger than polon's on L11 down_A and q_B (0.876 vs
   0.953). That direction fits polon's real n_eff being higher than the stride-2 iid count.
4. Real EMA vs model. Exact top-k of the real EMA matches the model's noisy top-k to ≤ 0.023.
5. KL-k of the noisy estimate. It blows up at n_full/d < 2 (L11 down_A 0.707), the trunc_deteq KL failure. The real
   estimate's KL-k is lower (0.317) because the real every-step EMA has about twice the n_eff.
6. KL vs top-k. KL selection is harmless for the warm sketch: it never sees the noisy bottom of the spectrum. Polon's U
   overlaps the KL-k eigenspace only 0.15–0.26 on attention sides, so its kept directions are the large-λ ones.

Convergence from a random start (error per refresh, production setting):
- L11 down_A 0.399 0.332 0.315 0.308 0.305 0.303 0.301 0.301
- k_B 0.184 0.186 0.189 0.190 0.191 0.191 0.191 0.192
- q_A 0.319 0.257 0.242 0.236 0.234 0.232 0.231 0.231
- q_B 0.290 0.248 0.236 0.231 0.229 0.228 0.227 0.227
- up_B 0.388 0.331 0.316 0.310 0.307 0.305 0.304 0.303

## Levers (predicted at polon's n_eff; simulated, mean over refreshes 5–9; pop = exact top-k of the population at that k)

| side | prod (k 256, p 16, KL, 200 steps) | p = 0 | p = 64 | p = 256 | top select | every 100 | every 400 | k = 128 (pop) | k = 384 (pop) | k = 512 (pop) |
|---|---|---|---|---|---|---|---|---|---|---|
| 11.down_proj.A | 0.300 | 0.302 | 0.302 | 0.301 | 0.302 | 0.306 | 0.301 | 0.370 (0.359) | 0.265 (0.232) | 0.242 (0.199) |
| 3.k_proj.B | 0.192 | 0.199 | 0.176 | 0.082 | 0.198 | 0.185 | 0.195 | 0.181 (0.188) | 0.136 (0.130) | — |
| 3.q_proj.A | 0.230 | 0.231 | 0.235 | 0.245 | 0.231 | 0.232 | 0.231 | 0.281 (0.271) | 0.228 (0.220) | 0.236 (0.228) |
| 3.q_proj.B | 0.226 | 0.227 | 0.228 | 0.235 | 0.227 | 0.230 | 0.227 | 0.262 (0.246) | 0.221 (0.200) | 0.228 (0.204) |
| 3.up_proj.B | 0.303 | 0.304 | 0.304 | 0.303 | 0.304 | 0.307 | 0.303 | 0.356 (0.348) | 0.273 (0.255) | 0.253 (0.229) |

Ranking, by the largest predicted gain:
1. **k** on the 8192-wide sides: 512 gives −0.05 to −0.06. The estimation gap to exact top-k grows with k (0.02 at 256,
   0.04 at 512).
2. **A full probe (ℓ = d) on k_B**: −0.11. It is the only route by which the sketch finds the λ < 1 directions that KL
   selection with exact eigenpairs uses (pop KL 0.055).
3. **k = 384 on k_B**: −0.056. This is above polon's d/2 cap.
4. Oversampling, selection rule and cadence: |Δ| ≤ 0.016 everywhere else. The fixed-T model gives cadence no real effect;
   a drifting T (A8) is where cadence would matter, and it is not modelled here.

On q_A and q_B no estimator lever closes the gap to oracle_q (0.19, 0.14). Exact top-k of the population is itself 0.22 and
0.21 there, so that headroom is in the structure: the diagonal and leftover level (dside_metric_oracle findings 3, 7, 8).

## Assumptions

- Derived: the refresh map, as code mirroring the optimizer and tested against it; the linearized recursion and its
  stationary law (first order in θ, G ignored).
- Approximated: fp64 refresh instead of polon's fp32 with int8 residual storage; Gaussian rows; θ capped at variance 1 in the
  theory draws.
- Assumed:
  - T fixed across refreshes (A8).
  - Independent steps, so stride 2 halves n_eff. This is contradicted at short horizons on q_A and L11 down_A, where
    per-step n_eff falls with the averaging length.
  - The 384-draw truth stands for the population (A7). Truth noise is 6–33% of the measured ‖S − T‖²; it is
    subtracted in n_eff.

Open: a drifting population (does cadence matter once T moves), and the k > d/2 cap with a full probe on 512-wide sides as a training change.
