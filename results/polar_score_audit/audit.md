# Audit: per-sample polar-step scoring (metric_score_full, worktree agent-aa1141f5a2cd097b3)

Scope: `lora_playground/metric_score_full.py` (`nl_score`, `nl_step`, `nl_direction`), `scripts/diag/score_metric.py`
(`build_new_rules`, `full`), `results/metric_score_full/` units. The code is uncommitted in the worktree. Some units were
still writing while this audit ran (`r1_s4500_cand.pt` was updated at 00:46, after `pareto_r1.log` at 00:42).

Scripts (CPU, this directory): `paired.py` (paired Δ vs polon4 from the .pt files, plus a check that the samples are the
same across units), `units.py` (unit and δ checks against the checkpoint), `pathcons.py` (linR vs polar ratios),
`pe_vs_exact.py` (the optimizer's polar express vs the scorer's exact msign). Their outputs are in the matching `.log` files.

Symbols: π is the progress of the polar step, N the centered noise-curvature cost (×n/(n−1)), Δ the paired difference
vs polon4 relative to polon4's mean, and SE the paired standard error over the noise samples b. ν = Σ a_k² = 0.0706 is
the open-loop noise variance of the EMA-Nesterov input (β = 0.9).

## Findings, ranked by whether they could change claim (i) or (ii)

### 1. The momentum input is noisier than the run's stationary input, and π and N are read at different noise levels (could change either claim; direction not measured)
- `nl_score` (metric_score_full.py:503–513) feeds x_b = ḡ_h + √ν ζ_b. Here ḡ₁ and ḡ₂ are the means of 24 noise batches each (for π), and ḡ is the mean of all 48 (for N), taken from the same noise pool.
- At s4500_cand (`units_s4500_cand.log`): tr Σ_B16 = 0.168 and the unbiased ‖ḡ‖² = 3.7e-3, so ‖ḡ‖²/trΣ = 0.022. The estimation noise of ḡ is trΣ/48 = 0.0208·trΣ, about as large as the signal itself.
- Total input noise in units of trΣ:
  - the run sees ν = 0.0706;
  - the N input carries ν + 1/48 = 0.0915 (+30%);
  - the π input carries ν + 1/24 = 0.112 (+59%).
- The merged-Frobenius normalization makes the step's signal share depend on the input noise level. Every challenger puts less of its step into T's top-k span than polon4 does (span share 0.17–0.21 vs 0.37–0.39, from the logs). That plausibly helps the challengers more when the input is noisier. This mechanism is unverified.
- The margins most at risk are cand's Δπ of +4.0% at s4500_l1 and R1ph's ΔN tie at s4500_l1.
- Fix: draw the input ḡ from a disjoint, larger pool. A cheaper check is to rescale the injected ζ to √(ν − 1/24) for π and √(ν − 1/48) for N, so the total input noise matches ν. Then rerun polon4, cand, R1pq and R1ph at the 4 states.

### 2. The scorer fails its own ordering gate, so claim (i) does not carry over to training (interpretation)
- `analyze.py:281` gate 2 requires J(polon4) > J(l1) > J(cand), with J = π − ½ρN.
- cand has more π and less N than polon4 (finding 6), so J(cand) > J(polon4) for every ρ ≥ 0. The gate fails whether or not the l1 polar step exists (it was never scored, so `analysis.json` gate2 is empty).
- Claim (i) is therefore a statement inside a model that orders the known pair opposite to the training ordering the gate encodes. Even if (i) holds there, it does not predict a training win over polon.

### 3. R1ph's N advantage depends on the step path, at the few-percent level (affects the θ/2 half of claim (i))
Ratios to polon4, linear form `linR` (noise-only step, n = 4) vs polar `nl P` (`pathcons.log`):

| state | R1pq N lin / polar | R1ph N lin / polar | R1ph π lin / polar |
|---|---|---|---|
| s2000_cand | 0.933 / 0.863 | 1.002 / 0.919 | 1.210 / 1.180 |
| s2000_l1 | 0.975 / 0.908 | 1.079 / 0.989 | 1.244 / 1.213 |
| s4500_cand | 0.906 / 0.879 | 0.998 / 0.956 | 1.208 / 1.209 |
| s4500_l1 | 0.916 / 0.903 | 1.027 / 0.997 | 1.194 / 1.191 |

- π ratios agree within 3% between the two paths. The N ratio under polar is 1–9 points lower than under linR for every R1p variant.
- R1ph has less N than polon4 under polar at 3 of 4 states, but more N under linR at 2 of 4.
- R1pq is below polon4 in N under both paths at all states.
- cand agrees across paths: N ratio 0.78–0.85 under linR and 0.79–0.80 under polar.

### 4. "θ/4" and "θ/2" depend on a unit-conversion convention, and the derived θ itself is not Pareto
- score_metric.py:317 converts the derived raw-T damping θ to a scalar in whitened coordinates: θ' = mult · s_t · θ / mean(D), with D = Dinv⁻² at δ = 1e-8. This is the harmonic mean of the per-coordinate whitened damping θ/D_j.
- θ' is added as λ = (K + θ')/(ℓ + θ') on the cand tracker's U (score_metric.py:318). So the damping is applied in whitened coordinates, as the docstring at line 305 says, not in raw coordinates.
- The arithmetic-mean convention, θ·mean(1/D), is larger by mean(D)·mean(1/D): median 2.2, p10 1.08, p90 21.9 over the 224 sides at s4500_cand.
- At mult = 1 (the derived θ), R1p has more N than polon4 at all 4 states: ΔN = +1.1 ± 0.5%, +11.5 ± 0.7%, +8.3 ± 0.6%, +14.6 ± 0.7%.
- The Pareto points need θ shrunk 2–4× under the smaller of the two conventions. Raw damping (R1a, R1a1) was never scored under the polar step.

### 5. polon4 is a polon-like reconstruction, not polon's deployed metric (it favors polon4, so it is conservative for both claims)
What matches polon (`--precond_delta 1e-4`, `precond one-sided`, `lowrank_rank 256`, level 1):
- δ = 1e-4 Dinv (score_metric.py:205);
- the d-side statistic is raw gᵀg / r: one-sided sets C_B⁻¹ = I, see optim.py:11141;
- level 1, with λ = cτ against a bulk of 1;
- units: c makes tr(cT̃) = tr N̂_cand, and tr N̂_cand / d = 1.001 (median), which matches polon's unit-diagonal R (optim.py:11675).
- The spectra are similar: polon4's λ has median 2.8 and max 135, vs the tracker's K at median 2.6 and max 125.

What differs from polon:
- polon4 takes the exact top-k by τ of the current state's 48-batch moment. polon uses an EMA Nyström sketch (β = 0.99, about 200 effective samples, refreshed every 200 steps) with KL-mass selection and a diagonal residual fill.
- polon4 whitens by D4 = rdinv(q, 1e-4); polon whitens by the raw q. These differ only on coordinates with q < 1e-4·q_max: median fraction 0, p90 0.47%.
- polon4 is fit to the same 48 noise batches that supply the 16 scored ζ_b, so it is fit in-sample. That tends to lower polon4's N and makes the challengers' N margins conservative.
- polon8 (δ = 1e-8) was never scored, so the δ effect is not measured directly.

δ per rule:
- cand, l1, R1p*, L1D, polon8: 1e-8 (the run's δ);
- polon4, l1d4, R1b*: 1e-4;
- R1a*: dense, with D4 whitening.

### 6. Step norm, msign path, pairing (checked; no problem that could flip a claim)
- **Step norm.** `nl_step` calls `merged_fro_step(A, B, WA, WBᵀ, lr_eff)` with scale 1 and LoRA+ 1. These are the run's values: train.py:2641 sets the scale to alpha/r = 256/256, and the LoRA+ default is 1. The merged norm ‖B dA + dB A‖_F = lr_eff per pair, identically for every rule, as in optim.py:4764. The factor-space |Δ| differs by ≤ 1.5% across rules (0.589–0.598 at s4500).
- **msign.** The scorer's msign is exact: an fp64 eigendecomposition of the r×r Gram (metric_score_full.py:418). The runs use polar express in fp32, 6 steps for cand and l1, 8 for polon. Against the exact msign on 256×d blocks, polar express with 6 steps has relative error 1.1e-3 for condition number ≤ 30, 1.3e-2 at 300 and 0.31 at 3000 (`pe_vs_exact.log`). The condition number of the real x S is not logged, so this is unchecked but likely small.
- **Momentum input.** The input is the EMA-Nesterov filter, a₀ = 1 − β² and a_k = (1 − β)β^(k+1), which matches optim.py:4424. Apart from finding 1, it is the right input.
- **Pairing.** All rules use the same noise batches b, the same ḡ halves and the same 20-sequence eval set. polon4's per-sample π_b agrees across independent units to ≤ 4e-4 relative, with correlation 1.0000. The SEs in `pareto.py` come from per-sample differences, so they are paired; they are 10–20× smaller than the unpaired SEs. They are conditional on the fixed ḡ, eval set and noise pool, though. For example, R1ph's ΔN ranges over −8.1, −1.1, −4.4 and −0.3% across states, a spread far larger than the per-state SE of about 0.5%.

### 7. Bookkeeping (does not change the claims)
- `pareto_r1.log` is stale for r1_s4500_cand. The .pt now also has R1ph: Δπ = +20.9 ± 0.5% and ΔN = −4.4 ± 0.45%.
- cand's polar step is missing at s2000_l1, and l1's polar step was never scored at any state.
- The r1m units read `--module_r group_share_4500_cand.json` at every state, including s2000 and the l1 states. This affects only R1pm*.

## Paired results (`paired.log`, polar step, vs polon4)

| rule | state | n | Δπ (± SE) | ΔN (± SE) |
|---|---|---|---|---|
| R1pq (θ/4) | s2000_cand | 16 | +14.2 ± 0.3% | −13.7 ± 0.5% |
| | s2000_l1 | 16 | +15.9 ± 0.1% | −9.2 ± 0.5% |
| | s4500_cand | 16 | +15.7 ± 0.4% | −12.1 ± 0.5% |
| | s4500_l1 | 16 | +13.0 ± 0.4% | −9.7 ± 0.6% |
| R1ph (θ/2) | s2000_cand | 16 | +18.0 ± 0.2% | −8.1 ± 0.5% |
| | s2000_l1 | 16 | +21.3 ± 0.1% | −1.1 ± 0.5% |
| | s4500_cand | 16 | +20.9 ± 0.5% | −4.4 ± 0.45% |
| | s4500_l1 | 16 | +19.1 ± 0.4% | **−0.3 ± 0.6%** |
| cand | s2000_cand | 32 | +8.9 ± 0.2% | −19.9 ± 0.5% |
| | s4500_cand | 32 | +7.8 ± 0.3% | −21.1 ± 0.5% |
| | s4500_l1 | 32 | +4.0 ± 0.3% | −21.1 ± 0.4% |

"All states" means these 4 states: steps 2000 and 4500 on the cand and l1 trajectories.

## Verdicts

- **(i) R1p at θ/4 and θ/2 has more π and less N than polon4 at all states.**
  - θ/4: holds within the scorer, at 4 of 4 states, under both the polar and linear paths.
  - θ/2: does not hold as stated. Its N is tied with polon4 at s4500_l1 (−0.3 ± 0.6%) and only −1.1 ± 0.5% at s2000_l1. Under the linear path its N is above polon4 at 2 of 4 states.
  - Whether either result transfers to training can't be told, because of finding 1 (inflated input noise) and finding 2 (the gate fails). The "θ/4" and "θ/2" labels also depend on the θ conversion convention (finding 4).
- **(ii) cand beats polon4 on both terms, so the ordering gate fails.**
  - Holds within the scorer at the 3 states where cand was scored: Δπ = +4 to +9%, ΔN ≈ −20%, z ≥ 15. The linear path agrees.
  - Because J(cand) > J(polon4) for every ρ ≥ 0, gate 2 fails no matter what l1 gives.
  - The margin most exposed to finding 1 is Δπ = +4.0% at s4500_l1. The polon4 reconstruction (finding 5) biases toward polon4, so it does not weaken this result.
