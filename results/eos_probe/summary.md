# eos_probe: edge of stability of the one-sided oi runs (lin_cand_lr0.12, lin_cand_l1_lr0.12)

Verdict. The noise-averaged (mean-dynamics) frozen map puts both arms at the momentum edge early in the run:
λ₁/13.57 ≈ 0.9–1.25 at steps 500 and 2000. The ratio then falls with the lr decay, to 0.4–0.7 at 4500, about 0.4 at
6000, about 0.2 at 7500 and 0.06–0.09 at 8500. This contradicts the SDE prediction (ratio ≤ 0.2) for the first half
of the run and matches "at the edge" (within 1.5× of 1) at 500–2000. Sharpening does not keep pace with the decay.
ℓ=1 sits above cand at 2000 and 4500 (1.25 vs 0.88, 0.69 vs 0.42), the two arms are equal at 500 and 6000, and ℓ=1 is
slightly above at 7500–8500. With the in-run noise scale, the noise kernel norm K (Agarwala & Pennington, momentum
version) is 0.64–0.69 at 500, 0.43–0.47 at 2000, 0.26–0.28 at 4500, 0.18 at 6000, 0.09 at 7500 and 0.03 at 8500. The
P-weighted noise scale c is about 4× uncertain between this probe and the floor test (see c below).

Columns (one row per arm × checkpoint step; each read is a 30-step continuation of the run's own command):
- mean: λ₁ of the step-scaled mean map, s·P_eff^½ G P_eff^½, divided by the Nesterov momentum threshold 13.57.
  P_eff = Kᵀ 𝒲 K, where 𝒲 is the deterministic-equivalent mean msign Jacobian (docs/notes/msign_det_equiv.md eq. 6).
  Its noise spectra come from n = 128 per-sequence held-out gradients and G is the GN on 32 held-out sequences.
  The column gives the median [min, max] over all reads; n64 is the same quantity with 64 sequences.
- sample32 / sample4: the per-sample frozen map (msign Jacobian at the one realized momentum), λ₁/13.57, with
  curvature on 32 or 4 contexts. It bears on mean-square or Lyapunov stability, not on the mean edge.
- c_crit: the smallest multiplier of the applied step that raises the held-out loss (32 contexts), median [min, max].
- ηλ_dir: dsharp along the applied update, η_eff·λ_dir on the next step's batches, median of the events.
- R: pooled Σq/Σ(q−e), with q = f(θ+Δ) − f(θ) − g·Δ and e = f(θ+Δ) − f(θ). The denominator −g·Δ is noise-dominated,
  so the sign is unresolved.
- K_HD = c[Σ_top20 φ(z_i) + (tr − Σ_top20 z_i)/2] and K_tr = c·tr/2. Here z_i are the top-20 mean-map eigenvalues,
  tr = tr(G P_eff) by Hutchinson (4 probes per read, relative SE about 1%), and φ is the Nesterov noise factor.
  c = tr(P_eff Cov_step)/tr(G P_eff) is measured in run. K_tr(c_fl) uses the floor test's c = 5.32e-5 instead.

| arm | step | η/η₀ | hw | reads | mean [min,max] | n64 | sample32 | sample4 | c_crit [min,max] | ηλ_dir | K_HD | K_tr | K_tr(c_fl) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ℓ=1 | 500 | 0.94 | Blackwell | 5 | 1.12 [0.95,1.49] | 1.24 | 2.27 | 10.1 | 1.03 [0.06,1.91] | 6.6e-4 | 0.69 | 0.69 | 0.16 |
| cand | 500 | 0.94 | Blackwell | 5 | 1.12 [0.79,1.54] | 1.24 | 2.28 | 9.1 | 0.04 [0.00,1.34] | 5.9e-4 | 0.65 | 0.64 | 0.15 |
| ℓ=1 | 2000 | 0.78 | Blackwell | 5 | 1.25 [0.82,1.33] | 1.39 | 2.40 | 5.0 | 1.03 [0.18,3.44] | 4.1e-4 | 0.46 | 0.47 | 0.12 |
| cand | 2000 | 0.78 | Blackwell | 5 | 0.88 [0.67,1.19] | 0.91 | 2.01 | 5.2 | 1.41 [0.02,3.56] | 2.0e-4 | 0.43 | 0.43 | 0.11 |
| ℓ=1 | 4500 | 0.50 | Blackwell+H200 | 4 | 0.69 [0.52,0.90] | – | 1.43 | – | 1.98 [0.73,4.12] | −5e-5 | 0.27 | 0.28 | 0.07 |
| cand | 4500 | 0.50 | Blackwell+H200 | 4 | 0.42 [0.40,0.43] | – | 0.82 | – | 0.08 [0.00,1.72] | −2e-5 | 0.26 | 0.26 | 0.07 |
| ℓ=1 | 6000 | 0.33 | Blackwell+H200 | 4 | 0.41 [0.35,0.48] | – | 0.79 | – | 0.95 [0.00,3.94] | 3.7e-4 | 0.18 | 0.18 | 0.05 |
| cand | 6000 | 0.33 | Blackwell+H200 | 4 | 0.40 [0.39,0.45] | – | 1.12 | – | 3.42 [0.06,6.62] | 6.8e-4 | 0.17 | 0.18 | 0.04 |
| ℓ=1 | 7500 | 0.16 | H200 | 2 | 0.22 [0.21,0.23] | – | 0.42 | – | 0.29 [0.26,0.32] | −6.8e-4 | 0.09 | 0.09 | 0.02 |
| cand | 7500 | 0.16 | H200 | 2 | 0.20 [0.20,0.20] | – | 0.39 | – | 8.75 [8.75,8.75] | 2.1e-4 | 0.08 | 0.09 | 0.02 |
| ℓ=1 | 8500 | 0.05 | H200 | 2 | 0.09 [0.09,0.09] | – | 0.18 | – | 1.01 [0.98,1.03] | −3.4e-3 | 0.03 | 0.03 | 0.01 |
| cand | 8500 | 0.05 | H200 | 2 | 0.06 [0.06,0.06] | – | 0.13 | – | 1.05 [0.13,1.97] | 6.7e-4 | 0.03 | 0.03 | 0.01 |

Hardware: both arms of a state always ran in one allocation. At 4500 and 6000, the two reads per arm from Blackwell
(_r) are pooled with the two from H200 (_h); only the H200 reads carry the in-run c and trace.

Checks:
- Damping. The mean map has no damping input; measure() returns the same mean λ at damping 1e-3 and 1e-1 to 1e-6
  (CPU test).
- Damping, per-sample map. At cand s500, the max over 3 reads of λ₁ is 166, 172, 154 and 108 at damping 1e-4, 1e-3,
  1e-2 and 1e-1. It is nearly flat, so it is not a damping artifact. It is a per-sample Jacobian redrawn every step.
- Sample size. Going from n = 64 to n = 128 noise sequences lowers the ratio by 4–11%. The direction fits
  Marchenko–Pastur inflation at small n, so the n→∞ value is probably a few % lower still.
- The DE matches Monte Carlo of the exact msign Jacobian to 0.9%. The NoiseStats → mean_half pipeline matches Monte
  Carlo to 1.0% (tests/test_precond_sharpness_onesided.py).
- Frozen-map reconstruction of the applied step: fit residual ≤ 5.7e-3 on the real runs and 4e-6 on CPU.

Spectrum. Each row lists the top-20 relaxation rates z_i = ελ_i, the median over reads, together with
tr(G P_eff) = Σ z.
- ℓ=1 500: 16.4 15.4 11.9 11.2 10.5 10.1 8.9 8.7 8.4 7.7 7.4 7.1 6.8 6.6 6.3 6.0 5.6 5.4 5.0 4.6; tr 6175
- cand 500: 16.1 11.7 10.7 9.5 9.1 8.3 7.7 7.6 7.4 7.2 7.0 6.4 6.0 5.8 5.6 5.3 5.0 4.8 4.4 4.1; tr 5744
- ℓ=1 2000: 14.6 12.3 9.6 8.5 7.7 7.5 6.8 6.2 6.2 6.0 5.6 5.4 5.3 5.0 4.8 4.6 4.4 4.1 3.8 3.6; tr 4313
- cand 2000: 11.6 8.1 7.5 7.3 7.3 6.6 6.2 5.9 5.6 5.4 5.3 5.2 5.0 4.6 4.5 4.2 4.0 3.7 3.5 3.2; tr 4026
- 4500, 6000, 7500, 8500: in eos_probe_summary.json (top20_z_median_over_reads).

The top 20 hold 2–4% of the trace. Most of tr(G P_eff) lies in a bulk of modes with z ≪ 1, which relax in about 1/z
steps or more. So K is set by the bulk (K_top20 ≤ 0.02), and the stationary-floor formula, which assumes every mode
is equilibrated, over-predicts.

Noise scale c. In run, c ≈ 2.0–2.2e-4 at every state. It comes from held-out per-sequence gradient covariance / 16
under the Kronecker model, P-weighted. The floor test measured 5.3e-5 at step 2000 from the B16 training-gradient
covariance with its linear-gain 𝒫. The factor of about 4 is unexplained. Candidates are sequence correlation within
a B16 batch, the Kronecker approximation in tr(P Cov), and the different 𝒫. K scales linearly with c, so at step 2000
K lies between 0.11 (floor c) and 0.43–0.47 (in-run c).

Files: analyze.py → analyze.log, eos_probe.json (per unit), eos_probe_summary.json (pooled). run_unit*.sh and
driver*.sh are the launchers; units_*.txt list the units. <arm>_s<step><tag>.{cmd,out,err}: tag "" = wave 1
(4 contexts, per-sample only); _d* = damping sweep; _m = mean map, 3 reads, n = 64 and 128, top 4; _r = mean map,
2 reads, top 20 (40-iteration full-reorthogonalisation Lanczos); _h = _r rerun at 4500 and 6000 on H200; the in-run Hutchinson trace and c are present in the _h units and in the _r units at 500, 2000, 7500 and 8500 (code added mid-run).
