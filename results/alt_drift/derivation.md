# Does the full-Φ d-side loop have a slow non-gauge mode that the candidate lacks?

Scope: the two `lowrank_track="oi"` d-side rules of `docs/notes/dside_metric_coherent.md` Section 5, reimplemented
from `lora_playground/optim.py` (`_oi_observe`, `_oi_reexpress`, `_oi_clip`, `_oi_dstep`, `_oi_dcommit`,
`_oi_first_state`) in `results/alt_drift/toy.py` (stationary linearization, Lyapunov, long simulation) and
`results/alt_drift/transient.py` (the code's start, the measurement window 100–150, drifts, heavy tails).
Toy outputs: `toy_<case>.json`, `transient_<case>.json` in this directory.

## 0. Answer

No. Linearized about the stationary fixed point, the full-Φ rule has two kinds of modes that the candidate lacks:

1. Gauge modes at eigenvalue 1. These are the exact global gauge of Theorem 6(e) and, when a coordinate is absorbed
   into span U, near-exact local gauges (Heywood directions). They do not move Y.
2. Factor-analysis modes at β+ρν, with ν an eigenvalue of the static FA Jacobian J_F below 1. In every spectrum
   tested, these are no slower than the slowest U mode the two rules share.

Toy results:

- **Stationary variance, i.i.d. blocks.** The predicted and simulated stationary variance of the gain η is about the
  same under both rules (Φ/cand 0.75–1.1 per direction).
- **Per-step change in Y.** The per-step change of the scale-free action of Y on a momentum (analyze.py's `dYv`) has
  Φ/cand = 0.94–1.00 at stationarity.
- **Measurement window, drifts, heavy tails.** In the window 100–150 from the code's start, and under diagonal-scale
  drift, eigenvector drift or heavy-tailed rows, Φ/cand `dYv` = 0.86–1.03.

The toy reproduces the measured diagonal signature, and that signature is kick cancellation:

- `dlogD_rms` Φ/cand = 0.36–0.77 (measured 0.42–0.62).
- Φ's `dlogD_ac1` is 0.09–0.16 in the window (measured 0.13–0.30), against ≈0 for cand.

The toy does not reproduce the measured Y excess of 1.27–1.75× and 7–8.5×. The excess therefore does not come from a
slow mode of the loop driven by i.i.d. block noise. On q_proj the 7–8.5× ratio is driven by cand's `dYv` being
unusually small (0.008–0.009, against 0.04–0.06 on other modules). Φ's q_proj `dYv` (0.064–0.068) is in line with
its own other modules (0.055–0.10).

## 1. The coupled maps

Notation:

- ρ = 1−β.
- S_s = Z_sᵀZ_s is the raw block Gram (d×d), with E S_s = T.
- W := D^{-1/2} (diagonal).
- C(D) := W T W.
- Ĉ_s := W S_s W is the whitened block Gram.

**Tracker step 𝒯_β(U,K,ℓ; Ĉ) (rule 6a–c with the clip, `_oi_observe`):**

- K̃ = βK + ρ diag(UᵀĈU)
- ℓ̃ = [β((d−k)ℓ + ΣK) + ρ tr Ĉ − ΣK̃]/(d−k)
- (K⁺,ℓ⁺) = clip(K̃,ℓ̃)
- U⁺ = qr(U + (ρ/β) Ĉ U K⁻¹)

**Candidate** (state q, W_old, U, K, ℓ; the code's D = q/s₀ + δ·max, with s₀ a scalar debias):

- D = q, W = D^{-1/2}
- (U,K,ℓ) ← reexpress(U,K,ℓ; W/W_old). This is the QR of SU with S = diag(W/W_old), with K and ℓ taken as the
  Rayleigh quotients and the trace of SNS.
- (U⁺,K⁺,ℓ⁺) = 𝒯_β(·; W S_s W)
- q⁺ = βq + ρ diag S_s
- W_old⁺ = W

**Full-Φ** (state D, m, U, K, ℓ; no rebase):

- (U⁺,K⁺,ℓ⁺) = 𝒯_β(·; D^{-1/2} S_s D^{-1/2})
- m⁺ = βm + ρ diag S_s
- D⁺_j = m⁺_j / N⁺_jj, where N_jj = ℓ(1−Σ_i U_ji²) + Σ_i K_i U_ji² (the δ guard is inactive in all toys)

**Identity used throughout** (exact while the guard is off). With Ñ := diag(N)^{-1/2} N diag(N)^{-1/2}:

  Y_Φ = D^{-1/2}N^{-1}D^{-1/2} = m^{-1/2} Ñ^{-1} m^{-1/2}.

The diagonal of Y_Φ is carried by the raw EMA m, the same object as cand's q. N enters only through its
correlation-normalized form Ñ. The diag-N noise that a block injects into N reappears with the opposite sign in
D = m/diag N. This is the mechanism behind Φ's smaller and positively autocorrelated `dlogD` increments (Section 4).

**Population fixed points** (S_s → T):

- **cand:** D* = diag T, and (U*,K*,ℓ*) = PPCA of the correlation matrix C* = corr(T): the top-k eigenpairs, with ℓ
  the mean of the rest. This follows from Proposition 8(iv) and Theorem 6(f). At the fixed point W/W_old = 1, so
  reexpress is the identity.
- **Φ:** D* solves the factor-analysis equations D*_j · PPCA(C(D*))_jj = T_jj, where N* = PPCA(C(D*)). This is
  Proposition 8(vii) in the population. The solution is a one-parameter family D* → cD* (with K, ℓ → K/c, ℓ/c),
  which is the gauge of Theorem 6(e). It reaches the boundary (D_j → 0, a Heywood case) when a coordinate is
  explained by span U. The spiky toy below hits this boundary: the FA alternation does not converge in 2·10⁵
  iterations, and two coordinates' whitened eigenvalues grow to 354 and 208.

## 2. Linearization

### 2.1 The tracker at a fixed C

Let λ₁ ≥ … ≥ λ_d be the eigenvalues of C, and v_i its eigenvectors. The Jacobian of 𝒯_β at its fixed point has these
eigenvalues:

- **K and ℓ:** β (k+1 modes). With the clip inactive, K⁺ = βK + ρ diag(UᵀCU) is first-order independent of U.
- **U, retained i → complement j:** μ_ij = β + ρ λ_j/λ_i. This is Proposition 8(v).
- **U, rotations inside the span:** the coefficient of v_i in the earlier column i' (i' < i in QR order) is
  multiplied by β + ρ λ_i/λ_{i'} < 1. Gram–Schmidt removes the opposite coefficient. The stable ordering of columns
  is therefore descending λ, and the slowest within-span mode is β + ρ max_i λ_{i+1}/λ_i.
- **Non-tangent U directions** (U + U·sym): eigenvalue 0, removed by the QR.

### 2.2 Candidate

q is exogenous to the tracker, so its Jacobian is block-triangular (q → W_old → (U,K,ℓ)). The rebase only adds
off-diagonal blocks. The spectrum is:

  spec J_cand = {β (q: d modes)} ∪ {0 (W_old)} ∪ {β (K, ℓ)} ∪ {β + ρλ_j/λ_i : i ≤ k < j} ∪ {β + ρλ_{i+1}/λ_i : i < k}, with λ = spec corr(T).

The candidate has no gauge, because q's scale is physical. Its slowest mode is a U mode at
β + ρ max(λ_{k+1}/λ_k, max_{i<k} λ_{i+1}/λ_i). Check against the toy:

| case | λ_{k+1}/λ_k of corr T | predicted slowest | toy slowest |
|---|---|---|---|
| dense64 | 0.961 | 0.99961 | 0.99961 |
| spiky64 | 0.943 | 0.99943 | 0.99943 |

### 2.3 Full-Φ

Write θ = (U,K,ℓ), A for the fixed-C tracker Jacobian, and H for the response of PPCA(C) to δC. The steady state of
𝒯_β at C+δC is θ* + H δC, so the one-step response to δC is (I−A)H.

Further linear maps:

- x = δlog D (d-vector).
- L x = δC = −½(XC + CX), where X = diag(x).
- P θ = δlog diag N.

The D-step is algebraic: x_{t+1} = δlog m_{t+1} − P θ_{t+1}. Eliminating x gives the closed loop

  θ_{t+1} = [A + (I−A) M] θ_t + (I−A) H L δlog m_t,  M := −H L P,

and m is an exogenous AR(1) with eigenvalue β.

The static FA map x ↦ −δlog diag PPCA(C(x)) has Jacobian J_F = −P H L. The nonzero spectra of M and J_F coincide.
On the K and ℓ block, I−A = ρI, so the closed loop has eigenvalues β + ρν for ν ∈ spec J_F. The U block has
I−A = ρ(1 − λ_j/λ_i), which is smaller, so FA modes that load on U are slower than β + ρν.

**Exact gauge, ν = 1.** J_F·1 = 1, because a uniform x scales C, and hence N, by e^{-x}. In scalar coordinates
x = δlog D and y = δlog N (one scalar for the scale of N):

- y' = βy − ρx
- x' = −y' = ρx − βy

The physical scale s = x + y is set to 0 in one step (DN_jj snaps to m). The gauge coordinate a = (x−y)/2 obeys
a' = a + (ρ−β)s/2, which is eigenvalue 1. This is exact for the nonlinear stochastic map as well:
(D,U,K,ℓ,m) → (cD,U,K/c,ℓ/c,m) commutes with every step, because the whitened block scales by c^{-1/2} and the QR is
scale-free. The mode is therefore neutral, a random walk that never relaxes, and Y is invariant along it.

**Near-exact local gauges, ν → 1.** If the whitened coordinate e_j lies (nearly) in span U, a change of D_j is absorbed
by the retained block: the product D_j K stays fixed, and so does Y_jj = 1/(D_j N_jj) and the j-th row of Y. This
gives ν → 1 with Y-movement → 0. The fixed point is then pushed toward the Heywood boundary D_j → 0. In spiky64:

- J_F eigenvalues: 1, 0.999999, 0.999996, 0.857, …
- The corresponding Φ Jacobian eigenvalues are 1.0000 and 1.0000.
- Their Y-movement is ‖dŶ‖/‖v‖ = 6·10⁻⁴, against 0.5–27 for every other mode.

These modes are harmless for Y. Their side effect is numerical: whitened eigenvalues of several hundred, held off
only by the δ guard.

**Slow FA modes, ν < 1.** These change Y. The largest non-gauge ν is 0.925 (dense64) and 0.857 (spiky64). With U
coupling, the slowest non-gauge eigenvalue of J_Φ (from the numerical Jacobian of the gauge-fixed map) is:

| case | cand slowest non-gauge | Φ slowest non-gauge | Φ gauge modes |
|---|---|---|---|
| dense64 (d 64, k 8) | 0.99961 (τ = 1/(1−μ) = 2570) | 0.99944 (1780) | 1 (exact) |
| spiky64 | 0.99943 (1750) | 0.99940 (1665) | 1, 1.0000, 1.0000 (Y-move 6e-4) |

In these spectra, Φ's slowest non-gauge mode is not slower than cand's. Cand's slowest is the shared U mode at
λ_{k+1}/λ_k of corr T. Φ's own cut ratio λ_{k+1}/λ_k is smaller, 0.83 in dense64, because the FA rescaling sharpens
the top-k spectrum. Its slowest mode is a mixed FA/U mode.

The theory does not exclude ν₂ → 1 for a non-localized direction, which would give a slow mode that is visible in Y.
No tested T produced one.

## 3. Stochastic version

**Lyapunov equation.** Linear-noise approximation about the fixed point x*:

- x_{t+1} − x* = J(x_t − x*) + ξ_t, where ξ_t = F(x*, S_t) − F(x*, T) and Q = Cov ξ (O(ρ²)).
- Σ = JΣJᵀ + Q, and Γ_h := J^h Σ.

For the observable η = cᵀx:

- Var η = cᵀΣc
- τ_int = 1 + 2Σ_{h≥1} cᵀΓ_h c / cᵀΣc
- E Δη² = cᵀ(2Σ − Γ₁ − Γ₁ᵀ)c
- lag-1 autocorrelation of increments = cᵀ(2Γ₁ − Σ − Γ₂)c / E Δη²

**One mode.** For a single mode with eigenvalue μ and kick variance q:

- Var = q/(1−μ²) ≈ q / (2(1−μ))
- E Δ² = 2q/(1+μ) ≈ q, independent of μ
- increment lag-1 autocorrelation = −(1−μ)/2 ≤ 0

A slow mode therefore raises σ_η² and τ_η, but it cannot raise the per-step change above the fresh kick, and on its
own it cannot make increments positively autocorrelated. Positive lag-1 correlation of increments needs two coupled
modes, or a drifting input.

**Shared per-mode values** (Gaussian rows, r rows per block, E S = T). These hold for both rules:

| mode | per-step kick variance | stationary variance | τ_int |
|---|---|---|---|
| K_i (relative) | ρ²·2/r | ρ²(2/r)/(1−β²) ≈ ρ/r | (1+β)/(1−β) = 199 |
| U cross (i, j), coefficient on v_j | ρ²(λ_j/λ_i)/r | ≈ ρ(λ_j/λ_i) / (2r(1−λ_j/λ_i)) | 2 / (ρ(1−λ_j/λ_i)) |

Full-Φ adds FA modes with τ = 2/(ρ(1−ν)). It removes the kick that the N-diagonal duplicates of m (the identity in
Section 1).

η_g := log gᵀŶg is the log gain on a fixed direction g, where Ŷ = dY/tr(YT) (scale-free) and the g are 4 unit
directions drawn from N(0,T), like momentum rows. σ_η² is the sum over modes of the mode's variance times (∂η/∂mode)².
The table gives the Lyapunov predictions and the simulated values (β = 0.99, r = k, 20000 steps after a 500-step
burn-in):

| case, rule | σ_η² ×10⁴, linear (4 g) | σ_η² ×10⁴, sim | τ_η linear | τ_η sim | E Δη² linear | sim | ‖Δu‖ rms linear | sim |
|---|---|---|---|---|---|---|---|---|
| dense64 cand | 3.4, 7.4, 4.8, 3.2 | 3.4, 7.0, 5.2, 3.0 | 306–746 | 361–885 | 5.9e-6 | 6.0e-6 | 1.039e-2 | 1.040e-2 |
| dense64 Φ | 2.6, 6.8, 4.0, 3.0 | 2.9, 6.1, 3.1, 2.7 | 310–856 | 312–685 | 5.2e-6 | 5.3e-6 | 0.980e-2 | 0.980e-2 |
| spiky64 cand | 2.1, 3.4, 5.7, 2.7 | 2.1, 3.6, 5.9, 2.3 | 369–519 | 279–945 | 4.0e-6 | 4.0e-6 | 0.930e-2 | 0.927e-2 |
| spiky64 Φ | 1.7, 3.7, 5.1, 2.4 | 1.7, 3.9, 5.1, 2.3 | 302–406 | 182–650 | 4.4e-6 | 4.4e-6 | 0.929e-2 | 0.929e-2 |

Here u = GŶ/‖GŶ‖_F, the toy analogue of analyze.py's `dYv`.

- **Agreement with simulation.** The linearization matches the simulation to within a few percent on increments and
  on ‖Δu‖, and to within ~30% on σ_η². The simulated τ is noisy: 20000 steps is ≈30 τ, and the estimator truncates
  at ac < 0.02.
- **The Φ/cand comparison.** σ_η² Φ/cand = 0.75–1.1, τ_η Φ/cand is about 1, and ‖Δu‖ Φ/cand = 0.94 (dense) and
  1.00 (spiky).
- **Linear increments.** The linear increment lag-1 autocorrelation is −0.002 to 0.05 for both rules.

## 4. The measurement window and non-stationary inputs (transient.py)

Both rules start exactly as the code does ("first", prior N₀ = I). Φ starts at block 1, with
D₀ = diag S₁ + δ·max and m₀ = D₀. Cand starts at block 2, with D = debiased q.

Statistics are means over replicates, in a window of 51 steps:

- `dYv` is analyze.py's statistic, with M = 8 rows ~ N(0,T) fixed per replicate.
- `dlogD_rms` and `dlogD_ac1` are the same statistics on the scale-free log D, x = log D − mean_j log D.

| case | window | dYv Φ/cand | dlogD_rms Φ/cand | dlogD_ac1 cand | dlogD_ac1 Φ |
|---|---|---|---|---|---|
| dense d64 k8 | 100–150 | 0.95 | 0.48 | 0.006 | 0.160 |
| dense d64 k8 | 600–650 | 0.99 | 0.57 | 0.003 | 0.025 |
| spiky d64 k8 | 100–150 | 0.96 | 0.60 | −0.000 | 0.085 |
| dense d512 k256 (v_proj k/d) | 100–150 | 0.98 | 0.36 | | |
| spiky d512 k64 | 100–150 | 1.01 | 0.59 | | |
| dense d1024 k128 (q_proj k/d) | 100–150 | 1.00 | 0.40 | | |
| dense64, raw-scale drift (A = 0.3, P = 600) | 100–150 | 0.95 | 0.51 | | |
| spiky64, raw-scale drift | 100–150 | 0.97 | 0.62 | | |
| dense64, eigenvector drift (0.002 rad/step) | 100–150 | 0.93 | 0.48 | | |
| spiky64, eigenvector drift | 100–150 | 0.94 | 0.59 | | |
| dense64, rows multivariate-t (df 3) | 100–150 | 0.86 | 0.49 | | |
| spiky64, rows multivariate-t (df 3) | 100–150 | 0.86 | 0.61 | | |

For comparison, the production measurement (`results/precond_noise/full_100_150.json`, steps 100–150, sh = Φ,
main = cand) gives `dlogD_rms` Φ/cand = 0.42–0.62 and `dlogD_ac1` Φ = 0.13–0.30 against cand 0.008–0.16. Those two are
reproduced; `dYv` Φ/cand = 1.27–1.75 (down, v) and 7.0–8.5 (q) is not.

- **What the D signature is.** It is the kick cancellation of Section 1. D_Φ = m/diag N subtracts the part of the
  block's diagonal that N also absorbed, so increments are smaller. The remainder is the smooth relaxation of N,
  which gives positive lag-1 correlation. This is not a slow mode: the positive ac1 fades from 0.16 to 0.025 between
  windows 100 and 600 as the prior N₀ = I washes out (β^100 = 0.37, β^600 = 0.002).
- **Why diagonal drift is followed.** Both rules follow raw per-coordinate scale drift without extra error in Y.
  Cand follows through q and the rebase. Φ follows through m and the one-step D match, and the FA problem is
  equivariant under raw diagonal rescaling.

## 5. What the analysis does and does not establish

Established (derived):

- the cand spectrum (Section 2.2);
- the closed-loop form A + (I−A)M and the β+ρν modes on the K/ℓ block;
- the exact gauge eigenvalue 1, and its exact invariance under the nonlinear stochastic map;
- the identity Y_Φ = m^{-1/2}Ñ^{-1}m^{-1/2};
- the single-mode fact that slowness does not raise the per-step change.

Measured on toys (d 64–1024, β = 0.99, r = k, Gaussian or t rows, three kinds of drift):

- the Jacobian spectra;
- the Y-invisibility of the ν ≈ 1 modes;
- Φ/cand ≈ 1 for σ_η², τ_η and the per-step change.

Not established:

- that no T gives a non-localized ν₂ near 1, which would be a slow mode visible in Y. This is open; none was found.
- what produces the production `dYv` excess. The toy lacks dependent rows within a block (the rows are images of one
  ∇, Table 3), coupling to the partner side's metric through C_B, and the real non-stationarity of training.

A discriminating measurement, from the existing dumps: compute `dYv` for Φ with Ñ replaced by the cand N in Φ's
coordinates, i.e. m^{-1/2}Ñ_cand^{-1}m^{-1/2}. If the excess disappears, it lives in the correlation structure of
the Φ tracker. If it stays, it lives in m versus q.

## Reproduce

```
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
python results/alt_drift/toy.py dense64 20000; python results/alt_drift/toy.py spiky64 20000
python results/alt_drift/transient.py dense 64 8 4 600     # [kind d k reps late [A P]], env HEAVY=1 / ROT=0.002
```

## 6. Production check: diagonal × correlation grid (`hybrid_grid.py`, `hybrid_grid.json`)

Dumps: `/mnt/ceph/users/nghosh/precond_noise/main`, steps 100–150, 50 consecutive pairs per side, the same momenta
m_t, and analyze.py's dYv and dcos. Each cell is Y = diag^{-1/2} · (corr part)^{-1} · diag^{-1/2}.

The diagonal is either:

- m: Φ's raw EMA, reconstructed as D_Φ ∘ diag N_Φ, because `oim` is not in the dumps.
- q: Dinv_main^{-2}.

The correlation part is one of:

- Ñ_Φ: the Φ tracker's N normalized to unit diagonal.
- Ñ_cand: the candidate tracker's N normalized to unit diagonal.
- N_cand: the candidate tracker's N, unnormalized.

Reproduction check. The cells (m, Ñ_Φ) and (q, N_cand) reproduce `full_100_150.json`'s sh and main dYv to every
printed digit, and dcos to within 1%. For (m, Ñ_Φ) this is close to an identity, because m is reconstructed from
D_Φ.

The table gives dYv, with the ratio to (q, N_cand) in parentheses:

| side | m,Ñ_Φ | m,Ñ_cand | m,N_cand | q,Ñ_Φ | q,Ñ_cand | q,N_cand |
|---|---|---|---|---|---|---|
| L3.down_proj.A | 0.0579 (1.27) | 0.0458 (1.00) | 0.0454 (0.99) | 0.0581 (1.27) | 0.0460 (1.01) | 0.0456 |
| L11.down_proj.A | 0.0547 (1.45) | 0.0379 (1.00) | 0.0376 (0.99) | 0.0550 (1.45) | 0.0381 (1.01) | 0.0378 |
| L3.q_proj.A | 0.0676 (8.48) | 0.0080 (1.00) | 0.0080 (1.00) | 0.0683 (8.57) | 0.0079 (1.00) | 0.0080 |
| L11.q_proj.A | 0.0644 (7.00) | 0.0092 (1.00) | 0.0093 (1.01) | 0.0648 (7.04) | 0.0092 (1.00) | 0.0092 |
| L3.v_proj.B | 0.1018 (1.75) | 0.0486 (0.83) | 0.0489 (0.84) | 0.1029 (1.76) | 0.0579 (0.99) | 0.0583 |
| L11.v_proj.B | 0.0771 (1.56) | 0.0435 (0.88) | 0.0438 (0.89) | 0.0782 (1.59) | 0.0489 (0.99) | 0.0493 |

dcos, as the ratio to (q, N_cand):

- Every Ñ_Φ cell: 1.37–2.43 on down_proj and v_proj, 53–69 on q_proj.
- Every Ñ_cand or N_cand cell: 0.49–1.12.

The excess is entirely in the Φ tracker's correlation structure Ñ_Φ:

- Swapping the diagonal (m ↔ q) moves dYv by at most 2% when the correlation part is held. On v_proj, m with the
  candidate's correlations is 11–17% quieter than q.
- Normalizing N_cand changes dYv by about 1%.

The prediction on record holds. The stationary i.i.d. toy (Sections 2–4) does not produce this excess, so the source
of the extra motion in Ñ_Φ in production is still open.

## 7. Which part of Ñ_Φ moves (`ntilde_parts.py`, `ntilde_parts.json`)

Same dumps, pairs and momenta as Section 6. Each entry is "Φ / cand" and is a mean over 50 pairs.

Quantities:

- dYv_U and dYv_K: dYv with the diagonal held at q_t and only U (resp. only K, ℓ) moved to t+1.
- ‖sin θ‖: the Frobenius norm of the sines of the principal angles between U_t and U_{t+1}.
- edge: the share of out-of-span column motion in the bottom 10% of columns by K.
- corr: the Pearson correlation of ‖sin θ‖ with the rms Δ log D (centred), after removing the linear trend in t.
- K/ℓ max and K/ℓ min: the extremes of the tracked spectrum, over the step means.
- lev10: the share of projector motion in the top 10% of coordinates by leverage h_j = ‖U_t e_j‖².
- cf_rebased: the Φ per-step dYv after applying `_oi_reexpress` with s = (D_t/D_{t+1})^{1/2} to its t+1 state.

| side | dYv_U | dYv_K | ‖sin θ‖ | edge | corr | K/ℓ max | K/ℓ min | lev10 | Φ actual → cf_rebased |
|---|---|---|---|---|---|---|---|---|---|
| L3.down_proj.A | .058/.044 | .0005/.0025 | .54/.52 | .19/.16 | .86/.89 | 2756/493 | 9.9/2.5 | .12/.12 | .0579 → .0578 |
| L11.down_proj.A | .055/.036 | .0005/.0027 | .57/.51 | .19/.15 | .68/.79 | 2338/368 | 8.7/1.9 | .12/.13 | .0547 → .0547 |
| L3.q_proj.A | .068/.0058 | .0010/.0028 | .47/.088 | .18/.064 | .89/.86 | 993/22 | 3.3/1.06 | .14/.12 | .0676 → .0675 |
| L11.q_proj.A | .064/.0071 | .0009/.0031 | .45/.10 | .18/.056 | .82/.84 | 918/25 | 3.5/1.06 | .14/.12 | .0644 → .0643 |
| L3.v_proj.B | .095/.049 | .0048/.0046 | .33/.35 | .11/.10 | .70/.74 | 4.5/3.7 | 1.01/1.00 (cand 90% of K at the floor) | .12/.09 | .1018 → .1012 |
| L11.v_proj.B | .074/.043 | .0036/.0038 | .32/.35 | .12/.10 | .80/.85 | 3.3/3.1 | 1.08/1.00 (cand 45% at the floor) | .11/.08 | .0772 → .0768 |

Other measurements:

- Changing D alone, with N held, moves Φ by dYv 0.0017–0.0074.
- The rebase itself rotates U by ‖sin θ‖ 0.011–0.021.

Conclusions:

- **U rotation carries all of the motion in both rules.** dYv_U ≈ dYv_tot, and dYv_K is ≤ 7% of it.
- **H-rebase is refuted.** Re-expressing Φ's state by the D change leaves dYv unchanged to within 1%. The Φ–cand
  difference therefore lies in the tracker update, not in un-re-expressed coordinates.
- **The correlation does not discriminate.** The U-rotation vs log D correlation is high in both rules (0.68–0.89),
  so it is a common driver (one block moves both D and U), not a signature of Φ.
- **H-gap's gap claim is refuted.** Φ's edge gap K_min/ℓ is wider than cand's, not narrower (3–4× on down_proj and
  q_proj).
- **The spectrum-stretching part of H-gap holds.** Φ's whitened dynamic range K_max/ℓ is 5–6× cand's on down_proj
  and 40× on q_proj.
- **The motion is not concentrated where H-gap predicts.**
  - It is not leverage-concentrated: the top 10% of coordinates carry 11–14% of it, against 8–13% for cand.
  - Φ's edge columns carry only a mild excess: 0.18–0.19 against 0.15–0.16 for cand on down_proj, where uniform would
    be 0.10.
- **down_proj and v_proj: same rotation, larger metric response.** The subspace rotates about as much in both rules
  (Φ/cand 0.92–1.12). Φ's larger dYv comes from the larger K/ℓ contrast, which turns the same rotation into more metric
  change. On v_proj, cand clips 45–90% of K to ℓ, and a rotation inside that floored part of the span leaves Y
  unchanged.
- **q_proj: both effects at once.** Φ rotates 4.5–5.3× more, and its edge share is 3× cand's. In cand's whitening the
  q_proj spectrum is nearly flat (K/ℓ 1.06–25), and U barely moves.

The rebase counterfactual is static: rebase is applied to the dumped states, and the tracker is not re-run from them.
A dynamic effect of rebasing on later updates is not measured.

## 8. Is Φ's large K/ℓ its population fixed point? (`fa_fixed.py`, `fa_dump120*.json`, `fa_ckpt400.json`)

**Method.**

- **The FA fixed point** is D_j = T_jj/N_jj with N = PPCA_k(C(D)) and the clip K ≥ ℓ. Each iteration takes one
  warm-started orthogonal-iteration step plus a Rayleigh–Ritz step (k = 256), and the gauge is fixed by
  mean log D = mean log T_jj. The iteration runs in fp32 on a GPU, capped at 3000 iterations.
- **The candidate's fixed point** is PPCA of corr T.
- **Second moments.** Step 120 uses the dumped debiased EMA T̂. Step 400 uses T_emp: 200 i.i.d. B16 batches at the
  checkpoint's weights, which is not the tracker's EMA.
- **The prior-aware variant** puts the trackers' undebiased prior N₀ = I at weight b = β^t into the target,
  C = bI + (1−b)D^{-1/2}T̂D^{-1/2}, and m = bD + (1−b)T̂_jj.
- **ψ_j = ℓ/N_jj** is coordinate j's uniqueness share. A Heywood case is ψ → 0.
- **cos²** is the mean squared principal cosine between the top-k subspaces of the fixed point and the tracker, taken
  in physical coordinates (orth(D^{1/2}U)).

| side | Φ FP K/ℓ max/min (prior-aware) | Φ tracker | FP ψ_min | cos² FP–tracker | cand FP (prior-aware) | cand tracker |
|---|---|---|---|---|---|---|
| L3.down_proj.A @120 | 4089/13.3 (1817/6.5) | 2784/9.9 | .0039 | .91 | 2460/12.6 (1128/6.3) | 454/2.3, cos² .77 |
| L11.down_proj.A @120 | 3840/11.8 (1733/5.9) | 2325/8.7 | .0024 | .91 | 2161/11.1 (1006/5.7) | 335/1.8, cos² .74 |
| L3.q_proj.A @120 | 2642/4.8 (976/2.4) | 1005/3.3 | .0044 | .87 | 1188/4.8 (455/2.5) | 20/1.06, cos² .47 |
| L11.q_proj.A @120 | 1901/5.0 (696/2.5) | 912/3.5 | .0058 | .87 | 1079/5.0 (404/2.5) | 22/1.05, cos² .53 |
| L3.v_proj.B @120 | 152/1.9 (43/1.2) | 4/1.01 | .025 | .65 | 78/2.0 (24/1.3) | 4/1.00 |
| L11.v_proj.B @120 | 46/1.8 (19/1.3) | 3/1.06 | .054 | .69 | 26/1.8 (11/1.3) | 3/1.00 |
| L3.down_proj.A @400 | 3347/12.1 | 2558/10.7 | .0034 | .87 | 2027/11.4 | — |
| L11.down_proj.A @400 | 2609/10.5 | 2012/9.2 | .0032 | .88 | 1521/9.9 | — |
| L3.q_proj.A @400 | 2375/4.4 | 1091/3.9 | .0038 | .86 | 1003/4.4 | — |
| L11.q_proj.A @400 | 1479/4.6 | 899/4.0 | .0073 | .87 | 855/4.6 | — |
| L3.q_proj.B @400 | 4740/5.0 | 221/3.2 | .0011 | .63 | 295/5.1 | — |
| L11.q_proj.B @400 | 3180/4.1 | 171/2.9 | .0014 | .65 | 152/4.2 | — |
| L3.up_proj.B @400 | 338/11.1 | 105/5.2 | .14 | .53 | 276/10.1 | — |
| L11.up_proj.B @400 | 221/9.4 | 69/5.2 | .13 | .58 | 195/8.9 | — |
| L3.v_proj.B @400 | 142/1.9 | 9/1.1 | .028 | .59 | 96/1.9 | — |
| L11.v_proj.B @400 | 54/1.6 | 6/1.3 | .058 | .66 | 39/1.6 | — |

The candidate tracker state does not exist at step 400: the checkpoint comes from a full-Φ run with no shadow.

**Convergence.**

- No fixed point reached the 1e-7 tolerance in 3000 iterations. The tail is sublinear: the per-iteration
  rms Δlog D is 3e-7 to 1.2e-5 at the cap, and the diagonal mismatch max|log(model diag/data diag)| is 4e-7 to 1.4e-4.
- No coordinate hit the δ guard, at either time.
- The fixed points are Heywood-prone: ψ_min is 0.001–0.007 on down_proj and q_proj.

**Fixed point versus tracker.**

1. **The large contrast is the FA target, not an overshoot.** On down_proj and q_proj.A, Φ's fixed point has more
   contrast than its tracker at both times. The ratio tracker/FP of K/ℓ max is:
   - 0.38–0.68 at step 120 without the prior;
   - 1.0–1.6 against the prior-aware fixed point;
   - 0.46–0.77 at step 400.

   The subspaces agree at cos² 0.86–0.91. Part of the contrast is in T itself: PPCA of corr T already gives
   K/ℓ 855–2460 on these sides. FA stretches K/ℓ max a further 1.4–2.2× (16–21× on q_proj.B), with almost the same
   subspace (cos² FP_Φ–FP_cand 0.94–0.99) and the same K_min/ℓ.
2. **On down_proj and q_proj.A, the online alternation undershoots its target and does not run away.**
   - At step 120, the prior N₀ = I (β^120 = 0.30) explains the undershoot: the tracker sits between the no-prior and
     prior-aware fixed points.
   - Measured against the no-prior fixed point, the gap narrows modestly from step 120 to step 400 (from 0.38–0.68
     to 0.46–0.77).
   - Elsewhere the tracker is far below its fixed point, with cos² 0.53–0.69: K/ℓ ratio 0.05–0.07 on q_proj.B, 0.31
     on up_proj.B, 0.03–0.11 on v_proj.B.
3. **The candidate tracker is far below its own fixed point, and the prior does not explain it.** At step 120 its
   K/ℓ max is 20–454, against 404–1128 for the prior-aware fixed point and 1079–2460 without the prior, with
   cos² 0.47–0.77.

Caveats:

- T_emp at step 400 is an i.i.d. estimate at fixed weights; the tracker sees an EMA over drifting weights.
- The prior-aware Φ target transports the prior as bD, which is approximate.
- The computation is fp32.

## 9. Cross-fit of the fixed points (`crossfit.py`, `crossfit_ckpt400.json`, `crossfit_dump120.json`)

**Method.**

- **Fit and score.** Each fit gives (D, U, K, ℓ) on one half. On the other half the held-out weights are the Rayleigh
  quotients K_i^ho = u_iᵀ C_ho(D) u_i at the fit D and U, and ℓ^ho is the mean of the held-out complement.
- **Criterion.** Δφ is the held-out φ(Y; T_ho)/d, profiled over the scale of Y, minus that of Y = diag(T_fit)^{-1}.
  Lower is better.
- **Step 400.** Fit on shares {1,2} and score on {3,4}, and the reverse; the two directions are averaged, and both
  directions give the same ordering. Each half is 100 batches, so rows/d = 25600/d. Rows within a batch are images of
  one gradient, so the effective n is lower.
- **Step 120.** Fit on T̂_120 and score on blocks 121–150 only, (E_150 − β^30 E_120)/(1 − β^30). This holds out
  forward in time and includes drift; the scoring n/d is 0.9–15.

| side @400 | rows/d | FA K/ℓ in→ho (max) | PPCA in→ho | tracker in→ho | Δφ FA | Δφ PPCA | Δφ tracker |
|---|---|---|---|---|---|---|---|
| L3.down_proj.A | 3.1 | 3397→3246 | 2051→1959 | 2558→2527 | −0.846 | −0.796 | −0.817 |
| L11.down_proj.A | 3.1 | 2648→2522 | 1540→1467 | 2012→1883 | −0.764 | −0.719 | −0.751 |
| L3.q_proj.A | 12.5 | 2403→2225 | 1023→946 | 1091→1161 | −0.940 | −0.889 | −0.902 |
| L11.q_proj.A | 12.5 | 1497→1404 | 870→815 | 899→915 | −0.924 | −0.893 | −0.892 |
| L3.q_proj.B | 12.5 | 5405→3562 | 334→202 | 221→294 | −1.170 | −0.753 | −0.873 |
| L11.q_proj.B | 12.5 | 3396→2589 | 166→120 | 171→193 | −0.803 | −0.520 | −0.633 |
| L3.up_proj.B | 3.1 | 394→215 | 320→174 | 105→136 | −0.288 | −0.257 | −0.290 |
| L11.up_proj.B | 3.1 | 247→164 | 219→143 | 69→79 | −0.246 | −0.229 | −0.255 |
| L3.v_proj.B | 50 | 231→47 | 147→32 | 9→12 | +0.182 | +0.134 | −0.080 |
| L11.v_proj.B | 50 | 67→31 | 48→22 | 6→7 | −0.029 | −0.033 | −0.080 |

| side @120 → blocks 121–150 | FA in→ho | PPCA in→ho | Φ tracker in→ho | cand tracker in→ho | Δφ FA / PPCA / Φ tracker / cand tracker |
|---|---|---|---|---|---|
| L3.down_proj.A | 4089→3187 | 2460→1911 | 2784→2479 | 454→1831 | −0.845 / −0.790 / −0.832 / −0.697 |
| L11.down_proj.A | 3841→3144 | 2161→1761 | 2325→2213 | 335→1676 | −0.825 / −0.770 / −0.811 / −0.662 |
| L3.q_proj.A | 2642→1967 | 1188→879 | 1005→1045 | 20→650 | −0.914 / −0.861 / −0.868 / −0.299 |
| L11.q_proj.A | 1901→1568 | 1079→891 | 912→997 | 22→666 | −0.944 / −0.909 / −0.910 / −0.351 |
| L3.v_proj.B | 152→18 | 78→9 | 4→11 | 4→6 | +0.219 / +0.181 / +0.111 / −0.027 |
| L11.v_proj.B | 46→10 | 26→6 | 3→6 | 3→5 | +0.023 / +0.022 / +0.051 / −0.037 |

The three predictions:

1. **Held-out K/ℓ ≪ in-sample.**
   - Not on down_proj and q_proj.A. At step 400 the held-out K/ℓ max is 92–96% of in-sample. In the step-120
     forward hold-out it is 75–82%, and this includes drift.
   - Partly on q_proj.B and up_proj.B: held-out is 55–76% of in-sample.
   - Yes on v_proj.B: held-out is 20–46% of in-sample at step 400, and 12–22% at step 120. That is the side where
     rank r = k = d/2.
2. **FA loses more held out than PPCA.**
   - No on 8 of 10 sides at step 400. There FA beats PPCA by 0.016–0.42 nats/d, with the same sign in both directions.
   - Yes on v_proj.B (+0.003 and +0.047). At step 400 on L3.v_proj.B, both fixed points score worse than the
     diagonal reference.
   - In the step-120 forward hold-out, FA beats PPCA by 0.035–0.055 on down_proj and q_proj.A.
3. **The tracker's contrast is closer to the held-out value.**
   - The tracker's own K/ℓ moves little when held out (−6% to +37%). FA's in-sample contrast overstates its held-out
     value by 4–45%, and by 2–8× on v_proj.
   - On the criterion, the Φ tracker sits just behind FA on down_proj, q_proj.A and up_proj (0.01–0.04 nats/d) and well
     behind it on q_proj.B (0.17–0.30). It is the best of the three on v_proj.
   - The candidate tracker's compressed weights (K/ℓ 20–454) are miscalibrated: the held-out data in its own subspace
     has K/ℓ 650–1831. It scores worst on down_proj and q_proj.A, by 0.14–0.62 nats/d against FA.

## 10. Does the gain motion predict the Φ − cand loss gap through Proposition 10? (`gain_motion_cost.py`, `gain_motion_cost.json`)

**Gain motion.** This comes from the precond_noise dumps over steps 100–150, with both rules run on the same rows and
the candidate applied.

- Directions q_j are the eigenvectors of T̂ at step 120, cut into the step-400 curvature bins by rank.
- The effective gain is μ_jt = q_jᵀY_tq_j times the merged-Frobenius scale (tr(Y_tC)/tr(Y_tCY_t))^{1/2}, with
  C = T̂_120.
- Var(Δ log μ) is the variance of the per-step increments, pooled per bin.

**Costs.** These come from the step-400 data (results/opt_gain side_data): h_j, n_j, g2_j and y_j = q_jᵀY_Φq_j.

- The step scale is edge.json's ε_Φ, rescaled so that max_j εy_jh_j equals edge's ελ₁. Edge's ε belongs to its own
  normalization of Y.
- The resulting εμh is used for both rules.
- τ_rel = 1/(the bin's geometric mean of εμh).
- F_bin = Σ ε y_j n_j/4.
- L_lag is taken two ways: F/2 (Corollary 9), or max(0, Σ g2_j/(2h_j)).
- excess = (e^{3σ²χ} − 1) L_lag + F σ² τ_rel/(τ_rel + 2τ_η), with σ² = Var(Δ log μ) τ_η/2 and χ = τ_η/(τ_η + τ_rel).

τ_η is taken three ways:

- K100: the K-mode value 1/ρ = 100.
- Uedge: 1/(ρ(1 − ℓ/K_min)) from each rule's dumped spectrum. This is 111–143 for Φ and 170–1878 for the candidate,
  and 1401–8812 on v_proj, where the candidate's K sit at the floor.
- direct: the 51-step window bound, 6–10 steps.

The model scale is 224/6 times the sum over the six sides. The resulting F_model = 1.9e-3, against the measured 0.009
(factor 4.65; the table also gives a column calibrated by this factor).

| side | Var(Δ log μ) by bin, low → high curvature: Φ / cand | τ_rel range (steps) | Φ − cand excess, K100 (F/2; g²) | Uedge (F/2; g²) |
|---|---|---|---|---|
| L3.q_proj.A | 1e-7…7.1e-5 / 6.5e-6…1.7e-5 | 1.6e4–1.6e5 | +2.5e-10; +1.0e-9 | −3.8e-9; −1.2e-7 |
| L11.q_proj.A | 0…5.3e-5 / 3.7e-6…2.0e-5 | 9e3–1.3e5 | +2.7e-10; +1.0e-9 | −5.0e-9; −2.0e-7 |
| L3.v_proj.B | 1.4e-6…1.3e-5 / 3.1e-5…3.9e-5 | 200–3600 | −2.4e-8; −2.5e-7 | −4.0e-6; −2.9e-4 |
| L11.v_proj.B | 8e-7…7.7e-6 / 9e-6…1.8e-5 | 240–1200 | −7.4e-9; −5.4e-8 | −1.3e-6; −3.1e-5 |
| L3.down_proj.A | 0…4.8e-4 / 1.6e-6…3.0e-4 | 3e3–2.5e5 | +4.8e-9; +2.4e-8 | −8.6e-10; −3.7e-8 |
| L11.down_proj.A | 0…2.8e-4 / 1.1e-6…2.5e-4 | 3e3–1.5e5 | −3.5e-10; +2e-11 | −7.1e-9; −1.2e-7 |

| τ_η, L_lag | predicted model Φ − cand | F-calibrated (×4.65) | measured gap |
|---|---|---|---|
| K100, F/2 | −9.8e-7 | −4.6e-6 | +1.3e-3 to +1.7e-3 |
| K100, g² | −1.0e-5 | −4.9e-5 | |
| Uedge, F/2 | −2.0e-4 | −9.2e-4 | |
| Uedge, g² | −1.2e-2 | −5.5e-2 | |
| direct, F/2 | −7.8e-8 | −3.7e-7 | |
| direct, g² | −1.3e-7 | −6.2e-7 | |

**Strained bins.** σ² ≤ 0.03 in every bin except the candidate's L3.v_proj.B under Uedge (0.14–0.17) and its
L11.v_proj.B (0.04–0.075). There the exact lognormal lag factor e^{3σ²χ} − 1 is used. These bins dominate the Uedge
rows.

Verdict:

- **The sign is wrong under every choice.** The prediction is negative, so it says Φ would gain from its gain motion,
  while the measured gap is positive.
- **The size depends heavily on τ_η.** It runs from 10⁻⁴ of the gap (direct, K100) up to 30× the gap (Uedge with
  L_lag from g²). That top end is carried by the candidate's floored v_proj spectrum.
- **Where Φ's gain moves more.** Along the curvature modes, Φ's gain moves more only in the top-curvature bins of
  q_proj and down_proj. In the low and mid bins and on all of v_proj the candidate's gain moves more. The larger
  momentum-weighted `dYv` of Sections 6–7 therefore does not carry over to larger gain motion along the curvature
  modes.

Caveats:

- The gain motion is measured in the window of the run that applied the candidate (steps 100–150), while the costs come
  from the step-400 Φ run.
- ε comes from a rescale of edge.json and leaves F 4.65× below the measured 0.009.
- g2 is the opt_gain placeholder.
- The model scale assumes the six sides are representative.
