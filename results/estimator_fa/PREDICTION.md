# Predictions (written before any T was captured or any score computed)

## Setup fixed before computing

Symbols, per LoRA side (A: d = d_in, B: d = d_out):

- T_h: the d x d gradient-row second moment at the training batch (B128), reconstructed from half h of the
  B16 capture (`gpu_capture.py`): T_h = S_h/(8 n) + (7/8) M̂_h, with M̂_h = (m_hᵀ m_h − S_h)/(n(n − 1)).
  Half 1 builds every metric; half 2 is held out and only scores.
- τ̄_h = tr T_h / d. θ_ref = c_ref τ̄_2, c_ref = 0.1125 (primary), 0.07 (sensitivity).
- Σ*_2 = T_2 + θ_ref I, the held-out target covariance; P a candidate metric (inverse covariance).
- e = eig(P^½ Σ*_2 P^½) (d values). All divergences are minimised over a scalar multiple of P first, because the
  merged-Frobenius step sets the step's scale itself.

Divergences, per dimension:

| name | formula in e | meaning |
|---|---|---|
| s | std(log e) | prior score (approx_class) |
| KLf | log mean(e) − mean(log e) | (2/d) min_α KL(N(0,Σ*_2) ‖ N(0, α P⁻¹)), target ‖ model |
| KLr | log mean(1/e) + mean(log e) | (2/d) min_α KL(N(0, α P⁻¹) ‖ N(0,Σ*_2)), model ‖ target (Stein's loss on P) |
| J | sqrt(mean(e) mean(1/e)) − 1 | (1/d) min_α [KLf + KLr], Jeffreys (symmetric) |
| Q | −tr(P M̂_2)² / tr(P T16_2 P T_2) | negative optimal-η one-step decrease of the quadratic model with curvature T16_2 = S_2/n, gradient second moment T_2, mean-gradient outer product M̂_2 (held out); lower is better |

Arms (all from half 1, except polon's stored state): dense_c = (T_1 + c τ̄_1 I)⁻¹, c ∈ {0.1125, 0.45, 1.8};
pow½ = (T_1 + 0.45 τ̄_1 I)^-½; polon_stored = its applied metric from the checkpoint state
(D^-½ R̂⁻¹ D^-½, as approx_class.py); polon_rule = polon's selection rule applied to T_1 (exact eigh in place of
the Nyström sketch). Trained final-loss order to reproduce:
dense_0.1125 < dense_0.45 < pow½_0.45 < polon < dense_1.8.

## What polon solves (from the code, before any number)

`optim.py:_refresh_write` keeps the k Ritz pairs of largest λ − 1 − log λ of Kfull, the whitened target restricted to
the probe span with its diagonal filled to 1 (`_refresh_rr`). Model: D^½ (I + U(K − I)Uᵀ) D^½ with D = diag(T)
(the raw Q/P diagonal, re-based each refresh), K = Ritz values (both signs of λ − 1 allowed). For eigen-aligned U,
KL(N(0, R) ‖ N(0, I + U(K−I)Uᵀ)) = ½ Σ_dropped (λ − 1 − log λ), so the selection is the minimiser of the FORWARD KL
(target ‖ model) over that class, at FIXED tail I (diag(T) whitening, Ψ not refit) and θ = 0 (δ = 1e-4 of q_max).
It is one half-step of a fixed point: the rank part is optimal given Ψ = diag(T); Ψ is never updated to
diag(Σ − WWᵀ). The reverse KL would score directions by 1/λ − 1 + log λ, which is not what the code computes.
Prediction: the large count of kept λ < 1 directions comes from the target's whitened spectrum (many small whitened
eigenvalues in the span), not from a reverse-KL criterion.

## P1. Which divergence passes the calibration gate (5 arms, 10 pairs, steps 562 and 844)

Prediction: Q passes (it scores the step the optimizer takes, and is not dominated by the noisy far tail of T_1);
among the Gaussian divergences J comes closest. s fails on pow½ vs dense_1.8 (it did in the contaminated run).
KLf fails by ranking pow½ worse than polon and dense_1.8 (its AM term is dominated by the head, where pow½
under-preconditions by √τ). KLr ranks dense_1.8 last correctly but over-penalises polon's tail.
Confidence: low (~0.4 that Q passes at both steps; ~0.3 that no divergence passes all 10 pairs).

## P2. Polon's gap to the budget-constrained minimiser, by component

Components swapped one at a time (polon → minimiser) and the reverse (minimiser → polon); Shapley share over the
4 components: head selection, head scaling, tail (identity in diag(T) coordinates vs refit Ψ), damping θ.
Prediction: tail + damping carry ≥ 60 % of the gap (median over sides); tail alone ≥ 35 %; head selection ≤ 25 %;
head scaling ≤ 15 %. Rationale: polon's diag(T) counts head mass in the tail (implicit extra damping ~0.24 τ̄ in
results/theta_origin), and has θ ≈ 0 against θ* ≈ 0.1 τ̄.

## Kill conditions

- K1: no divergence orders all 5 arms at either step → no recipe; report the closest divergence and stop.
- K2: the passing divergence's budget minimiser does not beat polon_rule on held-out half 2 at median → the
  "minimise D over the budget class" recipe is refuted for that D.
- K3: head selection's share > tail's share at median → P2 refuted.
- K4: dense_0.1125 is not the best arm under every candidate divergence at c_ref = 0.1125 → the half-1 T is too
  noisy to build dense metrics from; report as a measurement problem, not as a calibration verdict.

## Added mid-run (coordinator), written before the sweeps ran

Estimator damping sweep (`estep_sweep.py`, `estep_ksweep.py`): step error of polon-emu+θ_e and warm FA+θ_e (t = 20)
against the dense target (T_1 + c_t τ̄ I)⁻¹, c_t ∈ {0.03, 0.1}, c_e ∈ {0.01, 0.03, 0.1, 0.3, 1}, k ∈ {64, …, 1024}
(≤ d/2).
- S1: the structured estimators want c_e* > c_t (extra damping stands in for the tail they cannot represent).
- S2: c_e* decreases with k toward c_t; c_e*/c_t − 1 scales with the tail mass fraction f_k = tr(T − T_k)/tr T, and
  f_k collapses the three widths better than k/d (prediction of the coordinator, adopted). Kill: c_e* ≤ c_t at
  k = 256 on the median side of every width, or no monotone decrease with k.
- S3: FA's c_e* is closer to c_t than polon-emu's at the same k (its refit tail carries part of the leftover mass).

## Added mid-run: post-msign score (written before the per-batch capture ran)

Map (code: `_cw_apply_grouped` non-fold branch per applied_metric.py, one-sided precond so the r-side whitener is I,
`merged_fro_step`): per side, W_X = msign(M_X S_X) S_Xᵀ with S_X S_Xᵀ = P_X (the step depends on P only, since
msign(M P^½ O) Oᵀ = msign(M P^½) for orthogonal O), Ŵ_X = W_X / ‖W_X‖_F, and the merged update
ΔW ∝ −(B Ŵ_A + Ŵ_B A) (one per-pair scalar s; it cancels in a cosine). M is the momentum in training; here the
per-B128-batch gradient rows (no momentum).
Prediction (coordinator, adopted): the post-msign distance 1 − cos(ΔW_arm, ΔW_target) moves polon ahead of
dense_1.8 (removes the polon ≥ dense_1.8 flip). Mine: it also removes the pow½ ≥ dense_1.8 flip, because msign
flattens the spectrum the metric divergences penalised; probability the full order passes ~0.35. Kill: τ ≤ 0.6.

## Added mid-run: whitened-relative-error damping rule (coordinator's FOAM-style test), written before it ran

h(θ) = ‖C^-½ (T_2 + θI − C) C^-½‖_F / √d (and the spectral norm), C = T̂ + θI the estimator's damped model
(dense: T_1 + θI; structured: the fitted C at damping θ, self-consistent), T_2 the held-out half (n = 512).
θ_τ = smallest θ with h ≤ τ; τ calibrated so the dense median θ_τ / τ̄ = 0.1.
- F1: the structured c_est(k) exceeds the dense value (0.1) at every k, and decreases with k toward it, because the
  tail misfit (∝ f_k) adds to h a term the dense estimator does not have. The polon-emu value exceeds FA's.
- F2: against the step-error sweep's c_e*, the ratio median falls OUTSIDE [0.5, 2] for polon-emu at small k (the
  rule charges the whole tail misfit to θ, the step error does not), inside for FA at k ≥ 256. Interim sweep values
  (seen before writing this) are c_e*/c_t ≈ 1.3–7 (emu), ≈ 0.75–2.7 (FA), with no monotone k trend, so the
  coordinator's "opposite k trend" kill is likely to fire on the trend part.
- F3: the dense θ_τ / τ̄ varies across sides (q90/q10 > 3) and is not explained by d (|Spearman| < 0.5).

## Added mid-run: frequent-directions rule θ_struct = θ_dense + ρ_k (written before computing ρ_k)

c_FD(k) = 0.1 + ρ_k/τ̄, ρ_k = λ_{k+1}(T_1) (raw) or λ_{k+1}(Ψ^-½ T_1 Ψ^-½)·mean(Ψ) with Ψ = diag T_1 (whitened;
mean Ψ = τ̄, so c = 0.1 + λ_{k+1} of the whitened T_1). Prediction: c_FD decreases with k (correct trend by construction),
the whitened version exceeds the raw one, and the median ratio c_FD / c_e* lies in [0.5, 2] for FA, while for emu
it is within range at k ≥ 256 only. Kill as for the τ-rule.

## Outcomes (step 562; written after computing)

Arms in trained order: dense_0.1125 < dense_0.45 < pow½_0.45 < polon < dense_1.8. τ = Kendall τ of a score's arm
order against it. Data under /mnt/ceph/users/nghosh/estimator_fa_T/ (step562_n512, rows/*).

- P1 (gate, 22 sides d ≤ 2048, T at n = 512 per half): **no divergence passes.** s, KLf, J: τ 0.6 (pow½ ≥ dense_1.8,
  polon ≥ dense_1.8); KLr τ 0.8 (only polon ≥ dense_1.8; closest); Q τ −0.6; Quad τ 0.6; QuadM τ −0.6. P1's "Q passes"
  refuted; "s fails pow½ vs dense_1.8" confirmed. K4 (T_1 too noisy) fired at n = 64 and is resolved at n = 512:
  dense_0.1125 best under every Gaussian divergence; KLf/KLr/J dense argmins c = 0.117/0.123/0.120 vs c_ref 0.1125.
  Quad / QuadM dense argmins c = 0.0033 / 2.9: they bracket c* and neither orders the arms. No recipe recommended.
- P2 (U3 Shapley, n = 64, provisional): KLf shares θ 0.30, tail 0.33, sel 0.02, scale ≈ 0; KLr tail 0.72, θ 0.21.
  tail+θ ≥ 60% and sel ≤ 25%, scale ≤ 15% confirmed; tail ≥ 35% holds under KLr only.
- Step-error check (28 sides, n = 64): FA+θ lowest median relative step error at every width (0.26 / 0.53 / 0.68 at
  d = 512 / 2048 / 8192, polon stored 0.57 / 0.65 / 0.72); undamped FA collapses (Heywood, min Ψ/τ̄ ~ 2e-10) on L5
  gate_A / up_A.
- S1–S3 (k × c_e sweep, n = 64, uncalibrated, d ≤ 2048 complete, d = 8192 k ≤ 128 only): S1 (c_e* > c_t) holds for emu
  (c_e*/c_t 1.3–7.6), mostly not for FA (0.75–3.7, ≈ 1 at k ≤ 256). S2 refuted: c_e* does not decrease with k (FA rises
  0.1 → 0.27 at k = 512 on d = 2048), and neither f_k nor k/d collapses log(c_e*/c_t) (pooled R² ≤ 0.14). S3 (FA closer
  to c_t than emu) confirmed.
- Post-msign (8 attention pairs, 16 held-out B128 batches; MLP pairs stopped): dist = 1 − cos(ΔW_arm, ΔW_dense_0.1125)
  τ 0.8 with the single flip polon (0.173) ≥ dense_1.8 (0.089). The coordinator's prediction (polon moves ahead of
  dense_1.8) is refuted: polon stays 2× farther than dense_1.8. Mine: pow½ flip removed (0.088 < 0.089, near-tie),
  kill τ ≤ 0.6 not triggered (τ = 0.8), full order not passed. dec τ −0.6 (rewards flatter updates, like Q / QuadM).
- FD rule c = 0.1 + ρ_k/τ̄: **killed.** Ratio to sweep c_e* is 4–37 at k ≤ 256, in [0.5, 2] only at k ≥ 512 (d = 2048);
  c_FD falls with k while c_e* does not (trend kill). Whitened ρ 1.1–1.7× raw, as predicted, no better.
- FOAM τ-rule (τ_F = 0.167, τ_2 = 1.68 from dense calibration; d = 512 all k, d = 2048 k = 64; rest stopped):
  **killed.** F-norm c_est / c_e* = 12–300; spectral-norm cells hit the low edge at d = 512 (τ_2 > 1 is loose), one cell
  in range (emu, d = 2048, k = 64: 1.83). F1 (structured c_est > dense) confirmed but by far more than the sweep wants;
  F2 refuted; F3 refuted: dense θ_τ/τ̄ tracks d (Spearman 0.61; median 0.028 at d = 512, 0.12 at d = 2048; 4 sides at 512).
  **Mechanism (misfit floor):** h mixes estimator misfit (T_1 − T̂) with noise (T_2 − T_1); damping removes only the
  noise. Probe (foam_probe.py, L5 k_proj_B, d = 512, k = 128): emu ‖Σ − C‖/‖Σ‖ stays 0.31–0.41 for c = 0.01 … 30, so
  emu h_F falls only 0.62 → 0.19 (> τ_F) while dense h_F falls 0.23 → 0.008. A τ set at the dense noise level is
  unreachable for a structured model. **Unexplained:** at d = 512 the F-norm bisection hits the high edge (c ≥ 30) at
  k ≥ 128 but not at k = 64, i.e. the larger head fits worse under this metric; not investigated.

## Added: stale-metric gate (written before the step-281 capture)

Every arm's metric is built from step-281 data (dense/pow½ from T_281, n = 512 B16 batches pooled over both capture
halves; polon from its stored state at step 281) and scored against step 562 (T_2 n = 512 and the seed-21 rows):
KLf, KLr, s, post-msign dist with the fresh target (dense_0.1125 from T_1 at 562) and with the stale target
(dense_0.1125 from T_281). Coordinator's hypothesis: if staleness is what static scores missed, polon moves ahead of
dense_1.8 and τ → 1. Mine: staleness hurts the low-damping arms most (a sharp inverse of an old T mismatches the new
directions), so the stale dense argmin c for KLf/KLr rises above ≈ 0.12 (to 0.2–0.5); but polon's stored state is
also stale and its λ<1 head directions are unaffected by that, so the polon ≥ dense_1.8 flip survives (P ≈ 0.7);
τ stays ≤ 0.8. A 281 → 562 gap (281 steps) exceeds the ≤ 200-step refresh age, so this is an upper bound on staleness.

### Outcome: stale-metric gate (8 attention pairs, 16 sides d ≤ 2048; T_281 from 512 B16 batches, 4 seeds)

- Staleness does not explain the polon ≥ dense_1.8 flip: τ is unchanged (KLf / s 0.6, KLr / post-msign dist 0.8) in the
  stale, live and fresh families, and polon stays worst of the 5 arms in every score. Coordinator's hypothesis refuted;
  mine (flip survives, τ ≤ 0.8) confirmed.
- Staleness raises the dense argmin: KLr 0.122 (fresh) → 0.201 (stale), KLf 0.116 → 0.138. Prediction "0.2–0.5": met
  for KLr only. Live eigenvalues move the KLr argmin back to 0.163 and the KLf argmin to 0.112.
- Live eigenvalues (stale basis, step-562 Rayleigh quotients; polon: K = α diag(Uᵀ Dw^-½ T_1 Dw^-½ U), live tail q)
  recover a share (stale − live)/(stale − fresh) of the staleness gap: polon 0.33 (KLf), 0.79 (KLr), 0.18 (dist_fresh);
  dense_0.03 0.34 / 0.39 / 0.17; dense_0.1125 ≤ 0.14; negative for dense_0.45, pow½, dense_1.8 (their gaps are small,
  ≤ 0.036 KLf). Most of the low-damping staleness cost is in the basis, not the eigenvalues.
- Known-answer check: with step 562 fed as "stale", K_live/K_stored = 1.00 and polon KLr 0.484 vs 0.482.
