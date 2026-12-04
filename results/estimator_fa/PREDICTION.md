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
