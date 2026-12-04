# Dense-exact FA-tail alternation on captured T: is the floor failure in the algorithm or in the sketch?

Rule under test: `lora_playground/optim.py`, block comment above `LowRankCurvatureWhitenLoRA._fa_init`
(polon `--lowrank_fa_tail`). Script: `dense_alt.py`. Inputs: `/mnt/ceph/users/nghosh/estimator_fa_T/step{281_n256,562,844}/`
(`results/estimator_fa/gpu_capture.py` format; T = B128 second moment via `estimator_fa.t_at_batch`, halves averaged).

## Symbols (per side; d = side width; diagonals in units of max diag T)

- T (d × d) the captured B128 gradient-row second moment, x = diag T / max diag T, T_r = T / max diag T.
- θ = c · mean x, c = 0.1. Σ* = T_r + θ I.
- Ψ_o (d) the whitener: x + θ at alternation 1, then max(x + θ − h_prev, θ).
- S = Ψ_o^-½ Σ* Ψ_o^-½ = Σ_j κ_j u_j u_jᵀ (exact eigh, all d pairs). Head K = the k = 256 pairs of largest
  KL mass κ − 1 − log κ (signed κ, no diagonal fill). U = [u_j]_{j∈K}.
- g_i = Σ_{j∈K} U_ij² (κ_j − 1); h = Ψ_o ∘ g; raw tail r = x + θ − h; Ψ = max(r, θ).
- m = min_i r_i / θ (the unfloored margin; pass ≥ −0.25). Floored fraction f = mean_i [r_i ≤ θ].

## PREDICTION (written before any number was computed)

### Hypotheses

- H1 (algorithm): S − I is indefinite; the KL top-k drops a bulk of κ < 1 directions, so h overshoots
  diag(Σ* − Ψ_o) = Ψ_o ∘ diag(S − I) and r goes negative; worse as d − k grows.
- H2 (sketch/EMA path): the head is fitted to a matrix R̂ whose diagonal exceeds the live (x + θ)/Ψ_o that the tail
  formula subtracts from. Two concrete routes: (H2a) the θ term enters as the span projection Qgᵀ θΨ_o⁻¹ Qg,
  whose diagonal Σ_m P_im² θ/Ψ_o,m can exceed θ/Ψ_o,i on large-Ψ_o coordinates; (H2b) the sketched T (EMA of
  re-based sketch rows) and the q EMA (x) disagree.

### Derivation (why H1 cannot produce r < 0 in the exact algorithm)

If T ⪰ 0 then S ≻ 0, every κ_j > 0, and for ANY subset K of its eigenpairs Σ_{j∈K} κ_j u_j u_jᵀ ⪯ S. The (i, i)
entry gives Σ_K κ_j U_ij² ≤ S_ii = (x_i + θ)/Ψ_o,i. Hence

  r_i = x_i + θ − Ψ_o,i Σ_K U_ij² (κ_j − 1) ≥ Ψ_o,i Σ_K U_ij² ≥ 0.

This holds for every Ψ_o > 0, every selection rule (KL, top-λ, any subset), every T ⪰ 0, so also for a drifting T
as long as the head and x come from the SAME T. The dropped κ < 1 bulk does make g exceed the truncated diag(S − I)
on coordinates the head covers, but by at most S_ii − Σ_K U_ij², never past S_ii. Therefore:

- P1. Exact dense, fixed T, PSD T: m ≥ 0 at every alternation, every d, every member. Floored fraction f can be
  large (coordinates whose head weight Ψ_o,i Σ_K U_ij² < θ, i.e. barely in the head's span): predicted f rising with
  d − k (d = 8192: f ≳ 0.3), and stable after 2–3 alternations. H1 is killed if P1 holds.
- P2. Drifting T (281 → 562 → 844, x and head both from the current step, Ψ_o carried): m ≥ 0 by the same bound.
- P3. If the captured T is indefinite (the unbiased M̂ term in `t_at_batch` can be), some κ < 0 can break the bound;
  any negative m there is an artefact of the capture estimator, not of the rule. The primary run uses T projected
  onto the PSD cone; the raw T is run as a second arm.
- P4 (H2a, discriminating arm "span"): head from the Ritz pairs of P(Ψ_o^-½ T_r Ψ_o^-½ + θΨ_o⁻¹)P, P the exact
  top-(k + 64) eigenspace of Ψ_o^-½ T_r Ψ_o^-½ (production's structure with a noiseless sketch). The bound no longer
  holds for the θ part. Prediction: m < 0, most negative at d = 8192 (largest ratio max Ψ_o / θ), order of the
  production −13.8 or larger in magnitude.
- P5 (H2b, discriminating arm "split"): head from half-1 T, x from half-2 T (an estimate of the head matrix that
  disagrees with the live diagonal, as a stale/noisy sketch EMA would). Prediction: m < 0 with magnitude
  ≈ max_i Ψ_o,i (R̂_ii − (x_i + θ)/Ψ_o,i)/θ.

Kill conditions: H1 dead if P1 holds (m ≥ 0 everywhere in the exact arm). H2a supported if "span" goes below
−0.25 at refresh 1; H2b supported if "split" does. If neither goes negative, the failure is in a path not modelled
here (re-seeding, Nyström fp32 core, θ guard feedback) and both are refuted.
