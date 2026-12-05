# Audit of `docs/notes/optimal_metric.md`

Scope: every numbered proposition re-derived by hand, independent CPU checks in `audit_checks.py`
(output `audit_checks.log`), and a re-run of the note's two scripts from copies in `rerun/`. The copies keep the
original outputs in `results/optimal_metric/` untouched. Measured facts are taken from `polar_step_flow.md` §4,
§5h and §5i, from `msign_det_equiv.md` and from the edge time series in the audit brief.

## Top three problems

1. **The note's measured states are not in a hold, and the edge data contradict its phase table.** The B16 lr-0.12
   runs use `--lr_scheduler_type hold_power --hold_frac 0 --decay_power 1` (`results/long_pair/lin_cand_l1_lr0.08.out`):
   a linear decay from step 0, so η = 0.97 at step 250 and 0.5 at step 4500, as item 13 lists. "0.79 of the edge in
   the hold" (summary, §9b) describes an early-decay state. The newer edge series contradicts three statements.
   - The ratio ε λ_max / z_c is 1.12 at step 500 for both arms. That is above the linearized edge, so (S) is
     violated, not "21% slack", and f of (8) is undefined there.
   - ℓ=1 stays above the edge at step 2000 (1.25, η = 0.78) and near it at step 4500 (0.90). The row "early decay:
     (S) slack" is false for the low-contrast arm.
   - ℓ=1 ran above the linearized edge for thousands of steps and still finished within 0.4σ_AdamW of the candidate
     (0.34478 against 0.34546, σ = 0.0017). The outcome data therefore do not support (S) as a hard constraint the
     metric must meet. Both arms sit at the same 1.12 at step 500, which favors the note's own "attractor" reading.
     Under that reading the note says stability decides where H stops sharpening, not whether contrast is needed.
2. **Section 8's saturation mechanism conflicts with the data the note cites.** Three separate problems:
   - The comparison mixes states. The one-step ratio 1.08 is `kp_test` at the candidate's ckpt250 with both metrics
     (`results/kp_test/kp.py:67-68`). The realized 0.58 and 0.41 come from each arm's own state. "Pers cannot produce
     the realized sign" is therefore not shown, because Pers at the ℓ=1 arm's own ḡ was never measured.
   - Item 9 reports the signal's own curvature over the 40-step window as zero within its spread. On that window the
     realized progress is linear in Δ̄ and nothing saturates. Any consumption happened before the window, and it
     enters through ḡ at each arm's state.
   - The note explains the fall from 0.58 to 0.41 by "curvature scale s(t) growing saturates more modes". But
     ε λ_max falls from step 500 to step 4500 (candidate 1.12 → 0.43, ℓ=1 1.12 → 0.90 of z_c), so W ε λ falls and
     fewer modes saturate. If saturation is the cause, the driver is ℓ=1's relative ε λ_max rising (ratio ℓ=1 /
     candidate 1.00, 1.42, 2.09 at steps 500, 2000, 4500), not s(t).
3. **The consumed-progress formula of (Cons), Proposition 6 and Π_W is off by factors of 2.** Gradient flow on
   ½h x² with initial gradient √s gives a decrease of (s/(2h))(1 − e^{−2Ehp}), not (s/h)(1 − e^{−Ehp}). The note's
   form has the right slope as E → 0, but it saturates at twice the available loss and at half the rate
   (`audit_checks.log` B: at E = 3, flow 0.175, note 0.333). The corrected optimum is p_j = W₀(2β_j)/(2E h_j), which
   SLSQP confirms to 4e-6. It equals the note's form at horizon 2E (μ absorbs the constant). In Π_W the mode signal
   must be (v_iᵀP^{1/2}ḡ)² over 2λ_i, because "h_i" of a whole-network mode is undefined. `check.py` validates the
   Lambert form against the same wrong objective, so its 1e-13 agreement does not test the physics.

## Verdict per proposition

Column meanings: **verdict** is correct, wrong (corrected line given) or conditional (the unstated assumption
named); **check** is how this audit tested it.

| prop | verdict | check | note |
|---|---|---|---|
| §3 objective, (1), floor | correct under (SDE), with momentum's unit zero-frequency gain | hand | (1−ελ)² ≈ e^{−2ελ} needs ελ ≪ 1, which fails for the top modes (stated in the note) |
| 1 | conditional: (E) must also diagonalize the noise covariance C for "holds without (A6)" | hand + `check.py` suite C | Moré–Sorensen applies (one constraint); θ unique; ε₀ formula correct |
| Φ itself | inconsistent convention (see C1) | hand | the injection uses c (floor accounting), (N) uses ν (literal step) |
| 2 | correct under (GN), (A6), (E), gains restricted to diagonal in u | hand + `check.py` | needs zero within-factor off-diagonals of H for ω_j to be the cross-factor term only |
| 3 | formula correct; the global scalar is wrong (C2) | `audit_checks` A4 | tr(HPHP)/tr(HP) is the mean of ω̃ = hp + ω, not of ω: 16.0 against 8.2 on the synthetic |
| 3b | correct under (A6), as a KKT system restricted to diagonal gains; incomplete without (A6) (C3) | `audit_checks` A, A2, A3 | MC E[ΔᵀHΔ] matches ε²c pᵀ(H∘H)p to −0.06% (4 SE); per-pair μ is common across active rows to 1e-5 |
| 4 | small-ε and ε₀ regimes correct; large-ε regime wrong with cross-terms (C4) | hand | — |
| 5, (4) | correct | hand (KKT of (a,b)) + `check.py` | (4) reduces to ℓ = K p_U/p_B, consistent with (3) |
| 5, (4') | correct under one K, one ℓ_B, flat ω per set and n = 1; "θ_T → 0 at high lr" wrong (C5) | hand | — |
| 6 | wrong by factors of 2 (top problem 3) | `audit_checks` B | regime structure (identity → inverse curvature) survives |
| 7, (6) | correct | hand + `audit_checks` C + `check.py` | ψ_max = 0.844 at z = 0.47; √π/8 limit exact |
| 7, (7) | correct under (Pers), (SDE), one factor, (E) | hand | the bound extends to the whole network (see "added step") |
| 8 | correct to first order in ελ; one bullet misworded (C6) | hand + `audit_checks` G | peak of ε_t D(t) matches to 7 digits |
| 9 | correct for a simple top eigenvalue | `audit_checks` E (FD, 3e-8) | the constraint premise is contradicted by the edge series (top problem 1) |
| 10, (8) | correct for EMA-Nesterov at β = 0.9, z_c = 13.5714, the recursion of §4 | `audit_checks` F (own Lyapunov) + `near_edge.py` | table column labels are rounded (C7) |

## Corrected lines

- **C1 (Φ convention).** ($\Phi$) is introduced as "the injection of one step", but a momentum step injects
  ½ε²ν c tr(HPHP). The note's ½ε²c tr(…) is the step's contribution to the stationary floor. Two results depend
  on this choice.
  - Prop 8's "the myopic objective prices noise twice as high" holds only with c. With the literal ν c the myopic
    price is 2ν ≈ 0.14 of the floor price.
  - §4's x* = progress/(2·injection) ≈ 0.1 uses the measured, ν-type injection inside a c-type Φ. In Φ's own
    convention x* ≈ 0.1·ν. "Far above ε₀" holds either way.
  - Corrected line: "($\Phi$) keeps the progress of one step and that step's injection into the stationary floor,
    ½ε²c tr(H_out K_P H_out K_P), which is 1/ν times the second-order cost of the momentum step itself."
- **C2 (Prop 3 scalar).** Replace with
  "$\omega\approx\bigl(\operatorname{tr}(HPHP)-\sum_jh_j^2p_j^2\bigr)/\operatorname{tr}(HP)$; $\operatorname{tr}(HPHP)/\operatorname{tr}(HP)=\sum\lambda_i^2/\sum\lambda_i$ is the mean of $\tilde\omega_j=h_jp_j+\omega_j$."
- **C3 (Prop 3b without (A6)).** The injection is ε² pᵀ(H∘C)p with C = Cov ζ: Monte Carlo 176.46 ± 0.30 against
  176.87 for H∘C and 158.74 for c(H∘H) (`audit_checks` A2). The general system is
  [ε²(H∘C) + 2 diag(μ_{l(j)} ν C_jj n_j)] p = ε s. The note's split-half estimator returns ((H∘C)p)_j / C_jj
  (max relative error 0.003, against 0.77 for ((H∘H)p)_j / h_j). It therefore measures the correct row even where
  (A6) fails, as on v_proj (item 14), but only if the system is written with H∘C. Corrected line: "The coherent
  cost is pᵀ(H∘C)p = E‖JPζ‖²_{H_out}; under (A6) it equals c pᵀ(H∘H)p."
- **C4 (Prop 4, large ε).** With cross-layer terms, (SNR_j − εω_j)_+ → 0 for every j once ε > max_j SNR_j/ω_j.
  Formula (3) then returns p = 0, which violates (N). The optimum becomes the minimum of the copositive form
  pᵀ(H∘H)p on the product of per-pair ellipsoids with p ≥ 0. That is not θ_l → −min h_j/n_j. Moré–Sorensen covers
  one ellipsoid only, so with several pairs and θ < 0 global optimality is not certified. `check.py` shows this
  as the 1.6e-4 shortfall in suite A.
- **C5 (Prop 5 bullet).** Replace "At high learning rate, θ_T → 0" with "At ε = ε₀, θ_T = 0 and ℓ* = ℓ_B × the SNR
  ratio. Above ε₀, θ_T < 0 and ℓ* < ℓ_B × ratio."
- **C6 (Prop 8 last bullet).** The floor is ½εcp_j, so κ_j < 0 needs V_j > ε_tcp_j, that is twice the floor. "Lags
  above the floor" is not enough.
- **C7 (Prop 10 table).** The columns are z = 0.1, 5, 10.7, 11.67, 13, that is z/z_c = 0.0074, 0.37, 0.79, 0.86,
  0.958. At exactly 0.01 and 0.96, f = 0.916 and 5.36.
- **C8 (Cons, Prop 6, Π_W).** Replace the formulas with
  progress_j = (s_j/(2h_j))(1 − e^{−2E h_j p_j}) and p_j = W₀(2β_j)/(2E h_j), keeping the same β_j.
  The saturated limit is p_j ≈ ln(2β_j)/(2E h_j). The mode sum is
  Π_W = Σ_i ((v_iᵀP^{1/2}ḡ)²/(2λ_i))(1 − e^{−2Wελ_i}).
  The crossover sits at λE ≈ ½, not 1.
- **C9 (§8).** Replace "Progress linear in the gain (Pers) cannot produce the realized sign" with "Pers evaluated at a
  common state cannot. The one-step ḡᵀPḡ at the ℓ=1 arm's own state is not measured, and the 40-step signal
  curvature is zero within its spread (item 9)."
- **C10 (§8, s(t)).** Replace "consistent with the curvature scale s(t) growing" with "not explained by s(t), since
  ε λ_max falls from step 500 to 4500 in both arms. ℓ=1's ε λ_max relative to the candidate's rises 1.00 → 2.09."
- **C11 (summary and §9b).** Replace "in the hold" with "at step 510 of a linear decay from step 0 (η ≈ 0.94)". Then
  update the ratios to the series 1.12 / 1.12 (500), 0.88 / 1.25 (2000), 0.43 / 0.90 (4500), 0.39 / 0.35 (6000),
  candidate / ℓ=1.

## Added step (supports a conclusion the note asserts without derivation)

Props 7 and 8 treat one factor with own curvature only, but about 90% of the cost is cross-layer (item 10). The
bound still holds for the whole network under (SDE) and (A6).

- The leftover is L = Σ_i (cε₀/4) λ_i φ(ε₀t_dλ_i).
- Its derivative is ∂L/∂p_j = (cε₀/4) Σ_i ψ(z_i) ∂λ_i/∂p_j.
- The weights satisfy ∂λ_i/∂p_j = (HP^{1/2}v_i)_j²/λ_i ≥ 0 and Σ_i ∂λ_i/∂p_j = h_j.
- Hence ∂L/∂p_j ≤ (cε₀/4) h_j max ψ, and the noise price per unit SNR stays ≤ 0.21/T_eff for coherent modes too.
- Numerically the ratio is 0.064 of the bound on a rank-5 coherent synthetic (`audit_checks` H).

## Assumption ledger

Column meanings: **label** is the note's tag or a new one; **status** is derived, measured (with the source),
assumed, or inherited without rationale; **conflict** names any measured fact it contradicts.

| label | status | conflict with data |
|---|---|---|
| (GN) | measured, 1–5% at step 250 (`kp_test`) | none |
| (A6) whole network, C = cH | measured in trace only at step 2000 (§5i, P-weighted c). The block structure (cross-layer noise ∝ cross-layer curvature) is not measured | item 14: on v_proj the noise is not Kronecker and C_d changes between batch sets (cos 0.48–0.73); v_proj carries 29–30% of the cost (item 12). Per-direction v_j = c h_j, (2'), "T⁻¹" and ω_j = c R_jj / v_j are model-internal there. The floor identity tr(HΣ) = (ε/2) tr(PC) and the H∘C form do not need (A6) (`audit_checks` D, A2) |
| (Lin) | measured, step 250 (item 8) | the deterministic-equivalent damping (0.40–0.76 on high-noise column directions, `msign_det_equiv.md`) means the deployed gain is P_eff = Γ(Y)∘Y. The note's optimum is for P_eff, and Y must invert Γ. Not stated |
| (R) | derived | none |
| (E) | assumed | none measured; the note states its failure mode |
| (N) | inherited without rationale for its form | `merged_fro_step` (`lora_playground/optim.py:1561-1570`) normalizes each factor to unit Frobenius before one merged scale with the A–B cross term 2⟨BᵀdB, dA Aᵀ⟩. The A- and B-side noise are correlated (both come from G), so the cross term does not vanish in expectation. (N), one weighted sum over both factors with no cross term and one μ per pair, omits the per-factor normalization and this term |
| Φ convention (c, not νc) | assumed, unstated | see C1 |
| (SDE) | refuted for the top modes (stated) | the edge series (top problem 1) |
| (S) as a constraint | assumed | violated at step 500 (both arms, 1.12) and for ℓ=1 at step 2000 (1.25) with no final-loss penalty |
| (Pers) | assumed | refuted only at a common state (C9) |
| (Cons) | assumed | the 40-step signal curvature is zero (item 9). The (Cons) formula is wrong (C8). Π_W feeds a persistent signal into a consumption model, but (Pers) and (Cons) are exclusive per direction |
| (Shape) | measured 250 → 500 (item 7); the top grows a common +15–17% from 2000 → 4500 (item 16) | none |
| (Flat) | refuted per factor | "refuted even with separate span and bulk values" is unsupported: the pooled sign-flip data contain no within-set variation, and ω_U and ω_B evaluated at the current gains absorb the span × bulk term |
| zero start, continuum, P fixed (Props 7, 10) | assumed | the runs are on a linear decay, not at constant ε (§9b finite-time floor) |
| floor fails ≥ 5× | relayed; the derivation is not in either note | the "therefore most of tr(HP) is unequilibrated" step has a second explanation, the polar normalization near the edge. Momentum's f ≥ 0.47 can explain at most 2.1× |
| per-pair sign-flip coherence = ω | inherited without rationale | per-pair flips keep the partner factor of the same pair in the "own" part, while ω_j counts it as "other" |

## Conclusions checked against the data

- **"Optimal contrast highest in the hold, falls through the decay; driven by stability and saturation, not noise."**
  - **Not noise.** Derived under (SDE) and (Pers) for one factor, and extended above to the coherent whole
    network. This part survives for modes below the edge.
  - **Stability.** Derived only if (S) is a constraint that binds. The data show both arms above the linearized
    edge at step 500, with no final-loss penalty for the arm that stayed above it longer. The stability leg is
    unsupported as stated. It needs either the stochastic or normalized edge, or the attractor model.
  - **Saturation.** Needs a step the note lacks: a time-varying (Cons) optimum with horizon E_t. Prop 6 is a one-shot
    constant-gain window problem. Under (Cons) a consumed direction has s_j → 0 and gets p_j → 0 in every phase, so
    "saturation relaxes as E_t shrinks" needs fresh signal on fast directions, that is a moving valley (§5c of the
    parent), which is not modelled.
  - **Sign of the effect.** The realized-progress penalty of low contrast grows from 0.58 to 0.41 between steps 250
    and 4500, which by itself argues the contrast case did not weaken by mid-decay.
  - **What is consistent.** The loss-gap shape a + bη (item 5: b = +5.66e-3, a = −0.98e-3), which closes as η → 0.
    But an lr-proportional b is also the signature of a floor difference, the noise mechanism the note rules out,
    so the gap shape does not discriminate.
- **Do ℓ=1's edge ratios above 1 at steps 500–2000 change a conclusion?** Yes, three of them.
  - "(S) relaxes first in the decay" holds for the candidate (0.43 by step 4500) but not for ℓ=1 (0.90).
  - "lowering contrast … moves the run toward the edge" is false at step 500 (1.12 for both), true at 2000 and
    4500, and reversed at 6000 (0.35 against 0.39).
  - The 0.79 / "21% slack" figures and "a rule with 1.27× more top-mode gain reaches the edge" are superseded.

## Conclusions that survive

1. Prop 1 (damped-inverse optimum, ε₀, negative damping above ε₀), with C1's convention stated.
2. Prop 2 and Prop 3b as KKT conditions with diagonal gains. The H∘C form generalizes them, and the note's estimator
   already measures H∘C.
3. The coherent cost is one global output-space form, E‖JPζ‖²_{H_out}, which does not split into per-factor scalars.
4. Props 5, 7, 8, 9 and 10 as algebra; the closed forms (4), (6), (7), (8), √π/8 and the ψ peak all check.
5. Under (SDE) and (Pers), the schedule-aware noise price is at most 0.21/T_eff per unit SNR, for the whole coherent
   network too. Noise alone asks for little contrast, and its peak comes late in the decay.
6. The qualitative Lambert structure of Prop 6: identity for slow directions, inverse curvature for relaxed ones.
   The crossover is at λE ≈ ½.
7. Prop 3's damping falls with ε, and the cross-layer price lowers it (`check.py`).

## Script re-runs

The scripts were run from copies in `rerun/` (CPU, `CUDA_VISIBLE_DEVICES=""`): `check.py` took 4 min 9 s and
`near_edge.py` 4 s. Both outputs are byte-identical to the originals: `diff` of `check.log` and of `near_edge.log`
against `results/optimal_metric/` is empty.

- **Myopic regret table, damping table and Prop 6 table.** Every cell in §11 matches `check.log` after rounding.
- **(4') "within 18% at 0.1ε₀".** The worst case is factor 2, 20.4 against 17.22, which is 18.5%.
- **Prop 10 table.** It matches `near_edge.log`, but see C7 for the column labels.
- **Limit of `check.py`.** It tests each closed form against a numerical optimum of the same model objective.
  It cannot catch modelling errors such as C1, C3 or C8, or conflicts with data.
- **Prop 3b Monte Carlo** (`audit_checks` A: 3 factors × 4 directions, 6 shared output dimensions, 51%
  cross-factor). E[ΔᵀHΔ] = 158.64 ± 0.28 against ε²c pᵀ(H∘H)p = 158.74. E‖JPζ‖²_{H_out}/c = 669.95 against
  pᵀ(H∘H)p = 670.35.
