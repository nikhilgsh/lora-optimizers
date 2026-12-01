# Audit of `docs/notes/theta_derivation.md`

**Verdict: fail.** Do not train on rule (9) yet. The algebra of Lemma 1 and Propositions 2–5 is correct. The rule's
recommendation at the measured coupling is θ = 0, and it rests on two links that do not hold:
- L2 is contradicted by data already on disk.
- L9 is inconsistent with the Fisher identity that L1 itself uses.

With either link repaired, the threshold χ* disappears and the model gets the sign of the measured floor ablation
right. Three propagation formulas are also wrong: (P3), (P2) for L4, and (P5).

Scripts: `results/theta_derivation_audit/{floor_delta,pi_floor,l9_toy,ek}.py`. They use the `ffcv-pl` env, run on CPU and import
`results/theta_derivation/fam.py`. Unless stated otherwise, every number below uses the note's inputs: cand s4500
spectra (`results/nonmyopic/rot_cache.npz`), $N_{\rm tok}=23{,}456$, $T_{\rm run}=9000$ and
$\bar\sigma=4\times10^{-4}$ ($Z=5.4$, $z_h=2.93$).

## 1. Contradiction (top priority): the model says θ = 0; the data say damping helps

**Measured** (`docs/plans/polon_lever_ablations.md`): with polon's floor removed (δ = 1e-4 → 1e-8), the eval loss at
step 9000 is worse by 1.03e-3. That is about 8× the same-seed spread of 1.2e-4. With ℓ=1's damping removed, it is worse
by 6.8e-4.

### 1a. The model's predicted change for δ = 1e-4 → 1e-8

The damping is θ = δ·max_j T_jj. ΔL is the model's final loss (3) at δ = 1e-8 minus the loss at δ = 1e-4, summed over
224 sides, with its absolute prefactor $c_T\bar\sigma/(2\chi)$. "Worse" is the share of sides where ΔL > 0, the
measured sign. π is the persistent signal fraction of (P7); π = 0 is the note's model.

| π | χ | ΔL (model) | share worse | measured sign? |
|---|---|---|---|---|
| 0 | 1 | +8.5e-2 | 0.95 | yes, 80× too large |
| 0 | 4.4 | +2.8e-2 | 0.65 | yes, 27× too large |
| 0 | χ* per side | −3.4e-3 | 0.00 | **no** |
| 0 | 56 | −2.1e-3 | 0.02 | **no** |
| 0.1 | 56 | +1.3e-2 | 1.00 | yes, 13× too large |
| 0.3 | 56 | +4.3e-2 | 1.00 | yes |
| 1 | 56 | +1.5e-1 | 1.00 | yes |

**Under the note's own model, the measured sign appears only at χ ≲ 4, which the gate's χ ≈ 56 excludes. The
noise-only χ_n of 59–73 (`results/theta_coupling/`, provisional) excludes it too. Any persistent signal fraction
π ≥ 0.1 restores the sign at χ = 56.**

Caveats:
- These are cand spectra, not polon's; polon's spectra are not cached.
- The absolute size overshoots by 13–140× in every row, so the model's absolute loss scale $c_T\bar\sigma/2\cdot\sum g$
  is unvalidated as well (it implicates L2/L8; see 1b).
- Per the user's ruling, this is a diagnostic, not a gate.

### 1b. Which links must be wrong, ranked by how cheaply data on disk can test them

1. **L2, the signal model. Contradicted. Test cost: none, it is already measured.**
   - `results/link_L2/` (provisional) measures the band signal fraction at τ ∈ [θ₀/3, 3θ₀]. It falls 6.3× from s2000
     to s8500 and fits a·η + b. (Init) allows at most a 0.55× decay at the boundary.
   - A signal that scales with η is not an initial displacement being consumed.
   - Its consequence for the threshold is exact. At Z = 5.4, $\max_z z\psi(z)/Z=0.079$ (at z = 1.2). Under (P7),
     g′ < 0 for every z once π ≳ 0.05: g′ has no root $z_h$, χ* = ∞, and θ = 0 is never a stationary point.
   - The threshold is therefore a property of (Init), not of the damped-inverse family.
   - What remains: derive π (or replace g with the a·η + b signal law) from the link_L2 measurement, without fitting
     it to the ablation. Then re-solve (S).
2. **L9, the drain pattern. Internally inconsistent at χ ≫ 1. Test cost: a CPU toy (done), then
   `results/theta_coupling/`.**
   - L1 takes the per-side Fisher identity. Applied to the whole network, $C=H/N$, it gives an exact noise loss of
     $(1/2N)\sum_\mu\mu^2c_1\varphi(2\mu S)$, where μ are the eigenvalues of $M=Y^{1/2}HY^{1/2}$.
   - In the drained regime this is nearly independent of the cross-side coupling: with constant step size the
     stationary covariance is $\Sigma=\varepsilon Y/(2N)$ exactly, and the loss sees only the own blocks.
   - L9 instead puts χ in the drain, which gives a loss of order $\chi^{-1/2}$ there. For χ ≠ 1, a side direction
     $e_j$ is not an eigenvector of M, so its displacement drains at a mixture of rates, not at one rate $\chi\kappa$.
   - Toy (`l9_toy.py`: 24 sides, block-diagonal undamped inverse, $C=H/N$). The table gives Lemma 1's noise loss over
     the exact loss.

     | marginal χ (median) | z_own | Lemma 1 with L9 / exact | Lemma 1 with χ = 1 / exact |
     |---|---|---|---|
     | 2.3 | 2–200 | 0.95–0.72 | 1.16–1.09 |
     | 6.6 | 2–200 | 0.73–0.50 | 1.33–1.23 |

     The error of L9 grows with χ. In the drained regime χ = 1 is closer than L9. At the gate's χ = 56, L9 is far off.
   - Consequence: the "χ multiplies the relaxation number" mechanism behind χ* is not supported. Under the Fisher
     identity, the drained-regime coupling acts closer to χ = 1, which is the row of 1a with the measured sign.
3. **L4, the polar damping Γ_j. Test cost: CPU, using the per-direction Γ from `msign_det_equiv.md` / `results/link_L4/`
   if they are saved per direction.**
   - Γ = 0.40–0.76 and is lower on noisy (tail) directions. It already damps the tail as a θ > 0 would. So the deployed
     "δ = 1e-8" is not the undamped inverse the model scores, and the model's ΔL for the floor ablation is mis-assigned.
   - Note also that the note's formula for inserting Γ is wrong (finding 2.2 below). Fix that before this test.
4. **Threshold as an artifact of g.** This is item 1 under another name: g′'s single root at $z_h$ exists only
   under (Init) with π < 0.05. No separate test is needed.
5. **χ_noise ≪ χ_full. Ruled out.** `results/theta_coupling/` shows that the gate's Δ is a noise step (cos 0.999),
   with a cross-side share of ξᵀGξ ≈ 0.89 and χ_n of 59–73. Note that items 2 and 5 are different claims. The marginal
   noise χ can be 56 while the drained price is near 1.

## 2. Findings ranked by weight

1. **Two load-bearing links fail (Section 1).** The headline result (θ = 0 on 94% of sides at χ = 56) is an output of
   L2 and L9 together. L2 is contradicted by measurement, and L9 contradicts L1's own Fisher identity. The note's
   ledger lists L9 as "pending" and L2 as "unmeasured"; both should read "contradicted".
2. **(S) and (P2) are wrong for Γ_j (L4) and for the closed-loop factor (L5).**
   - For χ_j, the loss carries $1/\chi_{n,j}$, so the multiplier cancels as the note says.
   - For a deployed gain $\Gamma_jy_j$, the loss in terms of z carries no 1/Γ_j, and (N) is computed on the deployed
     step. The correct condition is
     $\sum_j\Gamma_jw_j(w_j-\bar w_\Gamma)g'(\Gamma_j\zeta_\Gamma w_j)=0$, with
     $\bar w_\Gamma=\sum\Gamma^2w^2(1-w)/\sum\Gamma^2w(1-w)$ and
     $\zeta_\Gamma=K/(\sum\Gamma^2\tau/(\tau+\theta)^2)^{1/2}$.
   - Remark 6 and the L4 row of (P2) must change accordingly.
   - The closed-loop factor of L5 multiplies the noise variance, not z. It enters as a factor on the noise term of g,
     not as $m_j$.
3. **(P3) has the wrong sign and size.**
   - The identity $\theta(\lambda\tau,K)=\lambda\theta(\tau,K\sqrt\lambda)$ is right, but it compares dampings in
     different units. The metric deployed from $\hat T=\lambda T$ is $(\lambda T+\hat\theta)^{-1}$, whose effective
     damping on T is $\hat\theta/\lambda=\theta(\tau,K\sqrt\lambda)$.
   - So $\delta\ln\theta_{\rm eff}=(e_K/2)\,\delta\ln\lambda\approx-0.72\,\delta\ln\lambda$. Measured:
     −0.72 [−0.89, −0.64] over 70 sides (`ek.py`). The note's value is +0.2.
   - This affects the L11 and L13 rows, which stay small at the 1% level, and every band-resolved mismatch between
     $\hat T$ and T.
4. **Hidden assumptions missing from the ledger.**
   - **(Sep) Side separability.** Each side's θ is chosen by minimizing that side's own loss. With χ ≫ 1 the loss has
     cross-side terms that depend on several sides' θ jointly, so per-side minimization is not the joint minimum.
   - **(χ-fixed) χ is independent of θ.** χ was measured at polon's metric (δ = 1e-4, `theta0_gate` log line 1), but
     it is a property of Y: $E[\xi^\top YHY\xi]$. The rule holds it fixed while varying θ over decades.
   - **(Tail) The tail of the spectrum.** ζ(θ) and χ* depend on
     $\sum\tau/(\tau+\theta)^2$ and on $\sum1/\tau$. Those sums are set by the band near θ (index about 300–1000) and,
     for χ*, by the bottom of the spectrum: the bottom 10% of eigenvalues carries about half of $\sum1/\tau$
     (NM §6, Table 5 text).
     - L11 measures only the trace and the top-16 sum of $\hat T$, so it does not test this link.
     - The rule specifies τ from $\hat T$ (sketch plus diagonal bulk), but every evaluation uses the offline full
       spectrum.
     - The deployed lower limit is the floor δ·max T_jj, not θ = 0.
   - **(State) Spectra from the wrong optimizer.** All evaluations use cand and ℓ=1 spectra. The rule is for polon,
     whose spectra are not cached.
   - **(Signal pattern) χ_s held over the drain.** Lemma 1 applies the L9 premise to the coherent displacement too, but
     the ledger's L9 row covers only the noise.
5. **L3, fixed shape, is not natural as deployed.**
   - The model's own time-varying optimum gains 4–12%, which is larger than the effects the rule is meant to resolve.
     The floor ablation's model effect at χ = 1 is 7.5% of model loss.
   - The implementation re-solves θ at each refresh with the whole-run S. That is neither the fixed-shape optimum nor
     (8).
   - (8) can be scored on CPU beside the best θ(t) now. It does not need the conv rerun to start.
6. **e_K.** Recomputed: −1.44 [−1.78, −1.28] locally (χ 1 → 1.05) and −1.54 [−2.22, −1.38] as the secant from 1 to
   4.4, both over sides positive at both ends. The note's −1.6 comes from a median ratio of 0.089 that includes sides
   driven to θ = 0, which biases it steeper. (P1), (P2) and (P5) should use the local value: the L1 range becomes
   θ ×1.07–1.41, and the token-count row ×1.33.
7. **(P5) is incomplete.** $n=(1-s)\tau$ also scales the noise term of g, which is a shift Z → Z/(1−s). So
   $\delta\ln\theta=(e_K/2+e_Z)s\approx-2\%$, not −4%. Under the Fisher identity κ follows n rather than τ, which is a
   further shift of the same order. The effect is small.
8. **Wording in Proposition 5's large-X limit.** At p = 1, ϱ ∝ (1−w)/w, not uniform. The uniform measure is ϱ·w/(1−w).
   (7) and its root 1.594 are correct; I re-derived both.

## 3. Verified as stated

- Objective (3).
- Lemma 1, given L9.
- Proposition 2, line by line.
- Proposition 3: the derivation of $d\ln\zeta/d\theta$ and $\bar w$, and the χ_j version of the multiplier.
- The existence test $g'(\zeta_0)$ with its Cauchy–Schwarz bracket.
- Corollary 4.
- The second line of (4) and (5).
- (7) and 1.594.
- (P1), (P2) for χ_j, (P4), and $e_Z$ = 0.30–0.41.
- Recomputed from the scripts:
  - χ* = 10.76 [2.17, 37.2], with 94% of sides below 56;
  - $\theta_{\rm fam}/\theta_{\rm bnd}$ = 0.84 [1.9];
  - $\theta_{\rm fam}/\theta_0$ = 0.63 [4.5];
  - $\zeta_\star$ = 1.82, and 64 floor increments.
- Not recomputed: Table 0 ($e_\rho$), Table 1 and the toy of §5.1.

## 4. Required changes before any training run

1. Mark L2 as contradicted, citing `results/link_L2/`. Replace (Init) with a signal law derived from that measurement
   (a·η + b in the band), with no constant fitted to run outcomes. Re-solve (S), then re-state the threshold. It
   vanishes for π ≳ 0.05.
2. Mark L9 as inconsistent with the whole-network Fisher identity. Either derive the noise term from the eigenvalues
   of $M=Y^{1/2}HY^{1/2}$, or measure the drained price on `theta_coupling`: the price of the accumulated displacement
   after its drain, not of one step. Add (Sep) and (χ-fixed) to the ledger.
3. Fix (S) and (P2) for Γ_j, and the L5 entry (finding 2.2), then propagate the measured per-direction Γ.
4. Fix (P3) to $e_K/2$, and re-scope L11 to the band near θ and to $\sum1/\tau$ on $\hat T$, plus the floor.
5. Re-run Section 5 on polon's spectra, or state the cand-to-polon transfer as a link.
6. Replace "θ = 0 above χ*" and the "opposite recommendations" bullet of §4 with the Section 1 result: under the
   model as written, the measured sign of the floor ablation requires χ ≲ 4 or π ≳ 0.05.
