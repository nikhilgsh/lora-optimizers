# Audit of docs/notes/y_theta_derivation.md (read-only, CPU)

**Overall: not an acceptable derivation of Y_θ.** The model behind §2 is the "price 56, drain 1, saturating head" variant, which `theta_derivation.md` §2.9 Table 5 already rejects. That variant fails the floor-ablation sign check and puts the θ minimum at the undamped edge on 99–100% of sides. At the measured operating point, the note's own premises give λ < 0 on 27 of 28 sides, so damping is the wrong sign. **Most important gap:** the per-direction model mixes curvatures. The reservoir and the noise price use mκ, but the drain uses κ. That mix breaks the first-order identity, and the note's own source notes rule it out.

## 1. Algebra (re-derived)
- The noise term holds. I re-derived it from an OU process on the linear decay: Var = η0²q²nTφ(z)/3, and ½mκ·Var = m c_T z²φ/(6T) = a z²φ. φ(0)=1 is correct. R = SNR c_T/(2m) is correct given its definition. (2), the small-z solution z = Rτ/(2(aτ+λ)), and θ = θ'/m = 6Tλ/(c_T m) all check. Units: λ is loss×τ and θ is τ. Both are consistent.
- **The signal term is wrong at first order.** For a small step, the loss falls by ḡ·Δ = ḡ²qS, whatever the curvature. The note has Rz = [ḡ²/(2mκ)]·2κqS = ḡ²qS/m, which is m (16–256) times too small. Two consistent fixes exist:
  - Drain at mκ: §2.9 row 3 shows this gives z 104× the measured value.
  - Reservoir at κ: this holds 2.8 nats against the run's 0.32-nat drop.
  No per-direction quadratic passes both checks. With a consistent signal term, (3) becomes y ∝ SNR/(mτ+θ'), not (SNR/m)/(mτ+θ'). (4) survives only when m is constant.
- **The λ<0 paragraph is wrong.** With R_j=0, the cost per unit norm is a_jτ_j ∝ m_jτ_j. The optimum is a corner: all excess norm goes to the smallest m·τ. That is the hard case of `optimal_metric.md` §4, Y ∝ (T−|θ|I)⁻¹. The note's "z>0 only where a(z²φ)'/z = 2|λ|/τ" describes a measure-zero set, not the solution.
- **"Bulk not fixed" is wrong.** Under λ ≥ 0, (2) with R=0 fixes y_bulk = 0. Under λ < 0 it fixes the corner. Neither gives 1/θ. In the band, Y_θ's gain is not ≈1/θ either: at τ = 9θ it is 1/(10θ).

## 2. Ledger labels (sources opened)
- **(E), "θ ×1.03"**: not checked by me.
- **κ = τ/c_T, 1.05–1.27**: correct (theta_derivation L1).
- **Own-side drain, "measured (repair_z)"**: mislabelled. The note's model uses own-side drain with a whole-network price, and §2.9 Table 5 row 4 rejects that model. repair_z's z_exact uses the own-side GN block H_kk, so it checks own GN against own Fisher, not own-side against whole-network drain. The "contradicted, ~10× faster" half matches side_traj_bins and the handoff.
- **m side medians 16–255**: correct (summary.log: 16.2–255.6).
- **"m IQR within ±30%"**: wrong; it is 0.70–1.40× of the median (36A 0.84–1.40).
- **"Head vs band medians up to 2×"**: wrong; it is 0.47–2.69× (78B 2.69, 39A 2.42, 37B 0.47).
- **"Signal persistent and saturating"**: self-contradictory. Persistent is Pers, which is linear and never consumed. Saturating is R(1−e⁻ᶻ), which is Init. theta_derivation §2.2–2.3 treats these as exclusive, and Pers at fixed norm gives θ = ∞ on 112/112 sides.
- **"Head z not measured"**: wrong. repair_check.txt gives z_rep 0.80 [0.50, 1.8] for τ/θ₀ in (9,30) and 0.85 [0.53, 1.9] for (30,∞). At z = 0.8, e⁻ᶻ = 0.45 and (z²φ)'/2z = 0.50, so the small-z premise fails by about 2×.
- **"Band and bulk signal = floor, τ<9θ₀"**: overreach. The handoff and nqm_read support [θ₀/9, 9θ₀), where floor/measured at m = 56 is 0.52–1.63. For the 24,832 directions with u < 0.11, the measured SNR is ≈1.9–2.1e-3. It is flat across states (ratios 0.94, 0.99, 0.96), and the floor explains only 0.08–0.25 of it. So R ≠ 0 there.
- **b_head ≈ 1e-2 "pooled"**: per-side cross-fit b ranges 6.3e-3 to 6.15e-2 (10×). nqm_read's head-band fit gives b = 2.47e-2.
- **Linear step, signal share 5%, fixed shape (L3)**: correct as cited.
- **"Per-side (Sep) noise used in a_j: contradicted"**: misattributed. a_j uses the whole-network marginal m, not Sep. The failure that actually applies is Table 5 row 4/5: price/drain splits overstate noise loss at 0.5–2 nats against the 0.32-nat drop.
- **Premises the ledger omits:**
  - (i) m_j is exogenous. head_xf.py measures m on polon's step Δ_k, so it depends on every side's metric.
  - (ii) The first-order identity, ḡ·Δ, is violated (see §1).
  - (iii) One λ is shared by the A and B sides of a pair ((N) in optimal_metric §1 sums over both factors).
  - (iv) The §2.9 Table 5 failure.
  - (v) Constant statistics over the run (L13).

## 3. Consistency check: does λ ≥ 0 hold?
Small-z optimum at λ = 0: z* = R/(2a) = 3T·SNR/(2m²). I computed it per side from summary.log (T = 9000, b_xf, m_head median).
- Median z* = 0.042 (range 0.0025–1.42).
- 27/28 sides have z* < 0.8, the measured head z.
So the realized lr already pushes more norm onto the head than this model's optimum wants, and λ < 0. Under λ < 0 the model prescribes more contrast, consistent with Table 5's undamped-edge minimum.

Caveat: z_rep comes from link_L4/repair_z (cand s4500 per §2.9) and head_xf from polon s4500, so this compares two states. The gap is ~20× in median.

The per-direction split itself is the piece §2.9 says "cannot represent both" injection and drain, and the handoff's "what remains" #2 says the same. The note adopts it without addressing that.

## 4. Does Y_θ = (T̂+θI)⁻¹ follow?
- **No.** At best, (4) gives (T+θI)⁻¹ on the head, in T's exact eigenbasis, and only under four conditions:
  - constant m and SNR;
  - small z;
  - λ > 0;
  - the m-scaling error made harmless by constant m.
- The deployed T̂ = D^½ND^½ adds two unmeasured steps. The note concedes the first: whether the head bases match (D flat on the head support). The second: the bulk gain becomes (ℓD_i + θ)⁻¹, not θ⁻¹.
- **The "flat lever, set θ to θ₀" step is unsupported:**
  - (a) The handoff ("Out of scope") says δ is not θ, and the δ and polon-plus-damping sweeps "are not θ evidence". The note cites both.
  - (b) The handoff puts θ₀ "≈80–90× polon's floor, just past the largest damping tested". The prescribed value is outside the measured flat range.
  - (c) "Within 1× commit spread" at one seed means unresolved, not flat.
  - (d) θ₀ of (15) comes from a different model: consumed signal, own-side z₀ = 1 matching, a 1/j spectrum. It is not this derivation's θ, which is negative here.

## 5. Verdict per section
- **§1 Setup**: holds with caveats. n_j is used for both noise and norm weight, which clashes with optimal_metric's n_j. The bulk/band boundary is wrong.
- **§2 Objective**: broken. The signal term is off by m at first order. "Persistent and saturating" is contradictory. It is the Table 5 variant that fails check 5. Fix: a whole-network tr f(M) noise term (theta_derivation Proposition 1) with a signal term linear to first order in ḡ·Δ.
- **§2 Constraint (1)**: holds with caveats. There is a rank-r cross term, the BᵀB weighting depends on the r-content of ΔA u_j, and λ is shared across A and B.
- **§3 Stationarity, (2)–(4)**: algebra holds given §2. The λ<0 paragraph is broken (the answer is the hard-case corner). The measured regime is λ<0, so (4) with θ>0 does not apply.
- **§4 Application**: broken. Head z is measured and not small, the bulk has unexplained persistent SNR, the flat-bulk evidence is excluded by the handoff, and θ₀ lies outside the tested range.
- **§5 Ledger**: several labels are wrong or misattributed, and five premises are missing (see §2 above).
- **§6 Open items**: item 2 is already answerable (head z ≈ 0.8). The decisive missing item is the sign of λ.

Checks: summary.log, nqm_read.log, repair_check.txt, side_traj.log, endpoint_scaling.log, theta_derivation §0–2.3 and §2.9, optimal_metric §1 and §4, nonmyopic (15), theta_handoff, merged_fro_step docstring. z* and the bend factors come from an inline python pass over summary.log.
