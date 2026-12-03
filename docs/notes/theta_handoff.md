# Damping θ for polon's d-side metric: state at handoff

No θ is derived yet. The model that would set Y = (T̂ + θI)⁻¹ now has every input measured out of sample; it agrees
with the δ ablation mid-run but not at the end of the run.

## What holds (each against data)

| link | result | where |
|---|---|---|
| own-side Fisher scale | τ/κ = 1.05–1.27× Fisher near θ₀ (central-difference GN verified unbiased vs exact) | `results/theta0_gate/`, `results/link_L6/gate_check.log` |
| one basis | GN own block diagonal in T's eigenbasis; θ moves ×1.03 | `results/link_L6/`, `results/t_vs_gn/tables.md` |
| linear step | polar gain / linear gain 0.89–0.96, flat in τ; momentum condition holds with 700–2500× margin | `results/link_L4/` |
| relaxation z | own-side drain × ω_s ≈ 0.79 reproduces measured z within 2× in every band | `results/repair_z/` |
| noise injection | coherent linear law ½(ν/b)·tr(H·Cov) with CROSS-FIT inputs: 1.24–1.45× measured T3/40 at steps 250/4500/7500, both arms; independent-sides law 13–17× low | `results/pinched_total/table.log` |
| band signal | in τ/θ₀ ∈ [1/9, 9) the measured "signal" is the NQM noise floor's lagged restoring gradient at whole-network curvature | `results/theta_pers_attrib/nqm_read.log` |
| head signal | persistent, saturating; cross-fit m_head ≈ 55 (× own-side), b_head 1.0–1.6e-2 (v_proj 5e-2) | `results/head_xf/`, `results/link_L2/zbins_*.log` |
| no momentum edge | out-of-sample z of the "top modes" is 1500–15000× below in-sample | `results/repair_noise/`, `results/m_spectrum/` |

## Retracted: in-sample selection

Ritz vectors came from a GN on contexts 0..31 while noise and curvature along them were measured on contexts including
them. Top-mode noise was inflated 500–47,000× and top-mode z ~3000×. Contaminated: `docs/notes/gap_model.md` Tables A0
(model column), A1, A2, A3 (top bands), L1, the edge clip ρ and every "top modes near or above z_c" claim; scripts in
`results/gap_model/modenoise/`, `results/flipflop/modes_wrap.py`, `results/eos_probe/`, `results/gap_model/eos_h/`.
Clean: realized steps, T3/40, traces, random-direction checks. Library guard: `precond_sharpness.measure` hands the
noise estimator contexts disjoint from the GN contexts (commit fc8f3325).

## Open question

Whole-network noise loss L_noise = (c₁/2N)·tr f(M), f(μ) = μ²φ(2μS), cross-fit SLQ at polon s4500 (k = 64 contexts,
5 paired seeds; `results/m_spectrum/README.md`). Columns: noise loss in nats; paired difference from polon.

| metric | L_noise | ΔL vs polon |
|---|---|---|
| polon (δ = 1e-4) | 6.29e-2 | — |
| δ = 1e-8 | 5.66e-2 | −6.3e-3 ± 1.6e-4 |
| d-side identity | 1.55e-1 | +9.2e-2 ± 1.0e-3 |

With the measured head signal (+1.4e-3) the model's total for removing δ is ≈ −4.9e-3 (helps); rescaling S and ν to
the ablation's lr 0.12 / Nesterov keeps the sign (noise term −2.6e-3). The measured ablation (`results/delta_checks/`):
removing δ helps by 1–2.8e-3 from step 250 to ~5750, then hurts from ~6000 and ends +1.03e-3. The step-4500 model
matches the mid-run data; the final-loss sign is set in the low-lr tail, which the model does not capture.

Candidate explanations for the late-tail sign flip, each with its test:
1. **The optimal damping rises as the lr decays.** The re-optimized remaining-horizon damping grows roughly as
   θ(t) ∝ 1/ε(t) (`docs/notes/nonmyopic_timevarying.md`). Little damping pays mid-run and more pays in the tail; a fixed
   δ cannot track this, and a model evaluated at step 4500 sees only the mid-run side. Test: split the model's ΔL by
   time window, giving the contribution of steps < 6000 vs ≥ 6000, and check that the tail term changes sign.
2. **Undrained tail noise.** With δ = 1e-8, low-τ directions get large gains; their noise relaxes slowly (z ≲ 1), so
   whatever is injected late is still in the iterate at step 9000. Test: the final-loss share from noise injected
   after step 6000, per metric.
3. **Statistics drift late in the run.** The A-side tr T rises ×2.6 over the run, so q shrinks relative to max q on
   some directions, and δ = 1e-8 then hands them very large gains. A step-4500 spectrum misses this. Test: the model
   on a step ≥ 7000 state.
A same-seed rerun at HEAD (`results/polon_seed1/{ref,d8}.out`; runtime code differs from the original only behind
off-by-default damped flags) reproduces the mid-run effect (removing δ helps by 1–2e-3 at steps 1000–5750) but not the
late flip: its final gap is +1.1e-4 against +1.03e-3, and the two polon runs differ by 6–8e-4 from step 6000 on. So the
same-seed spread of this recipe late in the run is ~7e-4, the size of the late δ effect, and the late flip is not
established. At the ablation's lr the model predicts −0.9e-3 at step 9000, within about 1.5 same-seed spreads of both
measured pairs, and −0.7 to −1.0e-3 mid-run against a measured −1 to −2.8e-3.

Earlier reading, superseded by the rerun: the measured gap is a smooth trajectory (−2.8e-3 at step 3500 to +1.03e-3 at 9000), and
the ℓ=1 arm shows the same pattern independently (δ = 1e-4 costs mid-run and pays in the tail).

Status of 1–2: NOT supported. With the step-4500 spectrum held fixed, the model's gap L_d8(t) − L_polon(t) stays
negative at every eval step from 250 to 9000 (lr 0.12/Nesterov: −0.9e-3 at 9000; as run: −4.9e-3); noise injected
after step 6000 has the same sign and is 6–7% of the final ΔL; the model reproduces at most a tenth of the measured
+3.8e-3 swing between steps 3500 and 9000 (`results/delta_traj/traj.log`). A rerun of the seed-0 pair with checkpoints
kept at 2000/4500/7000/8500 gives the matched decay-tail states that test 3.

Next measurements, cheapest first:
1. The model on a decay-tail state (step ≥ 7000); needs a polon checkpoint there.
2. Seed spread at this cell (none on disk beyond GPU nondeterminism).
3. Two runs (polon and δ = 1e-8, lr 0.12, Nesterov, checkpoints at 2000/4500/7500/8500): matched-state spectra plus a
   second ablation seed.

## Late-deficit investigation (matched rerun states, polon_seed1)

- Effective lr is shared: ε_eff(δ = 1e-8)/ε_eff(δ = 1e-4) moves < 1% from step 2000 to 8500 (`results/eff_gain/`).
- polon's diagonal statistic q is static from 2000 to 8500 (fraction with q/max q < 1e-4: 2.4% → 2.6%).
- Late bulk signal has the right sign but is 10–20× too small (`results/bulk_signal/`).
- The model's δ noise difference sat on one lumped Lanczos node (all 1.8e8 bulk directions at z ≈ 0.8), which never
  anneals by construction (`results/late_deficit/lump.log`). The measured tail drop needs it to anneal like η_t.
- Cross-fit bulk moments (`results/bulk_spread/`): the bulk trace sits on ~0.6% of directions at z ≈ 130–140. A
  two-moment (gamma) bulk gives the right sign and timing of the late δ rise but over-anneals 2.5–5× and puts polon's
  noise tail drop at ~2× the measured total. The truth lies between the lump and the two-moment shape; a resolved
  bulk density (deflated cross-fit Lanczos) is the pending test.
- θ ladder at matched s4500 (`results/matched_states/`): resolved nodes contribute ≤ 6e-5 per rung; with the lumped
  node the ladder favours less damping, without it the head signal favours more. No θ until the bulk is resolved.
- Effective-lr diagnostics are now logged by default for polon-family runs (commit 4e196fb4).
- Bulk density (`results/bulk_spread/README.md`): deflated Lanczos on one GN set and symmetrized cross-fit Lanczos both
  fail to resolve it. Cross-fit moments τ, μ₂, μ₃ (z₃ ≈ 26 z₂) admit a lump + spikes shape and a power law
  n(λ) ∝ λ^−2.33; the measured per-arm tail drops rule out lump + spikes (~6× too small) and keep the power law. Under
  it the model's δ gap anneals (retained 0.66 from 5000 to 9000) and dD(5000) = −1.7e-3 against measured −1.0 to
  −2.0e-3. The model's components are consistent with the data once the bulk is spread; the shape is inferred, not
  measured, and the model accounts for ~0.74 of the measured tail drop.

## θ sweep result (`results/theta_sweep/`, predictions frozen in commit 6bd67792)

Polon + extra damping in raw or whitened placement, θ̃ = 3e-4 or 3e-3, seed 0, vs polon at HEAD
(`results/polon_seed1/ref.out`). Final eval loss minus polon: raw 3× −0.54e-3, raw 30× +0.35e-3, whitened 3×
+0.43e-3, whitened 30× −0.07e-3. Mid-run raw damping costs up to +1.0e-2 (step 2000) and anneals away; the model
gets the mid-run pattern but keeps the raw penalty to the end (predicted +1.3e-3 / +4.7e-3 at 9000).
This sweep tested damping added ON TOP of polon's metric; it did not test the principled
Y = (T̂_PPCA + θI)⁻¹ in raw coordinates. Polon differs from that Y in two ways: its out-of-span level is ℓ = 1 in
whitened coordinates (not the PPCA level), and its δ sits in the whitened diagonal D = q/max q + δ. Next session:
re-read optim.py's polon level/damping code and the candidate and ℓ = 1 arms' definitions before planning.
Read-only notes from the code (unverified by a run): all three arms apply Y = D^-½(P + Uλ⁻¹Uᵀ)D^-½. Polon uses level
1 with the Nyström sketch's (U, K) (λ = K); the ℓ=1 arm (`--lowrank_track oi --lowrank_track_level_one`) uses level 1
with the oi tracker's (U, K); cand (`--lowrank_track oi`) uses λ = K/ℓ with the tracker's trace-identity level `oil`
(a PPCA-type level). `lowrank_level_rule="kl"` (optim.py ~6997–7011, `_kl_scan`) already computes
ℓ = (d − Σ_retained K)/(d − k).

Held-out checks (`results/theta_holdout/score_dev.log`): H1 and H2 pass; H3 excluded before scoring. The frozen
xf_fit.py was modified after freezing, so scoring used a copy adding one missing constant (`score_dev.py`).

## Harness guards added

`selection_split` hook (`# SPLIT:` required when a script selects directions and measures per-sample data),
`mechanism_gate` hook (no mechanism hunt before a known-answer and an out-of-sample check), and CLAUDE.md rules for
premise-check tables and measurement cross-checks.
