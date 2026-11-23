# Preconditioner findings, 2026-11-22/23

Setting unless stated: Llama-3.2-1B, OpenMathInstruct-2, LoRA $r=256$, batch 128 sequences (4 × grad-accum 32), 1125 steps, recipe = `kl-lowrank-polar-lora` with Nyström rank $k=256$, `--cw_merged_fro`, one-sided preconditioning, WSD50 (`hold_power` 0.5). Reference finals: recipe 0.34578 (lr 0.20), DiMuon WSD25 0.34910 (lr 7e-3), DiMuon linear 0.34946. Seed spread at this cell $\sigma \approx 0.0004$ (PoLoRA, 3 seeds); project proxy $\sigma = 0.0017$.

Status of each thread: **closed** (answered), **parked** (answered enough, set aside by decision), **open** (work running).

## 1. Scoring metrics against the gradient second moment

**Score.** A candidate metric $M$ for one side of one LoRA pair is scored by the held-out Gaussian likelihood against the *undamped* truth $T_{\rm ho}$ (factor-gradient second moment from the other data half):
$$
J(M) = \log\det M + m \log\frac{\operatorname{tr}(M^{-1}T_{\rm ho})}{m},
$$
minimised over a global scale; $\tfrac12\Delta J$ is a KL difference in nats. This replaces the earlier score $\mathrm{KL}(\tilde T\,\|\,M)$ with $\tilde T = T/\lambda_{\max}(T) + 10^{-4} I$, whose built-in floor decided several late-layer verdicts (§3).

**Calibration** (`results/damping_rescore/calib_lossnat.json`). Final loss per nat per layer is $\approx 4.0\times10^{-7}$ to $4.3\times10^{-7}$: diagonal → Nyström 7796 nats (matched damping; 7243 before) ↔ −0.0031; rank 128 → 256: 1556 nats ↔ −0.0008; rank 256 → 512: 1544 nats ↔ −0.0006.

## 2. Schedule and preconditioning (open: finals pending)

**Theory** (`docs/notes/precond_schedule_decoupling.md`). In a river–valley model with a frozen metric, a better metric is a faster river at matched temperature, a speed ratio $q$ that no schedule changes. Schedule-Free's shipped noise floor is metric-independent (Lemma 1), so the noise-floor part of a mid-run lead does not survive averaging. The surviving gap is $\Delta \approx -\ln q\cdot\varepsilon$ with $\varepsilon = -dL/d\ln\Phi$, and $\Delta_{\rm SF}/\Delta_{\rm WSD} \approx (\Phi_{\rm SF}/\Phi_{\rm WSD})^{b}$, $b = d\ln\varepsilon/d\ln\Phi$.

**Measured $b$** (§8 of that note, `results/b_measurement/`): $b \approx -0.12$ (range −0.17 to −0.08) on 20000-step constant-step PoLoRA runs; distance behaves like step count, not step size × steps. Predicted Schedule-Free gap ≈ 0.8× the WSD gap, i.e. ≈ −0.003 (range −0.0014 to −0.0066), and an unchanged step speedup $q \approx 1.09$–$1.10$.

**Implementation** (`lora_playground/schedule_free.py`, commits 5554c655 … 49e37e4f). A wrapper around any LoRA optimizer: fixed step (AMUSE β schedule, arXiv 2605.22432) or Polyak step (ScheduleFree+, arXiv 2605.19095); evaluation, checkpoints and saved adapters at the averaged weights $x$; resume restores state bitwise. Polyak variants diverged or drifted in the smoke and were cut. ScheduleFree+'s cold bias at small batch is a same-minibatch effect of its $I_t$ term (addendum in `docs/papers/schedulefree_polyak_central_flow_note.md`).

**Runs** (jobs 7527685–7527691, AMUSE β_init 0.6, ρ 0.8, warmup 56; finals pending). Eval loss at step 250:

| arm | best lr → loss | best WSD run at step 250 |
|---|---|---|
| DiMuon AMUSE | 1e-2 → 0.4205 (bracketed) | 0.4378 |
| recipe AMUSE | 0.20 → 0.4194 (bracketed) | 0.4218 |

Recipe − DiMuon at step 250: −0.001 under AMUSE vs −0.016 under WSD. The mid-run read is provisional; if the final gap is near −0.001 the derivation overestimates the surviving gap ($q$ would shrink under Schedule-Free, plausibly because msign is nonlinear).

## 3. Damping of the Nyström metric (open: online rule being built)

**Deployed form** (`optim.py` `_rdinv` variant A, `_lowrank_isqrt`): $D = q/q_{\max} + \delta$ with $\delta = 10^{-4}$, rank-$k$ part $I + U(K-1)U^\top$ in $D$-whitened coordinates, $K \ge 10^{-8}$. The floor is relative to the largest diagonal entry, not to $\lambda_{\max}$ of the full metric; the rank-$k$ part lifts $\lambda_{\max}$ 14× above $\max D$ at down_proj A-side layer 15.

**Scoring defect, now fixed.** Structured candidates had been scored with a damping choice that the Nyström baseline did not get. Matched, Nyström's damped KL improves by 2–8% at layers 3/11 and by 15% (up_B) / 4.7× (down_A) at layer 15 (`results/damping_rescore/summary.txt`, commit 4289dc9e). Those late-layer ratios also move 7× across $\delta_{\rm score} \in \{10^{-5}, 10^{-3}\}$, which is why $J$ (§1) is now the primary score.

**Likelihood choice of the floor** (`results/damping_rescore/delta_lik_*`, `scripts/diag/delta_likelihood.py`). Oracle (held-out truth) and prequential (stored metric scored on the next 50 steps of the stream) agree on 26 of 28 blocks exactly. The best uniform choice is the deployed one, diagonal-anchored $\delta = 10^{-4}$: the worst block gives up 1.5% of the metric's gain over the identity; a $\lambda_{\max}$-anchored floor is worse (best 3.2e-5, worst block 3%). Per-block $\delta^*$ spans $10^{-8}$ to $6\times10^{-2}$, by module type rather than layer; choosing it per block would recover ≈ 60–110 nats per layer, ≈ 3–4e-5 in loss.

**Step geometry.** At layer 15, 98% (down_A) and 53% (up_B) of the post-msign step lies in directions below $10^{-4}\lambda_{\max}$ of the metric; at layers 3/11, ≤ 7%. The likelihood scores the metric, not the post-msign step, so whether this costs loss is untested.

**Pseudoinverse** (`scripts/diag/pinv_probe.py`): no benefit. The reference default (`PseudoInverseConfig`, rtol = atol = 0) drops nothing from a positive-definite metric; any active cutoff moves the step away from the truth-preconditioned step.

**Code.** `--lowrank_floor_ref {diag_max,lambda_max}` (commits e32e465e, 946759f9): floor $c = \delta\lambda_{\max}(M_0)$ applied as $M_0 + cI$ in closed form, fp32 refit, ≈ 18 ms/step at refresh every 200 steps; default `diag_max` is bitwise unchanged. Being built: an online prequential floor, $M_c = M_0 + cI$ per pair-side with $c$ minimising $J$ on the steps since the last refresh, initialised by a split-window fit at the first refresh, no constant (no anchor, no grid).

## 4. Structure in the MLP metrics (parked)

**up_proj output side (up_B).** Weight-structured form `u_wB` = $K \odot (\mu\mu^\top + \operatorname{diag} r)$ with $K = W_{\rm down}^\top S W_{\rm down}$, $S$ the stored down_B Nyström metric, $\mu$ the δ-energy-weighted mean gate, plus the rank-256 correction (`results/wstruct_closure/summary.txt`, commit 647fdc46). $\Delta J$ vs matched Nyström: wins at layers 0–13, ties at 14, loses at 15 (+341; +82 with the $\lambda_{\max}$ floor on both arms); 16-layer sum −23934 ($\approx$ −3e-4 loss) against −8629 for the equal-memory rank-512 oracle. **Late-layer mitigation** (`results/wstruct_closure/mitigate_summary.txt`, commits f8c5ff1a, 147d16fa): a blend toward Nyström,
$$
M_\rho = (1-\rho)\,M_{\rm struct} + \rho\,M_{\rm Nys},
$$
with $\rho$ per pair-side chosen by likelihood on an inner split, is better than matched Nyström at all 16 layers: sum −25192 (−25379 adding a selected correction damping and 24 gate draws; −23934 unblended). The chosen $\rho$ is 0 at layers 3–10, 0.3–0.5 at 12–14 and 0.7 at 15; $\rho=1$ recovers Nyström, so the rule cannot lose beyond selection noise. A ridge alone leaves layer 15 at +305; more gate draws move $J$ by ≤ 13 nats; the correction's fixed $10^{-4}$ damping accounted for about half of the layer-15 loss. Value: −12690 KL nats over 16 layers ≈ 790 per layer ≈ −3.2e-4 final loss (one checkpoint, one held-out fold; the inverse-root route, diag + rank ≤ 2560 via a Gram, is derived, not numerically checked; deployment would choose $\rho$ online by the prequential rule of §3). On Qwen2.5-1.5B (step 562, layers 3/23) the δ-weighted Sinkhorn form is 0.37/0.64× Nyström, while the plain $K\odot\Phi$ model fails (1.20×) because gate pattern and error are 3–5× more dependent there.

**down_proj input side (down_A).** Headroom is large but not low-rank (the token-exact moment is 0.10–0.17× Nyström; half the residual KL needs ≈ 540 directions). Under the cheap-inverse-root constraint, no channel-block, gate-mixture or per-group form beats giving Nyström the same extra rank (`results/downA_structure/`). One variant does at equal memory: the least-squares linear part of $h$ in the MLP input $x$, $KC^{-1}K^\top$ cut to 256 directions plus the correction, beats the rank-512 oracle on layers 3/11/15 under both scores (`results/downA_jacobian/`, commit 137bdec3); it is down_proj-specific and its accumulator needs sketching. The external reviewer's Gaussian Jacobian model rests on a false premise ($\|K - JC\|/\|K\| = 0.63$–$0.71$).

**gate_proj output side.** Nyström is near the noise floor; no headroom worth modelling.

**Rank.** At layers 3/11 matched Nyström equals the best rank-256 model (oracle ratio 1.01–1.03); rank 512 gives 0.75–0.78×. Rank allocation and refresh interval are resource knobs, not likelihood-selectable.

## 5. Other results

**Head blocks** (`--head_block_base on`, lr 0.20): 0.34545 vs 0.34605 for the flag-off control on the same code, a gain of 0.0006 (1.5σ); the old reference 0.34578 is within σ of the control. Step-speedup estimate ≈ 1.10×.

**Qwen robustness** (`results/qwen_robustness/summary.txt`): d-side fit results replicate (Nyström closed fraction 0.61/0.44 input/output side vs Llama 0.59/0.38); q/k heads decouple; cross-layer share 7–13% (Llama 3–5%). On Qwen the Nyström refresh pins some $K$ at $10^{-8}$ (k/v output sides, up_A at layer 3), amplifying those directions ≈ $10^4$× in the step; Llama's smallest $K$ at step 1125 is 0.16.

**Hygiene** (commits aa160bad … 85dbac95): help text and wrapper comments corrected; `--precond_refresh_every` is inert under `gram_ns` and now says so; cuSOLVER warm-up removes the variable first-refresh spike.

**Precision rule** (project CLAUDE.md): optimizer math in bf16/fp16 where it holds, fp32 only where needed, never fp64.

## 6. Open and parked

| item | state |
|---|---|
| Schedule-Free finals (gap and step speedup under AMUSE, warmup controls) | open, runs finishing |
| online prequential floor | open, being implemented |
| robustness of the likelihood floor across Qwen, B16/9k, other $k$, moving parameters | open, offline |
| whether the layer-15 post-msign step geometry costs loss | open, needs a training run |
| up_B weight-structured form (blend fixes late layers, ≈ −3.2e-4); down_A least-squares form | parked |
| width-tied rank $k \propto d_{\rm side}^{1/2}$ | parked, strongest remaining lever on size |
| self-tuning EMA decay of the curvature statistics | parked until the floor rule is validated |
