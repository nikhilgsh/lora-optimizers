# Noise-weighted spectrum of S·J·H on Llama-3.2-1B (r16, r256): costed plan

Status: proposal. Nothing here is submitted, allocated or run.

## 0. Question and decision

On Llama-3.2-1B / OpenMathInstruct-2 / PoLoRA at the shared step size $S = 0.036$, the drained floor constant
$c = F/((S/4)N)$ falls from 2.04 (r16) to 1.48 (r256) (`docs/notes/sstar_rank_invariance.md` §7; reproduced by
`python scripts/analysis/llama_floor_chain.py`). Lemma 2′ of `~/scikb/docs/proofs/sstar.md` §3.3 says that the
stationary $c$ is $\sum_k w_k\varphi(a_k,\beta_1) \ge 2.48$ at $\beta_1 = 0.9$. A measured $c$ below that value
therefore has to come from modes that are not stationary after the 2000-step run or are not drained by the 500 steps
at $S/10$. The open premise is whether the noise weight of those slow modes is large enough, and grows enough from r16
to r256, to account for 2.04 → 1.48. This plan measures that weight.

Decision served: whether `sstar.md` §3.3/§4 ("Status of the conditions") may state that the Llama fall of $c$ is
explained by the drain (slow-mode share), or must instead record it as unexplained by Lemma 2′.

## 1. What the protocol actually measures: the kernel ψ

Symbols:
- $J_z := \partial(\text{factor step})/\partial z$, the Jacobian at fixed optimizer state of PoLoRA's factor step with
  respect to its Nesterov input $z = \beta_1^2 h + c_\beta x$, with $c_\beta = (1-\beta_1)(1+\beta_1) = 0.19$. This is
  $S\cdot J$ in the notation of `sstar.md`. It includes the step-size schedule's normalisation, the clip and the
  frozen preconditioners $P$, $Q$.
- $H$: the Gauss–Newton matrix of the training loss in **factor space** $(A, B)$ (§2 explains why).
- $a_k$: the eigenvalues of $J_z H$, which equal $S\kappa_k$ with $\kappa_k$ the eigenvalues of
  $K = J^{1/2}HJ^{1/2}$.
- $w_k$: the share of $\operatorname{tr}(JC)$ in mode $k$, with $C$ the minibatch-noise covariance of the factor
  gradient.
- $\mu := \sum_k w_k\,\delta_{a_k}$, the noise-weighted spectral measure.
- $\psi(a)$: the per-mode drained-floor constant of the exact protocol. The run starts with $\delta = e = 0$, takes
  $T = 2000$ steps at gain $a$, then $D = 500$ steps at $a/10$, and $\psi = (F_T - F_{T+D})/((S/4)c_\beta s_k)$. It is
  computed by `predict_drain` in `~/scikb/scripts/floor_momentum_toy.py`, iterated per mode.

Prediction of Lemma 2′ with the finite run: $c_{\rm pred} = \int\psi\,\mathrm d\mu$.

ψ at $\beta_1 = 0.9$, $T = 2000$, $D = 500$, from the per-mode 2×2 covariance iteration of `floor_momentum_toy.py`
(computed for this plan):

| $a$ | 1e-4 | 3e-4 | 1e-3 | 2.5e-3 | 4e-3 | 5.8e-3 | 1e-2 | 2e-2 | 3e-2 to 1 | 3 to 5 | 8 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ψ | 0.01 | 0.09 | 0.43 | 1.0 | 1.48 | 2.04 | 2.95 | 4.03 | 4.4 to 2.9 | 2.11 | 2.86 | 9.7 |
| stationary φ | 5.26 | 5.26 | 5.26 | 5.26 | 5.25 | 5.25 | 5.23 | 5.19 | 5.2 to 3.4 | 2.55 to 2.52 | 3.22 | 9.98 |

Consequences:
1. **The slow band is $a \lesssim 10^{-2}$, wider than the $a \lesssim 10^{-3}$ of the brief.** Above $a \approx 5\times10^{-4}$
   a mode is stationary within 2000 steps. Below $a \approx 2\times10^{-2}$, however, it does not drain in 500 steps
   at $S/10$, since its drain rate is $2(a/10)\cdot500 = 100a$. ψ crosses 2.04 at $a = 5.8\times10^{-3}$ and 1.48 at
   $a = 4\times10^{-3}$.
2. **No fully drained mode has ψ below 2.06.** The minimum over $a > 0.02$ is 2.06, at $a \approx 3.9$. So
   $c = 1.48$ at r256 requires a slow-band noise weight of at least $1 - 1.48/2.06 = 0.28$, whatever the fast modes do.
   If the fast weight sits where ψ ≈ 4.4 ($a \in [0.03, 1]$), the requirement is $1 - c/4.4$: 0.54 at r16 and 0.66 at
   r256.
3. ψ is a fixed function. Any other protocol (T = 4000, a different D, $S = 0.051$ by $a \to 1.42a$) is a re-read of
   the same μ, not a new measurement.

## 2. Estimator

**Space: factor space, Gauss–Newton.** The fluctuation recursion of Lemma 2′ runs in the space where the optimizer
steps, and the optimizer state ($m_A$, $m_B$, $P$, $Q$) and $J$ live in the factor coordinates $(A, B)$. The merged-weight
tangent coordinates of `tangent_noise_spectrum.py` describe the same first-order displacements, but with a metric that
is not the one $J$ acts in. Using them would require transporting $J$ through the non-orthonormal map
$(dA, dB) \mapsto B\,dA + dB\,A$, so they are the wrong space.

GN rather than the Hessian, for two reasons. It is PSD, so every $a_k \ge 0$ and the regime condition $0 < a_k$ of
Lemma 2′ is meaningful; negative Hessian modes have no stationary floor. And the noise is the GN curvature on this
workload (§9: true-target over model-sampled-target noise energy is 1.04–1.40, constant across ranks). The gauge
directions $(-XA, BX)$ are exact null modes of $H$, but the noise is orthogonal to them, so they carry no weight.

**Operator and inner product, without $J^{1/2}$.** $J_zH$ is self-adjoint in the $J$-inner product on the operator
$HJ_z$. Run Lanczos on $p \mapsto H(J_z p)$ with $\langle p, q\rangle_J = p^\top J_z q$, starting from a noise sample
$\xi$. The Gauss rule $\{(\theta_j, \omega_j)\}$ of that run is the measure
$\xi^\top J^{1/2}E_K(\mathrm da)J^{1/2}\xi$, normalised by $\xi^\top J\xi$. Its expectation over $\xi$ is exactly
$\mu$, with $\theta_j = a_j$ because $J_z$ already contains $S$.

Each step costs one $J_z$ product and one GN product. The $J$-norm of the new vector reuses the next step's $J_z$
product. Requirements:
- $J_z$ symmetric PSD (F-iv). Measure the symmetry error on 8 random pairs; the normalisation of the step size adds a
  rank-one asymmetric term, expected to be negligible.
- New library code: a $J$-inner-product Lanczos in `nlalib`, in both a full-reorthogonalisation and a three-term
  (`lanczos_lowmem`) form. Its CPU test is against the dense generalised eigenproblem on
  `nlalib.testing.fixtures`, per the nlalib standing rule. `lanczos_full` is Euclidean only.

**Noise starts.** $\xi = (x_1 - x_2)/\sqrt2$, from two fresh 16-sequence minibatch gradients at the checkpoint (the
`zeta` construction of `assumption_ema.synbuf`). It has covariance $C$ exactly and needs no estimate of the mean. Its
batches are disjoint from the GN batch and from the operating-point batch.

**$J_z$ product.** Use a central finite difference of the real PoLoRA step:
$J_z v \approx [\mathrm{step}(x_{\rm op} + \epsilon v/c_\beta) - \mathrm{step}(x_{\rm op} - \epsilon v/c_\beta)]/(2\epsilon)$.
- The buffer is the checkpointed $h$, and the operating gradient $x_{\rm op}$ is one fresh minibatch gradient.
- $\epsilon$ is relative ($10^{-2}\lVert x\rVert$, as `synbuf` uses). The linearity check compares $\epsilon$ with $2\epsilon$.
- What must change from `assumption_ema._Ctx.inject`, which reloads the checkpoint from ceph on every call:
  - restore the state from an in-GPU snapshot of `pair_state` and the factors;
  - block the preconditioner refresh, so $P$ and $Q$ stay at their checkpointed values (the "fixed state" of the lemma;
    9 of 10 production steps do not refresh).

**GN product.** Use `nlalib.curvature` `curvature_operator("gn", …, params=<LoRA names>)`. This is the factor-space
operator path of `scripts/diag/stability_regime.py` (`build_ops`, there with `"hessian"`).
- Precision: fp32 with fp64 accumulation. Low precision broadens exactly the bottom of the spectrum being measured.
- $n_H$, the number of 2048-token sequences in the GN batch, is a ladder (§4).

**Reuse.** `tangent_noise_spectrum.py` is reused for its data loading, its gradient sampling and its Gauss-rule
bookkeeping (`gauss_rule`). Its tangent parametrisation is not reused, and it has no optimizer state. The new
script is `scripts/analysis/sjh_spectrum.py`. Model and checkpoint loading follow `stability_regime.py`, and the step
map follows `assumption_ema._Ctx` with the two changes above.

**Readouts per run.** All are offline functions of $(\alpha, \beta)$:
- $c_{\rm pred} = \sum_j\omega_j\psi(\theta_j)$;
- the stationary $c = \sum_j\omega_j\varphi(\theta_j)$;
- the CDF $W(a^*) = \mu([0, a^*])$ at $a^* \in \{10^{-3}, 4\times10^{-3}, 10^{-2}, 2\times10^{-2}\}$, with
  Chebyshev–Markov–Stieltjes bounds from the Gauss nodes;
- $a_{\max}$, the top Ritz value.

**Resolution and Lanczos depth.** ψ rises from 0.4 to 4.0 over $a \in [10^{-3}, 2\times10^{-2}]$, which is
2–4 decades below the unknown top $a_{\max}$. An m-node Gauss rule resolves features of width about
$a_{\max}(\pi/2m)^2/2$ at the lower edge. Resolving a width of $\varepsilon = 5\times10^{-3}$ then needs
$m \gtrsim (\pi/2)\sqrt{3a_{\max}/(2\varepsilon)}$:

| $a_{\max}$ | 1 | 4 | 13 (near the edge 13.6) |
|---|---|---|---|
| required m | 28 | 55 | 98 |

Plan $m = 128$. One run gives the $m = 32, 64, 96, 128$ rules as nested truncations of the tridiagonal, so the
convergence of $c_{\rm pred}$ in m costs nothing extra. Mass below $10^{-3}$ is read as an aggregate, since ψ < 0.43
there.

**The main bias risk is a finite GN batch.** A GN on 32k tokens has an effective rank of about (tokens × a few
probable tokens), far below the factor dimension (11.3 M at r16, 180.4 M at r256). A sampled operator spreads both
edges of its spectrum, so noise from other batches can land on spurious near-null directions and inflate the slow
band. This is the effect being measured, so it is tested directly:
- a ladder $n_H$ = 16 / 32 (/ 64) sequences;
- a split-half check with a disjoint GN batch.

$c_{\rm pred}$ that still rises with $n_H$ means "not converged"; such a result is reported as a lower bound on
$c_{\rm pred}$ (an upper bound on the slow share), never as a value.

## 3. Checkpoints

Need: the full PoLoRA state ($m_A$, $m_B$, $P$, $Q$ and the factors) at step 2000 of the drain protocol
(`.tmp_launch/llama_drain.sh`, seed 0, $S = 0.036$) at r16 and r256.

On disk under `/mnt/ceph/users/nghosh/lora_ckpt` (searched with `timeout 60 ls`, depth ≤ 3, own directory only):
- `llama_drain/`: empty. The runs used `--checkpoint_keep_last 1` and removed the directory on a clean finish.
- `e12_frob_ema/`, `e17_long/r{16,256}_S0.036/adapters/step2000`, `e16_increments/r{16,256}/step2000`: the adapter
  only, with no optimizer state, so $J$ cannot be built from them.
- `e17_long/r{16,256}_S0.036/milestones/ckpt_step4000` and `e16_drain_src/r{16,256}_ckpt_step4000`: full state at
  $S = 0.036$, seed 0, but at step 4000. Neither has a measured drain.
- `e14_omega_llama/S0.051/r{32,128}/ckpt_step2000`: full state, but at the wrong S and ranks. The r256 one that
  `stability_regime` used is gone.

Options:
- **A (recommended).** Re-run `llama_drain.sh` to 2500 steps with the step-2000 checkpoint kept
  (`--keep_checkpoints`, `--checkpoint_every 2000`).
  - This gives the exact state, and a second realisation of the drained $F$ (hence $c$) on the trajectory whose
    spectrum is measured. The run-to-run spread of $c$ is unknown today.
  - Reproducibility evidence: the HEAD drift check reproduced $L(250)$ to $2\times10^{-5}$ (r16) and
    $3\times10^{-4}$ (r256) (`results/frob_drain/driftcheck_r*.log`).
  - Acceptance: the re-run $L(2000)$ within 0.002 of 0.45679 (r16) and 0.42412 (r256), and $c$ reported for both
    realisations.
- **B (cheaper, different question).** Drain 500 steps from the existing step-4000 checkpoints and measure the
  spectrum there. This tests Lemma 2′ with $\psi_{T=4000}$ (nearly identical: 0.44 at $10^{-3}$, 1.21 at
  $3\times10^{-3}$) against $c(T=4000)$. That value is unmeasured, and it may not fall with rank, so B does not
  address the 2.04 → 1.48 fact. B saves about 1.5 GPU-h of an 11–16 GPU-h plan, so not worth the change of question.
- Rejected: rebuild the optimizer state at the step-2000 adapter by stepping at $S = 0$. The rebuilt buffer and
  $P$, $Q$ are statistics at frozen weights, not the trajectory's state, and checking them against the true state
  costs more than option A.

**$S = 0.051$ is not needed.** The decision concerns the fall at the shared $S = 0.036$. $c_{\rm pred}(0.051)$ can be
read off the same μ with $a \to 1.42a$ as an unverified side prediction (the state at 0.051 differs) and compared with
the drained floors already measured at 0.051 (§7: 0.0148, 0.0222).

## 4. Cost

Measured unit costs:

| quantity | value | source |
|---|---|---|
| training step, r16 | 1.67 s (A100) | `results/frob_ema/r16_S0.036.log`, quoted in `.tmp_launch/allocs/llama_drain_r16.alloc` |
| training step, r16 | 2.11 s (L40S) | `results/frob_drain/r16.log`, `train_elapsed_sec` |
| training step, r256 | 1.97 s (A100) | `results/frob_ema/r256_S0.036.log` |
| training step, r256 | 1.434 s (Blackwell) | `timing_registry.json` key `blackwell/Llama-3.2-1B/r256/kl-diag-polar-lora/ns8/k1` |
| curvature product on 32k tokens, r256 factor space (exact Hessian, fp32) | 16.8 s (L40S) | `results/stability_regime/polora_lr1e-2_s2000.json`, `seconds_per_hvp` |
| 16-sequence gradient | 4.0 s (r16), 9.5 s (r256) | `results/llama_noise/r{16,256}_S0.036.log` |

Assumptions on the unmeasured costs:
- The GN product at 32k tokens is taken as 16.8 s. GN is a fused JVP plus VJP (no double backward), so this should be
  an upper bound, but it is unmeasured.
- The cost scales linearly in $n_H$, and is nearly rank-independent because the base-model passes dominate.
- A $J_z$ product is two optimizer steps, taken as ≤ 1 s.
- Planning number: 17.8 s per Lanczos step at $n_H = 16$ sequences, and 34.6 s at 32.

Every number is re-measured on the target card in the first 10 minutes (smoke, below) before anything is sized from
it.

**Before cuts.** The design one would write first: 3 seeds × 2 S × 2 ranks = 12 states; per state 8 noise starts ×
m = 128 at $n_H = 32$.
- Training: 12 × 2500 steps × about 1.8 s ≈ 15 GPU-h.
- Lanczos: 12 × 8 × 128 × 34.6 s ≈ 118 GPU-h.
- Total ≈ **133 GPU-h**.

**Cost cuts:**
1. **Seeds: 1.** The question is about the measured seed-0 $c$. Option A's re-run gives a second $c$ realisation for
   free. Noise starts are cut from 8 to 2 per rank. A single start's relative error on a band mass is about
   $\sqrt{2/N_{\rm eff}}$, and the noise fills thousands of units (§9: $d_\sigma$ tracks the adapter stable rank), so
   2 starts should give an SE on $c_{\rm pred}$ well below the 0.56 effect. Add 2 more only if the two differ by more
   than 0.15.
2. **Steps: none to cut in training.** The state must be step 2000, and the 500-step drain is kept for the second
   realisation of $c$; stopping at 2000 would save 0.5 GPU-h. Lanczos depth stays at m = 128 at r16. At r256, m is
   the smallest truncation at which r16's $c_{\rm pred}$ is within 0.05 of the m = 128 value, scaled by
   $\sqrt{a_{\max}(256)/a_{\max}(16)}$ and capped at 128.
3. **Amortize.** One model load per task, about 1 min on a 2.5 GB model, against 40–75 min tasks. `HF_HOME` is set
   as in `llama_drain.sh`. The m-convergence comes from the truncations of one run.
4. **One run, many reads.** From each tridiagonal: $c_{\rm pred}$ at any (T, D), the stationary $c$, the CDF at every
   $a^*$, and the $S = 0.051$ side prediction. The re-run gives the state and $c$ together.
5. **Downscale.** Only the end ranks r16 and r256, and no 0.051 runs. All validation is at r16: J-linearity,
   symmetry, lowmem against full reorthogonalisation, the $n_H$ ladder, split-half H, and a second operating point.
   A layer subset or a smaller model is not admissible: the slow modes are global eigenvectors of $J^{1/2}HJ^{1/2}$,
   and the question is about this model's measured $c$.
6. **Batch and fan-out.** All Lanczos tasks below are independent. They fan out one per GPU, which leaves the
   GPU-hours unchanged and cuts the wall time to that of the longest task. Batching several starts in one vmapped
   JVP is possible but unmeasured, and is not counted.

**After cuts, on Blackwell RTX PRO 6000** (`-p gpu --constraint=rtxblackwell`, 96 GB; the r256 lowmem Lanczos and
the r16 full basis of 128 × 11.3 M × 2 vectors in fp32, about 11.5 GB, fit). L40S times are used where Blackwell is
unmeasured, so these are upper bounds:

| # | task | GPU-h |
|---|---|---|
| 0 | CPU: nlalib J-inner Lanczos and its test; ψ table | 0 |
| 1 | smoke at r16 from the re-run checkpoint: timings of the GN and $J_z$ products, $J_z$ linearity ($\epsilon$ against $2\epsilon$), symmetry on 8 pairs, 16-step $a_{\max}$ at both ranks | 0.5 |
| 2 | re-run to 2500 steps with the step-2000 checkpoint kept, r16 and r256 in parallel (2500 × ≤ 1.43–1.67 s) | 2.1 |
| 3 | r16, $n_H = 16$, start $\xi_1$, full reorthogonalisation, m = 128 | 0.63 |
| 4 | r16, $n_H = 16$, start $\xi_1$, three-term lowmem (compare with 3) | 0.63 |
| 5 | r16, $n_H = 16$, disjoint GN batch, start $\xi_1$ (split-half) | 0.63 |
| 6 | r16, $n_H = 16$, second operating point $x_{\rm op}'$ (sensitivity of $J$) | 0.63 |
| 7 | r16, $n_H = 32$, starts $\xi_1$ and $\xi_2$ ($n_H$ ladder and production) | 2.46 |
| 8 | r256, $n_H = 32$, lowmem, starts $\xi_1$ and $\xi_2$, m ≤ 128 | 2.46 |
| | **unconditional total** | **≈ 10 GPU-h** |
| 9 | conditional: r16 $n_H = 64$ if 7 and 3 differ by more than 0.1 in $c_{\rm pred}$ (then r256 also at 64: +4.9) | +2.4 (+4.9) |
| 10 | conditional: two more starts per rank if the starts differ by more than 0.15 | +4.9 |

Totals: about **133 GPU-h before cuts → 10 GPU-h after (≤ 15 with the most likely conditional, 9 or 10)**.

Wall time, one GPU per task: phase 1 plus 2 ≈ 1.3 h (training at r16 and r256 in parallel, smoke on its checkpoint).
Phase 3–8 runs 7 GPUs at once, so the longest task (74 min) sets it: ≈ 1.3 h. **≈ 2.6–3 h wall plus queue**, and
≈ 5.5 h if 9 fires. On 2 GPUs it is ≈ 6 h.

Sizing: `--time` = task estimate × 3 (unmeasured slowdown) × 1.5. Training: 2500 × 1.67 s = 70 min → 5.2 h →
request 6 h, the launcher being resumable from its 250-step checkpoints. Lanczos at $n_H = 32$: 74 min → 5.6 h →
request 6 h until the smoke gives a measured product time, then re-size. Lanczos tasks write $(\alpha, \beta)$ after
every step, so a timeout loses nothing already computed.

## 5. Preposterior: what confirms or refutes, and what it changes

Effect to explain: $\Delta c = -0.56$ (2.04 → 1.48), a ratio of 0.73. Two read-outs:
- (i) **Absolute:** $c_{\rm pred}$ against the measured $c$ at each rank.
- (ii) **Ratio:** $c_{\rm pred}(256)/c_{\rm pred}(16)$ against 0.73. This is robust to any rank-free normalisation
  error in N.

A caveat applies to (i): the measured $F$ also contains 500 steps of mean-path progress at $S/10$, so the measured $c$
may exceed $c_{\rm pred}$ by a rank-similar amount. (ii) is the primary read-out.

| outcome (after $n_H$ convergence) | slow share $W(10^{-2})$, r16 → r256 | reading | change to `sstar.md` |
|---|---|---|---|
| confirm | rises by ≳ 0.1 (two-band arithmetic: about 0.54 → 0.66), $c_{\rm pred}$ ratio within 0.73 ± 0.1, and $W(10^{-2}) \ge 0.28$ at r256 | the drain explains the fall | §3.3 / §4 status: the Llama fall of $c$ is a finite-run effect of a rank-dependent slow share, measured. $D$'s failure is then a protocol artifact, and an infinite-horizon $c$ stays rank-free. Points to a longer drain, not a new lemma |
| refute (no slow weight) | $W(10^{-2}) < 0.28$ at r256, or a $c_{\rm pred}$ ratio > 0.9 | the drain cannot explain 1.48, since no fully drained mode gives ψ < 2.06 | §4 status records the fall as unexplained by Lemma 2′. Suspect (A2), (F-i) or the mean-path contamination of F, and stop citing the drain as the mechanism |
| partial | slow share present but rank-flat; ratio 0.85–0.9 | the drain lowers $c$ at both ranks but does not make it fall | state the level as explained and the slope as not |
| inconclusive | $c_{\rm pred}$ still moving with $n_H$ at 64, or start spread > 0.15 after 4 starts | estimator-limited | report a bound; no edit to the proof's status |

Predicted outcome from the evidence in hand:
- Measured $c(16) = 2.04$ lies below every stationary φ (≥ 2.48), so a slow share exists at r16 too.
- The noise filling more units at r256 (§9, $d_\sigma \propto$ adapter stable rank, exponent +0.73) suggests more weight
  in low-curvature directions at r256.

So I expect "confirm or partial", with credence about 0.6. This is a hypothesis, not a measurement. The test is
worth running because "refute" is not excluded: the drain tail ratios (0.29 against 0.33) look rank-similar, which
argues against a large rank change in modes near $a \approx 10^{-2}$.

## 6. REUSE_CHECK

From data on disk:
- **Drain tails** (`results/frob_drain/r{16,256}.log`, evals every 250 steps). The ratio of the second half's drop to
  the first is 0.29 at r16 and 0.33 at r256. Two drain samples per run constrain one effective decay rate. They
  cannot separate slow modes that never drained, which contribute nothing to the drop at all, from fast ones. So the
  tails cannot measure the undrained weight.
- **Pre-drain eval curve** (steps 250–2000): its slope mixes mean-path progress with fluctuation build-up and cannot
  be attributed to modes.
- **`results/llama_noise`**: σ² and the SNR only, with no curvature, so no $a_k$.
- **`results/tangent_noise`**: on Qwen, merged-tangent coordinates, an unweighted H, with no $J$ and no optimizer
  state. Its noise-start Ritz projections (`ch_*`) show curvature-noise alignment on another model, not μ on Llama.
- **`stability_regime`**: only the top Ritz value at r256 and S = 0.051 (that checkpoint is deleted), with no $J$.
- **(14) block statistics and $d_\sigma$**: the units of the noise, not its curvature under $J$.
- **ψ-inversion** of the two measured $c$ values: a one-parameter family of μ that fits any $c$, so it cannot decide.

Every route lacks the product $J_zH$ restricted to the noise, which is the quantity Lemma 2′ needs. No existing
Llama checkpoint holds the step-2000 optimizer state (§3).
