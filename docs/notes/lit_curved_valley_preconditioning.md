# Prior work: stale fitted metrics on curving valleys

## The idea checked

Take a preconditioner whose eigen-axes come from a running average of past gradient statistics, so the axes lag the landscape. If that preconditioner damps high-curvature directions strongly while the valley curves, the iterate settles at a standing offset from the valley floor, and the wall force from that offset opposes progress along the river.

Toy: $L = \tfrac{h}{2}(y - c(x))^2 - s x$, with wall gain $g$ on $y$ and floor slope $c'$ measured in the metric's frozen axes.
- Standing offset: $r^* = -c' s / \bigl(h(g + c'^2)\bigr)$.
- River speed: $\varepsilon s g/(g + c'^2)$.
- Stability: $\varepsilon h (g + c'^2) < 2$.
- Consequence: raising lr cannot recover the loss, and the best gain is $g^* = c'^2$ in the noise-free toy. Noise lowers it.
- The relevant $c'$ is how far the valley turns within the metric's memory. A step computed fresh from the current momentum (Muon/polar) should suffer less than a stale fitted metric with high contrast.

## Verdict

**Partial, with the specific combination apparently new.** Each ingredient has prior work, but no paper found combines them.
- Stale preconditioners hurt: Shampoo, SOAP, FOAM, SPlus.
- Tracking a moving target lags with a step-size trade-off: LMS/RLS, SGD under drift, Adam under drift.
- Rivers may curve: Wen et al. assume they turn only slowly.

What no paper found states:
1. A *standing offset* from a curving floor caused by a lagged metric's axes.
2. That this offset's wall force slows progress along the river in a way that lr cannot fix (the river speed factor $g/(g+c'^2)$ against the stability cap).
3. An optimal damping or gain $g^* \sim c'^2$ set by the bend rate within the metric's memory.

The closest statements are empirical or heuristic:
- SOAP at 8B diverges from a stale eigenbasis, attributed to the landscape changing quickly early in training. There is no geometry.
- FOAM raises damping when the stale metric drifts. Its justification is operator error, not progress along a curved valley.
- SPlus says stale Shampoo blows up when gradients land on stale low-magnitude axes, which is the high-contrast half of the story.

Classical adaptive filtering (Widrow 1976; RLS forgetting-factor tracking) has the "optimal memory depends on drift rate" structure. There, the drift is in the minimizer and the step size is the knob, not the metric's contrast.

Caveat: this is a targeted web search of roughly 20 queries, not exhaustive. The nonlinear-least-squares literature on geodesic acceleration and LM damping in curved canyons (Transtrum–Sethna) is the most likely place for an uncited, essentially equivalent deterministic statement. I read only its abstracts.

### Three papers to read first

1. **Khona et al. 2026, "SOAP, Muon, and Beyond", arXiv:2607.20548, §5.4.** Real-scale evidence that a stale eigenbasis (no current gradient, refresh every 10 steps) causes "slingshot" instability. The fix is a per-step QR plus the current gradient. With that fix SOAP reaches Muon parity, which fits the fresh-vs-stale prediction.
2. **Nam & Ahn 2026, FOAM, arXiv:2606.02365.** Adaptive damping $\varepsilon_t = \max(\varepsilon_0, \varepsilon_{t-1} h_t/\tau)$ driven by the drift of the stale factor relative to its own scale, with $h_t \propto \|(\hat L+\varepsilon I)^{-1/2}(L_t-\hat L)(\hat L+\varepsilon I)^{-1/2}\|_F$. Its regret bound needs $\varepsilon_0$ to grow with the refresh period $f$. This is the nearest "damping as a function of metric drift" rule, justified by operator error rather than by valley geometry.
3. **Wen et al. 2024/ICLR 2025, river-valley WSD, arXiv:2410.05192, §3.1.** This defines the river as a curved 1-D manifold. Its Assumption 2.4, "slow spinning of $v_d$", requires $\|\nabla v_d\|_{op} \le \kappa\gamma/(2\Delta)$ with $\kappa < 0.01$. That assumption is exactly the regime where the bend effect vanishes. The analysis covers GD/SGD only, with no preconditioner.

## Papers by topic

Closeness: **same** = states the mechanism; **partial** = shares the key ingredient(s); **adjacent** = related setting, different mechanism.

### 1. Curved valleys and preconditioning

| Paper | What it shows | Closeness |
|---|---|---|
| Wen, Li, Wang, Hall, Liang, Ma, *Understanding WSD: a river valley loss landscape perspective*, arXiv:2410.05192 (ICLR 2025) | The river is a 1-D manifold where $\nabla L \parallel v_d(\nabla^2 L)$. GD tracks the river and SGD oscillates around it. Assumption 2.4 bounds the spin of the river direction ($\kappa<0.01$). No preconditioner. | partial (curving allowed but assumed slow; no lagged metric) |
| Song, Baek, Ahn, Yun, *Through the River: schedule-free methods*, arXiv:2507.09846 | Toy river $\tfrac12(w_1w_2-1)^2 + \log(1+e^{-w_1})$, which is a curved hyperbola. SF-AdamW's $y_t$ oscillates around the river, and preconditioned sharpness $\lambda_1(P^{-1}H)$ sits at the stability threshold. Treats $P_t$ as "slowly varying". | adjacent (curved toy, but no offset or lag analysis) |
| Pagliardini, Ablin, Grangier, *AdEMAMix*, arXiv:2409.03137 (ICLR 2025) | On Rosenbrock, a slow momentum EMA (very old gradients) helps. Wen et al. cite it as a river-valley case. | adjacent (long memory in momentum helps on a curved valley; the opposite sign to the claim for the metric, worth reconciling) |
| Davis, Drusvyatskiy, Jiang, *GD with adaptive stepsize … fourth-order growth*, arXiv:2409.19791 (Math. Prog.) | Defines a "ravine" manifold and gives a near-linear rate with long adaptive steps. | adjacent |
| Transtrum, Machta, Sethna, *Geometry of nonlinear least squares … sloppy models*, arXiv:1010.1449 (PRE 2011); Transtrum & Sethna, arXiv:1201.5885; Transtrum arXiv:1207.4999 | LM is slow in narrow *curved canyons*. Geodesic acceleration adds a second-order correction for the canyon's bend, and the LM damping $\lambda$ trades GD against GN along the canyon. | partial (deterministic; the canyon curvature is the stated cause of slow progress; no stale metric) (abstracts only) |
| Song, Ahn, Yun, *Does SGD really happen in tiny subspaces?*, arXiv:2405.16002 (ICLR 2025) | Projecting onto the dominant Hessian subspace stalls training while the bulk carries progress. Conjectures an ill-conditioned valley. | adjacent |
| arXiv:2511.12558, *Training instabilities induce flatness bias in GD* | Leading Hessian eigenvectors rotate during instabilities ("rotational polarity"). | adjacent (measured axis rotation; no preconditioner) |

### 2. Stale or lagged preconditioners

| Paper | What it shows | Closeness |
|---|---|---|
| Khona et al., *SOAP, Muon, and Beyond*, arXiv:2607.20548, §5.4 | A stale SOAP eigenbasis causes oscillating gradient norms and loss spikes: damped at 621M, divergent at 8B. Refreshing every step is not enough without the current gradient; per-step QR plus $G_t$ fixes it and reaches Muon parity. KL-Shampoo accumulation is a second stabilizer. | partial (lag of the fitted axes empirically hurts at scale; mechanism is only "landscape changes rapidly") |
| Eschenhagen, Defazio, Lee, Turner, Shi, *Purifying Shampoo*, arXiv:2506.03595 | Grafting mainly fixes stale or mis-scaled eigenvalues. An adaptive eigenbasis refresh uses the off-diagonal residual of $\hat Q^\top L_t \hat Q$ (§4.1). Basis accuracy matters most early in training (§4.4). The paper explicitly does not tie staleness to landscape geometry; staleness in regret bounds is listed as open. | partial (the axis-lag measure is the empirical analogue of the "$c'$ in metric axes") |
| Nam & Ahn, *FOAM*, arXiv:2606.02365 | Adaptive damping plus EVD frequency for stale Shampoo. The operator gap $\propto (1-\beta^f)/\varepsilon_0^{(p+1)/p}$, and the regret has a staleness term $\propto 1/\varepsilon_0^2$ against an over-damping term $\varepsilon_0 D^2$, giving an interior optimum. | partial (closest "damping vs drift" result; regret and operator error, not a curved-valley offset) |
| Frans, Levine, Abbeel, *SPlus*, arXiv:2506.07254 (NeurIPS 2025), §4.1 | Stale Shampoo diverges when cached more than about 25–100 steps. The hypothesised cause is incoming gradients landing on stale low-magnitude (tail) axes. Instant-sign normalisation keeps the historical basis but removes historical magnitudes. | partial (the high-contrast × stale-axes interaction, as a stability rather than progress argument; heuristic) |
| Martens & Grosse, *K-FAC*, arXiv:1503.05671 | Factor and inverse refresh periods, plus LM-style damping adapted by the reduction ratio $\rho$. | adjacent (damping adapts to model-fit failure, which would capture a bend but is not analysed as one) |
| Zhang, Maes et al., *Understanding Adam requires better rotation-dependent assumptions*, arXiv:2410.19964 (NeurIPS 2025) | Adam degrades under random rotations of the loss, showing it depends on basis alignment. | adjacent (static misalignment, not lag) |

### 3. River-valley landscapes for LLMs

- Wen et al. 2024 and Song et al. 2025 are covered in §1.
- Cohen, Damian, Talwalkar, Kolter, Lee, *Central flows*, arXiv:2410.24206 (ICLR 2025): adaptive optimizers adapt to local curvature and implicitly regularise toward regions allowing larger steps. I did not verify whether the RMSProp central flow carries $\nu$ as a lagged state variable or treats curving rivers; the full text was too large to fetch. Closeness: adjacent.

### 4. Tracking drifting optima

| Paper | What it shows | Closeness |
|---|---|---|
| Widrow, McCool, Larimore, Johnson, *Stationary and nonstationary learning characteristics of the LMS adaptive filter*, Proc. IEEE 1976 | A moving minimum adds a "lag misadjustment" $\propto$ #weights / adaptation speed, against a noise misadjustment $\propto$ step size, giving an interior optimum. | partial (the canonical lag-vs-step trade-off; the drift is in the minimizer, not the metric) |
| RLS forgetting-factor tracking literature (e.g. Haykin, *Adaptive Filter Theory*; LMS-vs-RLS tracking comparisons) | Memory length $1/(1-\lambda)$ trades estimation noise against lag behind a time-varying system. RLS (a Newton-like fitted metric) can track *worse* than LMS. | partial (the "fitted second-order metric with memory tracks worse than a fresh first-order step" contrast; no valley geometry) (not read in full) |
| Cutler, Drusvyatskiy, Harchaoui, *Stochastic optimization under distributional drift*, arXiv:2108.07356 (JMLR 2023; NeurIPS 2021) | Splits the error into optimisation, noise and drift terms. Step decay can beat constant steps at low drift-to-noise. | adjacent |
| Sahu, Sarkar, Hogan, Wells, *Adapt or forget: Adam vs SGD in nonstationary optimization*, arXiv:2605.04269 | Adam's tracking floor has a drift term $\propto \Delta^2\varepsilon^2/(\alpha^2\mu^2)$, a $\beta_1$ memory-bias term, and a preconditioner-perturbation term $\propto(1-\beta_2)$. It does not model rotating curvature. | adjacent (lag decreases with lr here, unlike the claimed lr-proof offset) |
| arXiv:2601.12238, *Provable suboptimality of momentum SGD in nonstationary optimization* | Momentum amplifies drift lag, which grows without bound as $\beta\to1$ ("inertia window"). | adjacent |

### 5. Damping as a function of curvature drift

- FOAM (above) is the only rule found that sets damping from measured metric drift.
- K-FAC's LM rule adapts damping from the reduction ratio $\rho$, i.e. the observed failure of the quadratic model, not drift explicitly.
- Transtrum–Sethna tie damping and geodesic acceleration to canyon curvature in the deterministic least-squares setting.

None of these derives an optimal contrast $g^* \sim (\text{bend within memory})^2$.

## What would make the claim clearly distinct

- **Clearest separation from prior work:** the lr-cannot-fix result. Every tracking result above has lag *decreasing* in step size up to stability; here the wall-force offset sets a ceiling that lr does not lift.
- **Ties to the measurable quantity:** state $c'$ as (axis rotation of the fitted metric over its memory horizon) × (valley bend). Eschenhagen et al.'s off-diagonal residual of $\hat Q^\top L_t \hat Q$ is the existing measurement of the first factor.
- **Reconcile with AdEMAMix:** long *momentum* memory helps on Rosenbrock, while the claim is that long *metric* memory hurts. The toy should say why the two differ: momentum averages gradients, while the metric's frozen axes rescale them.
