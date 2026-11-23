<!-- Verbatim copy of the user's note "Polyak step size and SCF" (claude.ai chat artifact), pasted into the session on 2026-11-22. -->

# Schedule-Free + Polyak: a central-flow view

Nov 22, 2026 · @Nikhil Ghosh

Under a Polyak step, Schedule-Free's query point jiggles like SGD at step (1−β)γ, and the step settles where that jiggle's energy is a fixed fraction of the loss. One balance equation then sets the temperature, the batch scaling, the stability margin and a log-curvature penalty. It also shows that the correction term I\_t mostly measures jiggle, which suggests a cleaner parametrization.

## Setup

ScheduleFree+ with an SGD base. The paper uses Adam; see Caveats. Only x and z are stored; y is computed on the fly. Gradients are taken at y, steps are applied to z, and x (a running average of z, c\_t ≈ 1/t) is the model you ship.

```latex
y_t = \beta x_t + (1-\beta) z_t, \qquad z_{t+1} = z_t - \alpha_t\, g_B(y_t), \qquad x_{t+1} = (1-c_{t+1})\,x_t + c_{t+1}\, z_{t+1}
```

The step is computed, not chosen:

```latex
\alpha_t = \mathrm{warmup}_t \cdot \frac{\max\big(0,\; F_t + I_t\big)}{\hat e_t}, \qquad F_t = f_B(y_t), \qquad I_t = \beta\,\langle g_B(y_t),\; z_t - x_t\rangle
```

- **F\_t**: minibatch loss at y, with f\* = 0.
- **I\_t**: first-order estimate of f(z) − f(y). It comes from the convex Polyak bound for "gradient at y, step at z" (Oikonomou et al.).
- **ê\_t**: bias-corrected 10-step EMA of ‖g‖². For Adam it is √(π/2)·‖g‖₁.
- **warmup\_t**: a 0 → 1 ramp, the only step-size input.

Notation: γ is the realized step α\_t. G is the Gauss–Newton matrix, C the per-example gradient covariance, Σ\_y the covariance of y across runs ("the jiggle"), and A = ⟨G, Σ\_y⟩, twice the loss gap at y.

## Schedule-Free: y is SGD at step (1−β)γ

Eliminating z gives two exact relations. The query point y takes SGD steps of size η\_y = (1−β)γ, plus a drift β·ẋ from the moving average. And x averages y over roughly the last (1−β)t steps.

```latex
y_{t+1} - y_t = -(1-\beta)\gamma\, g_B(y_t) + \beta\,(x_{t+1} - x_t), \qquad t\,\dot x = \frac{y - x}{1-\beta}
```

In a direction of curvature λ with (1−β)t·η\_y·λ ≫ 1, the drift is negligible for fluctuations. So y jiggles exactly like SGD at η\_y, z jiggles 1/(1−β) times more, and x's jiggle decays:

```latex
\delta y_{t+1} \approx (I - \eta_y G_B)\,\delta y_t - \eta_y \xi_t, \qquad \Sigma_z \approx \frac{\Sigma_y}{(1-\beta)^2}, \qquad \mathrm{gap}_x \propto \frac{1}{B(1-\beta)\,t}
```

The central flow takes the curvature penalty at the query point:

```latex
\dot{\bar z} = -\gamma\Big[\nabla L(\bar y) + \tfrac12 R(\bar y)[\Sigma_y]\Big], \qquad \dot{\bar x} = c(t)\,(\bar z - \bar x), \qquad \dot\Sigma_y = \eta_y\Big[-T_{\eta_y,B}(\bar y)[\Sigma_y] + \tfrac{\eta_y}{B}\, C(\bar y)\Big]
```

- **Sharp directions.** y sits on the valley floor. The edge of stability is at (1−β)γλ = 2, so there is about 10× more headroom at β = 0.9.
- **Flat directions (slope a).** The drift dominates. x moves at γa/2 for any β.
- **Decoupling.** Speed is set by γ. Temperature (τ\_y = (1−β)γ/B) and stability are set by (1−β)γ. SGD ties all three to one η. Raising β cools y without slowing the river.
- **Loss gaps.** ½A at y, constant in t. ½A/(1−β)² at z. O(1/t) at x, independent of γ.

## The Polyak balance equation (★)

The step settles where signal plus jiggle energy uses up the current loss. The 10-step EMAs average over minibatches and jiggle, so in the flow γ = N̄/D̄, with both computed under Σ\_y.

**Numerator.** The jiggle enters twice. Once through the loss gap in F, and once through I, because the gradient's δy term is correlated with δ(z − x) ≈ δy/(1−β).

```latex
\bar N = N_0 + \kappa_\beta A, \qquad N_0 = L(\bar y) + \beta\langle \nabla L(\bar y),\, \bar z - \bar x\rangle, \qquad \kappa_\beta = \tfrac12 + \tfrac{\beta}{1-\beta}
```

**Denominator.** It is the mean gradient plus noise. The noise part obeys a fluctuation–dissipation identity: stationarity of E‖δy‖², where each step's pull (2η\_y A) balances its kick (η\_y² × noise). It holds in every regime, because it is the trace of the stationary covariance equation T\[Σ\_y\] = τ\_y C.

```latex
\bar D = \|\nabla L(\bar y)\|^2 + \underbrace{\tfrac1B \operatorname{tr} C + \operatorname{tr}\,\mathbb E_B[G_B \Sigma_y G_B]}_{=\;2A/\eta_y}
```

**Balance.** Setting γD̄ = N̄ with η\_y = (1−β)γ:

```latex
\gamma\,\|\nabla L(\bar y)\|^2 \;+\; \frac{3-\beta}{2(1-\beta)}\,\langle G, \Sigma_y\rangle \;=\; N_0 \qquad (\star)
```

Read it as a budget: the current loss N₀ is split between signal (first term) and jiggle (second term). More jiggle raises the denominator faster than the numerator, so the step falls. Polyak therefore acts as a thermostat. A(γ) increases with γ and has a pole at the edge of stability, so (★) has a unique root strictly inside the stable region.

## What (★) implies

The learning rate is replaced by a rule: the step stays stable, scales with batch size, and runs at a temperature that is a fixed fraction of the loss.

| Consequence | Statement | When |
| --- | --- | --- |
| Stability | The step settles strictly inside the edge; there is no LR to pick too large | always |
| Batch scaling | γ = (N₀/‖∇L‖²)/(1 + B\_noise/B), B\_noise = ((3−β)/4)·tr C/‖∇L‖². So γ ∝ B below B\_noise, flat above, and τ\_y does not depend on B | stable regime |
| Temperature | gap\_y = ((1−β)/(3−β))·N₀: 1/3 at β = 0, 1/21 at β = 0.9 | noise-dominated |
| Curvature penalty | Polyak: ∇\[L + ε\_β N₀ log tr G\], ε\_β = (1−β)/(3−β). Fixed step: ∇\[L + (τ\_y α/4) tr G\] | C = αG, stable regime |

- **Batch scaling** uses A = ½τ\_y tr C in the stable regime (from Σ\_y = ½τ\_y 𝓛⁻¹\[C\]). The denominator measures gradient noise, so linear scaling below the noise scale is built in.
- **The temperature stops being a hyperparameter.** Polyak sets the jiggle energy to a fixed fraction of the loss. That ratio is dimensionless, so it transfers across models, batch sizes and gradient-scale drift; a raw LR does not.
- **Log-trace penalty.** Polyak shrinks the step in sharp regions (γ ∝ 1/tr G), which holds the jiggle energy constant. The push becomes ∇tr G / tr G. It is scale-invariant, and its price falls with the loss: about ε\_β·ln 2 of the loss per halving of tr G.

## Why Polyak needs Schedule-Free

Polyak decides how hot to run (jiggle ∝ loss); Schedule-Free decides where that heat is felt (at y, not at the shipped x).

|  | SF alone (fixed γ) | Polyak alone (β = 0) | SF + Polyak |
| --- | --- | --- | --- |
| Who sets the temperature | you (γ, B, β) | the loss: gap = L/3 | the loss and β: gap\_y = ((1−β)/(3−β))·L |
| Gap at the shipped point | O(1/t) at x | L/3, permanent | O(1/t) at x |
| Batch scaling | none | automatic | automatic |
| Speed vs temperature | decoupled by β | tied | decoupled by β |
| Edge of stability | (1−β)γλ = 2 | step backs off by itself | both |

- **Without averaging**, f\* = 0 leaves the shipped iterate at gap L/3 forever (a 2.0-nat mean process ships at about 2.67). Removing that gap needs the true f\* or a decaying multiplier, and both are tuned quantities.
- **With Schedule-Free**, the shipped gap does not depend on γ, so f\* = 0 is the right choice. It keeps the step roughly constant, which is what Schedule-Free wants. A good f\* estimate would instead turn Polyak into a decay schedule.

## The correction term I\_t, and a proposed fix

I\_t is meant to estimate a mean quantity, β⟨∇L, z̄ − x̄⟩. In steady state it mostly measures the jiggle, because both of its factors contain δy:

```latex
\mathbb E[I_t] = \underbrace{\beta\langle \nabla L(\bar y),\, \bar z - \bar x\rangle}_{\text{intended}} \;+\; \underbrace{\frac{\beta}{1-\beta}\, A}_{\approx\, 9A \text{ at } \beta = 0.9}
```

That term cancels (1+β)/4 ≈ 48% of the denominator's restoring force (2A/(1−β) = 20A). Three consequences follow, and β fixes none of them:

- **Step noise.** I\_t is a product of two noisy factors, one of them 10× noisier than y.
- **A nearby pole.** A step multiplier m runs away at m\* = 4/(1+β) ≈ 2.1, against 4/(1−β) = 40 without I\_t. Near the pole, step-estimate errors are amplified about 1.9×.
- **Heat via β costs speed.** At fixed temperature, γ = η\_y/(1−β), so β sets the speed per unit of heat.

**Fix.** Drop I\_t and set the temperature with an explicit multiplier. Without I\_t, the noise-dominated balance gives a temperature ρ:

```latex
\rho \;=\; \frac{\mathrm{gap}_y}{N_0} \;=\; \frac{m(1-\beta)}{4 - m(1-\beta)} \qquad\Longleftrightarrow\qquad m = \frac{4\rho}{(1-\beta)(1+\rho)}
```

This leaves two dimensionless knobs. ρ sets the temperature and can be measured with a split-batch gradient-noise estimate. β sets the speed per unit of heat and the averaging window. Setting m = 2/(2−β) (1.82 at β = 0.9) reproduces SF+'s late-training operating point exactly.

| Linear regression, β = 0.9 | SF+ (with I\_t) | No I\_t, m = 2/(2−β) |
| --- | --- | --- |
| Restoring force cancelled | 48% | 5% |
| Runaway multiplier (in use) | 2.1 (1.0) | 40 (1.82) |
| gap\_y/L\*, flow-style step, B = 8 | 0.048 | 0.048 |
| Step η\_yλ₁, B = 8 | 0.231 | 0.231 |
| Step-size CV, B = 1 | 0.44 | 0.21 |
| Realized gap vs prediction, B = 1 / B = 8 | +81% / +15% | +18% / +7% |

What the fix changes early in training is unknown. While signal dominates, the mean part of I\_t is negative along rivers and brakes the step, whereas the fix is about 1.8× more aggressive there. One option is to ramp m from 1 alongside warmup. This needs a small-network ablation.

## Numerical checks

On two toy problems the central flow and (★) match ensembles of 200–2,000 runs to within a few percent, when every run uses the ensemble-averaged step the flow assumes.

| Check | Setting | Predicted | Measured |
| --- | --- | --- | --- |
| η\_y·S at equilibrium | valley uv = 1, label noise, β = 0.9, B = 1 | 0.091 | 0.090 (flow), 0.091 (runs) |
| η\_y·S at equilibrium | same, B = 8 | 0.552 | 0.551, 0.548 |
| Penalty ∝ loss | same, constant +0.125 added to the loss | η\_y·S 0.174 | 0.172, 0.173; drift to the flat point about 3× faster |
| gap\_y/L\* | linear regression, β = 0.9, B = 1–512 | 0.048 | 0.048–0.051 |
| gap\_y/L\* | same, β = 0, B ≤ 64 | 0.333 | 0.333–0.336 |
| gap\_z/L\* | same, β = 0.9 | 4.76 | 4.75–4.77 |
| gap\_y/L\* with multiplier m | β = 0.9, B = 8, m = 0.5 → 1.9 | 0.016 → 0.487 | 0.017 → 0.488; m = 2.3 > m\* diverged |

When each run uses its own noisy EMA step, the jiggle comes out 7–80% above the prediction. The excess grows with smaller batches and is larger with I\_t.

## Caveats and open questions

- **SGD base only.** For Adam, a frozen preconditioner P carries over with ‖∇L‖² → ∇LᵀP⁻¹∇L. Adam's v tracking the jiggle, and inner momentum, would shift the constants (3−β, κ\_β, m\*).
- **Timescale separation.** "y is SGD at η\_y" needs (1−β)²γλt ≫ 1. It fails for moderately flat directions early in training. There the full (δx, δz) covariance is needed, and x keeps y's jiggle.
- **The flow assumes a deterministic step.** Per-run EMA noise inflates the jiggle (see Checks).
- **Averaging weights.** SF+ weights x by t^r·γ\_max², where γ\_max is a running max of a noisy step. Weighting by t^r·warmup² lowered the shipped gap by 21% at B = 1 in the toy, and made it insensitive to a step spike.
- **β schedule.** Balancing heat (∝ 1−β) against shipped noise (∝ 1/((1−β)t)) suggests a horizon-free 1−β\_t ∝ t^(−1/2). This is back-of-envelope.
- **Optimal temperature is unknown.** The theory gives a direct dial (ρ), not its best setting.
- **No network validation yet.** All checks are on toys.

## Addendum: same-minibatch bias of the per-run Polyak step

*Added after the verbatim note; measured with `scripts/theory/sf_polyak_cold_diag.py` (results in `results/toy_sf/cold_diag.json`), linear regression with d = 10, λ from 0.5 to 2, σ = 1, β = β_p = 0.9, f\* = 0, 30k steps, 64 replicas.*

**Result.** With per-run EMA steps as implemented in `lora_playground/schedule_free.py`, SF+ (I\_t on, m = 1) runs **cold** at small batch, the opposite sign to the Checks paragraph above:

| variant | gap\_y/L\*, B = 1 | B = 8 | B = 64 |
| --- | --- | --- | --- |
| prediction (★) | 0.0476 | 0.0476 | 0.0476 |
| SF+ per-run (I on, m = 1) | 0.020 | 0.042 | 0.047 |
| I-free per-run, m = 2/(2−β) | 0.051 | 0.048 | 0.047 |
| SF+, I\_t from the exact gradient | 0.045 | 0.045 | |
| SF+, one ensemble-mean step shared by all runs | 0.049 | 0.048 | |

**Mechanism (fits the data; not yet derived separately).** The step size and the step use the same minibatch. Through the numerator EMA, α\_t contains (1−β\_p) m β ⟨g\_t, z − x⟩/ê, and multiplying by the step −α\_t g\_t leaves a mean drift

$$
\mathbb E[\Delta z] \ni -\frac{(1-\beta_p)\, m\, \beta}{\hat e}\, \mathbb E[g g^\top]\,(z - x),
$$

which pulls z toward x with weight from the noise covariance C/B and damps the jiggle. The frozen-step flow behind (★) omits this term, which is why the ensemble-mean step reproduces (★) and per-run steps do not. Cutting the same-batch link (exact-gradient I\_t, or a shared step) restores the prediction. The I-free variant has no ⟨g\_t, z − x⟩ term and matches (★) at every batch size.

**Ruled out.** The max(0, ·) clip (after the EMA only 1.2% of steps clip at B = 1, and a positive floor changes nothing); a transient (10× more steps gives the same gap); the EMA itself (removing it makes SF+ colder or divergent).

**Open discrepancy.** The Checks paragraph reports per-run steps 7–80% *above* the prediction, larger with I\_t. Neither the wrapper nor any variant above reproduces that sign; an I\_t from a fresh minibatch gives +30% at B = 1. The per-run implementation behind that paragraph must differ in some detail not identified here.

**Consequences.**
- The bias scales with the noise share of g, so it fades at large batch (−2% at B = 64); the LLM runs at B128 with gradient accumulation should sit close to (★).
- ScheduleFree+ (arXiv 2605.19095, §5) already requires the weight at step t to be independent of the sampling noise at t. A Polyak scalar built only from statistics up to t − 1 (`--sf_polyak_lag on`) satisfies that and should remove the bias; its toy check is pending.
