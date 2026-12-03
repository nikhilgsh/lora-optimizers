# Experiment: real final-loss gradient of the d-side metric shape

**Status.** Design for audit; nothing run. Supersedes the per-band finite-difference design discussed in chat (only the
second half of the run, new per-band code, no in-setup noise floor).

## 1. Question

Is the damped inverse $Y_\theta=(\hat T+\theta I)^{-1}$ with $\theta=\theta_0$ of rule (15) (`nonmyopic_metric.md` §7)
a stationary point of the **real** final eval loss among nearby d-side shapes, at fixed per-side step norm? If not,
which way does the optimal shape lie? This replaces a derived justification of the shape, which no model on file
supplies (`model_hierarchy.md`, in progress), by a measurement of the objective's own gradient.

## 2. Objects

| symbol | meaning |
|---|---|
| $\hat T_s$ ($d_s\times d_s$) | polon's sketched gradient second moment of side $s$ (Nyström tracker) |
| $\theta_0$ | rule (15), `--damped_theta_rule boundary`, formed per side at each sketch refresh |
| $Y_{p,m}$ | $(\hat T+m\,\theta_0 I)^{-p}$: shape family; base point $p=1$, $m=1$ |
| $L_T(p,m)$ | eval loss at step $T=9000$ of a full run with metric $Y_{p,m}$ |
| $\eta^\star$ | learning rate tuned for the base point |

The per-side step is normalized to a fixed Frobenius norm by `merged_fro_step` for every $(p,m)$, so $p$ and $m$
change only the distribution of the step over directions (the shape), not its size.

## 3. Measured quantities

Central differences at the base point, all runs from step 0, seed 0, same data order, $\eta=\eta^\star$:

$$D_p=\frac{L_T(1+\kappa,1)-L_T(1-\kappa,1)}{2\kappa},\qquad D_m=\frac{L_T(1,10)-L_T(1,1/10)}{2\ln10}.$$

- $D_p<0$: gains should fall faster with $\tau$ than $1/\tau$; $D_p>0$: slower (toward the inverse square root).
- $D_m$ is the slope in $\log\theta$ over two decades: the order-of-magnitude question.
- Noise floor $\sigma_{\rm pair}$: $|L_T|$ difference between the base run and a same-seed rerun of it (GPU
  nondeterminism along a shared data order), measured in this setup.

**Why fixed $\eta$ is valid.** If $\eta^\star$ minimizes $L_T$ at the base point, the envelope theorem gives
$\mathrm d L_T^{\min}/\mathrm dp=\partial L_T/\partial p$ at $\eta^\star$: re-tuning $\eta$ for the perturbed shapes
changes the derivative only at second order. This needs $\eta^\star$ bracketed for the base point (Section 5).

## 4. Decision rule

A derivative is called zero when $|L_T(+)-L_T(-)|<2\sigma_{\rm pair}$, nonzero otherwise; each verdict reports
$|L_T(+)-L_T(-)|/\sigma_{\rm pair}$.

| outcome | conclusion |
|---|---|
| $D_p$, $D_m$ both zero | shape locally stationary in both directions; $\theta_0$'s order of magnitude justified locally |
| $D_m$ zero, and $L_T(1,10)$, $L_T(1,1/10)$ each within $2\sigma_{\rm pair}$ of base | insensitive to $\theta$ over two decades (deliverable 3) |
| $D_p$ nonzero | damped inverse not stationary; sign gives the direction of the exponent correction |
| $D_m$ nonzero | $\theta_0$ off; sign gives the direction |

## 5. Arms and cost

| arm | $p$ | $m$ | purpose |
|---|---|---|---|
| base | 1 | 1 | base point |
| base rerun | 1 | 1 | $\sigma_{\rm pair}$ |
| $p^+$, $p^-$ | $1\pm\kappa$, $\kappa=0.15$ | 1 | $D_p$ |
| $m^+$, $m^-$ | 1 | 10, 1/10 | $D_m$ |
| lr bracket (if not on disk) | 1 | 1 at $\eta^\star\times\{2/3,3/2\}$ | $\eta^\star$ interior |

- 6 runs (8 with the bracket) × 9000 steps × 2.15 s/step (polon seed1 reference log, 15,250 tok/s at
  32,768 tok/step; the registry's older 1.61 s/step is not used) = 32 (43) GPU-hours; one RTX PRO 6000 per run,
  ~5.4 h wall each, `--time` 8 h.
- Reuse check before submission: query `load_runs` for damped_placement=raw with the boundary rule at any lr, and
  for polon same-seed reruns at lr 0.12, to drop arms already on disk.

## 6. Code needed (CPU tests before any run)

1. `--damped_theta_scale m` (multiplies the boundary rule's $\theta_0$). Test: $m=1$ bitwise equal to the
   current path; $\theta$ logged as $m\theta_0$.
2. `--damped_power p` (applies $(\hat T+\theta I)^{-p}$ in the raw placement). Test: $p=1$ bitwise equal to the
   current path; on a tiny tensor, the applied metric equals the dense $(\hat T+\theta I)^{-p}$ to fp32 tolerance;
   step norm unchanged by $p$ under `merged_fro_step`.
3. A 30–60-step loss-slope smoke of $p^\pm$, $m^\pm$ against the base (global smoke rule).

## 7. Cross-check B (frozen prediction)

Before the runs: from checkpoint gradients at polon steps 2000/4500/7000/8500 (one GPU, ~2 h), the parent linearized
model's $P_{jj}$ profile, and from it predicted signs and sizes of $D_p$ and $D_m$, written to this file. A matches
B → B becomes a validated cheap estimator of shape derivatives; A contradicts B → B's premises (frozen $J$, $H$;
quadratic loss) fail for this question.

## 8. Premises and limits

| premise / limit | status |
|---|---|
| $\eta^\star$ at the base point is interior | to check (Section 5) |
| per-side step norm fixed for every $(p,m)$ | by `merged_fro_step`; to assert in test 2 |
| first-order: $\kappa=0.15$ and one decade each way are in the linear range | assumed; $D_m$ over two decades is a finite slope, read as such |
| one workload, one seed, one horizon | limit: the verdict is for Llama-3.2-1B, OpenMath, r256, 9000 steps |
| local, not global | limit: stationarity does not exclude a better shape outside the family $Y_{p,m}$ (e.g. the PPCA tail, raw vs whitened placement) |
| polon's $\delta$ floor | the interaction between `damped_placement raw` and polon's δ floor is to be stated from the code before running |
