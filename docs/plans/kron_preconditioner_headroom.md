# How much does the diagonal $Q\otimes P$ lose? — plan

## Question

PoLoRA's large-side preconditioners $P$ ($d_{out}$) and $Q$ ($d_{in}$) are diagonal, fitted by the log-det (KL) divergence to the weight-gradient second moment $\overline{\Sigma}=\mathbb{E}[\mathrm{vec}(G)\,\mathrm{vec}(G)^\top]\approx Q\otimes P$, observed only through the factor gradients $g_A=sB^\top G$, $g_B=sGA^\top$. How much does the diagonal restriction cost, does that cost reach the update, and what cheaper structure recovers it?

## Measurement: held-out NLL of Kronecker fits

At a frozen checkpoint, sample minibatch gradients $G_s$ of the base weights (layers 3, 14, 25; all 7 projections), fit $(P,Q)$ on 64 samples, score on 32 held-out samples by

$$\mathrm{NLL}(P,Q)=\tfrac12\Big[\tfrac{\log\det\widetilde P}{d_{out}}+\tfrac{\log\det\widetilde Q}{d_{in}}+\log\tfrac{\operatorname{mean}_s \operatorname{tr}(\widetilde P^{-1}G_s\widetilde Q^{-1}G_s^\top)}{d_{out}d_{in}}\Big]$$

(nats per gradient entry, at the optimal overall scale; $\widetilde X = X/\lambda_{\max}(X)+\delta I$, the optimizer's relative damping). Differences in expected NLL equal differences in $\mathrm{KL}(\mathcal N(0,\overline{\Sigma})\,\|\,\mathcal N(0,Q\otimes P))$. Fits: `identity`, `diag_obs` (the method's estimator, run to its fixed point on the batch), `dense_obs` (same estimator, dense), `dense_full` (dense matrix-normal MLE on the full $G$). Script: `scripts/diag/kron_headroom.py`; summary: `scripts/diag/kron_headroom_summary.py results/kron_headroom/<run>.json`.

Gaps (module-averaged, each model at its best $\delta\in\{10^{-4},10^{-3},10^{-2}\}$; single seed; Qwen2.5-1.5B / OpenMathInstruct-2, `precond=factorwise` checkpoints of `e2_precond_qwen25_openmath_r{16,256}_postfix_h200`):

| checkpoint | identity $-$ diag | diag $-$ dense (factor grads) | dense (factor grads) $-$ dense (full $G$) | share of reachable gain left by diag |
|---|---|---|---|---|
| r=256, step 9000 | 0.790 | 0.561 | 0.063 | 0.465 |
| r=256, step 1000 | 0.784 | 0.574 | 0.063 | 0.472 |
| r=16, step 9000 | 0.772 | 0.175 | 0.457 | 0.476 |

Regenerate: `python3 scripts/diag/kron_headroom_summary.py results/kron_headroom/qwen_openmath_*.json`.

Readings (single model, single corpus):
- The diagonal restriction, not the factor-gradient observation, is where the method loses at r=256.
- The gap does not move between step 1000 and step 9000, so the structure of $\overline{\Sigma}$ appears set by the base model and data rather than the adapter.
- At r=16 the total gap is unchanged, but the factor gradients cannot reach it: $N$ samples give a dense estimate of rank at most $rN$, below $d$.
- The optimizer's own trained diagonal matches the offline `diag_obs` fit to 0.001 nats/entry on average, so the offline estimator reproduces the code.

Caveat: better KL is not a better step. The update is $D_A=C_B^{-1/2}\,\mathrm{msign}(C_B^{-1/2}\hat M_A Q^{-1/2})\,Q^{-1/2}$; with $Q^{-1/2}=U\Lambda^{-1/2}U^\top$ and msign's orthogonal equivariance, $D_A = C_B^{-1/2}\,\mathrm{msign}(C_B^{-1/2}\hat M_A U\Lambda^{-1/2})\,\Lambda^{-1/2}U^\top$. Only the overall scale of $Q$ drops out; both the basis $U$ and the spectrum $\Lambda$ change the step.

## Plan, in priority order

1. **Does a better $(P,Q)$ give a better step?** (gates 3–4) `scripts/diag/kron_onestep.py`: from the checkpoint's momentum, build $D_A,D_B$ for each $(P,Q)$ variant, rescale each to spectral norm 1, move the selected modules by $c\cdot\mathrm{lr}$, and line-search held-out loss over $c$. Primary metric: first-order decrease $\langle \overline G_{\text{eval}},\Delta W\rangle$ against the 32-batch held-out mean gradient (a single held-out batch is dominated by its own gradient). Variants: identity, trained diagonal, `diag_obs`, `dense_obs`, `dense_full` (dense also at $\delta=10^{-2}$), diag + rank-$k$.
2. **Where the $d\times d$ gap sits.** Same script, structure section: one side dense and the other diagonal (joint MLE); diag + rank-$k$ built from the eigen-directions of $D^{-1/2}P_{\text{dense}}D^{-1/2}$ with the largest per-direction KL $f(\lambda)=\lambda-1-\log\lambda$, $k\in\{1,4,16,64,256\}$; 128-wide diagonal blocks (Qwen2.5-1.5B head_dim); and a diagonal in a STALE eigenbasis (`--basis_ckpt`: $U$ from the step-1000 dense fit, diagonal refit at step 9000) — the "refresh the basis rarely" design.
3. **Build the cheapest structure that closes the gap** into `CurvatureWhitenLoRA` and compare against the diagonal in a short training run at r=256, with dense $(P,Q)$ as the ceiling reference. Only if (1) is positive.
4. **Choose $U$ by the step, not by $\overline{\Sigma}$** (ARO-style, arXiv 2602.09006: basis chosen to maximize the instantaneous loss-decrease rate of the base rule, recomputed every step from momentum). Only if (1) shows better KL does not give a better step.
5. **Low rank.** At r=16 the headroom needs an occasional full base-weight gradient to estimate $(P,Q)$. Low priority.

Parked: fitting $(P,Q)$ offline to maximize a held-out decrease (overfits a local criterion); spectrum-preserving updates (Pion arXiv 2605.12492, POET arXiv 2506.08001), which address a different question.

## Limits of the evidence

One model and corpus (Qwen2.5-1.5B / OpenMathInstruct-2), one seed, three layers. The only saved r=256 checkpoints are `precond=factorwise`; the fits re-estimate $(P,Q)$ at frozen $(A,B)$, so the training arm enters only through where $A,B$ ended up. The dense fits pick the smallest $\delta$ in the grid in all 21 modules and still overfit slightly (held-out 0.08 above fit), so the diag-vs-dense gap is, if anything, understated.
