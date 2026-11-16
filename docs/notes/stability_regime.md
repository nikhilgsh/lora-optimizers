# Stability regime of the Llama-3.2-1B / OpenMathInstruct-2 / r=256 LoRA runs

Question (from auto-lr, `~/auto-lr/docs/notes/regime_restriction.md`): is LoRA fine-tuning in this setting below the
stability edge, where auto-lr's mechanistic tail model applies?

## Setup

- Model and data: Llama-3.2-1B, OpenMathInstruct-2, LoRA rank 256, alpha 256, batch 32,768 tokens, constant rate.
- Operator: the Hessian $H$ of the mean supervised-token cross-entropy in the adapter parameters only (180M), on
  $n$ packed eval rows of 1,024 tokens. Lanczos with full reorthogonalisation, 16 steps
  (`scripts/diag/stability_regime.py`).
- Edges:
  - AdamW: the preconditioned sharpness $\eta\lambda_1(D^{-1/2}HD^{-1/2})$ against $(2+2\beta_1)/(1-\beta_1)=38$ at
    $\beta_1=0.9$, with $D$ Adam's bias-corrected denominator at the checkpoint (Cohen et al. 2022, arXiv 2207.14484,
    §2; the preconditioner is treated as frozen).
  - PoLoRA (`kl-diag-polar-lora`): no derived edge exists for a polar, magnitude-set update. The plain
    $\eta\lambda_1(H)$ is reported for reference only.
- Reading the numbers: $\lambda_{\max}$ is convex, so the top eigenvalue of an $n$-row sample average is biased upward
  in expectation. The in-sample value is an upper bound on the population value. The Ritz vector chosen on one row set
  and re-read on a disjoint one gives a lower bound.

## Results

Ratio to the edge, $\eta\lambda_1(D^{-1/2}HD^{-1/2})/38$, AdamW (files `results/stability_regime/<tag>.json`):

| run, step | rows $n$ | in-sample (upper bound) | held-out (lower bound) |
|---|---|---|---|
| lr 2e-4, step 2000 | 16 | 1.16 | 0.004 |
| lr 2e-4, step 2000 | 32 | 0.58 | 0.003 |
| lr 2e-4, step 2000 | 64 | 0.42 | 0.002 |
| lr 1e-4 (tuned), step 250 | 32 | 0.20 | 0.001 |

PoLoRA at lr 1e-2, $\eta\lambda_1(H)$: 0.59 in-sample and 0.54 held-out at step 2000; 0.57 and 0.55 at step 4000.

- The AdamW upper bound falls steadily with $n$, and the held-out values are 100–300 times smaller. The in-sample top
  direction is mostly sampling noise amplified by small Adam denominators, so the population value lies well below
  the in-sample one.
- AdamW at lr 2e-4 is below its edge: the tightest upper bound is 0.42. The tuned lr 1e-4 at step 250 is at most 0.20.
- PoLoRA's plain curvature reading agrees in and out of sample, so its top direction is real, but there is no edge to
  compare it with.

## Open

- The tuned-lr AdamW run is training to step 2000 (job 7483788). Reads at steps 1000 and 2000 at $n$ = 32 (that job)
  and $n$ = 64 (job 7483970) will show whether the ratio rises during training.
- The frozen-preconditioner edge ignores the change of $D$ between steps.
