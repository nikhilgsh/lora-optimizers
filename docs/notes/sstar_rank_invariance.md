# Rank dependence of the best merged step size

**Status.** That the best step size is independent of LoRA rank is measured (§1), not derived. §2–§3 are definitions and one exact condition. §4 measures the two sides of that condition on Qwen2.5-0.5B, the model on which the best step size drifts most, at about half the best step size. The same measurement on Llama-3.2-1B is running (§5). No explanation is offered (§6).

Optimizer: PoLoRA. Data: OpenMathInstruct-2. One seed throughout. "CF" is `shared_step_size_central_flow.md`, the data record.

## 1. What is measured

- $r$ is the LoRA rank and $T$ the number of training steps.
- $S$ is the size of one training step: the Frobenius norm of the change $B\,dA + dB\,A$ of a merged weight matrix, median over the adapted matrices.
- $L(S, r)$ is the eval loss after $T$ steps at step size $S$, and $S^*(r)$ the step size that minimises it.

**Llama-3.2-1B**, $S$ held constant, $T = 2000$ (CF §12.1):

| rank | $S = 0.018$ | $0.0255$ | $0.036$ | $0.051$ | $0.072$ |
|---|---|---|---|---|---|
| r16 | 0.4616 | 0.4583 | 0.4569 | 0.4576 | 0.4605 |
| r32 | 0.4515 | 0.4478 | 0.4462 | 0.4476 | 0.4519 |
| r64 | 0.4424 | 0.4381 | 0.4367 | 0.4380 | 0.4433 |
| r128 | 0.4358 | 0.4320 | 0.4310 | 0.4333 | 0.4384 |
| r256 | 0.4293 | 0.4253 | 0.4240 | 0.4268 | 0.4333 |

At every rank the loss is lowest at $S = 0.036$ and rises on both sides. A parabola in $\ln S$ through each row has its minimum at 0.038, 0.036, 0.035, 0.033, 0.033, which is $S^* \propto r^{-0.05}$.

**Qwen2.5-0.5B**, fixed learning rate, $T = 2000$: $S^*$ is 0.0101 at r16 and 0.0080 at r256, which is $S^* \propto r^{-0.08}$ from two ranks (CF §6.1).

## 2. Mean path and fluctuation

Noisy gradients make the weights fluctuate around a smoother trajectory, the **mean path**. The loss splits accordingly:

- $\bar L(S, r)$ is the eval loss on the mean path.
- $F(S, r) = L(S, r) - \bar L(S, r)$ is the **floor**, the loss that the fluctuation costs.

$L = \bar L + F$ is a definition. The mean path is not observed directly; two procedures approximate it. Averaging the weights over recent steps removes the fluctuation (Llama runs of §5); the average trails the weights by about 100 steps. Continuing the run for 500 steps at one tenth of the step size lets the fluctuation relax (**draining**; Qwen runs of §4); the run also progresses a little during the drain, which enlarges both the measured floor and the measured fluctuation.

A larger step travels further along the mean path in $T$ steps, so $\bar L$ falls as $S$ grows. A larger step also fluctuates more, so $F$ rises with $S$. Their sum has the minimum seen in §1.

## 3. The balance that sets the best step size

At a minimum of $L = \bar L + F$ inside the range of $S$,

$$\underbrace{-\frac{\partial\bar L}{\partial\ln S}}_{\text{gain}}(S^*, r) = \underbrace{\frac{\partial F}{\partial\ln S}}_{\text{added floor}}(S^*, r). \tag{1}$$

The **gain** is the loss saved on the mean path when $S$ is multiplied by $e$; the added floor is what the same change costs. Equation (1) needs only that both are smooth in $S$.

What (1) implies for rank depends on how each side varies with $S$:

- If the gain is $g(r)\,a(S)$ and the added floor is $f(r)\,b(S)$, with $a$ and $b$ the same at every rank, then $S^*(r)$ is rank-free exactly when $g(r)/f(r)$ is.
- If in addition $a \propto S^{\gamma}$ and $b \propto S^{\nu}$, and $g/f \propto r^{p}$, then $S^* \propto r^{\,p/(\nu-\gamma)}$.

Whether the two sides separate in this way, and the value of $\gamma$, have not been measured. A measured $p$ therefore says whether $S^*$ drifts and in which direction, not by how much.

## 4. The two sides on Qwen2.5-0.5B

Runs: fixed learning rate, 2000 steps and a 500-step drain, two learning rates per rank a factor 2 apart (CF §6.1). $S_{\rm lo}$ and $S_{\rm hi}$ are the mean step sizes over steps 1000–2000 of the two runs. All quantities come from saved adapters and logs.

- $F$ is the eval loss at step 2000 minus the eval loss after the drain, for the run at $S_{\rm lo}$.
- $D$ is the merged weights at step 2000 minus the merged weights after the drain, for the same run: the displacement that the drain removes.
- $P$ is the drained merged weights at $S_{\rm hi}$ minus those at $S_{\rm lo}$: the extra progress of the larger step.
- $\Delta L(P)$ is the drop of the eval loss from one end of $P$ to the other, on 24 eval batches. The gain is $\Delta L(P)/\ln(S_{\rm hi}/S_{\rm lo})$.
- $k_D$ is the second difference of the loss along $D$ on the same 24 batches, a direct curvature.

| | r16 | r32 | r64 | r128 | r256 | power of $r$, r16–r128 |
|---|---|---|---|---|---|---|
| $S_{\rm lo}$ | 0.0048 | 0.0048 | 0.0050 | 0.0047 | 0.0029 | $-0.01 \pm 0.02$ |
| $S_{\rm hi}$ | 0.0085 | 0.0082 | 0.0085 | 0.0080 | 0.0053 | |
| floor $F$ | 0.0016 | 0.0017 | 0.0021 | 0.0023 | 0.0017 | $+0.20 \pm 0.04$ |
| $\|D\|_F$ | 0.61 | 0.59 | 0.59 | 0.54 | 0.37 | $-0.05$ |
| $k_D$ | 0.0053 | 0.0060 | 0.0070 | 0.0076 | 0.0142 | $+0.18 \pm 0.01$ |
| gain | 0.0045 | 0.0049 | 0.0053 | 0.0062 | 0.0072 | $+0.15 \pm 0.01$ |
| $\|P\|_F$ | 10.0 | 8.9 | 8.3 | 7.7 | 5.7 | $-0.12$ |
| $\Delta L(P)/\|P\|_F$ | $2.6\times10^{-4}$ | $2.9\times10^{-4}$ | $3.3\times10^{-4}$ | $4.3\times10^{-4}$ | $7.7\times10^{-4}$ | $+0.25 \pm 0.03$ |

(`scripts/analysis/central_flow_arms.py`, output `results/real_river/central_flow_arms.json`. Powers are straight-line fits of the logarithm over r16–r128, whose step sizes agree within 8%; the $\pm$ is the standard error of that four-point fit. r256 ran at a step size $1.7\times$ smaller and is not in the fits.)

What the table shows, for r16–r128 at $S \approx 0.0048$:

1. **The floor and the gain both grow with rank**, as $r^{0.20}$ and $r^{0.15}$.
2. **Their quotient does not resolve a trend.** Floor over gain goes as $r^{+0.05 \pm 0.05}$, and between $0$ and $+0.10$ under the alternative definitions listed below.
3. **The displacements shrink slightly with rank while the loss changes over them grow.** $\|D\|_F$ and $\|P\|_F$ go as $r^{-0.05}$ and $r^{-0.12}$. The loss change per unit displacement along the progress grows as $r^{0.25}$, and the curvature measured along the removed displacement as $r^{0.18}$.

Items 1 and 3 are measurements and explain nothing. Item 2 is compatible both with (1) holding at a rank-free $S^*$ and with the measured drift of $S^*$ on this model; it cannot tell them apart.

Limits:

- Four ranks, one seed. Dropping one rank moves the powers within these ranges: floor 0.19 to 0.25, gain 0.13 to 0.16, $\Delta L(P)/\|P\|_F$ 0.19 to 0.28.
- The measurement is at $S_{\rm lo}$, about half of $S^*$ (0.008–0.010), and the gain is a finite difference over a ratio $S_{\rm hi}/S_{\rm lo}$ of 1.68–1.84 that varies with rank.
- The floor row is $F$, not $\partial F/\partial\ln S$. On these runs $F \propto S^{\nu}$ with $\nu$ between 0.85 and 1.05 (CF §6.1).
- Two eval sets are mixed: $F$ uses the eval loss of the training log, the gain and $k_D$ use 24 batches. The floor on those 24 batches is 0.0017, 0.0014, 0.0018, 0.0024 for r16–r128, a power of about $+0.17$ and not monotone.
- The gain from the eval losses of the training logs has power $+0.10 \pm 0.02$.
- $D$ and $F$ both include progress made during the drain; its size is not measured.
- This is the model on which $S^*$ drifts most. It says nothing yet about Llama.

## 5. The same measurement on Llama-3.2-1B [running]

Constant-$S$ runs at $S$ = 0.0255, 0.036, 0.051 for r16…r256, with the loss at averaged weights logged during training (`results/frob_ema/`, `results/frob_ema_l40s/`; analysis `scripts/analysis/frob_ema_arms.py`). They give $F(S, r)$ and $\bar L(S, r)$ around $S^*$, hence both sides of (1), their powers of $r$, and their dependence on $S$ (the $\nu$ and $\gamma$ of §3). The runs at $S = 0.036$ also save the final and the averaged weights, which give the displacement between them.

## 6. Open

1. The powers of $r$ of the gain and of the added floor on Llama, and whether each side separates into a function of $r$ times a function of $S$.
2. Why the floor and the gain grow with rank at all, and why at nearly the same power.
