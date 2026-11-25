# Polon initialization: the scale of $A_0$ and the metrics at the start of training

Data as of 2026-11-24. Measurements come from one single-seed polon run, and statistics over adapters are medians over its LoRA pairs.

| Setting | Value |
|---|---|
| Model and data | Llama-3.2-1B on OpenMathInstruct-2 (`packed_v1.1`) |
| LoRA | rank $r = 256$, $\alpha = r$, all linear layers (112 pairs), PEFT initialization ($A_0$ Kaiming-uniform, $B_0 = 0$) |
| Training | 128 sequences per step, 1125 steps, peak learning rate $\eta = 0.2$ with no warmup, seed 0 |
| Metric | diagonal plus rank-256 part, first refresh of the rank part at step 200 (`--lowrank_refresh_warmup` off) |

**Summary.**
- After one step, the scale of $A_0$ only decides how polon's merged step is split between moving $A$ and moving $B$. At the default scale the split is very lopsided, so the early phase is close to training $B$ with $A$ frozen.
- A closed-form rescaling of $A_0$ balances that split from the second step on. A sweep is prepared to test it.
- The metrics $P$ and $Q$ need no special initialization. $Q$ is not used at step 1, and its diagonal is essentially determined from step 2. The rank part of the metric is what arrives late.
- A second, conditional proposal shapes $A_0$ itself in the metric, so that the early $B$-only phase already uses polon's input geometry.

## 1. Polon in brief

A LoRA pair has $A\in\mathbb R^{r\times d_{in}}$ and $B\in\mathbb R^{d_{out}\times r}$, with $W = W_0 + \gamma BA$ and $\gamma = \alpha/r = 1$ here.

With $G = \partial L/\partial W$, the factor gradients are $G_A = B^\top G$ and $G_B = GA^\top$, and $\widehat M_A$, $\widehat M_B$ are their momenta.

$P$ (output side) and $Q$ (input side) are diagonal-plus-low-rank models of the gradient second moment, $\mathbb E[\operatorname{vec}G\operatorname{vec}G^\top]\approx Q\otimes P$, fitted by moving averages from $G_B$ and $G_A$ and normalized to maximum 1.
With $\operatorname{msign}(X) = (XX^\top)^{-1/2}X$, polon's directions are
$$
D_A = \operatorname{msign}\big(\widehat M_A Q^{-1/2}\big)\,Q^{-1/2}, \qquad D_B = P^{-1/2}\operatorname{msign}\big(P^{-1/2}\widehat M_B\big) .
$$
The merged Frobenius rule normalizes them, $\mathrm dA = D_A/\|D_A\|_F$ and $\mathrm dB = D_B/\|D_B\|_F$, and takes one shared step size
$$
s = \frac{\eta}{\gamma\,\|B\,\mathrm dA + \mathrm dB\,A\|_F}, \qquad \Delta A = -s\,\mathrm dA, \qquad \Delta B = -s\,\mathrm dB .
$$

## 2. The first two steps

Training starts from $B_0 = 0$ and $P_0 = Q_0 = \epsilon I$ with $\epsilon = 10^{-12}$. $G_t$ is the weight gradient at step $t$.

**Step 1.**
- $G_A = B_0^\top G_1 = 0$, so $\mathrm dA = 0$, and $Q$ stays at the identity after normalization. $Q$ is not used at this step.
- $G_B = G_1A_0^\top$, so $P_1 \propto \operatorname{diag}(G_1A_0^\top A_0G_1^\top)$, the output-side gradient energy seen through the random row space of $A_0$.
- With $O_1 = \operatorname{msign}(P_1^{-1/2}G_1A_0^\top)$, which has orthonormal columns, the step is Muon on the output-whitened gradient restricted to the row space of $A_0$:
$$
\Delta W_1 = -\eta\,\frac{P_1^{-1/2}O_1A_0}{\|P_1^{-1/2}O_1A_0\|_F}, \qquad \|B_1\|_F = s_1 = \frac{\eta}{\gamma\,\|\mathrm dB\,A_0\|_F} .
$$

**Step 2.**
- $G_A = B_1^\top G_2\propto O_1^\top P_1^{-1/2}G_2$, so the input metric becomes a one-batch estimate weighted by the output directions chosen at step 1:
$$
Q_2 \propto \operatorname{diag}\big(G_2^\top P_1^{-1/2}O_1O_1^\top P_1^{-1/2}G_2\big) .
$$
- With $\tilde G_2 = P_1^{-1/2}G_2Q_2^{-1/2}$, the first step of $A$ in whitened coordinates is $D_AQ_2^{1/2}\propto\operatorname{msign}(O_1^\top\tilde G_2)$, the polar factor of the whitened gradient projected onto step 1's output frame.
- $Q$ depends on $B$ through $O_1$. This is the circularity between the input metric and the factors, and Section 4 measures how much it matters.

## 3. The scale of $A_0$

**The scale is a gauge choice.** The rescaling $(A,B)\mapsto(cA, B/c)$ leaves $W$ unchanged, and msign together with the max-normalization of $P$ and $Q$ makes $P_1$, $Q_2$, $\mathrm dA$ and $\mathrm dB$ independent of $c$.

Scaling $A_0$ by $c$ divides $B_1$ by $c$, so after one step the two initializations differ exactly by this rescaling.

The step size still depends on $c$, because the two terms of $B\,\mathrm dA + \mathrm dB\,A$ scale as $1/c$ and $c$. The scale of $A_0$ therefore sets how the step is split between moving $A$ and moving $B$.

**Proposition 1 (balanced initial scale).** Let $A_0$ have i.i.d. entries of variance $\sigma^2$, so that $A_0A_0^\top\approx\sigma^2d_{in}I_r$. Scaling $A_0$ by
$$
c^2 = \frac{\eta}{\gamma\,\sigma^2d_{in}\sqrt r}
$$
makes $\|cA_0\|_F = \|B_1\|_F$, and hence makes the $A$ term and the $B$ term of the step-2 merged update comparable in norm.
For the Kaiming-uniform initialization, $\sigma^2 = 1/(3d_{in})$ and the scale is $c^2 = 3\eta/(\gamma\sqrt r)$, so $c\approx0.19$ in this run.

*Proof.* With unit-Frobenius $\mathrm dB$, $\|\mathrm dB\,A_0\|_F\approx\sigma\sqrt{d_{in}}$ and $\|A_0\|_F\approx\sigma\sqrt{d_{in}r}$. After scaling, $\|B_1\|_F = \eta/(\gamma c\sigma\sqrt{d_{in}})$, and setting it equal to $c\sigma\sqrt{d_{in}r}$ gives the formula.
The two terms of the step-2 update have norms of about $\|B_1\|_F/\sqrt r$ and $\|cA_0\|_F/\sqrt r$, which are then equal. ∎

**The default scale.** At $c=1$ the ratio of the $A$ term to the $B$ term at step 2 is $3\eta/(\gamma\sqrt r)\approx0.04$, so the early phase is close to training $B$ with $A$ frozen.
The imbalance fades by itself as $\|B\|_F/\|A\|_F$ grows toward 1, which takes on the order of a hundred steps in this run.

**Why a lasting effect is possible.** Merged Frobenius steps give both factors the same path length, $\|\Delta A_t\|_F = \|\Delta B_t\|_F = s_t$, and the trained factors satisfy $\|B\|_F\approx\|A-A_0\|_F$ throughout the run.

$A_0$ itself is never removed, and at the end of training it still makes up about a fifth of the squared norm of $A$, measured with the regenerated $A_0$. A smaller $A_0$ leaves less of this random component in the final adapter.

**Balance results that do not apply.** Rhee, Simon and Karkada (arXiv 2606.30509) show that Muon conserves $\sqrt{B^\top B}-\sqrt{AA^\top}$ once the factors are aligned, which gives balanced factors from a vanishing initialization of both.
LoRA's initialization is maximally imbalanced, and in the polon run that quantity is neither conserved nor driven to zero. It halves while $B$ grows from zero and then stays.

**Related analyses.**
- Pang et al. (arXiv 2606.00340) solve two GD steps of a square two-layer linear network exactly. With a fixed total learning rate, an unequal split between layers is optimal after one step and an equal split becomes locally optimal after two.
  - In polon the first step is all $B$ by construction, and the balanced scale equalizes the split from step 2.
  - Their setting (balanced orthogonal initialization, GD, square layers, no noise) differs from ours in every respect, so this is an analogy.
- NoRA (arXiv 2608.31036) rescales each column of $A$ to unit norm, motivated by AdamW, where the scale of $A$ acts as a learning rate.
  - At $r=256$ the column norms of a random $A_0$ already agree to within about 9%, so NoRA-init is nearly a uniform rescaling.
  - The merged Frobenius rule fixes $\|\Delta W\|_F$, which removes the learning-rate effect of that rescaling. Only the split effect of Proposition 1 remains.

## 4. The metrics at the start of training

**$P$ and $Q$ need no special initialization.** $Q$ is not used at step 1, because $\mathrm dA=0$ there. From step 2 on, the tiny prior $\epsilon$ and the max-normalization let a single batch determine $Q$.
$P$ is informative from step 1, since it is fitted from $G_1A_0^\top$ and $A_0$ is random but nonzero.

**What the step-2 metric already knows.** A 3-step run of the same configuration saved the metric after each step. Two statistics compare it with the metric at later checkpoints:
- the correlation of the log-diagonal of $Q$ with its step-2 value.
- the isotropy $\iota(C) = (\operatorname{tr}C)^2/(r\operatorname{tr}C^2)$ of $C = A^\star QA^{\star\top}$ for a factor $A^\star = \operatorname{msign}(RQ_2^{1/2})Q_2^{-1/2}$ built to be exactly isotropic in the step-2 metric ($R$ random). $\iota=1$ means perfectly isotropic.

| Statistic, against the metric at step | 112 | 562 | 1125 |
|---|---|---|---|
| correlation of the log-diagonal of $Q$ with step 2 | 0.83 | 0.79 | 0.79 |
| $\iota$ of $A^\star$ | 0.87 | 0.20 | 0.23 |
| $\iota$ of a random Gaussian factor | 0.43 | 0.12 | 0.12 |
| $\iota$ of the trained $A$ | 0.50 | 0.50 | 0.52 |

- The diagonal of $Q$ is essentially known from step 2.
- The drop after step 112 comes from the rank part of the metric, which stays the identity until its first refresh at step 200. Its stored eigenvalues are exactly 1 before the refresh and spread over more than two decades after it.
- The circularity of Section 2 therefore matters for the rank part, not for the diagonal.
- `--lowrank_refresh_warmup`, which also refreshes the rank part at steps 1, 2, 4 and so on, already removes that gap. New polon launchers enable it, but the reference run does not.

## 5. Shaping $A_0$ in the metric (conditional proposal)

**Motivation.** While the step is mostly the $B$ term, $\Delta W\approx P^{-1/2}OA_0$, and its input side is the random row space of $A_0$ with Euclidean geometry. Polon's input metric $Q$ is then effectively absent.

If instead $A_0 = c\,\operatorname{msign}(RQ^{1/2})Q^{-1/2}$, the input side of the $B$ term becomes $Q^{-1/2}\Pi Q^{-1/2}$, where $\Pi$ is a random rank-$r$ projector in whitened coordinates. That is the input-side power polon uses once $A$ moves.

The table in Section 4 shows that such an $A_0$ stays nearly isotropic until the rank part of the metric arrives, which covers the $B$-dominated phase.

**Procedure (a zeroth step on one batch, no weights updated).**
1. With the PEFT $A_0$ and $B=0$, run a forward and backward pass. Form $P$ and the step-1 direction $\mathrm dB$ as polon would.
2. Set $B$ temporarily to the simulated $B_1$ and run a second backward pass, which gives $G_A = B_1^\top G$ and hence $Q$ in the form of $Q_2$.
3. Set $A_0\leftarrow c\,\operatorname{msign}(RQ^{1/2})Q^{-1/2}$, with $c$ chosen so that $\|A_0\|_F$ equals the $\|B_1\|_F$ that the merged rule would produce, computed by simulating the step. Proposition 1's closed form assumes $A_0A_0^\top\propto I$, which no longer holds.
4. Optionally seed the moving averages of $P$ and $Q$ with the estimates from steps 1 and 2. By Section 4 this changes little.

The cost is two extra backward passes on one batch, about 0.1% of the run. The proposal is worth running only if the scale sweep shows that the early split matters.

## 6. Experiments and status

| Experiment | Question | Cost | Status |
|---|---|---|---|
| $A_0$ scale $k\in\{1/4, 1, 5/2\}$ times the balanced scale, at learning rates 0.14, 0.2 and 0.28 | Does balancing the step-2 split help, and is the balanced point the optimum? | 9 runs of about 4 GPU-hours | flags implemented and tested, short smoke in progress, not submitted |
| Default scale re-run at learning rate 0.2 | Does the existing learning-rate ladder for the default scale still apply to current code? | 1 run | prepared with the sweep |
| Metric-shaped $A_0$ (Section 5) at three learning rates | Does giving the $B$-dominated phase polon's input geometry help? | 3 runs plus code for the zeroth step | conditional on the scale sweep |

The scale sweep reads two predictions off its arms. If $k=1$ beats both neighbours, the step-2 split is what matters. If the smallest $k$ wins, removing the leftover random part of $A_0$ matters more.

**Implementation.**
- `--lora_init_a_scale k` multiplies every $A_0$ by $k$.
- `--lora_init_a_rule balanced` multiplies by $k$ times the scale of Proposition 1, with $\sigma^2$ measured from each $A_0$. It refuses to run without the merged Frobenius rule, $B_0=0$, no warmup and no LoRA+ multiplier.
- The sweep wrapper forwards both flags as named positionals.

## Reproduce

Scripts are in `scripts/diag/polon_geometry/`. The polon checkpoints are in `/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1/`, and the regenerated $A_0$ is at `/mnt/ceph/users/nghosh/lora_ckpt/polon_geometry/A0.safetensors` (`a0.py`, seed 0, CPU).

| Result | Command |
|---|---|
| Proposition 1 | `python -m pytest tests/test_lora_init_a_scale.py -q` |
| $\|B\|_F\approx\|A-A_0\|_F$ and the share of $A_0$ in $A$ | `python scripts/diag/polon_geometry/dispbal.py`, `python scripts/diag/polon_geometry/delta1.py` |
| Muon's conserved quantity in the polon run | `python scripts/diag/polon_geometry/delta1.py` |
| Section 4 table | `python scripts/diag/polon_geometry/unroll_an.py` and `stale.py`, after a 3-step run of the reference configuration with `--checkpoint_every 1 --keep_checkpoints` into `/mnt/ceph/users/nghosh/lora_ckpt/probe_unroll_step3_polon` |
| Sweep configurations | `params/mfro_lowrank_wsd50_onesided_k256_a0bal_llama32_openmath_r256_b128.json`, `params/mfro_lowrank_wsd50_onesided_k256_a0ref_llama32_openmath_r256_b128.json` |
