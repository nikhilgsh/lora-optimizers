# Polon's effective damping θ and the harmonic mean of its diagonal

Polon's realized d-side gain along the eigenvectors of the per-side curvature T is fit well by $(\tau+\theta)^{-1}$,
with $\theta/\bar\tau$ near ½ on the median side (`results/ckpt_signal/polon_shape_fit.log`). This note derives where
that θ comes from in polon's applied metric, tests each step of the derivation on one checkpoint, and states what the
same reading implies for the PPCA-tracker metrics (the "cand" and "ℓ = 1" rules).

## 1. Setup

Fix one pair side (A: the rows of $A$, so $d=d_{\rm in}$; B: the rows of $B^\top$, so $d=d_{\rm out}$).

- $T\in\mathbb R^{d\times d}$: the per-side curvature, the mean over noise batches of $x^\top x$ with
  $x=B^\top G$ (A side, $r\times d$) or $x=AG^\top$ (B side), $G$ the weight gradient. Eigenpairs
  $T v_j=\tau_j v_j$, $\|v_j\|=1$, and $\bar\tau:=\operatorname{tr}T/d$.
- $q\in\mathbb R^d_{>0}$: polon's running average of the diagonal of $T$ (pair state `Q` on the A side, `P` on the B
  side), $q_{\max}=\max_i q_i$, δ the run's floor, and the floored diagonal
  $$\tilde q := q+\delta q_{\max}\mathbf 1,\qquad D:=\operatorname{diag}(\tilde q)/q_{\max}.$$
- $(U,K)$: polon's rank-$k$ sketch, $U\in\mathbb R^{d\times k}$ orthonormal and $K\in\mathbb R^{k}_{>0}$, of the
  whitened curvature $D^{-1/2}TD^{-1/2}$ on its unit-diagonal scale.
- The applied metric and the realized gain along $v_j$:
  $$\hat Q:=D^{1/2}\bigl(I+U(\operatorname{diag}K-I)U^\top\bigr)D^{1/2},\qquad y_j:=v_j^\top\hat Q^{-1}v_j.$$
- $w_j:=D^{-1/2}v_j$, and the in-span fraction
  $$f_j:=\frac{\|U^\top w_j\|^2}{\|w_j\|^2}\in[0,1].$$

The gain is compared with $(\tau_j+\theta)^{-1}$ only up to an overall scale, since polon's merged Frobenius rule
fixes the step norm. To place θ in the units of $T$ we rescale $D$ so that the mean of $q$ matches the mean diagonal of
$T$:
$$D_T:=\frac{\bar\tau}{\overline q}\,\operatorname{diag}(\tilde q),\qquad \overline q:=\tfrac1d\textstyle\sum_i q_i .$$

## 2. Derivation

**Lemma 1 (exact head–tail split).** With $P_U:=I-UU^\top$,
$$y_j=\underbrace{w_j^\top U\operatorname{diag}(K)^{-1}U^\top w_j}_{y_j^{\rm head}}+\underbrace{\|P_Uw_j\|^2}_{y_j^{\rm tail}},
\qquad y_j^{\rm tail}=(1-f_j)\,\|w_j\|^2 .$$

*Proof.* $I+U(\operatorname{diag}K-I)U^\top=U\operatorname{diag}(K)U^\top+P_U$ has inverse
$U\operatorname{diag}(K)^{-1}U^\top+P_U$ because $U^\top U=I$ and $P_UU=0$. Then
$\hat Q^{-1}=D^{-1/2}(U\operatorname{diag}(K)^{-1}U^\top+P_U)D^{-1/2}$, and $\|P_Uw\|^2=\|w\|^2-\|U^\top w\|^2$. ∎

The tail weight $\|w_j\|^2$ is a $v_j$-weighted harmonic quantity of the diagonal. In units of $T$ it defines the
per-direction tail level
$$\theta_j:=\Bigl(\sum_{i=1}^d\frac{v_{ji}^2}{(D_T)_{ii}}\Bigr)^{-1}.$$

The derivation of $\theta\approx\mathrm{HM}$ takes three labelled steps.

- **Assumption (A1, head).** A direction inside the sketch span ($f_j\approx1$) has $y^{\rm head}_j\approx1/\tau_j$ in
  $T$ units. This holds when $v_j$ is close to $D^{1/2}u_i$ for one sketch column and $K_i$ matches the fresh
  Rayleigh quotient. Test: §3.2.
- **Assumption (A2, sharp split).** Each direction is either inside the span ($f_j\approx1$) or outside it
  ($f_j\approx0$). Test: the two-piece models of §3.3.
- **Assumption (A3, delocalization).** Tail eigenvectors spread evenly over coordinates and are uncorrelated with
  $1/\tilde q$, so $v_{ji}^2\approx1/d$. Test: §3.1.
- **Consequence.** Under (A2) and (A3), a tail direction has $y_j=\|w_j\|^2$ and
  $$\theta_j\approx\mathrm{HM}(D_T):=\Bigl(\frac1d\sum_i\frac{1}{(D_T)_{ii}}\Bigr)^{-1},\qquad
  \frac{\mathrm{HM}(D_T)}{\bar\tau}=\frac{\mathrm{HM}(\tilde q)}{\overline q}\le1 .$$
- **Result (claimed by `results/ckpt_signal/theta_origin.py`).** Combined with (A1), the gain is $1/\tau_j$ on the
  span and $1/\mathrm{HM}$ off it, which a single $(\tau+\theta)^{-1}$ with $\theta\approx\mathrm{HM}(D_T)$ smooths.

The identity $\mathrm{HM}\le\mathrm{AM}$ is the reason $\theta/\bar\tau$ cannot exceed 1 under (A3).

## 3. Measurements on one checkpoint

Sections 3.1–3.4 measure polon on one checkpoint, configured as follows.

| setting | value |
|---|---|
| run | polon, B16, linear decay from lr 0.12, 9000 steps, seed 0 |
| model and data | Llama-3.2-1B, OpenMathInstruct-2 packed, $r=256$ |
| polon state | step 4500, sketch rank $k=256$, $\delta=10^{-4}$ |
| sides | layers 5 and 11, both sides of all seven projections (28 sides) |
| $T$ | 48 noise batches |
| $T_2$ | 48 disjoint batches, used only to cross-check the sketch eigenvalues |

Every table cell is a median over sides, with the lower and upper deciles in brackets. Lemma 1 holds on the stored
state to round-off (gradient-pass log).
- Gradient pass: `results/theta_origin/gpu_pass.py`, log `results/theta_origin/gpu_pass.log`.
- Analysis: `results/theta_origin/analyze.py`, log `results/theta_origin/analyze.log`.

### 3.1 Tail level and delocalization (A3)

The tail level of each off-span direction matches the harmonic mean of the diagonal on the median side
[F:theta.tail-level-hm.polon-s4500]. Columns of the table below:
- θ_j/HM: median over tail directions ($f_j<\tfrac12$) of $\theta_j/\mathrm{HM}(D_T)$;
- PR: participation ratio $1/(d\sum_iv_{ji}^4)$, which is largest for a flat vector and about ⅓ for a Gaussian random
  vector;
- corr: Pearson correlation over coordinates of $v_{ji}^2$ with $1/\tilde q_i$;
- tail share: $y^{\rm tail}_j/y_j$;
- the last two rows check the premise $q\propto\operatorname{diag}T$ behind $D_T$
  (`results/theta_origin/posthoc.py`, log `posthoc.log`).

| quantity | median [q10, q90] |
|---|---|
| θ_j / HM, tail directions | 0.98 [0.88, 1.43] |
| PR, tail directions | 0.30 [0.22, 0.33] |
| corr, tail directions | 0.05 [−0.13, 0.12] |
| tail share, tail directions | 0.99 [0.66, 1.00] |
| correlation of $\log q$ with $\log\operatorname{diag}T$ | 0.999 [0.995, 0.999] |
| HM/AM from $\operatorname{diag}T$, over HM/AM from $\tilde q$ | 0.97 [0.62, 1.00] |

Assumption (A3) therefore holds on this checkpoint. Tail eigenvectors are as spread as random vectors and carry
almost no correlation with $1/\tilde q$.

The per-direction tail level does not explain the scatter of the fitted θ across sides
[F:theta.fit-scatter-unexplained.polon-s4500]. Write $\theta_{\rm tail}$ for the per-side median of $\theta_j$ over
tail directions. Replacing HM by $\theta_{\rm tail}$ was predicted to remove at least 30% of the variance of
$\log(\theta_{\rm fit}/\mathrm{HM})$, and it removes none, which kills that part of the prediction.

| per-side quantity (28 sides) | median [q10, q90] |
|---|---|
| θ_fit / τ̄ | 0.42 [0.03, 1.55] |
| HM / τ̄ | 0.56 [0.18, 0.94] |
| θ_fit / HM | 0.93 [0.16, 2.26] |
| variance of log θ_fit removed by θ_tail in place of HM | −0.12 |

Since $\theta_j\approx\mathrm{HM}$ on nearly every side, the scatter of $\theta_{\rm fit}/\mathrm{HM}$ must come from
the head or from the fit itself.

### 3.2 Head check (A1) and the location of the switch

The boundary between head and tail sits at the sketch rank $k$, not at $\tau_j=\theta_{\rm fit}$
[F:theta.switch-at-sketch-rank.polon-s4500]. Columns of the table below:
- $y\tau$: median of $y_j\tau_j$ in $T$ units over head directions, those with $f_j>0.9$ (unity means a gain $\tau_j^{-1}$);
- $r_c$: the eigen-rank, counted from the largest τ, at which the running mean of $f_j$ over 32 neighbouring ranks
  first drops below ½;
- $n_{\tau>\theta}$: the number of directions with $\tau_j>\theta_{\rm fit}$;
- $K/K_{\rm xf}$: stored sketch eigenvalue over its Rayleigh quotient on $T_2$, for the top 8 columns and for columns
  $k/2$ to $k$.

| d (sides) | $y\tau$ | $r_c/k$ | $n_{\tau>\theta}/k$ | $K/K_{\rm xf}$, top 8 | $K/K_{\rm xf}$, $k/2$–$k$ |
|---|---|---|---|---|---|
| 512 (4) | 1.07 [1.04, 1.13] | 1.44 [0.88, 1.91] | 1.53 [1.03, 1.84] | 1.08 [1.04, 1.11] | 1.23 [1.18, 1.27] |
| 2048 (18) | 1.13 [1.07, 1.41] | 0.98 [0.91, 1.09] | 1.97 [0.98, 7.32] | 1.05 [1.03, 1.09] | 1.22 [1.17, 1.37] |
| 8192 (6) | 2.27 [1.80, 2.50] | 0.90 [0.46, 1.04] | 3.75 [3.26, 17.2] | 1.13 [1.05, 1.15] | 1.25 [1.20, 1.52] |

- Inside the sketch span the gain is close to $1/\tau_j$ at $d\le2048$, which supports (A1) there.
- On the widest sides ($d=8192$) the in-span gain is about twice $\tau_j^{-1}$, for reasons not yet known. Few
  directions per side are head directions there (counts in `analyze.log`).
- At $d=512$ the sketch covers half the coordinates, so the 32-rank window is coarse against $d-k$.
- On the lower half of the sketch the stored $K$ exceeds its fresh-data Rayleigh quotient by about a fifth, which
  lowers $y^{\rm head}$ there by the same factor.

### 3.3 Smooth law against a sharp switch (A2)

A two-piece gain with no fitted θ describes polon's gain better than the fitted $(\tau+\theta)^{-1}$ on most sides
[F:theta.switch-at-sketch-rank.polon-s4500]. Each model has one free overall scale.

The rms is of $\log y_j$, with equal weight per bin of $\log_{10}(\tau_j/\bar\tau)$ (the weighting of
`results/ckpt_signal/theta_origin.py`). Columns: rms over directions, its ratio to the rms of model (a), and the fraction of sides on which the model's rms is
at most that of (a).

| model of $y_j$ | free parameters | rms | ratio to (a) | sides at or below (a) |
|---|---|---|---|---|
| (a) $(\tau_j+\theta)^{-1}$ | scale, θ | 0.27 [0.13, 0.76] | 1 | — |
| (b) $1/\tau_j$ if $f_j\ge\frac12$, else $1/\theta_j$ | scale | 0.16 [0.11, 0.39] | 0.71 [0.19, 2.42] | 0.64 |
| (b′) $1/\tau_j$ if $f_j\ge\frac12$, else $1/\mathrm{HM}$ | scale | 0.54 [0.21, 1.36] | 1.45 [0.99, 4.11] | 0.14 |
| (c) $f_j/\tau_j+(1-f_j)/\theta_j$ | scale | 0.29 [0.06, 1.30] | 1.22 [0.31, 2.72] | 0.46 |

- Model (b) supports (A2): the gain switches at the sketch boundary, and $(\tau+\theta)^{-1}$ smooths that switch.
- Model (b′) loses to (b) although $\theta_j/\mathrm{HM}$ is near 1 on the median tail direction. The rms weights
  every τ-bin equally, so the few lowest-τ tail directions, whose $\theta_j$ departs most from HM, weigh as much as
  the bulk.
- Model (c) does worse than (b), so partially aligned directions do not get the head gain $f_j/\tau_j$. The $K$
  inflation of §3.2 is consistent with this.

### 3.4 What sets the fitted θ (post hoc)

The hypothesis that the switch location sets $\theta_{\rm fit}$ is not supported. It was written after §3.1–§3.3 as P5
of `results/theta_origin/PREDICTIONS.md`: $\theta_{\rm fit}$ is set by $\tau_{(k)}$, the $k$-th largest eigenvalue,
together with HM. Script `results/theta_origin/posthoc.py`, log `posthoc.log`.

| test across 28 sides | value | kill line |
|---|---|---|
| variance of log θ_fit explained by log HM | 0.21 | — |
| variance of log θ_fit explained by log HM and log τ_(k) | 0.25 | below 0.20 |
| fraction of sides with θ_fit between HM and τ_(k) | 0.43 | below 0.50 |

The fit itself is fairly well identified, so fit noise accounts for only part of the scatter (script
`results/theta_origin/fit_width.py`, log `fit_width.log`).

| spread, in decades | median [q10, q90] |
|---|---|
| range of θ whose rms stays within 10% of the minimum | 0.33 [0.14, 1.0] |
| 10–90% range of θ_fit/HM across sides | 1.15 |

## 4. The PPCA-tracker rules

The same reading gives each d-side rule's off-subspace level from its stored state, with no gradient pass. In
`_lowrank_group` (`lora_playground/optim.py`) every rule deploys $I+U(\operatorname{diag}\lambda-I)U^\top$ in the
coordinates of $D$, with
$$\lambda=\begin{cases}K_{\rm sketch}&\text{polon, and polon with }\delta=10^{-8}\text{ (d8)},\\ K_{\rm oi}&\text{the }\ell=1\text{ rule (L1, \texttt{--lowrank\_track\_level\_one})},\\ K_{\rm oi}/\ell&\text{cand},\end{cases}$$
where $(U,K_{\rm oi},\ell)$ is the oi tracker's PPCA fit and ℓ its complement mean. Both tracker rules whiten by the
same $D$ (`--lowrank_track_rebase`, no tracker diagonal), and their whitened averages have unit diagonal. The tracker's
trace check $(\sum_iK_i+(d-k)\ell)/d$ is 0.999 on the median side.

- **Exact.** Relative to the head, the complement sits at 1 for polon, d8 and L1, and at ℓ for cand.
- **Consequence (with A3).** Writing $c=1$ for polon, d8 and L1 and $c=\ell$ for cand,
  $$\frac{\theta_{\rm rule}}{\bar\tau}=c\,\frac{\mathrm{HM}(q+\delta q_{\max})}{\overline q},$$
  with each run's own $q$ and δ. A3 was measured on polon only (§3.1) and is assumed for the tracker rules.

The states on disk are listed below [F:theta.ppca-level-ratios.s2000]. Script `results/theta_origin/p4_ppca_theta.py`, log
`results/theta_origin/p4_ppca_theta.log`, all 224 sides.
- cand and L1: every 250 steps up to step 2000, both at the lower floor δ.
- polon and d8: steps 2000 and 4500, among others (d8 at the lower floor δ).

Columns: the per-side ratio of two rules' θ, its median [q10, q90], and the fraction of sides where it is below 1.

| ratio of off-subspace levels | step | median [q10, q90] | sides below 1 |
|---|---|---|---|
| θ_cand / θ_L1, equal to ℓ | 2000 | 0.37 [0.22, 0.73] | 1.00 |
| θ_L1 / θ_polon | 2000 | 0.99 [0.51, 1.07] | 0.67 |
| θ_d8 / θ_polon | 2000 | 0.97 [0.25, 1.00] | 0.92 |
| θ_d8 / θ_polon | 4500 | 0.97 [0.29, 1.00] | 0.90 |

- ℓ is lower on the $d=2048$ sides than on the widest sides, and stops moving by step 1000 (per-width values in the log).
- The floor $\delta q_{\max}$ binds on almost no coordinate at $\delta=10^{-4}$. Lowering δ to $10^{-8}$ therefore
  leaves θ nearly unchanged on the median side and lowers it substantially only on the sides with the widest diagonal.

**Prediction for the training ordering.** If a larger θ, up to polon's, gives a lower final loss, the state ratios
order the arms as polon < L1 ≈ d8 < cand, with the cand gap the largest. The 9000-step final losses follow the same
order [F:dside.cand-vs-polon.b16-9k] [F:dside.l1-vs-polon.b16-9k] [F:damping.polon-ablate-final.b16-9k].

| arm | final eval loss at step 9000, or gap to polon |
|---|---|
| polon | 0.34405 |
| L1 | 0.34478 |
| cand | 0.34546 |
| polon with $\delta=10^{-8}$ (ablation run) | +1.03e-3 |

The agreement is weak evidence [F:polon.commit-spread.b16-9k]:
- every gap is one seed, below σ_AdamW, and within the spread of same-config polon runs across commits;
- the gap sizes do not follow the θ ratios, since d8 and L1 trail polon by about as much as cand trails L1 while their θ
  stays within a few percent of polon's on the median side, and no map from θ to final loss is derived;
- L1 and cand also differ from polon in non-metric knobs (oi tracker in place of the Nyström sketch, bf16 momentum,
  fewer Newton–Schulz steps, δ);
- the d8 states come from a same-recipe run (`polon_seed1/d8`), not from the ablation run whose final loss is quoted.

## 5. Status

| claim | status | evidence |
|---|---|---|
| Lemma 1, exact head–tail split of polon's gain | derived and checked on the stored state | §2, §3 |
| (A3) tail eigenvectors delocalized, θ_j ≈ HM(D_T) | measured on one checkpoint | §3.1 |
| (A1) head gain ≈ 1/τ in $T$ units | measured at d ≤ 2048; about 2× off at d = 8192 | §3.2 |
| (A2) sharp switch at the sketch rank k | measured; the two-piece model beats (τ+θ)⁻¹ on most sides | §3.2, §3.3 |
| θ_fit ≈ HM per side | holds on the median only; the per-side scatter is unexplained | §3.1, §3.4 |
| θ_cand = ℓ θ_L1 with ℓ below 1 | exact given the deployed form; A3 assumed for the trackers | §4 |
| θ ordering matches final-loss ordering | ordinal agreement, one seed, gaps below noise | §4 |

## 6. Open items

1. The source of the per-side scatter of $\theta_{\rm fit}/\mathrm{HM}$, which neither $\theta_j$ nor $\tau_{(k)}$
   explains. A direct test compares the low-τ gain implied by models (a) and (b) on the same side instead of comparing
   θ values.
2. The factor of about two in the head gain on the widest sides. Candidates are the sketch's lower-rank $K$ inflation and a
   mismatch between $q$ and $\operatorname{diag}T$ on those sides. Both are measurable from the saved $T$
   (`/mnt/ceph/users/nghosh/theta_origin_T/`).
3. A3 for the tracker rules. One gradient pass at a cand or L1 checkpoint would measure θ_j there.
4. Whether the switch at $k$ or the smooth $(\tau+\theta)^{-1}$ is the better design target. This note describes
   polon's gain and does not test either in training.
5. Coverage: one checkpoint, two layers and one seed in §3, and one step of the tracker states in §4.
