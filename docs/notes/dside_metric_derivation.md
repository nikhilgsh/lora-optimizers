# Diagonal plus rank-$k$ d-side metric: derivation from the step-quality objective

This note derives the d-side metric of `kl-lowrank-polar-lora` from one objective and one optimality condition.
The derivation recovers the diagonal, the basis and the weights that the optimizer already uses, and it replaces
the fixed level of the complement by a fitted scalar. Measurements and their sources are in Sections 6 and 7.

## 1. Setting

For one side of one adapted layer, step $s$ supplies a block of rows $Z_s\in\mathbb R^{r\times d}$ built from the
factor gradient, with $r$ the LoRA rank and $d$ the width of the side. The optimizer keeps a running average of
$Z_s^\top Z_s$ with normalized weights $\alpha_s\ge 0$, $\sum_s\alpha_s=1$. The target metric is the expectation of
that running average along the training trajectory,

$$T \;:=\; \mathbb E\Bigl[\sum_s \alpha_s\, Z_s^\top Z_s\Bigr] + \delta I ,$$

with $\delta>0$ the damping. We call $T$ the time-averaged population metric. It differs from the population
metric at the current weights by the lag of the running average, which we accept as given.

The optimizer applies an inverse metric $X$ from the family

$$\mathcal F \;=\; \bigl\{\,D^{-1/2}\,Y\,D^{-1/2} \;:\; Y = w\,(I-UU^\top) + U K^{-1} U^\top \bigr\},$$

where $D$ is a positive diagonal, $U\in\mathbb R^{d\times k}$ has orthonormal columns, $K$ is a positive diagonal
of $k$ weights, and $w>0$ is the inverse level of the complement of the basis $U$. The current optimizer fixes
$w=1$. We write $P := I-UU^\top$ and $C := D^{-1/2}\,T\,D^{-1/2}$ for the target in the coordinates whitened by $D$.

The step-quality objective is the cosine distance, in the $T$ inner product, between the step taken with $X$ and
the step taken with $T^{-1}$, averaged over an isotropic momentum:

$$J(X) \;:=\; 1-\frac{\operatorname{tr}(XT)}{\sqrt{d\,\operatorname{tr}(XTXT)}} . \tag{1}$$

## 2. One optimality condition

The objective (1) is invariant to a positive rescaling of $X$, and $\mathcal F$ is closed under that rescaling, so
we may trade (1) for a quadratic loss.

**Proposition 1 (least-squares form).** Let $L(X) := \lVert I - T^{1/2}XT^{1/2}\rVert_F^2$. For every $X\succ 0$,
$\min_{c>0} L(cX) = d\,\bigl(1-(1-J(X))^2\bigr)$. A minimizer of $L$ over $\mathcal F$ therefore minimizes $J$ over
$\mathcal F$.

*Proof.* With $a=\operatorname{tr}(XT)$ and $b=\operatorname{tr}(XTXT)$ we have $L(cX)=d-2ca+c^2b$, which is
minimized at $c=a/b$ with value $d-a^2/b$, and $(1-J(X))^2=a^2/(db)$ by (1). The value $d\,(1-(1-J)^2)$ increases
with $J$ on $[0,1]$. ∎

**Proposition 2 (optimality condition).** If $X$ minimizes $L$ over $\mathcal F$, then for every tangent direction
$\delta X$ of $\mathcal F$ at $X$,

$$\bigl\langle \delta X,\; T - T X T \bigr\rangle = 0 . \tag{2}$$

*Proof.* $L(X)=d-2\operatorname{tr}(XT)+\operatorname{tr}(XTXT)$, so
$\mathrm dL = -2\operatorname{tr}(\delta X\,T)+2\operatorname{tr}(\delta X\,TXT)$ by symmetry of $T$ and $X$. ∎

The residual $T-TXT$ vanishes exactly when $X=T^{-1}$. Condition (2) says that the residual has no component along
any direction in which the family can move.

## 3. The condition for each part of the family

Let $R := C - C\,Y\,C$ be the residual in whitened coordinates. Applying (2) to the four parts of $\mathcal F$
gives one condition per part.

**Corollary 3.**

1. *Level.* The direction $\delta Y = P$ gives $\operatorname{tr}(PR)=0$, which is solved by
   $$w = \frac{a-e}{b},\qquad a := \operatorname{tr}(PC),\quad b := \operatorname{tr}\bigl((PCP)^2\bigr),\quad
   e := \operatorname{tr}\bigl(K^{-1}U^\top C\,P\,C\,U\bigr). \tag{3}$$
2. *Weights.* The directions $\delta Y = u_iu_i^\top$ give $u_i^\top R\,u_i = 0$ for each column $u_i$ of $U$.
3. *Diagonal.* The variation $D\mapsto D\,e^{\Delta}$ with $\Delta$ diagonal gives
   $\operatorname{diag}(YC)=\operatorname{diag}(YCYC)$.
4. *Basis.* A variation $\delta U$ with $U^\top\delta U=0$ gives $P\,R\,U\,(K^{-1}-wI)=0$.

*Proof.* Items 1, 2 and 4 are (2) in whitened coordinates with the stated $\delta Y$. For item 3,
$\delta X=-\tfrac12(\Delta X+X\Delta)$, so (2) reads $\operatorname{tr}\bigl(\Delta\,X(T-TXT)\bigr)=0$ for every
diagonal $\Delta$. The diagonal of $XT=D^{-1/2}\,YC\,D^{1/2}$ equals the diagonal of $YC$, and likewise for $XTXT$. ∎

**Corollary 4 (invariant basis).** Suppose the columns of $U$ are eigenvectors of $C$ with eigenvalues
$\lambda_1,\dots,\lambda_k$. Then item 4 holds, item 2 holds if and only if $K_i=\lambda_i$, and item 1 gives
$w=S_1/S_2$ with $S_1$ and $S_2$ the sums of the remaining eigenvalues and of their squares.

*Proof.* $CU=U\Lambda$ gives $PCU=0$, hence $e=0$ and $PRU=0$. Further $u_i^\top Ru_i=\lambda_i-\lambda_i^2/K_i$,
and $a=S_1$, $b=S_2$. ∎

**Remark (level with the weights held fixed).** Proposition 1 needs a family closed under positive rescaling.
$\mathcal F$ is closed because $w$ and $K$ are both free. The one-parameter family obtained by freezing $K$ and
varying $w$ alone is not closed, so on that family the minimizer of $L$ and the minimizer of $J$ can differ. They
agree when the basis is invariant, since $(w,K)=(S_1/S_2,\Lambda)$ then minimizes $L$ over all of $\mathcal F$ by
Corollary 4. For a sketched basis the level (3) is the minimizer of $L$ with $K$ frozen, and Section 6 compares it
with the level that minimizes $J$ in hindsight.

Corollary 4 places the existing rules. The optimizer's basis and weights satisfy items 4 and 2 when the basis is an
invariant subspace of $C$. Its fixed level $w=1$ satisfies item 1 only when $S_1=S_2$. The earlier diagonal update
by majorize-minimize is the fixed-point step $D_j\leftarrow D_j\,\operatorname{diag}(YCYC)_j/\operatorname{diag}(YC)_j$
of item 3 with two substitutions, an invariant basis and statistics of the running average in place of $C$.

## 4. Estimating the level from the stream

The target $C$ is not available, but (3) is linear in $C$ through $a$ and quadratic in $C$ through $b$ and $e$.

**Assumption A1 (independent steps).** Conditionally on the trajectory, the blocks $Z_s$ of different steps are
independent, and each has second moment proportional to $T$ up to the damping. *Test:* Section 6, forward estimate.

Let $\tilde Z_s := Z_s D^{-1/2}$ and $P_s := \tilde Z_s U$. For two different steps $s\ne t$ let
$G_{st} := \tilde Z_s\tilde Z_t^\top - P_sP_t^\top$, which equals $\tilde Z_s P\tilde Z_t^\top$. Let $\omega_s$ be
the weights of the running average over the interval between two refreshes, renormalized to $\sum_s\omega_s=1$,
and let $c_2 := 1-\sum_s\omega_s^2 = \sum_{s\ne t}\omega_s\omega_t$. For $\delta=0$ the estimators are

$$\hat a = \sum_s\omega_s\bigl(\lVert\tilde Z_s\rVert_F^2-\lVert P_s\rVert_F^2\bigr),\qquad
\hat b = \frac{1}{c_2}\sum_{s\ne t}\omega_s\omega_t\lVert G_{st}\rVert_F^2,\qquad
\hat e = \frac{1}{c_2}\sum_{s\ne t}\omega_s\omega_t\operatorname{tr}\bigl(K^{-1}P_s^\top G_{st}P_t\bigr). \tag{4}$$

**Proposition 5 (unbiasedness).** Under A1, for a basis $U$ and weights $K$ that do not depend on the steps
entering (4), $\hat a$, $\hat b$ and $\hat e$ are unbiased for $a$, $b$ and $e$ of the matrix
$\mathbb E[\tilde Z_s^\top\tilde Z_s]$.

*Proof.* $\hat a$ is linear in $\tilde Z_s^\top\tilde Z_s$. Each summand of $\hat b$ and $\hat e$ is bilinear in
$\tilde Z_s^\top\tilde Z_s$ and $\tilde Z_t^\top\tilde Z_t$ with $s\ne t$, so its expectation factorizes by
independence, and the weights $\omega_s\omega_t/c_2$ sum to one. ∎

A product of one step with itself would add that step's own noise to $\hat b$ and $\hat e$, which is why (4)
pairs different steps only. With damping, the target is $C=s_0\,\mathbb E[\tilde Z_s^\top\tilde Z_s]+\delta D^{-1}$
with $s_0$ the total weight of the running average, and the known diagonal $\delta D^{-1}$ enters $a$, $b$ and $e$
as exact additive terms. The estimators need the previous step's block $\tilde Z_{s-1}$ when only consecutive
pairs are used, the projections $P_s$ that the sketch update already forms, and three scalar accumulators per side.
The level fitted from (4) uses the same steps that define it, so its own residual is biased at order one over the
number of steps.

The same pairing gives an unbiased estimate of the objective itself for any metric fitted from earlier steps,

$$\hat J = 1-\frac{\hat N}{\sqrt{d\,\hat Q}},\qquad
\hat N=\sum_s\omega_s\operatorname{tr}\bigl(\tilde Z_sY\tilde Z_s^\top\bigr),\qquad
\hat Q=\frac{1}{c_2}\sum_{s\ne t}\omega_s\omega_t\bigl\lVert\tilde Z_sY\tilde Z_t^\top\bigr\rVert_F^2 , \tag{5}$$

which we call the forward estimate. $\hat N$ and $\hat Q$ are unbiased by the argument of Proposition 5, and
$\hat J$, a ratio of the two, is biased at order one over the number of steps.

## 5. Resulting algorithm

The algorithm keeps the structure of the current optimizer and changes two rules.

- **Diagonal.** $D$ is the damped running average of squared gradients, as now.
- **Basis and weights.** $U$ and $K$ are the leading eigenpairs of the whitened running average, estimated by the
  warm-started sketch, as now. The retained pairs are those with the largest eigenvalues.
- **Level.** At each refresh the complement of the new basis is deployed with inverse level $w=(\hat a-\hat e)/\hat b$
  from (4), measured over the interval that is ending for the basis deployed in that interval. The level stays at
  $w=1$ when fewer than two pairs of steps exist or when $\hat a-\hat e$ or $\hat b$ is not positive.

No constant is introduced. The weights are not refitted, since Corollary 4 identifies them with the eigenvalue
estimates and Section 6 finds no gain from refitting them.

## 6. Measurements

All scores are $J$ against the time-averaged population metric, estimated without noise bias by fitting on some
interleaved step streams of one training run and scoring with products of two untouched streams. The run is the
B16 configuration of the optimizer on Llama-3.2-1B, layer 3, at step 200.

| side (width $d$) | current optimizer | fitted level, largest-eigenvalue selection | exact top-256 of the same data | best in the family |
|---|---|---|---|---|
| `up_proj.B` (8192) | 0.396 | 0.396 | 0.395 | 0.378 |
| `gate_proj.B` (8192) | 0.135 | 0.133 | 0.131 | 0.115 |
| `down_proj.A` (8192) | 0.385 | 0.385 | 0.374 | 0.355 |
| `q_proj.A` (2048) | 0.293 | 0.280 | 0.248 | 0.23 |
| `q_proj.B` (2048) | 0.304 | 0.291 | 0.279 | 0.27 |
| `v_proj.B` (512) | 0.199 | 0.159 | 0.196 | 0.165–0.186 |

The last column extrapolates the exact top-256 to infinitely many samples at fixed lag, and it is uncertain by
about 0.01 except on `v_proj.B`.

Each remaining part of the family was tested against the same target.

| part of the family | finding |
|---|---|
| diagonal | the diagonal of the population metric scores within 0.02 of the optimizer's diagonal once the rank-256 part is present |
| basis | fitting the diagonal and the low-rank part jointly returns the top-256 of the whitened matrix |
| weights | the best weights in hindsight improve $J$ by at most 0.004 |
| level estimated in-sample | worse than level 1 on the 8192-wide sides |
| forward estimate (5) | ranks 14 candidate metrics as the noise-free score does, rank correlation at least 0.89 from 16 steps |

## 7. Status and limits

- The level rule is measured on replayed gradient rows. It is not yet implemented in the optimizer, and no
  training-loss comparison exists.
- On the `q_proj` sides the sketched basis is worse than the exact top-256 of the same data, and an additional
  power pass, which the optimizer cannot form from its sketch, would be needed to close that difference.
- The distance from the best member of the family to a well-sampled dense metric is 0.2–0.3 on four of the six
  side types. Rank, and not the fit within the family, sets that distance.

## Provenance

- Exact and estimated residuals of Corollary 3, checked against finite differences and on a small problem with
  known $T$: `lora_playground/metric_conditions.py`, `tests/test_metric_conditions.py`.
- Replay and scoring scripts: `scripts/diag/dmm_replay.py`, `dmm_cross.py`, `dmm_oracle.py`, `dmm_pool.py`,
  `dmm_minor.py`, `dmm_debiased.py`, `dmm_prequential.py`, `joint_family_ceiling.py`.
- Population passes at frozen checkpoints: `scripts/diag/pop_truth_early.py` and
  `results/pop_truth_early/summary_by_type.txt`.
- Tables of Section 6: `results/dmm_replay/minor_<side>.txt` and `pool_<side>.txt`;
  `results/joint_family_ceiling/summary.txt`; `results/dmm_prequential/<side>.json`.
- Captured rows: `/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16_400`.
