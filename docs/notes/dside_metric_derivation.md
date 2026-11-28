# Diagonal plus rank-$k$ d-side metric: stationarity conditions of the step-quality objective

The step-quality objective for the d-side metric of `kl-lowrank-polar-lora` has stationarity conditions on the
diagonal plus rank-$k$ family, and the optimizer's basis and weights satisfy them when the basis is an invariant
subspace of the whitened target and the weights are its eigenvalues. The same conditions give a fitted level for
the complement of the basis. The diagonal and the choice of subspace are not derived, and they rest on the
measurements of Section 7. Section 6 lists each rule of the algorithm as derived or measured.

## 1. Setting

For one side of one adapted layer, step $s$ supplies a block of rows $Z_s\in\mathbb R^{r\times d}$ built from the
factor gradient, with $r$ the LoRA rank and $d$ the width of the side. The optimizer keeps a running average of
$Z_s^\top Z_s$ with weights $\alpha_s\ge0$ normalized to $\sum_s\alpha_s=1$. Every fixed number of steps, at a
*refresh*, it recomputes a rank-$k$ approximation of that average from a *sketch*, which is the product of the
whitened running average with a $d\times(k+p)$ probe matrix.

The target is the expectation of the running average over the minibatch draws,

$$T \;:=\; \mathbb E\Bigl[\sum_s \alpha_s\, Z_s^\top Z_s\Bigr] + \delta I ,\qquad \delta>0 , \tag{1}$$

which we call the time-averaged population metric. It differs from the population metric at the current weights
by the lag of the running average, which we accept as given.

The optimizer applies an inverse metric $X$ from the family

$$\mathcal F \;=\; \bigl\{\,D^{-1/2}\,Y\,D^{-1/2} \;:\; Y = w\,P + U K^{-1} U^\top ,\ P := I-UU^\top\bigr\},$$

where $D$ is a positive diagonal, $U\in\mathbb R^{d\times k}$ has orthonormal columns, $K$ is a positive diagonal
of $k$ weights, and $w>0$ is the inverse level of the complement of the basis $U$. The current optimizer fixes
$w=1$. We write $C := D^{-1/2}\,T\,D^{-1/2}$ for the target in the coordinates whitened by $D$.

The step-quality objective is

$$J(X) \;:=\; 1-\frac{\operatorname{tr}(XT)}{\sqrt{d\,\operatorname{tr}(XTXT)}} . \tag{2}$$

For a momentum vector $m$ with $\mathbb E[mm^\top]=T$, the three traces are $\mathbb E[m^\top Xm]$,
$\mathbb E[m^\top XTXm]$ and $\mathbb E[m^\top T^{-1}m]=d$. Objective (2) is therefore one minus the cosine, in the
$T$ inner product, between the step $Xm$ and the step $T^{-1}m$, with the inner product and the two squared norms
averaged separately over $m$. For $T\succ0$ and $X\succ0$ we have $\operatorname{tr}(XT)>0$, and the
Cauchy–Schwarz inequality applied to $T^{1/2}XT^{1/2}$ gives $0\le J(X)<1$.

## 2. Least-squares form and stationarity

**Proposition 1 (least-squares form).** Let $L(X) := \lVert I - T^{1/2}XT^{1/2}\rVert_F^2$ and
$\varphi(J) := d\,(1-(1-J)^2)$. For every $X\succ 0$, $\min_{c>0} L(cX) = \varphi(J(X))$. Let $\mathcal G$ be a set
of positive definite matrices closed under multiplication by positive scalars. If $L$ attains its minimum over
$\mathcal G$ at $X^\star$, then $X^\star$ minimizes $J$ over $\mathcal G$.

*Proof.* With $f=\operatorname{tr}(XT)$ and $q=\operatorname{tr}(XTXT)$ we have $L(cX)=d-2cf+c^2q$, minimized at
$c=f/q>0$ with value $d-f^2/q=\varphi(J(X))$. For $X\in\mathcal G$ and $c>0$ the matrix $cX$ lies in $\mathcal G$,
so $\varphi(J(X^\star))\le L(X^\star)\le\min_{c>0}L(cX)=\varphi(J(X))$, and $\varphi$ increases on $[0,1)$. ∎

The converse holds only after rescaling, since a minimizer of $L$ also satisfies
$\operatorname{tr}(XT)=\operatorname{tr}(XTXT)$. $\mathcal F$ is closed under positive rescaling because $w$ and
$K$ are both free. We assume, and do not prove, that $L$ attains a minimum at a point of $\mathcal F$ with $w>0$
and $K$, $D$ positive.

**Proposition 2 (stationarity).** If $L$ has a local minimum over $\mathcal F$ at such a point $X$, then for every
tangent direction $\delta X$ of $\mathcal F$ at $X$,

$$\bigl\langle \delta X,\; T - T X T \bigr\rangle = 0 . \tag{3}$$

*Proof.* $L(X)=d-2\operatorname{tr}(XT)+\operatorname{tr}(XTXT)$, so
$\mathrm dL = -2\operatorname{tr}(\delta X\,T)+2\operatorname{tr}(\delta X\,TXT)$ by symmetry of $T$ and $X$. ∎

Condition (3) is necessary and not sufficient, since $L$ is not convex in $U$.

## 3. The condition for each part of the family

Let $R := C - C\,Y\,C$ be the residual in whitened coordinates.

**Corollary 3.** Condition (3) is equivalent to the following five conditions.

1. *Level.* The direction $\delta Y = P$ gives $\operatorname{tr}(PR)=0$.
2. *Weights.* The directions $\delta Y = u_iu_i^\top$ give $u_i^\top R\,u_i = 0$ for each column $u_i$ of $U$.
3. *Diagonal.* The variation $D\mapsto D\,e^{\Delta}$ with $\Delta$ diagonal gives
   $\operatorname{diag}(YC)=\operatorname{diag}(YCYC)$.
4. *Basis, out of the span.* A variation $\delta U$ with $U^\top\delta U=0$ gives $P\,R\,U\,(K^{-1}-wI)=0$.
5. *Basis, inside the span.* A rotation $\delta U=U\Omega$ with $\Omega$ skew gives
   $(U^\top RU)_{ij}\,(K_i^{-1}-K_j^{-1})=0$ for $i\ne j$.

*Proof.* Items 1 and 2 are (3) in whitened coordinates with the stated $\delta Y$. For item 3,
$\delta X=-\tfrac12(\Delta X+X\Delta)$, so (3) reads $\operatorname{tr}\bigl(\Delta\,X(T-TXT)\bigr)=0$ for every
diagonal $\Delta$, and the diagonal of $XT=D^{-1/2}\,YC\,D^{1/2}$ equals the diagonal of $YC$, likewise for $XTXT$.
For items 4 and 5 write $Y=wI+U(K^{-1}-wI)U^\top$, so that
$\langle\delta Y,R\rangle=2\operatorname{tr}\bigl(\delta U^\top R\,U(K^{-1}-wI)\bigr)$, and insert the two kinds of
$\delta U$. ∎

Expanding item 1 with $\operatorname{tr}(PCYC)=w\operatorname{tr}(PCPC)+\operatorname{tr}(K^{-1}U^\top CPCU)$ gives
the level at frozen weights,

$$w=\frac{a-e}{b},\qquad a := \operatorname{tr}(PC),\quad b := \operatorname{tr}\bigl((PCP)^2\bigr),\quad
e := \operatorname{tr}\bigl(K^{-1}U^\top C\,P\,C\,U\bigr). \tag{4}$$

**Corollary 4 (invariant basis).** Suppose the columns of $U$ are eigenvectors of $C$ with eigenvalues
$\lambda_1,\dots,\lambda_k$, and let $\Lambda:=\operatorname{diag}(\lambda_i)$. Let $S_1$ and $S_2$ be the sums of
the remaining $d-k$ eigenvalues and of their squares. Then items 4 and 5 hold for every $K$, item 2 holds if and
only if $K=\Lambda$, and item 1 with $K=\Lambda$ gives $w=S_1/S_2$. At that point
$L=(d-k)-S_1^2/S_2$.

*Proof.* $CU=U\Lambda$ gives $PCU=0$, hence $e=0$, $PRU=0$ and $U^\top RU$ diagonal. Further
$u_i^\top Ru_i=\lambda_i-\lambda_i^2/K_i$, and $a=S_1$, $b=S_2$. The value of $L$ follows from
$\operatorname{tr}(YC)=\operatorname{tr}(YCYC)=k+S_1^2/S_2$. ∎

Two limits of Corollary 4 matter for the algorithm.

- **Choice of subspace.** Every invariant subspace is stationary, and the value $(d-k)-S_1^2/S_2$ is smallest for
  the subspace whose complement maximizes $S_1^2/S_2$. That subspace is not the top-$k$ one in general. For the
  spectrum $(1,1,0.01)$ and $k=1$, removing the eigenvalue $0.01$ gives $L=0$ and removing an eigenvalue $1$ does
  not.
- **Diagonal.** Item 3 is not implied by the other items, and $D=\operatorname{diag}(T)$ does not satisfy it. The
  fixed-point step $D_j\leftarrow D_j\,\operatorname{diag}(YCYC)_j/\operatorname{diag}(YC)_j$ decreases $L$ to first
  order, since $\partial L/\partial\Delta_j=-2\,[\operatorname{diag}(YCYC)-\operatorname{diag}(YC)]_j$. Neither
  positivity of the ratio nor monotone decrease of the full step is proved. The earlier majorize-minimize update
  of the diagonal is the fixed-point step for an invariant basis with $Y=(S_1/S_2)P+U\Lambda^{-1}U^\top$ and with
  statistics of the running average in place of $C$.

## 4. A level that is consistent with the objective

The optimizer's weights are sketch estimates of eigenvalues of the running average and not the eigenvalues of
$C$. With the weights frozen, the family $\{wP+UK^{-1}U^\top\}$ is not closed under rescaling, so the level (4),
which minimizes $L$, need not minimize $J$. For an invariant basis and frozen $K\neq\Lambda$ the level (4) is
$S_1/S_2$, whereas the level that minimizes $J$ is

$$w_J=\frac{S_1}{S_2}\cdot\frac{\sum_i(\lambda_i/K_i)^2}{\sum_i\lambda_i/K_i},$$

which follows from maximizing $(wS_1+\sum_i\lambda_i/K_i)/\sqrt{w^2S_2+\sum_i(\lambda_i/K_i)^2}$ over $w$.

We therefore fit the two coefficients of the cone $\{\,wP+\kappa\,UK^{-1}U^\top : w,\kappa>0\,\}$, which is closed
under rescaling, so that Proposition 1 applies to it.

**Proposition 5 (level by two coefficients).** For fixed $D$, $U$ and $K$, $L$ is a convex quadratic in
$(w,\kappa)$ whose minimizer solves

$$\begin{pmatrix} b & e\\ e & g\end{pmatrix}\begin{pmatrix} w\\ \kappa\end{pmatrix}
=\begin{pmatrix} a\\ f\end{pmatrix},\qquad
f:=\operatorname{tr}\bigl(K^{-1}U^\top CU\bigr),\quad
g:=\operatorname{tr}\bigl(K^{-1}U^\top CU\,K^{-1}U^\top CU\bigr), \tag{5}$$

with $a$, $b$, $e$ from (4). If the solution has $w,\kappa>0$, it minimizes $J$ over the cone, and the deployed
metric $P+(\kappa/w)\,UK^{-1}U^\top$ has the same $J$.

*Proof.* With $B_1=P$ and $B_2=UK^{-1}U^\top$, $L=d-2\sum_i c_i\operatorname{tr}(B_iC)+\sum_{ij}c_ic_j
\operatorname{tr}(B_iCB_jC)$ for $c=(w,\kappa)$. The matrix $\operatorname{tr}(B_iCB_jC)$ is a Gram matrix of
$C^{1/2}B_iC^{1/2}$, with entries $b$, $e$, $g$, and the linear term has entries $a$, $f$. Proposition 1 applies to
the cone, and $J$ is invariant to the factor $w$. ∎

For an invariant basis with $K=\Lambda$, (5) gives $\kappa=1$ and $w=S_1/S_2$, in agreement with Corollary 4.

## 5. Estimation from the gradient stream

The five quantities in (5) are linear in $C$ ($a$, $f$) or quadratic in $C$ ($b$, $e$, $g$). We estimate them
over the interval between two refreshes, during which $D$, $U$ and $K$ are held fixed.

**Assumption A1 (independent steps, common second moment).** Write $\tilde Z_s := Z_sD^{-1/2}$. Over the interval,
the blocks $\tilde Z_s$ of different steps are independent, they are independent of $D$, $U$ and $K$, and they
share one second moment $M:=\mathbb E[\tilde Z_s^\top\tilde Z_s]$. *Status:* an approximation. The weights at step
$t$ depend on earlier blocks, the diagonal is a running average of the same gradients, and the second moment
varies along the trajectory. Section 7 reports the only test, which is indirect.

Let $\omega_s$ be the weights of the running average over the interval, renormalized to $\sum_s\omega_s=1$, let
$c_2:=\sum_{s\ne t}\omega_s\omega_t$, let $P_s:=\tilde Z_sU$, and for $s\ne t$ let
$G_{st}:=\tilde Z_s\tilde Z_t^\top-P_sP_t^\top=\tilde Z_sP\tilde Z_t^\top$. For $\delta=0$ the estimators are

$$\hat a=\sum_s\omega_s\bigl(\lVert\tilde Z_s\rVert_F^2-\lVert P_s\rVert_F^2\bigr),\qquad
\hat f=\sum_s\omega_s\lVert P_sK^{-1/2}\rVert_F^2, \tag{6}$$

$$\hat b=\frac1{c_2}\sum_{s\ne t}\omega_s\omega_t\lVert G_{st}\rVert_F^2,\qquad
\hat e=\frac1{c_2}\sum_{s\ne t}\omega_s\omega_t\operatorname{tr}\bigl(K^{-1}P_s^\top G_{st}P_t\bigr),\qquad
\hat g=\frac1{c_2}\sum_{s\ne t}\omega_s\omega_t\lVert P_sK^{-1}P_t^\top\rVert_F^2 . \tag{7}$$

**Proposition 6 (unbiasedness).** Under A1 and for $\delta=0$, the estimators (6) and (7) are unbiased for $a$,
$f$, $b$, $e$, $g$ evaluated at $C=M$.

*Proof.* The estimators (6) are linear in $\tilde Z_s^\top\tilde Z_s$. Each summand of (7) is bilinear in
$\tilde Z_s^\top\tilde Z_s$ and $\tilde Z_t^\top\tilde Z_t$ with $s\ne t$, so its expectation factorizes by
independence into the corresponding trace at $M$, and the weights $\omega_s\omega_t/c_2$ sum to one. ∎

Three qualifications bound what Proposition 6 delivers.

- **Varying second moments.** If the blocks have second moments $M_s$ with $\bar M=\sum_s\omega_sM_s$, the linear
  estimators remain unbiased for $\bar M$, and $\mathbb E\hat b=[\,b(\bar M)-\sum_s\omega_s^2\,b(M_s)\,]/c_2$,
  which lies below $b(\bar M)$ when the $M_s$ differ. The same holds for $\hat e$ and $\hat g$.
- **Damping.** With $E:=\delta D^{-1}$ and $C=M+E$, the linear quantities gain the known terms
  $\operatorname{tr}(PE)$ and $\operatorname{tr}(K^{-1}U^\top EU)$. The quadratic quantities gain a known term and a
  cross term that is linear in $M$, for example $b(C)=b(M)+2\operatorname{tr}(PMPE)+\operatorname{tr}(PEPE)$. Each
  cross term needs one further linear accumulator.
- **Target.** The estimators target the average of the second moment over one interval. That average equals the
  whitened $T$ of (1) only if the second moment is constant over the memory of the running average.

A product of one step with itself would add that step's own noise to the quadratic estimators, which is why (7)
pairs different steps only. When only consecutive pairs are kept, the normalizer $c_2$ is replaced by
$\sum_s\omega_s\omega_{s-1}$.

The same pairing estimates the two traces of (2) for any $Y$ fitted from earlier steps,

$$\hat N=\sum_s\omega_s\operatorname{tr}\bigl(\tilde Z_sY\tilde Z_s^\top\bigr),\qquad
\hat Q=\frac1{c_2}\sum_{s\ne t}\omega_s\omega_t\bigl\lVert\tilde Z_sY\tilde Z_t^\top\bigr\rVert_F^2,\qquad
\hat J = 1-\frac{\hat N}{\sqrt{d\,\hat Q}} . \tag{8}$$

Under A1, $\hat N$ and $\hat Q$ are unbiased for $\operatorname{tr}(YM)$ and $\operatorname{tr}(YMYM)$. The ratio
$\hat J$, which we call the forward estimate, is consistent and is biased at order one over the number of steps,
and the solution of (5) with estimated entries carries a bias of the same order.

## 6. Resulting algorithm

Each rule is listed as derived above or as resting on a measurement of Section 7.

- **Diagonal** (measured). $D$ is the damped running average of squared gradients, as in the current optimizer.
  It does not satisfy item 3 of Corollary 3.
- **Basis** (stationarity derived for an invariant subspace, estimation by the sketch measured). $U$ spans the
  leading eigenvectors of the whitened running average, estimated by the warm-started sketch.
- **Choice of subspace** (measured). The retained eigenpairs are those with the largest eigenvalues. The current
  optimizer ranks them by $\lambda-1-\log\lambda$.
- **Weights** (derived for an invariant basis with population eigenvalues, otherwise measured). $K$ holds the
  sketch's eigenvalue estimates and is not refitted.
- **Level** (derived, Proposition 5, with estimators (6) and (7)). At each refresh the statistics accumulated over
  the interval that is ending, for the basis deployed in that interval, give $(w,\kappa)$ by (5). The newly fitted
  basis is deployed with relative inverse level $w/\kappa$ in place of $1$. That the ratio measured for one basis
  suits the next is a measured fact. The level stays at $1$ when fewer than two pairs of steps exist or when the
  solution of (5) is not positive.

## 7. Measurements

**Scoring.** One training run of the B16 configuration on Llama-3.2-1B is split into six streams by step index
modulo six. Each stream carries its own running average with the time constant of the original, so the streams
are independent samples of one trajectory. Metrics are fitted on up to four streams and scored on the remaining
two with $J$ computed from products of the two scoring streams, which removes the sampling noise of the reference
from the quadratic trace. All values are for layer 3 at step 200.

| side (width $d$) | current optimizer | level by (5), largest-eigenvalue choice | exact top-256 of the same data, level from its own leftover spectrum | the previous column extrapolated to infinitely many samples |
|---|---|---|---|---|
| `up_proj.B` (8192) | 0.396 | 0.396 | 0.395 | 0.378 |
| `gate_proj.B` (8192) | 0.135 | 0.133 | 0.131 | 0.115 |
| `down_proj.A` (8192) | 0.385 | 0.385 | 0.374 | 0.355 |
| `q_proj.A` (2048) | 0.293 | 0.280 | 0.248 | 0.23 |
| `q_proj.B` (2048) | 0.304 | 0.291 | 0.279 | 0.27 |
| `v_proj.B` (512) | 0.199 | 0.159 | 0.196 | 0.165–0.186 |

The extrapolation is a line in the reciprocal of the number of pooled streams. Its two fits agree within 0.01
except on `v_proj.B`, where the second column lies below it. The last two columns use one choice of subspace and
one rule for the level, so they are references and not the minimum of $J$ over $\mathcal F$.

The rules of Section 6 that are listed as measured rest on the following findings against the same target.

| rule | finding |
|---|---|
| diagonal | with the rank-256 part present, the diagonal of the population metric and the optimizer's diagonal differ by at most 0.02 in $J$ on six side types |
| basis | minimizing $J$ jointly over the diagonal and the low-rank part, from six starting points, returns the top-256 of the whitened matrix on all 13 sides tried |
| choice of subspace | the best contiguous choice of 256 eigen-directions takes none from the bottom of the spectrum on the 2048- and 8192-wide sides |
| weights | the best weights in hindsight lower $J$ by at most 0.004 on the 8192-wide sides and by nothing beyond the level elsewhere |
| level transfer | the level by (5) is within 0.002 of the best level in hindsight on the `q_proj` and `v_proj` sides |
| level from the fit's own data | worse than level 1 by 0.005 to 0.03 on the 8192-wide sides |
| A1, indirectly | the forward estimate (8) from 16 steps ranks 14 candidate metrics as the six-stream score does, with rank correlation at least 0.89 on five sides |

The rank correlation does not detect a bias common to all candidates, so it does not test the level of
$\hat J$.

## 8. Status and limits

- The level rule is measured on replayed gradient rows. It is not yet implemented in the optimizer, and no
  training-loss comparison exists.
- On `q_proj.A` and `q_proj.B` the sketched basis scores worse than the exact top-256 of the same data. No change
  to the probe count removed that difference in the replay.
- A dense metric fitted on four pooled streams scores far below every member of $\mathcal F$ on four side types.

| side | rank-256 extrapolation | dense, four pooled streams |
|---|---|---|
| `up_proj.B` | 0.378 | 0.205 |
| `down_proj.A` | 0.355 | 0.082 |
| `q_proj.A` | 0.23 | 0.077 |
| `q_proj.B` | 0.27 | 0.080 |

- Existence of an interior minimizer of $L$ over $\mathcal F$, monotone decrease of the diagonal fixed-point step,
  and the transfer of the level between consecutive bases are not proved.

## Provenance

- Exact and estimated residuals of Corollary 3, checked against finite differences and on a small problem with
  known $T$: `lora_playground/metric_conditions.py`, `tests/test_metric_conditions.py`.
- Replay and scoring scripts: `scripts/diag/dmm_replay.py`, `dmm_cross.py`, `dmm_oracle.py`, `dmm_pool.py`,
  `dmm_minor.py`, `dmm_debiased.py`, `dmm_prequential.py`, `joint_family_ceiling.py`.
- Population passes at frozen checkpoints: `scripts/diag/pop_truth_early.py` and
  `results/pop_truth_early/summary_by_type.txt`.
- Tables of Sections 7 and 8: `results/dmm_replay/minor_<side>.txt` and `pool_<side>.txt`,
  `results/joint_family_ceiling/summary.txt`, `results/dmm_prequential/<side>.json`.
- Captured rows: `/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16_400`.
