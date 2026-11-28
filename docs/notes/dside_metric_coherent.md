# The d-side preconditioner as the minimizer of one criterion

One side of an adapter has width $d$ and receives, at update $s$, a block of gradient rows $Z_s\in\mathbb R^{r\times d}$
with $S_s:=Z_s^\top Z_s$. The optimizer multiplies the gradient by a $d\times d$ inverse metric $Y$. We state one
estimation problem for $Y$, solve it, derive a per-update rule from it, and give the status of every detail of the
code that implements that rule.

## 1. Model, family and criterion

**Target.** Let $T_s:=\mathbb E[S_s\mid\mathcal F_{s-1}]$ be the second moment of block $s$ given the past
$\mathcal F_{s-1}$. With a decay $\beta$ between zero and one and $\rho:=1-\beta$, the target and its running estimate
at update $t$ are as follows. The decay defines which average of the $T_s$ is estimated, and its value is a
modelling choice.

$$T:=\rho\sum_{s\le t}\beta^{t-s}T_s,\qquad M:=\rho\sum_{s\le t}\beta^{t-s}S_s .$$

**Family.** Let $D$ be a positive diagonal matrix, $U\in\mathbb R^{d\times k}$ have orthonormal columns $u_i$,
$P:=I-UU^\top$, $K=\operatorname{diag}(K_i)$ be positive weights and $w>0$. The family is

$$Y=D^{-1/2}RD^{-1/2},\qquad R:=wP+UK^{-1}U^\top,\qquad \ell:=1/w. \tag{1}$$

We call $\ell$ the level and $C:=D^{-1/2}MD^{-1/2}$ the whitened estimate, with eigenvalues
$\lambda_1\le\dots\le\lambda_d$ and eigenvectors $v_i$. The optimizer applies $Y$ in total, half before the polar step
and half after, so the unrestricted ideal is $Y=T^{-1}$.

**Constraint.** The constrained family adds $K_i\ge\ell$ for every $i$ to (1). Then
$Y^{-1}=D^{1/2}\bigl(\ell I+U(K-\ell I)U^\top\bigr)D^{1/2}$ is a diagonal matrix plus a positive semidefinite matrix of
rank $k$. The constraint is a modelling choice, and Section 4 states what depends on it.

**Criterion.** For a positive definite matrix $A$,

$$\Phi(Y;A):=\operatorname{tr}(YA)-\log\det Y,\qquad \Phi(Y;T)-d-\log\det T=2\,\mathrm{KL}\bigl(N(0,T)\,\|\,N(0,Y^{-1})\bigr). \tag{2}$$

$\Phi(\,\cdot\,;A)$ is strictly convex with minimizer $A^{-1}$, the matrix the optimizer should apply, and it is
linear in $A$. For independent Gaussian rows it is the negative log-likelihood of the precision $Y$ up to scale. In
the list of Donoho, Gavish and Johnstone (arXiv 1311.0851, their Section 3) it is the entropy loss with estimate $Y^{-1}$.

The first two properties do not single out $\Phi$, since $\operatorname{tr}(YAY)-2\operatorname{tr}Y$ shares both.
Taking $\Phi$ is a choice, listed among the open gaps. Its linearity carries both lemmas and the per-update rule.

**The problem** is to minimize $\Phi(Y;T)$ over the constrained family, and the estimator minimizes $\Phi(Y;M)$ over
it. The assumptions below are each used only where cited.

- **(A1)** $M\succ0$. If $M$ is singular and $k$ is positive, $\Phi(\,\cdot\,;M)$ is unbounded below on (1), since
  a column $u_i$ in the null space with $K_i\to0$ sends $\Phi\to-\infty$. *Violated* when the running average holds
  fewer than $d$ effective rows. *Untested.*
- **(A2)** $D$ is fixed before the data. *Violated:* the code whitens with a damped running diagonal of the
  same rows (Table 3), so the family itself moves with the data.
- **(A3)** $M$ is the average of $m$ independent blocks with common mean $T$, with any dependence between the rows
  of one block. *Violated:* $T_s$ drifts, and running-average weights make $m$ an effective count (Section 5).
- **(A3g)** (A3) with independent Gaussian rows, so that $M$ averages $n=mr$ independent rows. *Violated by
  construction.* With $G$ the minibatch gradient of the adapted weight matrix, the blocks of the two factors are
  $B^\top G$ and $(GA^\top)^\top$ up to scale. The $r$ rows are linear images of one $G$, and $S_s$ is a quadratic form in it.

## 2. Unbiasedness

**Lemma 1 (unbiasedness).** If $Y_s$ is $\mathcal F_{s-1}$-measurable, then
$\mathbb E[\Phi(Y_s;S_s)\mid\mathcal F_{s-1}]=\Phi(Y_s;T_s)$. For a $Y$ fixed before the data, $D$ included, $\mathbb E\,\Phi(Y;M)=\mathbb E\,\Phi(Y;T)$.

*Proof.* $\Phi(Y_s;S_s)-\Phi(Y_s;T_s)=\operatorname{tr}\bigl(Y_s(S_s-T_s)\bigr)$ has conditional mean zero, and the
second claim sums the first with weights $\rho\beta^{t-s}$. ∎

The lemma requires second moments only: no independence across updates and no product of two updates. It
applies to the updates $K^+$ and $\ell^+$ of rule (6), which read block $s$ at a state fixed before it. It applies
neither to a $\hat Y$ computed from $M$ (Section 5) nor to a member whose $D$ is computed from $M$.

**Remark (the quadratic objective).** A second criterion with the same unrestricted minimizer is

$$L(Y;A):=\lVert I-A^{1/2}YA^{1/2}\rVert_F^2=d-2\operatorname{tr}(YA)+\operatorname{tr}(YAYA).$$

$L$ is quadratic in $A$, and for deterministic $T$ the plug-in $L(Y;M)$ exceeds $L(Y;T)$ in mean by
$\mathbb E\lVert Y^{1/2}(M-T)Y^{1/2}\rVert_F^2$. An unbiased estimate requires two estimates $M_a$, $M_b$ with
$\mathbb E[M_a\otimes M_b]=T\otimes T$, an assumption on the dependence between updates that Lemma 1 does not require.

## 3. The minimizer within the family

Let $c_i:=u_i^\top Cu_i$ and $f(x):=x-\log x-1$, which is convex and vanishes only at its minimizer $x=1$.

**Theorem 2 (minimizer).** Assume (A1) and $0<k<d$. Parts (a)–(e) concern family (1) without the constraint.

- **(a) Weights and level, at any $U$ and $D$.** The unique minimizer of $\Phi(Y;M)$ over $(K,w)$ is
  $K_i=c_i$ and $\ell=\operatorname{tr}(PC)/(d-k)$, and there $\operatorname{tr}(YM)=d$.
- **(b) Directions, at any $D$, $K$, $w$.** Some minimizer over $U$ has eigenvectors of $C$ as columns. With $w$
  fixed, a minimizer over $(U,K)$ is the eigenvectors with the $k$ largest $f(w\lambda_i)$ and $K_i=\lambda_i$.
- **(c) Selection and level, at any $D$.** A minimizer over $(U,K,w)$ exists. Up to relabelling equal eigenvalues,
  its complement is a run $\lambda_{j+1},\dots,\lambda_{j+d-k}$ with mean $\ell_j$ as level. The retained set is the $k$
  largest $f(\lambda_i/\ell_j)$, and $j\in\{0,\dots,k\}$ minimizes the function $G$ of (3).
- **(d) Diagonal, at any $R$.** With $g_j:=D_j^{-1/2}$, $\Phi=g^\top(R\circ M)g-\sum_j\log g_j^2-\log\det R$ is
  strictly convex and coercive on positive $g$. Its unique minimizer is characterized by a unit diagonal of $YM$. A
  positive diagonal of $M$ suffices for this part.
- **(e) Gauge.** $(D,w,K)$ and $(D/w,\,1,\,wK)$ give the same $Y$, so the level is the scale of $D$.
- **(f) Constrained family, at any $D$.** A minimizer over $(U,K,w)$ subject to $K_i\ge\ell$ is the eigenvectors of the
  $k$ largest eigenvalues with $K_i=\lambda_i$ and $\ell$ the mean of the others.

$$G(j):=(d-k)\log\ell_j-\sum_{i=j+1}^{j+d-k}\log\lambda_i=\Phi-d-\log\det M\ \ge 0,\qquad \ell_j:=\frac1{d-k}\sum_{i=j+1}^{j+d-k}\lambda_i. \tag{3}$$

*Proof.*

- (a) With $\eta_i:=1/K_i$, $\Phi=w\operatorname{tr}(PC)+\sum_i\eta_ic_i-(d-k)\log w-\sum_i\log\eta_i+\sum_j\log D_j$.
  This function is strictly convex in $(w,\eta)$ with the stated stationary point, and (A1) makes $c_i$ and
  $\operatorname{tr}(PC)$ positive. Substituting gives $\operatorname{tr}(RC)=(d-k)+k$.
- (b) Let $R$ have eigenpairs $(\gamma_a,q_a)$, so $\operatorname{tr}(RC)=\sum_{a,b}\gamma_a\lambda_b(q_a^\top v_b)^2$
  with a doubly stochastic matrix of squares. By Birkhoff's theorem the sum is smallest at a permutation $\pi$. The
  member $\sum_a\gamma_av_{\pi(a)}v_{\pi(a)}^\top$ of (1) has the same $\log\det$ and no larger trace.
- (b), fixed $w$. For a member aligned with eigenvectors, with retained index set $I$, part (a) gives $K_i=\lambda_i$ and
  $\Phi=w\operatorname{tr}C-d\log w+\sum_j\log D_j-\sum_{i\in I}f(w\lambda_i)$.
- (c) For each of the finitely many $I$ the last expression is coercive in $w$, so a joint minimizer $(I,w)$ exists,
  $w$ solves (a), and $I$ is optimal for that $w$. Since $f$ is convex, the $d-k$ smallest $f(\lambda_i/\ell)$ are
  consecutive in the sorted spectrum. Substituting (a) gives (3), and concavity of the logarithm gives $G\ge0$.
- (d) $\operatorname{tr}(YM)=g^\top(R\circ M)g$. The Schur product theorem applied to $(R-\lambda_{\min}(R)I)\circ M$
  gives $R\circ M\succeq\lambda_{\min}(R)\operatorname{diag}(M)\succ0$. The gradient in $\log g_j$ is twice $(YM)_{jj}$
  minus two. Part (e) is a substitution in (1).
- (f) The constraint makes the $1/K_i$ the $k$ smallest eigenvalues of $R$, so the permutation of (b) pairs them with
  the $k$ largest $\lambda_i$. At that alignment $\Phi$ is convex in $(w,\eta)$, and its minimizer (a) satisfies the
  constraint, because each of the $k$ largest eigenvalues is at least the mean of the others. ∎

Condition (d) equates the covariance between coordinate $j$ of a row and of the preconditioned row with its value
under the model $N(0,Y^{-1})$. Summed over $j$ it gives $\operatorname{tr}(YM)=d$, which with the weight equations of
(a) is the level equation. Once $D$ solves (d), the level is therefore not a separate block.

**Scope of the theorem.** Every part is algebra on the given $M$ and $D$. An M-estimator reading requires (A2).

- Proved: (a) and (d) are unique blockwise minimizers. (b), (c) and (f) give global minimizers at a given $D$, unique
  up to repeated $\lambda_i$, ties in $f$ and ties of $G$ over $j$. Alternating (c) with (d) never raises $\Phi$.
- Open: a joint minimizer over $(D,U,K,w)$. With the constraint that problem is Gaussian maximum-likelihood factor
  analysis. The family is not closed, since an entry of $\ell D$ can tend to zero (the Heywood case), and $\Phi$ is
  not jointly convex. No factor-analysis source was checked for existence or uniqueness.

**Proposition 3 (quadratic objective, same directions).** At fixed $D$ and $w$, a minimizer of $L(Y;M)$ over
$(U,K)$ is the eigenvectors of $C$ with the $k$ largest $|1-w\lambda_i|$ and $K_i=\lambda_i$.

*Proof.* With $G_U:=U(K^{-1}-wI)U^\top$, $L=\lVert(I-wC)-C^{1/2}G_UC^{1/2}\rVert_F^2$. By the Eckart–Young theorem the
best symmetric approximant of $I-wC$ of rank $k$ is its part on the $k$ eigenvalues of largest modulus, which is
$C^{1/2}G_UC^{1/2}$ for the corresponding eigenvectors and $K_i=\lambda_i$. This member need not satisfy the constraint. ∎

Both criteria therefore return eigenvectors of $C$ with $K_i=\lambda_i$, and differ in the four rows of Table 1.

**Table 1. Where the two criteria differ** (sums over the complement of the retained set).

| | $\Phi$ of (2) | $L$ |
|---|---|---|
| retained set at level $\ell$ | $k$ largest $f(\lambda_i/\ell)$ | $k$ largest $\lvert1-\lambda_i/\ell\rvert$ |
| level | $\sum\lambda_i/(d-k)$ | $\sum\lambda_i^2/\sum\lambda_i$ |
| diagonal condition | $(YM)_{jj}=1$ | $(YM)_{jj}=(YMYM)_{jj}$ |
| weights at a basis that is not an eigenbasis | $K_i=c_i$ | $\sum_m(u_i^\top Cu_m)^2(K_m^{-1}-w)=c_i-w\,u_i^\top C^2u_i$ |

## 4. Selection: unit level, fitted level and the constraint

**Corollary 4 (exact eigenpairs of $C$ at one $D$).**

- (i) *Unit level, no constraint.* By Theorem 2(b) the minimizer over $(U,K)$ is the $k$ largest $f(\lambda_i)$ with
  $K_i=\lambda_i$. Since $f$ is unbounded near zero, this rule favours the small eigenvalues of a noisy $C$.
- (ii) *Fitted level, no constraint.* The minimizer is the scan of Theorem 2(c). It is the $k$ largest eigenvalues
  if and only if $j=0$ minimizes $G$, for instance when the $d-k$ smallest eigenvalues are equal.
- (iii) *Constrained family.* The minimizer is the $k$ largest eigenvalues at the fitted level, by Theorem 2(f).

**Table 2. The three rules in simulation** with $D=\operatorname{diag}M$, which violates (A2) (Gaussian rows, sizes
in the check script; the last three columns are the mean of $\Phi(\hat Y;T)$ above its unrestricted minimum).

| population spectrum of $C_0$ | rows | (i) retains an eigenvalue below one | (ii) retains bottom eigenvalues | (i) | (ii) | (iii) |
|---|---|---|---|---|---|---|
| flat complement, six eigenvalues from 3 to 12 | 1000 | all trials | no trial | 5.10 | 1.18 | 1.18 |
| identity | 125 | all trials | all trials | 7.34 | 7.97 | 2.16 |

Neither unconstrained rule returns the $k$ largest eigenvalues in general. The rule that always does is the
constrained minimizer (iii), and Section 6 derives the per-update rule against it.

## 5. Finite samples

The unbiasedness lemma covers a $Y$ fixed before the data. The minimizer $\hat Y$ of $\Phi(\,\cdot\,;M)$ depends on $M$, so
$\Phi(\hat Y;M)$ underestimates $\Phi(\hat Y;T)$. Write $C_0:=D^{-1/2}TD^{-1/2}$.

**Lemma 5 (gap).** For any estimator, and with value $\operatorname{tr}(\hat YT)-d$ if $\hat Y$ satisfies Theorem 2(a) on $M$,

$$\Phi(\hat Y;T)-\Phi(\hat Y;M)=\operatorname{tr}\bigl(\hat Y(T-M)\bigr). \tag{4}$$

*Proof.* The $\log\det$ terms cancel, and $\operatorname{tr}(\hat YM)=d$ by (a). ∎ The held-out scale
$\operatorname{tr}(\hat YT)/d$ of an in-sample solution is therefore one plus the gap per coordinate.

**Proposition 6 (first-order gap).** Assume (A1)–(A3). Let $C_0$ have eigenvalues $\tau_i$, of which $I$ indexes the $k$
largest, with complement mean $\bar\tau$. Let $\hat Y$ retain the $k$ largest eigenvalues of $C$ with the scalars of
Theorem 2(a). Let $v_{ij}$ be the variance of $(C-C_0)_{ij}$ in that eigenbasis and $v_c$ that of the
complement's trace. To second order in $C-C_0$, valid when $v_{ij}\ll(\tau_i-\tau_j)^2$ across the cut,

$$\mathbb E\operatorname{tr}\bigl(\hat Y(T-M)\bigr)\approx\underbrace{\sum_{i\in I}\frac{v_{ii}}{\tau_i^2}}_{\text{weights}}
+\underbrace{\sum_{i<j\in I}\frac{2v_{ij}}{\tau_i\tau_j}}_{\text{rotations in the span}}
+\underbrace{\frac{v_c}{(d-k)\bar\tau^2}}_{\text{level}}
+\underbrace{\sum_{i\in I}\sum_{j\notin I}\frac{2v_{ij}(\tau_i-\bar\tau)}{\tau_i\bar\tau(\tau_i-\tau_j)}}_{\text{directions out of the span}}. \tag{5}$$

Under (A3g), $v_{ij}=\tau_i\tau_j/n$ off the diagonal and twice that on it, and (5) becomes

$$\frac2n\Bigl[k+\tfrac{k(k-1)}2+\tfrac{\sum_{j\notin I}\tau_j^2}{(d-k)\bar\tau^2}+\sum_{i\in I}\sum_{j\notin I}\frac{\tau_j}{\bar\tau}\,\frac{\tau_i-\bar\tau}{\tau_i-\tau_j}\Bigr]. \tag{5g}$$

*Proof.* Let $\theta$ be local coordinates of (1) at the population minimizer, $H$ the Hessian of $\Phi(\,\cdot\,;T)$
and $h:=\nabla_\theta\operatorname{tr}\bigl(Y(\theta)(M-T)\bigr)$. Linearity of (2) in $M$ gives
$\hat\theta-\theta\approx-H^{-1}h$, so the mean gap is $\operatorname{tr}(H^{-1}\operatorname{Cov}h)$. At an eigenbasis $H$
is diagonal in the coordinates $1/K_i$, $w$ and one rotation angle per pair of eigenvectors, so only the variances
of the components of $h$ enter. For $i\in I$, $j\notin I$ the angle has

$$H=\frac{2(\tau_i-\bar\tau)(\tau_i-\tau_j)}{\tau_i\bar\tau},\qquad h=\frac{2(\tau_i-\bar\tau)}{\tau_i\bar\tau}\,(C-C_0)_{ij}. \qquad ∎$$

With $m$ independent blocks, $v_{ij}$ is the variance over blocks of the block's entry divided by $m$. We define the
effective rows per block $r_{\rm eff}$ as the ratio of the value $\tau_i\tau_j/r$ for independent Gaussian rows to that
variance. When the ratio is the same for all pairs, (5) is (5g) with $n=mr_{\rm eff}$. For running-average weights
over $t$ updates, $m=(1+\beta)(1-\beta^t)/\bigl((1-\beta)(1+\beta^t)\bigr)$ per stream of independent blocks.

A flat complement makes every summand of the last term of (5g) equal to one, and (5g) is then $2/n$ times the number
of parameters: $k$ weights, $k(k-1)/2$ rotations and $k(d-k)$ directions out of the span. Under (A3g) the directions
therefore carry almost all of the gap. The summands are convex in $\tau_j$, so the flat complement gives the
smallest value of (5g) among complements of equal mean, and a summand diverges as $\tau_j\to\tau_i$. The gap of a $D$
computed from the data and the gap of the selection are not derived.

**Proposition 7 (cross-fitted scalars).** Let $\hat U$ be any basis and $C'$ the whitened average of fresh blocks,
with $\mathbb E[C'\mid\hat U]=C_0'$. Write $T'$ for the matrix with $C_0'=D^{-1/2}T'D^{-1/2}$ and
$a_i':=\hat u_i^\top C_0'\hat u_i$. Set $\tilde K_i:=\hat u_i^\top C'\hat u_i$ and $\tilde\ell:=\operatorname{tr}(\hat PC')/(d-k)$.

- (i) $\mathbb E[\tilde K_i\mid\hat U]=a_i'$ and $\mathbb E[\tilde\ell\mid\hat U]=\operatorname{tr}(\hat PC_0')/(d-k)$. These
  means are the minimizers of $\Phi(\,\cdot\,;T')$ over $(K,w)$ at $\hat U$, by Theorem 2(a) applied to $T'$.
- (ii) For any scalars $(K,\ell)$ at $\hat U$, $\Phi(Y;T')$ exceeds its minimum over scalars at $\hat U$ by exactly
  $\sum_if(a_i'/K_i)+(d-k)\,f\bigl(\operatorname{tr}(\hat PC_0')/((d-k)\ell)\bigr)$.
- (iii) For any row law, $\mathbb E[a_i'/\tilde K_i\mid\hat U]\ge1$ and likewise for the level, so the expected
  scale $\operatorname{tr}(\tilde YT')/d$ is at least one. Under (A3g) with $n'$ fresh rows the first mean is
  $n'/(n'-2)$, and the scale exceeds one by $2k/((n'-2)d)$ and a level term of order $1/(n'd)$.

*Proof.* (i) is linearity. (ii) substitutes into the expression in the proof of Theorem 2(a). (iii) is Jensen's
inequality for $x\mapsto1/x$, and $n'\tilde K_i/a_i'\sim\chi^2_{n'}$ under (A3g). ∎

The proposition describes the estimator that takes the directions from the running average up to a refresh and the
scalars from the blocks after it. Its target $T'$ is the mean of those blocks, which equals the target $T$ of
Section 1 only without drift. The leave-one-out form of (i) is equations (9)–(10) of Bartz (arXiv 1611.00798).
Cross-fitting removes the excess (ii) of the scalars and leaves the excess of $\hat U$ and the selection. By (iii),
a measured scale below one is a sampling fluctuation or a sign that the scoring target or diagonal differs from
that of the fit, and non-Gaussian rows cannot produce it in expectation.

**Remark (eigenvectors of $M$, and when not).** Let the projector $\Pi(C)$ onto the retained span depend on the data
through $C$ only and satisfy $\Pi(QCQ^\top)=Q\Pi(C)Q^\top$ for orthogonal $Q$. Take $Q=VSV^\top$ with $V$ an eigenbasis
of $C$ and $S$ a diagonal sign matrix. Then $QCQ^\top=C$, so $V^\top\Pi V$ commutes with every $S$ and is diagonal, and
eigenvectors of $C$ span $\Pi$ (the class of Ledoit and Wolf, arXiv 1207.5322, Section 3.1). The argument fixes
neither which eigenvectors nor the weights. Its hypotheses fail here: $D$ singles out the coordinate axes, and blocks
arrive one by one, so dependence through $C$ only is a restriction that sufficiency of $M$ under (A3g) cannot lift.

## 6. The per-update rule

The state $(D,U,K,\ell)$ models the whitened running average by $N:=R^{-1}=\ell P+UKU^\top$. With
$\tilde Z:=Z_sD^{-1/2}$, the rule replaces the unstored average in $M_s=\beta M_{s-1}+\rho S_s$ by $N$, which defines
$\hat C_s:=\beta N+\rho\tilde Z^\top\tilde Z$. Every statistic of block $s$ is read at the state before block $s$:

$$K_i^+=\beta K_i+\rho\lVert\tilde Zu_i\rVert^2,\qquad
\ell^+=\beta\ell+\rho\,\frac{\lVert\tilde Z\rVert_F^2-\lVert\tilde ZU\rVert_F^2}{d-k},\qquad
U^+=\operatorname{qr}\Bigl(UK+\tfrac\rho\beta\tilde Z^\top\tilde ZU\Bigr). \tag{6}$$

**Proposition 8 (what rule (6) computes).**

- (i) $(K^+,\ell^+)$ is the exact minimizer of $\Phi(\,\cdot\,;\hat C_s)$ over $(K,w)$ at $U$, and
  $\ell^+=(\operatorname{tr}\hat C_s-\sum_iK_i^+)/(d-k)$. Both are linear in $S_s$, so the unbiasedness lemma applies, and the
  conditional mean of $K_i^+$ is $\beta K_i+\rho\,u_i^\top D^{-1/2}T_sD^{-1/2}u_i$.
- (ii) $UK+\tfrac\rho\beta\tilde Z^\top\tilde ZU=\hat C_sU/\beta$, so $U^+$ is one step of orthogonal iteration on $\hat C_s$.
- (iii) Replace $\tilde Z^\top\tilde Z$ by a fixed $C_0$ with distinct eigenvalues $\tau_i$. The fixed points of (6)
  are the eigenvector subsets of $C_0$ with $K$ their eigenvalues and $\ell$ the mean of the others.
- (iv) At a fixed point of (iii), a perturbation of column $i$ toward a complement eigenvector $v_j$ is multiplied by
  $\beta+\rho\tau_j/\tau_i$ per step. Only the $k$ largest eigenvalues form a stable fixed point.

*Proof.* (i) is Theorem 2(a) with $u_i^\top Nu_i=K_i$ and $\operatorname{tr}(PN)=(d-k)\ell$. (ii) uses $NU=UK$.
(iii) A fixed point has $C_0U=U\Theta$ with $\Theta$ upper triangular, and $\Theta=U^\top C_0U$ is symmetric, hence
diagonal. (iv) $\hat C_s(v_i+\varepsilon v_j)=\tau_iv_i+\varepsilon(\beta\tau_i+\rho\tau_j)v_j$. ∎

By (i), the tracked $K_i$ is a running average of Rayleigh quotients at the past bases, not $u_i^\top Cu_i$ at the
current one. Table 3 gives the status of every detail of the code that runs (6). Its diagonal is $D_q:=q/q_{\max}+\delta$, where
$q$ is the running average of the squared entries of the rows and $\delta$ a damping constant.

**Table 3. Status of each detail of the per-update rule as coded.**

| detail | status |
|---|---|
| $K^+$ and $\ell^+$ of (6) | follows from the criterion: Proposition 8(i) |
| block $s$ is read at the state before it and committed after the step | follows: the measurability Lemma 1 requires |
| $U^+$ computed as the QR factor of $U+\tfrac\rho\beta\tilde Z^\top\tilde ZUK^{-1}$ | exact: a positive column scaling keeps the QR factor |
| one power step per block, on $\beta N$ in place of $\beta M_{s-1}$ | approximations, no error bound; $N$ discards the complement's deviation from $\ell P$, the coupling $PCU$ and the off-diagonal of $U^\top CU$ |
| $K^+$ attached to $U^+$ | approximation of order $\rho^2$ per update; $K$ averages Rayleigh quotients at past bases |
| convergence of the stochastic recursion at constant $\rho$ | open |
| the $k$ largest eigenvalues | follows for the constrained family: Theorem 2(f), Proposition 8(iv); $K_i\ge\ell$ is not enforced |
| the step applies $K_i/\ell$ at unit level, that is $\ell Y$ | open: relies on the step rule ignoring a side's scale, not verified here |
| rows are whitened by $D_q$ times a scalar, read before block $s$ | modelling choice; violates (A2); not Theorem 2(d) for $k>0$; open |
| the step applies the current $D_q$, also read before its own block | same diagonal as the whitening of that block; the state mixes blocks whitened by earlier $D_q$: open |
| $\beta$ (curvature decay to the power of the update stride), $k$, $\delta$ | free modelling choices |
| start: the sketch-based optimizer runs to its first refresh at update 64 or later, whose $(U,K)$ with $\ell=1$ is the initial state | free choice; the initial state is in another diagonal (Section 7); transient not bounded: open |
| two Cholesky-QR passes in float32 | numerical choice; orthonormality is bounded by a unit test only |

## 7. Relation to the sketch-based optimizer

The default optimizer keeps a randomized sketch and refreshes $(U,K)$ periodically. It differs from the exact
unit-level rule of Corollary 4 in five ways, and no result above covers any of them.

- (a) At each refresh the sketch is reset to the rank-$k$ model with an identity complement applied to new probes.
  After the first refresh the sketched matrix is a running average of that model and the later blocks, not $C$.
- (b) Rows are whitened by the raw running diagonal frozen at the last refresh, while the step applies $D_q$.
- (c) The weights are Ritz values of a Nyström reconstruction on the sketch's span, floored, not $u_i^\top Cu_i$.
- (d) The $k$ largest $f$ are selected among the Ritz values of the sketch's span, not among the $d$
  eigenvalues of $C$. A range finder favours directions of large eigenvalue, so the small eigenvalues that the exact
  unit-level rule retains in Table 2 need not appear among its Ritz values. That effect was not measured here.
- (e) $U$ is stored in 8-bit integers with per-block scales, and the sketch in 16-bit floats.

## 8. Open gaps

- **The diagonal.** The two diagonal conditions of Table 1 are different equations, and the coded $D_q$ satisfies
  neither when $k>0$. Solved at one fixed basis on `up_proj.B`, they move $D$ in opposite directions (the last
  table of `results/online_linear/derivation.md`).
- **The criterion.** (2) is one of several criteria linear in $T$ with minimizer $T^{-1}$, and $L$ is a further
  candidate. By Table 1 the choice changes the selection, the level, the diagonal and the weights.
  *Placeholder: comparison of the candidates against the error of the polar step at finite $r/d$; no result yet.*
- **The size of the gap.** (5g) underestimates the measured in-sample gap on every side (Table 4). By (5) the gap
  scales with the block-level variances $v_{ij}$, which dependence between the rows of a block inflates.
  *Placeholder: per-side table of the measured $v_{ij}$ ratio and $r_{\rm eff}$, from a separate study; no number here.*
- **Drift.** $T$ is defined through $\beta$. No result relates $T$ to the second moment that the next update meets.
- **The constraint.** $K_i\ge\ell$ is a modelling choice. Table 2 reports its effect in one simulation only.
- **Existence of a joint minimizer**, and every row of Table 3 marked open.

## 9. Checks

Table 4 reports one replay with one seed on six sides of the third layer, read at update 250. *In-sample* is the
exact solution of parts (a) and (b) of the theorem on the running average. Its (5g) column takes a flat complement
and $n=mr$, with $m$ from the count formula for three streams that each hold a sixth of the updates.

*Cross-fitted* takes the sketch-based basis with scalars from the blocks after its refresh. $\Delta J_\times$ is the
held-out quadratic score of rule (6) minus that of the sketch-based optimizer, with the paired 2 s.e. of the side. No
standard error was measured for the scale.

**Table 4. Held-out scale $\operatorname{tr}(YT)/d$ and $\Delta J_\times$.**

| side | $d$ | in-sample scale minus one: (5g) | measured | ratio | cross-fitted scale, measured | $\Delta J_\times$ (2 s.e.) |
|---|---|---|---|---|---|---|
| `up_proj.B` | 8192 | 0.023 | 0.275 | 12 | 1.108 | −.008 (.005) |
| `gate_proj.B` | 8192 | 0.023 | 0.231 | 9.9 | 1.092 | +.001 (.008) |
| `down_proj.A` | 8192 | 0.023 | 0.054 | 2.3 | 0.817 | −.013 (.007) |
| `q_proj.A` | 2048 | 0.022 | 0.108 | 4.8 | 0.894 | −.030 (.007) |
| `q_proj.B` | 2048 | 0.022 | 0.431 | 19 | 1.076 | −.017 (.011) |
| `v_proj.B` | 512 | 0.018 | 1.392 | 78 | 1.158 | −.040 (.030) |

The (5g) column is the smallest value (5g) takes at this $n$, and the measured gap exceeds it by the ratio shown.
Proposition 7(iii) puts the expected cross-fitted scale at one or above. Two sides are below one, which by that
proposition is a fluctuation or a difference between the target or diagonal of the fit and of the score.

## Provenance

- Identities, (5) against Monte Carlo with independent, heavy-tailed and dependent rows, Table 2 and the fixed
  points of (6): `python scripts/diag/check_dside_coherent.py` (float64; last line `DSIDE_COHERENT_OK`).
- Table 3: `_oi_init`, `_oi_observe`, `_oi_commit`, `_oi_seed` of `LowRankCurvatureWhitenLoRA` in
  `lora_playground/optim.py` (`--lowrank_track oi`). Section 7: `_refresh_members` there.
- Table 4: `results/online_linear/summary.txt`, members `batch_top_D0`, `fresh_a`, `adfd_noD`, with its 2 s.e. column.
- Sources read: arXiv 1311.0851 (Section 3); arXiv 1207.5322 (Section 3.1); arXiv 1611.00798 (equations (9)–(10)).
