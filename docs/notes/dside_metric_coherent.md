# The d-side preconditioner as the minimizer of one criterion

One side of an adapter has width $d$ and receives, at update $s$, a block of gradient rows $Z_s\in\mathbb R^{r\times d}$
with $S_s:=Z_s^\top Z_s$. The optimizer multiplies the gradient by a $d\times d$ inverse metric $Y$. We state one
estimation problem for $Y$, solve it, derive a per-update rule from it, and give the status of every detail of the
code that implements that rule.

## 1. Model, family and criterion

**Target.** Let $T_s:=\mathbb E[S_s\mid\mathcal F_{s-1}]$ be the second moment of block $s$ given the past
$\mathcal F_{s-1}$. With a decay $\beta$ between zero and one and $\rho:=1-\beta$, the target and its running estimate
at update $t$ are

$$T:=\rho\sum_{s\le t}\beta^{t-s}T_s,\qquad M:=\rho\sum_{s\le t}\beta^{t-s}S_s .$$

The decay $\beta$ defines which average of the $T_s$ is estimated, so it belongs to the problem statement. Its value
is a modelling choice that no result below fixes.

**Family.** Let $D$ be a positive diagonal matrix, $U\in\mathbb R^{d\times k}$ have orthonormal columns $u_i$,
$P:=I-UU^\top$, $K=\operatorname{diag}(K_i)$ be positive weights and $w>0$. The family is

$$Y=D^{-1/2}RD^{-1/2},\qquad R:=wP+UK^{-1}U^\top,\qquad \ell:=1/w. \tag{1}$$

We call $\ell$ the level and $C:=D^{-1/2}MD^{-1/2}$ the whitened estimate, with eigenvalues
$\lambda_1\le\dots\le\lambda_d$ and eigenvectors $v_i$. The optimizer applies $Y$ in total, half before the polar step
and half after, so the unrestricted ideal is $Y=T^{-1}$.

**Constraint.** The constrained family adds $K_i\ge\ell$ for every $i$ to (1). Then
$Y^{-1}=D^{1/2}\bigl(\ell I+U(K-\ell I)U^\top\bigr)D^{1/2}$ is a diagonal matrix plus a positive semidefinite matrix of
rank $k$, which for fixed $D$ is the covariance of probabilistic PCA in $D$-scaled coordinates. The constraint is a
modelling choice, and Section 4 states what depends on it.

**Criterion.** For a positive definite matrix $A$,

$$\Phi(Y;A):=\operatorname{tr}(YA)-\log\det Y,\qquad \Phi(Y;T)-d-\log\det T=2\,\mathrm{KL}\bigl(N(0,T)\,\|\,N(0,Y^{-1})\bigr). \tag{2}$$

$\Phi(\,\cdot\,;A)$ is strictly convex with minimizer $A^{-1}$. When $M$ is the average of $z_az_a^\top$ over $n$ rows,
$n\Phi(Y;M)$ is twice the Gaussian negative log-likelihood of the precision $Y$ up to a constant. In the list of
Donoho, Gavish and Johnstone (arXiv 1311.0851, their Section 3), (2) is the entropy loss with estimate $Y^{-1}$.

We choose (2) for two properties: its unrestricted minimizer is the matrix the optimizer should apply, and it is
linear in $A$. The linearity carries the unbiasedness lemma, the gap identity (4) and the online rule (6).

**The problem.** Minimize $\Phi(Y;T)$ over the constrained family. The estimator minimizes $\Phi(Y;M)$ over it.

**Assumptions**, each used only where cited.

- **(A1)** $M\succ0$. If $M$ is singular and $k$ is positive, $\Phi(\,\cdot\,;M)$ is unbounded below on (1), since
  a column $u_i$ in the null space with $K_i\to0$ sends $\Phi\to-\infty$. *Violated* when the running average holds
  fewer than $d$ effective rows. *Untested.*
- **(A2)** $D$ is fixed before the data. *Violated:* the code whitens with a damped running diagonal of the
  same rows (Table 4), so the family itself moves with the data.
- **(A3)** $M$ is the average of $n$ independent $N(0,T)$ rows. *Violated:* rows of one block share a batch, $T_s$
  drifts, and no bound on fourth moments is known. *Untested.*

## 2. Unbiasedness

**Lemma 1 (unbiasedness).** If $Y_s$ is $\mathcal F_{s-1}$-measurable, then
$\mathbb E[\Phi(Y_s;S_s)\mid\mathcal F_{s-1}]=\Phi(Y_s;T_s)$. For a $Y$ fixed before the data, $D$ included, $\mathbb E\,\Phi(Y;M)=\mathbb E\,\Phi(Y;T)$.

*Proof.* $\Phi(Y_s;S_s)-\Phi(Y_s;T_s)=\operatorname{tr}\bigl(Y_s(S_s-T_s)\bigr)$ has conditional mean zero, and the
second claim sums the first with weights $\rho\beta^{t-s}$. ∎

The lemma requires second moments only: no independence across updates and no product of two updates. It does
not cover a member whose $D$ is computed from $M$.

**Remark (the quadratic objective).** A second criterion with the same unrestricted minimizer is

$$L(Y;A):=\lVert I-A^{1/2}YA^{1/2}\rVert_F^2=d-2\operatorname{tr}(YA)+\operatorname{tr}(YAYA).$$

$L$ is quadratic in $A$. For deterministic $T$, $\mathbb E\operatorname{tr}(YMYM)$ exceeds $\operatorname{tr}(YTYT)$ by
$\mathbb E\lVert Y^{1/2}(M-T)Y^{1/2}\rVert_F^2$. An unbiased estimate of $L(Y;T)$ requires two estimates $M_a$, $M_b$
with $\mathbb E[M_a\otimes M_b]=T\otimes T$, an assumption on the dependence between updates. We take (2) as the
primary criterion because the lemma holds without that assumption.

## 3. The minimizer within the family

Let $c_i:=u_i^\top Cu_i$ and $f(x):=x-\log x-1$, which is convex and vanishes only at its minimizer $x=1$.

**Theorem 2 (minimizer).** Assume (A1). Parts (a)–(e) concern family (1) without the constraint.

- **(a) Weights and level, at any $U$ and $D$.** The unique minimizer of $\Phi(Y;M)$ over $(K,w)$ is
  $K_i=c_i$ and $\ell=\operatorname{tr}(PC)/(d-k)$, and there $\operatorname{tr}(YM)=d$.
- **(b) Directions, at any $D$, $K$, $w$.** Some minimizer over $U$ has eigenvectors of $C$ as columns. With $w$
  fixed, a minimizer over $(U,K)$ is the eigenvectors with the $k$ largest $f(w\lambda_i)$ and $K_i=\lambda_i$.
- **(c) Selection and level, at any $D$.** A minimizer over $(U,K,w)$ exists. Its complement is a run
  $\lambda_{j+1},\dots,\lambda_{j+d-k}$ of consecutive eigenvalues, its level is their mean $\ell_j$, its retained set is
  the $k$ largest $f(\lambda_i/\ell_j)$, and $j$ minimizes the function $G$ of (3) over $0\le j\le k$.
- **(d) Diagonal, at any $R$.** With $g_j:=D_j^{-1/2}$, $\Phi=g^\top(R\circ M)g-\sum_j\log g_j^2$ is strictly convex
  and coercive. Its unique minimizer is characterized by $(YM)_{jj}=1$ for every $j$.
- **(e) Gauge.** $(D,w,K)$ and $(D/w,\,1,\,wK)$ give the same $Y$, so the level is the scale of $D$.
- **(f) Constrained family, at any $D$.** A minimizer over $(U,K,w)$ subject to $K_i\ge\ell$ is the eigenvectors of the
  $k$ largest eigenvalues with $K_i=\lambda_i$ and $\ell$ the mean of the others.

$$G(j):=(d-k)\log\ell_j-\sum_{i=j+1}^{j+d-k}\log\lambda_i=\Phi-d-\log\det M\ \ge 0,\qquad \ell_j:=\frac1{d-k}\sum_{i=j+1}^{j+d-k}\lambda_i. \tag{3}$$

The retained set is the $k$ largest eigenvalues exactly when $j=0$ minimizes $G$. A sufficient case is a flat
complement, where the $d-k$ smallest eigenvalues are equal and $G(0)=0$.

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
  minus two.
- (e) Substitute in (1).
- (f) The constraint makes the $1/K_i$ the $k$ smallest eigenvalues of $R$, so the permutation of (b) pairs them with
  the $k$ largest $\lambda_i$. At that alignment $\Phi$ is convex in $(w,\eta)$, and its minimizer (a) satisfies the
  constraint, because each of the $k$ largest eigenvalues is at least the mean of the others. ∎

Condition (d) equates the covariance between coordinate $j$ of a row and coordinate $j$ of the preconditioned row
with its value under the model $N(0,Y^{-1})$. Its sum over $j$ is the trace identity of (a).

**Scope of the theorem.**

- Proved: (a) and (d) are unique blockwise minimizers, and alternating (c) with (d) never raises $\Phi$.
- Proved: (b), (c) and (f) give global minimizers at a given $D$, unique up to repeated $\lambda_i$ and ties.
- Every part is algebra on the given $M$ and $D$. Reading a minimizer as the M-estimator of (2) requires (A2).
- Open: existence of a joint minimizer over $(D,U,K,w)$, since (1) is not closed ($D_j\to\infty$ is not excluded).
- Open: convergence of the alternation to a joint minimizer, since $\Phi$ is not jointly convex.

**Proposition 3 (quadratic objective, same directions).** At fixed $D$ and $w$, a minimizer of $L(Y;M)$ over
$(U,K)$ is the eigenvectors of $C$ with the $k$ largest $|1-w\lambda_i|$ and $K_i=\lambda_i$.

*Proof.* With $G_U:=U(K^{-1}-wI)U^\top$, $L=\lVert(I-wC)-C^{1/2}G_UC^{1/2}\rVert_F^2$. By the Eckart–Young theorem the best
symmetric approximant of $I-wC$ of rank $k$ is its part on the $k$ eigenvalues of largest modulus. The approximant equals
$C^{1/2}G_UC^{1/2}$ with $U$ the corresponding eigenvectors and $K_i=\lambda_i$, which (1) admits and which need not satisfy the constraint. ∎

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

- (i) *Unit level, no constraint.* The minimizer over $(U,K)$ is the $k$ largest $f(\lambda_i)$ with $K_i=\lambda_i$. It
  retains an eigenvalue below one whenever that eigenvalue's $f$ is among the $k$ largest.
- (ii) *Fitted level, no constraint.* The minimizer is the scan of Theorem 2(c). It is the $k$ largest eigenvalues
  if and only if $j=0$ minimizes $G$.
- (iii) *Constrained family.* The minimizer is the $k$ largest eigenvalues at the fitted level, by Theorem 2(f).

The three items restate parts (b), (c) and (f) of Theorem 2 for the eigenpairs of $C$.

The function $f$ grows without bound as its argument approaches zero, so (i) favours small eigenvalues of a noisy $C$.
Table 2 reports a simulation of the three rules with $D=\operatorname{diag}M$, which violates (A2).

**Table 2. Selection in simulation** (Gaussian rows, small $d$, sizes in the check script; the last three columns
are the mean of $\Phi(\hat Y;T)$ above its unrestricted minimum).

| population spectrum of $C_0$ | rows | (i) retains an eigenvalue below one | (ii) retains bottom eigenvalues | (i) | (ii) | (iii) |
|---|---|---|---|---|---|---|
| flat complement, six eigenvalues from 3 to 12 | 1000 | all trials | no trial | 5.10 | 1.18 | 1.18 |
| identity | 125 | all trials | all trials | 7.34 | 7.97 | 2.16 |

Neither unconstrained rule returns the $k$ largest eigenvalues in general. The rule that always does is the
constrained minimizer (iii), and Section 6 derives the per-update rule against it.

## 5. Finite samples

The unbiasedness lemma covers a $Y$ fixed before the data. The minimizer $\hat Y$ of $\Phi(\,\cdot\,;M)$ depends on
$M$, so $\Phi(\hat Y;M)$ underestimates $\Phi(\hat Y;T)$. Hats mark the parameters of $\hat Y$.

$$C_0:=D^{-1/2}TD^{-1/2},\qquad a_i:=\hat u_i^\top C_0\hat u_i,\qquad \delta_i:=\hat K_i-a_i .$$

**Lemma 5 (gap).** For any estimator, $\Phi(\hat Y;T)-\Phi(\hat Y;M)=\operatorname{tr}\bigl(\hat Y(T-M)\bigr)$. If
$\hat Y$ satisfies Theorem 2(a) on $M$, the gap equals $\operatorname{tr}(\hat YT)-d$ and

$$\operatorname{tr}\bigl(\hat Y(T-M)\bigr)=\sum_i\delta_i\bigl(\hat w-\hat K_i^{-1}\bigr)+\hat w\,(\operatorname{tr}C_0-\operatorname{tr}C). \tag{4}$$

*Proof.* The $\log\det$ terms cancel and $\operatorname{tr}(\hat YM)=d$ by (a). For (4), use
$\operatorname{tr}(\hat PC_0)-\operatorname{tr}(\hat PC)=\operatorname{tr}C_0-\operatorname{tr}C+\sum_i\delta_i$. ∎

The held-out scale $\operatorname{tr}(\hat YT)/d$ of an in-sample solution is therefore one plus the gap per
coordinate. In (4) a retained top direction overstates its variance ($\delta_i>0$), and the overstatement is charged at
the complement's weight $\hat w>\hat K_i^{-1}$. For a retained bottom direction both signs flip.

**Proposition 6 (first-order gap).** Assume (A1)–(A3). Let $\tau_i$ be the eigenvalues of $C_0$, let $I$ index its $k$
largest with complement mean $\bar\tau$, and let $\hat Y$ retain the $k$ largest eigenvalues of $C$ with the scalars of
Theorem 2(a). To second order in $C-C_0$,

$$\mathbb E\operatorname{tr}\bigl(\hat Y(T-M)\bigr)\approx\frac2n\Bigl[\underbrace{k}_{\text{weights}}+\underbrace{\tfrac{k(k-1)}2}_{\text{rotations in the span}}
+\underbrace{\tfrac{\sum_{j\notin I}\tau_j^2}{(d-k)\bar\tau^2}}_{\text{level}}+\underbrace{\sum_{i\in I}\sum_{j\notin I}\frac{\tau_j}{\bar\tau}\,\frac{\tau_i-\bar\tau}{\tau_i-\tau_j}}_{\text{directions out of the span}}\Bigr]. \tag{5}$$

The $\approx$ neglects third-order terms, which requires $\tau_i\tau_j/n\ll(\tau_i-\tau_j)^2$ for $i\in I$, $j\notin I$.

*Proof.* Let $\theta$ be local coordinates of (1) at the population minimizer, $H$ the Hessian of $\Phi(\,\cdot\,;T)$
and $h:=\nabla_\theta\operatorname{tr}\bigl(Y(\theta)(M-T)\bigr)$. Linearity of (2) in $M$ gives
$\hat\theta-\theta\approx-H^{-1}h$, so the mean gap is $\operatorname{tr}(H^{-1}\operatorname{Cov}h)$. At an eigenbasis $H$
is diagonal in the coordinates $1/K_i$, $w$ and one rotation angle per pair of eigenvectors. Under (A3),
$\mathbb E(C-C_0)_{ij}^2=\tau_i\tau_j/n$ off the diagonal and twice that on it. For $i\in I$, $j\notin I$ the angle has

$$H=\frac{2(\tau_i-\bar\tau)(\tau_i-\tau_j)}{\tau_i\bar\tau},\qquad h=\frac{2(\tau_i-\bar\tau)}{\tau_i\bar\tau}\,(C-C_0)_{ij}. \qquad ∎$$

A flat complement makes every summand of the last term of (5) equal to one, and (5) is then $2/n$ times the number
of parameters. A summand exceeds one exactly when $\tau_j>\bar\tau$ and diverges as $\tau_j\to\tau_i$, so a spectrum
without a gap at the cut is outside (5).

**Table 3. Gap (5) for a flat complement, by block**, at $k=256$ and $n=25600$ rows (100 blocks of 256, taken as
independent).

| block | parameters | $d=512$ | $d=2048$ | $d=8192$ |
|---|---|---|---|---|
| weights | $k$ | 0.020 | 0.020 | 0.020 |
| level | $1$ | 0.00008 | 0.00008 | 0.00008 |
| rotations in the span | $k(k-1)/2$ | 2.55 | 2.55 | 2.55 |
| directions out of the span | $k(d-k)$ | 5.12 | 35.8 | 159 |
| diagonal, if solved by (d) with $T^{-1}$ in the family | $d-1$ | 0.040 | 0.16 | 0.64 |
| held-out scale, one plus gap$/d$, without the diagonal | | 1.015 | 1.019 | 1.020 |

The directions carry almost all of the gap and the scalars almost none. The gap of a $D$ computed from the data and the
gap of the selection are not derived.

**Proposition 7 (cross-fitted scalars).** Let $\hat U$ be any basis and $C'$ a whitened second moment with
$\mathbb E[C'\mid\hat U]=C_0$. Set $\tilde K_i:=\hat u_i^\top C'\hat u_i$ and $\tilde\ell:=\operatorname{tr}(\hat PC')/(d-k)$.

- (i) $\mathbb E[\tilde K_i\mid\hat U]=a_i$ and $\mathbb E[\tilde\ell\mid\hat U]=\operatorname{tr}(\hat PC_0)/(d-k)$. These
  means are the minimizers of the population criterion over $(K,w)$ at $\hat U$, by Theorem 2(a) applied to $T$.
- (ii) For any scalars $(K,\ell)$ at $\hat U$, $\Phi(Y;T)$ exceeds its minimum over scalars at $\hat U$ by exactly
  $\sum_if(a_i/K_i)+(d-k)\,f\bigl(\operatorname{tr}(\hat PC_0)/((d-k)\ell)\bigr)$.
- (iii) Under (A3) with $n'$ fresh rows, $\mathbb E[a_i/\tilde K_i\mid\hat U]=n'/(n'-2)$. The held-out scale then
  exceeds one by $2k/((n'-2)d)$ and a level term of order $1/(n'd)$.

*Proof.* (i) is Lemma 1. (ii) substitutes into the expression in the proof of Theorem 2(a). (iii) uses
$n'\tilde K_i/a_i\sim\chi^2_{n'}$. ∎

The proposition describes the estimator that takes the directions from the running average up to a refresh and the
scalars from the blocks after it. Item (i) requires only second moments and fresh blocks independent of $\hat U$. Its
leave-one-out form is equations (9)–(10) of Bartz (arXiv 1611.00798). Cross-fitting removes the excess (ii) of the
scalars. It leaves the excess of $\hat U$ over the population eigenvectors, and it leaves the selection.

**Remark (eigenvectors of $M$, and when not).**

- *Equivariance.* Let the projector $\Pi(C)$ onto the retained span depend on the data through $C$ only and satisfy
  $\Pi(QCQ^\top)=Q\Pi(C)Q^\top$ for orthogonal $Q$. Take $Q=VSV^\top$ with $V$ an eigenbasis of $C$ and $S$ a diagonal
  sign matrix. Then $QCQ^\top=C$, so $V^\top\Pi V$ commutes with every $S$ and is diagonal, and eigenvectors of $C$
  span $\Pi$. Ledoit and Wolf (arXiv 1207.5322, Section 3.1) define the class of estimators with this
  equivariance. The argument fixes neither which eigenvectors nor the weights.
- *Sufficiency.* Under (A3) the likelihood depends on the rows through $M$ only, so $M$ is sufficient. Any estimator
  that reads individual blocks is then matched in risk by one that reads $M$ and independent noise.
- *Violations.* $D$ singles out the coordinate axes, so the problem with $D$ estimated is not rotation-equivariant.
  Blocks arrive one by one, so dependence through $C$ only is a restriction. Without (A3) a block-level estimator such
  as the cross-fitted one can carry information that $M$ lacks.

## 6. The per-update rule

The state $(D,U,K,\ell)$ models the whitened running average by $N:=R^{-1}=\ell P+UKU^\top$. With
$\tilde Z:=Z_sD^{-1/2}$, the rule replaces the unstored average in $M_s=\beta M_{s-1}+\rho S_s$ by $N$, which defines
$\hat C_s:=\beta N+\rho\tilde Z^\top\tilde Z$. Every statistic of block $s$ is read at the state before block $s$:

$$K_i^+=\beta K_i+\rho\lVert\tilde Zu_i\rVert^2,\qquad
\ell^+=\beta\ell+\rho\,\frac{\lVert\tilde Z\rVert_F^2-\lVert\tilde ZU\rVert_F^2}{d-k},\qquad
U^+=\operatorname{qr}\Bigl(UK+\tfrac\rho\beta\tilde Z^\top\tilde ZU\Bigr). \tag{6}$$

**Proposition 8 (what rule (6) computes).**

- (i) $(K^+,\ell^+)$ is the exact minimizer of $\Phi(\,\cdot\,;\hat C_s)$ over $(K,w)$ at $U$, and
  $\ell^+=(\operatorname{tr}\hat C_s-\sum_iK_i^+)/(d-k)$. Both are linear in $S_s$, so Lemma 1 applies.
- (ii) $UK+\tfrac\rho\beta\tilde Z^\top\tilde ZU=\hat C_sU/\beta$, so $U^+$ is one step of orthogonal iteration on $\hat C_s$.
- (iii) Replace $\tilde Z^\top\tilde Z$ by a fixed $C_0$ with distinct eigenvalues $\tau_i$. The fixed points of (6)
  are the eigenvector subsets of $C_0$ with $K$ their eigenvalues and $\ell$ the mean of the others.
- (iv) At a fixed point of (iii), a perturbation of column $i$ toward a complement eigenvector $v_j$ is multiplied by
  $\beta+\rho\tau_j/\tau_i$ per step. Only the $k$ largest eigenvalues form a stable fixed point.

*Proof.* (i) is Theorem 2(a) with $u_i^\top Nu_i=K_i$ and $\operatorname{tr}(PN)=(d-k)\ell$. (ii) uses $NU=UK$.
(iii) A fixed point has $C_0U=U\Theta$ with $\Theta$ upper triangular, and $\Theta=U^\top C_0U$ is symmetric, hence
diagonal. (iv) $\hat C_s(v_i+\varepsilon v_j)=\tau_iv_i+\varepsilon(\beta\tau_i+\rho\tau_j)v_j$. ∎

Rule (6) is exact in (i) and (ii). It approximates the minimizer of $\Phi(\,\cdot\,;M)$ in the following ways, none
with an error bound.

- **One power step** replaces the eigendecomposition of Theorem 2(b).
- **$\beta N$ replaces $\beta M_{s-1}$.** The discarded $M_{s-1}-N$ is the complement's deviation from $\ell P$, the
  coupling $PCU$ and the off-diagonal of $U^\top CU$.
- **Selection.** By (iv) the rule holds only the top set, the constrained minimizer of Theorem 2(f). It does not
  enforce $K_i\ge\ell$ away from that fixed point.
- **Weights at the moved basis.** $K^+$ is exact at $U$ and is attached to $U^+$. Its distance from the Rayleigh
  quotients at $U^+$ is of order $\rho^2$. Reading block $s$ at $U^+$ would break the measurability the lemma requires.
- **Convergence** of the stochastic recursion at constant $\rho$ is not proved.
- **The diagonal** is not updated by (6).

Table 4 gives the status of every detail of the code that runs (6). Its diagonal is $D_q:=q/q_{\max}+\delta$, where
$q$ is the running average of the squared entries of the rows and $\delta$ a damping constant.

**Table 4. Status of each detail of the per-update rule as coded.**

| detail | status |
|---|---|
| $K^+$ and $\ell^+$ of (6) | follows from the criterion: Proposition 8(i) |
| block $s$ is read at the state before it and committed after the step | follows: the measurability Lemma 1 requires |
| $U^+$ computed as the QR factor of $U+\tfrac\rho\beta\tilde Z^\top\tilde ZUK^{-1}$ | exact: a positive column scaling keeps the QR factor |
| one power step per block | approximation, no error bound |
| $\beta N$ in place of $\beta M_{s-1}$ | approximation, no error bound |
| $K^+$ attached to $U^+$ | approximation of order $\rho^2$ |
| the $k$ largest eigenvalues | follows for the constrained family: Theorem 2(f), Proposition 8(iv); $K_i\ge\ell$ is not enforced |
| the step applies $K_i/\ell$ at unit level, that is $\ell Y$ | open: relies on the step rule ignoring a side's scale, not verified here |
| rows are whitened by $D_q$ times a scalar, read before block $s$ | modelling choice; violates (A2); not Theorem 2(d) for $k>0$; open |
| the step applies the current $D_q$, also read before its own block | same diagonal as the whitening of that block; the state mixes blocks whitened by earlier $D_q$: open |
| $\beta$ (curvature decay to the power of the update stride), $k$, $\delta$ | free modelling choices |
| start: the sketch-based optimizer runs to its first refresh at update 64 or later, whose $(U,K)$ with $\ell=1$ is the initial state | free choice; the initial state is in another diagonal (Section 7); transient not bounded: open |
| two Cholesky-QR passes in float32 | numerical choice; orthonormality is bounded by a unit test only |
| $Z_s$ is the factor gradient divided by $\sqrt r$, with no $r$-side preconditioner | definition of $S_s$ |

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

- **The diagonal.** The two diagonal conditions of Table 1 are different equations, and no result here orders their
  solutions. The coded $D_q$ satisfies neither when $k>0$.
- **The criterion.** $\Phi$ is the Kullback–Leibler divergence from the row distribution to the model and penalizes
  the scale of $Y$. At its best scale, $L$ is a decreasing function of the cosine between $T^{1/2}YT^{1/2}$ and $I$.
  Each is a proxy for training loss, and only a training run that changes a row of Table 1 discriminates between them.
- **The directions' gap.** (5) requires a spectral gap at the cut and (A3). No estimate covers a continuous spectrum.
- **Drift.** $T$ is defined through $\beta$. No result relates $T$ to the second moment that the next update meets.
- **Fourth moments.** Lemma 1 requires second moments. The variance of $\Phi(Y;M)$ and (5) require
  fourth moments, and (5) is stated for Gaussian rows only.
- **The constraint.** $K_i\ge\ell$ is a modelling choice. Table 2 reports its effect in one simulation only.
- **Existence of a joint minimizer**, and every row of Table 4 marked open.

## 9. Checks

Table 5 reports one replay with one seed on six sides of the third layer, read at update 250.

- *In-sample* is the exact solution of Theorem 2(a,b) on the running average, retaining the top eigenvalues.
- *Cross-fitted* takes the sketch-based basis with scalars from the blocks after its refresh.
- $\Delta J_\times$ is the held-out quadratic score of rule (6) minus that of the sketch-based optimizer, with the paired
  2 s.e. of the side. No standard error was measured for the held-out scale.

**Table 5. Held-out scale $\operatorname{tr}(YT)/d$, predicted and measured, and $\Delta J_\times$.**

| side | $d$ | in-sample, (5) flat | in-sample, measured | cross-fitted, Prop. 7 | cross-fitted, measured | $\Delta J_\times$ (2 s.e.) |
|---|---|---|---|---|---|---|
| `up_proj.B` | 8192 | 1.020 | 1.275 | 1.000 | 1.108 | −.008 (.005) |
| `gate_proj.B` | 8192 | 1.020 | 1.231 | 1.000 | 1.092 | +.001 (.008) |
| `down_proj.A` | 8192 | 1.020 | 1.054 | 1.000 | 0.817 | −.013 (.007) |
| `q_proj.A` | 2048 | 1.019 | 1.108 | 1.000 | 0.894 | −.030 (.007) |
| `q_proj.B` | 2048 | 1.019 | 1.431 | 1.000 | 1.076 | −.017 (.011) |
| `v_proj.B` | 512 | 1.015 | 2.392 | 1.000 | 1.158 | −.040 (.030) |

The measured in-sample scale exceeds one on every side, the sign that (4) gives for retained top directions, and
exceeds the flat value of (5) on every side. The measured cross-fitted scale is not one. Which of (A2), (A3), drift
and the spectrum at the cut accounts for either difference was not isolated.

The two diagonal conditions of Table 1 were also solved at one fixed basis. On `up_proj.B` the slope of
$\log(D/\operatorname{diag}M)$ on the logarithm of the diagonal left outside the retained span is +.74 for the
condition of $\Phi$ and −.87 for that of $L$. The other five sides are in Table 3 of `results/online_linear/derivation.md`.

## Provenance

- Identities, (5) against Monte Carlo, and the fixed points of (6): `python scripts/diag/check_dside_coherent.py`
  (float64; last line `DSIDE_COHERENT_OK`).
- Table 4: `_oi_init`, `_oi_observe`, `_oi_commit`, `_oi_seed` of `LowRankCurvatureWhitenLoRA` in
  `lora_playground/optim.py` (`--lowrank_track oi`). Section 7: `_refresh_members` and the class docstring there.
- Table 5: `results/online_linear/summary.txt`, members `batch_top_D0`, `fresh_a`, `adfd_noD`, with its 2 s.e. column.
- Sources read: arXiv 1311.0851 (Section 3); arXiv 1207.5322 (Section 3.1); arXiv 1611.00798 (equations (9)–(10)).
