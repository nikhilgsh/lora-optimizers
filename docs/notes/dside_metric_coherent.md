# The d-side preconditioner: one criterion, one estimation problem and its per-update rule

One side of an adapter has width $d$ and receives, at update $s$, a block of gradient rows $Z_s\in\mathbb R^{r\times d}$.
The optimizer multiplies the gradient of that side by a $d\times d$ inverse metric $Y$. We state the criterion $Y$
minimizes, the population problem it defines, the estimator that replaces the population target by data, and the
per-update rule that tracks the estimator's minimizer.

Each piece carries one of four labels: *derived* (proved
here from the criterion and the stated premises), *choice* (a stated modelling choice), *approximation* (no error
bound) or *open*. Table 2 collects the labels.

## 1. Target and estimator

Let $S_s:=Z_s^\top Z_s$, let $\mathcal F_{s-1}$ be the history before block $s$, and let

$$T_s:=\mathbb E[S_s\mid\mathcal F_{s-1}]$$

be the expected second moment of block $s$ given the past, with the rows treated as having mean zero. With a decay
$\beta\in(0,1)$ and $\rho:=1-\beta$, the target at update $t$ is the running average of the expected second moments,
and the estimator replaces each expected moment by the observed one:

$$\bar T_t:=\rho\sum_{s\le t}\beta^{t-s}T_s,\qquad M_t:=\rho\sum_{s\le t}\beta^{t-s}S_s. \tag{1}$$

The target and its decay are a choice. In the code $\beta$ is the curvature decay at update stride one.

**Lemma 1 (linearity).** Let $\Phi(Y;A)$ be affine in $A$, as the criterion (2) below is. If $Y_s$ is
$\mathcal F_{s-1}$-measurable, then $\mathbb E[\Phi(Y_s;S_s)\mid\mathcal F_{s-1}]=\Phi(Y_s;T_s)$. If $Y$ is fixed
before the blocks, then $\mathbb E\,\Phi(Y;M_t)=\mathbb E\,\Phi(Y;\bar T_t)$.

*Proof.* $\Phi(Y_s;S_s)-\Phi(Y_s;T_s)$ is linear in $S_s-T_s$, whose conditional mean is zero, and the second claim
sums the first with the weights of (1). ∎

The lemma uses no independence, identical distribution, Gaussianity or equal weights, and it is the only
justification for replacing $\bar T_t$ by $M_t$. It fails in three places.

- A minimizer $\hat Y_t$ computed from $M_t$ depends on $M_t$, so $\Phi(\hat Y_t;M_t)$ underestimates
  $\Phi(\hat Y_t;\bar T_t)$ by the gap (8) of Section 7.
- The diagonal $D$ of the family (3) is computed from the same rows (Section 5).
- The metric built from blocks up to $t$ is applied to the gradient of update $t+1$, whose second moment is
  $T_{t+1}$, while the estimator targets $\bar T_t$ (open, Section 9).

## 2. The criterion

For positive definite $Y$ and $A$,

$$\Phi(Y;A):=\operatorname{tr}(YA)-\log\det Y,\qquad \Phi(Y;A)-d-\log\det A=2\,\mathrm{KL}\bigl(N(0,A)\,\|\,N(0,Y^{-1})\bigr). \tag{2}$$

$\Phi(\,\cdot\,;A)$ is strictly convex with minimizer $A^{-1}$, and it is linear in $A$. For independent Gaussian
rows it is the negative log-likelihood of the precision $Y$ up to scale, and Donoho, Gavish and Johnstone (arXiv
1311.0851, Section 5.1) list it as the entropy loss. Adopting $\Phi$ is a choice, and Proposition 3 states the
property that singles it out. The premise that the optimizer should apply the inverse of the second moment is
inherited from the design of the optimizer and is not argued here.

The group in Proposition 3 comes from the step. With $G\in\mathbb R^{r\times d}$ of full row rank, the direction of
the step at metric $Y$ is

$$\operatorname{step}(G,Y):=(GYG^\top)^{-1/2}GY .$$

**Lemma 2 (equivariance of the step).** For every invertible $J$ and every $c>0$,

$$\operatorname{step}(GJ^{-\top},J^\top YJ)=\operatorname{step}(G,Y)\,J,\qquad \operatorname{step}(G,cY)=\sqrt c\,\operatorname{step}(G,Y).$$

*Proof.* $GJ^{-\top}J^\top YJJ^{-1}G^\top=GYG^\top$ and $GJ^{-\top}J^\top YJ=GYJ$. The second identity is a substitution. ∎

A change of input coordinates $x\mapsto J^{-1}x$ maps the weight $W$ to $WJ$, its gradient to $GJ^{-\top}$ and the
second moment of the rows to $J^{-1}AJ^{-\top}$. By Lemma 2 the step transforms as the weight does exactly when the
metric transforms as $J^\top YJ$, so the step itself imposes no preferred coordinates.

The factor $\sqrt c$ is
removed by the merged Frobenius normalization of the update, and the overall scale of $Y$ is the gauge of the family
(Theorem 6(e)). The damping $\delta$ of the diagonal (Section 5) breaks the equivariance only for entries below
$\delta\max_jD_j$, and it is a numerical guard fixed at $10^{-8}$, not part of the model.

**Proposition 3 (characterization).** Let $F(Y;A)=\langle E(Y),A\rangle+h(Y)$ with $E$ symmetric-valued and $E$, $h$
continuous on positive definite matrices. Suppose that $F(\,\cdot\,;A)$ has the unique minimizer $A^{-1}$ for every
$A$, and that for every invertible $J$ the difference $F(J^\top YJ;J^{-1}AJ^{-\top})-F(Y;A)$ depends on $J$ only.
Then $F=\gamma\Phi+\text{const}$ with $\gamma>0$.

*Proof.* Comparing the parts linear in $A$ gives $E(J^\top YJ)=J^\top E(Y)J$. At $Y=I$, $E(I)$ commutes with every
rotation, so $E(I)=\gamma I$ and $E(Y)=\gamma Y$. The remainder $\chi(J):=h(J^\top YJ)-h(Y)$ is additive over products.
A continuous additive $\chi$ vanishes on the compact orthogonal group and is linear in the logarithms of a positive
diagonal matrix, with equal coefficients by permutation. The singular value decomposition gives
$\chi(J)=\kappa\log|\det J|$, so $h(Y)=\tfrac\kappa2\log\det Y+\text{const}$, and stationarity at $A^{-1}$ gives
$\kappa=-2\gamma$. A unique minimizer excludes $\gamma=0$, and a minimum excludes $\gamma<0$. ∎

Linearity is a hypothesis because Lemma 1 needs it. $L(Y;A):=\lVert I-A^{1/2}YA^{1/2}\rVert_F^2$ satisfies the
invariance, but it is quadratic in $A$, and its plug-in value is biased upward by an amount that Lemma 1 cannot
remove.

**Remark (smaller groups).** The full group is needed for the conclusion, and two smaller groups admit further
criteria that are linear in $A$ and minimized at $A^{-1}$, with diagonal conditions other than Theorem 6(d).

- Under orthogonal $J$ only, every $F_p(Y;A):=\tfrac1p\operatorname{tr}(Y^pA)-\tfrac1{p-1}\operatorname{tr}(Y^{p-1})$
  with $p\in(1,2]$ qualifies. $F_p$ tends to $\Phi$ up to a constant as $p\to1$, and $2F_2=\operatorname{tr}(YAY)-2\operatorname{tr}Y$.
- Under diagonal rescalings and permutations, the only changes of coordinates that map the family (3) to itself,
  $\Phi(Y;A)+\vartheta\sum_j\bigl[A_{jj}/(Y^{-1})_{jj}+\log(Y^{-1})_{jj}\bigr]$ qualifies for every $\vartheta>0$.

## 3. The population problem and the estimator

**Family.** Let $D$ be a positive diagonal matrix, $U\in\mathbb R^{d\times k}$ have orthonormal columns $u_i$,
$\Pi:=UU^\top$, $K=\operatorname{diag}(K_i)$ be positive weights and $\ell>0$ the level. The family $\mathcal Y$ is

$$Y=D^{-1/2}RD^{-1/2},\qquad R:=\ell^{-1}(I-\Pi)+UK^{-1}U^\top,\qquad N:=R^{-1}=\ell(I-\Pi)+UKU^\top,\qquad K_i\ge\ell. \tag{3}$$

The model covariance $Y^{-1}=D^{1/2}ND^{1/2}=\ell D+D^{1/2}U(K-\ell I)U^\top D^{1/2}$ is a positive diagonal matrix plus
a positive semidefinite matrix of rank at most $k$. The family and $k$ are a choice. The constraint $K_i\ge\ell$ is
derived from well-posedness (Proposition 4). For a given $D$ write $C:=D^{-1/2}M_tD^{-1/2}$, with eigenvalues
$\lambda_1\le\dots\le\lambda_d$ and eigenvectors $v_i$.

**Problem and estimator.**

$$Y_t^\star:=\operatorname*{arg\,min}_{Y\in\mathcal Y}\Phi(Y;\bar T_t),\qquad \hat Y_t:=\operatorname*{arg\,min}_{Y\in\mathcal Y}\Phi(Y;M_t). \tag{4}$$

The estimator is justified by Lemma 1 alone. Table 1 lists what each later result assumes.

**Table 1. Assumptions by result.**

| assumption | used by | status in the code |
|---|---|---|
| (A1) $M_t\succ0$ | Theorem 6 except (f), Propositions 5, 10 | fails while $rt<d$, since $\operatorname{rank}M_t\le rt$ after $t$ blocks |
| (A1') $\operatorname{rank}C>k$ | Proposition 4, Theorem 6(f) | holds once $rt>k$ for blocks of full rank; not checked by the code |
| (A2) $D$ and $Y$ fixed before the blocks they are scored on | Lemma 1 for $M_t$, Propositions 10, 11 | violated: $D$ is computed from the same rows |
| (A3) independent blocks of common mean with finite fourth moments, any dependence inside a block | Proposition 10 | $T_s$ drifts |
| (A3g) (A3) with $n$ independent Gaussian rows, equally weighted | (9g), Proposition 11(iii) | violated by construction, see below |

(A3g) fails by construction. With $\nabla$ the minibatch gradient of the adapted weight matrix, the block of one
adapter factor is the other factor applied to $\nabla$, up to scale, so the $r$ rows are linear images of one $\nabla$.

**Proposition 4 (the constraint makes the problem well posed).** Let $C$ be singular with $\operatorname{rank}C>k$,
which holds while $k<rt<d$ for blocks of full rank. Without the constraint $K_i\ge\ell$, $\Phi(\,\cdot\,;M_t)$ is
unbounded below over (3) at every $D$. With it, the minimum over $(U,K,\ell)$ at a given $D$ is attained, at the member
of Theorem 6(f).

*Proof.* Without the constraint, a column $u_i$ in the null space of $C$ contributes $\log K_i$ and no trace term, and
$K_i\to0$ sends $\Phi\to-\infty$. With it, $K_i\to0$ forces $\ell\to0$, and the term $\operatorname{tr}((I-\Pi)C)/\ell$
dominates, because the complement of any $k$ directions carries positive trace when $\operatorname{rank}C>k$. The
minimizer is Theorem 6(f). ∎

With $M_t$ of full rank the constraint is still needed for selection: Corollary 7 shows that the unconstrained
minimizers can retain small eigenvalues of $C$, and with the constraint the minimizer is the top $k$ eigenvalues.

**Proposition 5 (existence on the closure).** Assume (A1). Over the matrices $\Sigma\succ0$ of the form "nonnegative
diagonal plus positive semidefinite of rank at most $k$", $\Sigma\mapsto\Phi(\Sigma^{-1};M_t)$ attains its minimum.
The model covariances of the family (3) are the subset whose diagonal part is positive.

*Proof.* The function is continuous and tends to infinity as $\Sigma$ approaches a singular matrix or infinity, so
its sublevel sets are compact in the positive definite cone. The set is closed in that cone: along a convergent
sequence both parts are bounded by the sum, a subsequence of each converges, and rank is lower semicontinuous. For
the last claim take $D$ the diagonal part, $\ell=1$, and $U$, $K-I$ the eigenpairs of the whitened remainder,
padded with $K_i=1$. ∎

Whether a minimizer has a positive diagonal part, so that it lies in the family and is not a Heywood case of factor
analysis, and whether it is unique, is open.

## 4. Blockwise minimizers

Let $c_i:=u_i^\top Cu_i$ and $f(x):=x-\log x-1$, which is convex and vanishes only at $x=1$. Write $w:=1/\ell$.

**Theorem 6 (blockwise minimizers).** Let $0<k<d$. Parts (a)–(e) and (g) assume (A1) and drop the constraint. Part
(f) assumes (A1') only.

- **(a) Weights and level, at any $U$ and $D$.** The unique minimizer of $\Phi(Y;M_t)$ over $(K,w)$ is $K_i=c_i$ and
  $\ell=\operatorname{tr}((I-\Pi)C)/(d-k)$, and there $\operatorname{tr}(YM_t)=d$.
- **(b) Directions, at any $D$, $K$, $w$.** Some minimizer over $U$ has eigenvectors of $C$ as columns. With $w$
  fixed, a minimizer over $(U,K)$ is the eigenvectors with the $k$ largest $f(w\lambda_i)$ and $K_i=\lambda_i$.
- **(c) Selection and level, at any $D$.** A minimizer over $(U,K,w)$ exists. Up to relabelling equal eigenvalues, its
  complement is a run $\lambda_{j+1},\dots,\lambda_{j+d-k}$ with mean $\ell_j$ as level, the retained set is the $k$
  largest $f(\lambda_i/\ell_j)$, and $j\in\{0,\dots,k\}$ minimizes $\Gamma$ of (5).
- **(d) Diagonal, at any $R$.** With $g_j:=D_j^{-1/2}$, $\Phi=g^\top(R\circ M_t)g-\sum_j\log g_j^2-\log\det R$ is
  strictly convex and coercive on positive $g$, and its unique minimizer is characterized by $(YM_t)_{jj}=1$ for all
  $j$. A positive diagonal of $M_t$ suffices for this part.
- **(e) Gauge.** $(D,\ell,K)$ and $(\ell D,1,K/\ell)$ give the same $Y$, so the level is the scale of $D$.
- **(f) Constrained family, at any $D$.** A minimizer over $(U,K,\ell)$ subject to $K_i\ge\ell$ is the eigenvectors of
  the $k$ largest eigenvalues with $K_i=\lambda_i$ and $\ell$ the mean of the others.
- **(g) Diagonal at an eigenbasis.** If the $u_i$ are eigenvectors of $C$ and $K_i$ their eigenvalues, then
  $(YM_t)_{jj}-1=\bigl((M_t)_{jj}-(Y^{-1})_{jj}\bigr)/(\ell D_j)$ with $(Y^{-1})_{jj}=D_jN_{jj}$, so the condition of
  (d) holds if and only if the model covariance and $M_t$ have the same diagonal.

$$\Gamma(j):=(d-k)\log\ell_j-\sum_{i=j+1}^{j+d-k}\log\lambda_i\ \ge 0,\qquad \ell_j:=\frac1{d-k}\sum_{i=j+1}^{j+d-k}\lambda_i. \tag{5}$$

*Proof.*

- (a) With $\eta_i:=1/K_i$, $\Phi=w\operatorname{tr}((I-\Pi)C)+\sum_i\eta_ic_i-(d-k)\log w-\sum_i\log\eta_i+\sum_j\log D_j$.
  This function is strictly convex in $(w,\eta)$ with the stated stationary point, and (A1) makes $c_i$ and the trace
  positive. Substituting gives $\operatorname{tr}(RC)=(d-k)+k$.
- (b) Let $R$ have eigenpairs $(\gamma_a,q_a)$, so $\operatorname{tr}(RC)=\sum_{a,b}\gamma_a\lambda_b(q_a^\top v_b)^2$
  with a doubly stochastic matrix of squares. By Birkhoff's theorem the sum is smallest at a permutation $\pi$, and the
  member $\sum_a\gamma_av_{\pi(a)}v_{\pi(a)}^\top$ of (3) has the same $\log\det$ and no larger trace. At an aligned
  member with retained index set $I$, part (a) gives $K_i=\lambda_i$ and
  $\Phi=w\operatorname{tr}C-d\log w+\sum_j\log D_j-\sum_{i\in I}f(w\lambda_i)$.
- (c) For each of the finitely many $I$ the last expression is coercive in $w$, so a joint minimizer $(I,w)$ exists.
  Since $f$ is convex, the $d-k$ smallest $f(\lambda_i/\ell)$ are consecutive in the sorted spectrum. Substituting
  (a) gives (5), and concavity of the logarithm gives $\Gamma\ge0$.
- (d) $\operatorname{tr}(YM_t)=g^\top(R\circ M_t)g$, and the Schur product theorem applied to
  $(R-\lambda_{\min}(R)I)\circ M_t$ gives $R\circ M_t\succeq\lambda_{\min}(R)\operatorname{diag}(M_t)\succ0$. The
  gradient in $\log g_j$ is $2(YM_t)_{jj}-2$. Part (e) is a substitution in (3).
- (f) The constraint makes the $1/K_i$ the $k$ smallest eigenvalues of $R$, so the permutation of (b), which holds for
  positive semidefinite $C$, pairs them with the $k$ largest $\lambda_i$. Under (A1') those eigenvalues and the mean
  of the others are positive, so $\Phi$ at that alignment is convex in $(w,\eta)$ with minimizer (a), which satisfies
  the constraint because each of the $k$ largest eigenvalues is at least the mean of the others.
- (g) $N$ and $C$ share eigenvectors and agree on the span of $U$, so $RC-I=(C-N)/\ell$, and
  $(YM_t)_{jj}=(RC)_{jj}$. ∎

Parts (a) and (d) are unique blockwise minimizers. Parts (b), (c) and (f) are global at a given $D$ and unique up to
repeated $\lambda_i$, ties in $f$ and ties of $\Gamma$ over $j$. Part (f) is the solution of probabilistic PCA, quoted
from Tipping and Bishop (1999, their equations (7), (8)) in `results/eigvec_justification/derivation.md`, which did
not open the paper. Every part is algebra on the given $M_t$ and $D$.

By (g), a member at unit level with $D=\operatorname{diag}M_t$ gives coordinate $j$ the model variance
$(M_t)_{jj}\bigl(1+\sum_i(K_i-1)U_{ji}^2\bigr)$, which exceeds $(M_t)_{jj}$ whenever the retained weights exceed one.

**Corollary 7 (selection at one $D$).**

- (i) *Unit level, no constraint.* By Theorem 6(b) the minimizer over $(U,K)$ is the $k$ largest $f(\lambda_i)$ with
  $K_i=\lambda_i$. Since $f$ is unbounded near zero, this rule favours small eigenvalues of a noisy $C$, and while
  $C$ is singular it has no minimizer (Proposition 4).
- (ii) *Fitted level, no constraint.* The minimizer is the scan of Theorem 6(c). It is the $k$ largest eigenvalues if
  and only if $j=0$ minimizes $\Gamma$, for instance when the $d-k$ smallest eigenvalues are equal.
- (iii) *Constrained family.* The minimizer is the $k$ largest eigenvalues at the fitted level, by Theorem 6(f).

In simulation with Gaussian rows and an identity covariance, both unconstrained rules retain bottom eigenvalues in
every trial (check script, part 9).

## 5. The per-update rule

The rule is alternating block minimization of $\Phi(\,\cdot\,;M_s)$ over $(K,\ell)$, $U$ and $D$, warm-started from
the previous update's state, with one sweep per update. It tracks the moving minimizer $\hat Y_s$ of (4) and is not
stochastic gradient descent on $\Phi$, because the direction gradient has signal-to-noise ratio below one even when
built from many updates (Section 10). The sweep structure is a choice, and its convergence is open.

**State and one-step target.** The state before update $s$ is $(D,U,K,\ell)$ of (3) and the raw running diagonal
$m:=\operatorname{diag}M_{s-1}$. Every statistic of block $s$ is read at this state. With the whitened block
$\tilde Z:=Z_sD^{-1/2}$, the rule replaces the unstored whitened average in
$D^{-1/2}M_sD^{-1/2}=\beta D^{-1/2}M_{s-1}D^{-1/2}+\rho\tilde Z^\top\tilde Z$ by the model $N$, which defines the
one-step target

$$\hat C_s:=\beta N+\rho\tilde Z^\top\tilde Z .$$

**One update.** With $\operatorname{qr}$ the orthonormal factor whose triangular factor has a positive diagonal:

$$\begin{aligned}
&\tilde K_i\leftarrow\beta K_i+\rho\lVert\tilde Zu_i\rVert^2,\qquad
\tilde\ell\leftarrow\beta\ell+\rho\,\frac{\lVert\tilde Z\rVert_F^2-\lVert\tilde ZU\rVert_F^2}{d-k} && \text{(6a) weights and level}\\
&(K^+,\ell^+)\leftarrow\operatorname{clip}(\tilde K,\tilde\ell) && \text{(6b) the constraint } K_i\ge\ell\\
&U^+\leftarrow\operatorname{qr}\Bigl(UK+\tfrac\rho\beta\tilde Z^\top\tilde ZU\Bigr) && \text{(6c) directions}\\
&m^+\leftarrow\beta m+\rho\operatorname{diag}(Z_s^\top Z_s),\qquad N^+_{jj}\leftarrow\ell^+\Bigl(1-\sum_iU^{+2}_{ji}\Bigr)+\sum_iK_i^+U^{+2}_{ji} && \text{(6d) raw diagonal}\\
&D_j^+\leftarrow\max\bigl(m_j^+/N^+_{jj},\ \delta\max_{j'}m_{j'}^+/N^+_{j'j'}\bigr) && \text{(6e) diagonal}
\end{aligned}$$

The clip of (6b) sorts $\tilde K$ ascending as $c_{(1)}\le\dots\le c_{(k)}$, takes the first $p\ge0$ with
$c_{(p+1)}\ge\ell_p$ (with $c_{(k+1)}:=\infty$), where

$$\ell_p:=\frac{(d-k)\tilde\ell+\sum_{q\le p}c_{(q)}}{d-k+p},$$

and sets $\ell^+=\ell_p$ and $K_i^+=\max(\tilde K_i,\ell^+)$. The diagonal step (6e) leaves $(U^+,K^+,\ell^+)$
unchanged: $R$ is held fixed in the whitened coordinates, so the state needs no re-expression when $D$ moves. The
rule reads $m^+$, a running average over blocks, rather than a statistic of block $s$ alone such as
$(Y\tilde Z^\top\tilde Z)_{jj}$, because the per-block statistic is heavy-tailed (rows within a block are dependent,
Table 4), and an exponentiated per-block step on it overflowed.

**Start.** The first tracked block of a side is its first block with nonzero rows (an $A$ side waits while $B=0$ at
initialization, where $Z_s=0$). Before it the state is the $k=0$ member $N=I$ at $D_0=\operatorname{diag}(Z_s^\top
Z_s)+\delta\max_j(Z_s^\top Z_s)_{jj}$, the block's own diagonal, and $m$ starts at that prior's own diagonal,
$m=D_0$. The running diagonal $m$ is never debiased: $N$ carries the prior's weight $\beta^t$, and $m$ describes the
same weighted average, so that (6d)–(6e) compare like with like. That block replaces (6a)–(6c) by the exact minimizer of Theorem 6(f) on
$\hat C=\beta I+\rho\tilde Z^\top\tilde Z$: $U$ the top $k$ right singular vectors of $\tilde Z$, completed by random
orthonormal columns where $\operatorname{rank}\tilde Z<k$ (they tie with the complement in $\hat C$), $K_i$ the
Rayleigh quotients of $\hat C$ and $\ell$ from the trace. The clip and (6d)–(6e) follow as in every update. The prior
$N=I$ keeps $\ell>0$ when the block has rank at most $k$, decays at the rule's own $\beta$, and is a choice.

**Application.** The update of step $s$ applies the state committed after the previous step. With $\bar G$ the
momentum of the gradient of this side,

$$z=\bar GD^{-1/2}N^{-1/2},\qquad W=\operatorname{msign}(z)\,N^{-1/2}D^{-1/2},\qquad N^{-1/2}=\ell^{-1/2}(I-\Pi)+UK^{-1/2}U^\top, \tag{7}$$

and the merged Frobenius normalization sets the size of $W$. With $L:=D^{-1/2}N^{-1/2}$, $LL^\top=Y$ and
$W=\operatorname{msign}(\bar GL)L^\top=\operatorname{step}(\bar G,Y)$, so the symmetric root of $Y$ is not needed.
$N^{-1/2}$ needs no damping, because the state stays positive (Proposition 8(vi)).

**Configuration.** `--lowrank_track oi --lowrank_track_start first --lowrank_track_floor --lowrank_track_diag` with
update stride one and `--precond_delta 1e-8`.

**Proposition 8 (what each step computes).**

- (i) $(\tilde K,\tilde\ell)$ is the exact minimizer of $\Phi(\,\cdot\,;\hat C_s)$ over $(K,\ell)$ at $U$, and
  $\tilde\ell=(\operatorname{tr}\hat C_s-\sum_i\tilde K_i)/(d-k)$. Both are linear in $S_s$ with coefficients fixed
  before block $s$, so by Lemma 1 the conditional mean of $\tilde K_i$ is $\beta K_i$ plus $\rho$ times the Rayleigh
  quotient of $D^{-1/2}T_sD^{-1/2}$ at $u_i$.
- (ii) $(K^+,\ell^+)$ is the exact minimizer of $\Phi(\,\cdot\,;\hat C_s)$ over $\{K_i\ge\ell\}$ at $U$.
- (iii) $UK+\tfrac\rho\beta\tilde Z^\top\tilde ZU=\hat C_sU/\beta$, so $U^+$ is one step of orthogonal iteration on
  $\hat C_s$.
- (iv) Replace $\tilde Z^\top\tilde Z$ by a fixed $C_0$ with distinct eigenvalues $\tau_i$, at fixed $D$. The fixed
  points of (6a)–(6c) are the eigenvector subsets of $C_0$ with $K$ their eigenvalues and $\ell$ the mean of the others.
- (v) At eigenvectors of $C_0$ and any weights $K$, a perturbation of column $i$ toward a complement eigenvector $v_j$
  is multiplied by $(\beta K_i+\rho\tau_j)/(\beta K_i+\rho\tau_i)$ per update, which at a fixed point is
  $\beta+\rho\tau_j/\tau_i$. Only the span of the $k$ largest eigenvalues is a stable fixed point.
- (vi) If the state before the update satisfies $K_i\ge\ell$, then $K^+\ge\beta K$ and $\ell^+\ge\beta\ell$, so the
  state stays positive without (A1) when $U$ is orthonormal.
- (vii) Before the guard, $D^+$ makes the model diagonal equal the data diagonal at fixed $R^+$,
  $D_j^+N_{jj}^+=(M_s)_{jj}$. If $U^+$ is an eigenbasis of $D^{+-1/2}M_sD^{+-1/2}$ with $K^+$ its eigenvalues, $D^+$
  is the minimizer of Theorem 6(d) at $R^+$. A fixed point of the alternation of Theorem 6(f) with (6e) is therefore
  a point at which every block is at its blockwise minimizer.

*Proof.* (i) is Theorem 6(a) on $\hat C_s$, with $u_i^\top Nu_i=K_i$ and $\operatorname{tr}((I-\Pi)N)=(d-k)\ell$.
(ii) In $(\eta,w)$ the problem is convex with linear constraints $\eta_i\le w$, so the KKT conditions suffice. On an
active set $\mathcal S$, $\eta_i=w$ with multiplier $\ell-\tilde K_i\ge0$, and stationarity in $w$ gives
$(d-k+|\mathcal S|)\ell=(d-k)\tilde\ell+\sum_{\mathcal S}\tilde K_i$. The clip's $p$ smallest weights satisfy
$\tilde K_i\le\ell_p$, since adding $c_{(p)}<\ell_{p-1}$ to the pool gives $c_{(p)}\le\ell_p\le\ell_{p-1}$, and the
others satisfy $\tilde K_i\ge\ell_p$ by the choice of $p$. (iii) uses $NU=UK$. (iv) A fixed point has $C_0U=U\Theta$
with $\Theta$ upper triangular, and $\Theta=U^\top C_0U$ is symmetric, hence diagonal.
(v) $\hat C_s(v_i+\varepsilon v_j)=(\beta K_i+\rho\tau_i)v_i+\varepsilon(\beta K_i+\rho\tau_j)v_j$. (vi)
$\lVert\tilde ZU\rVert_F\le\lVert\tilde Z\rVert_F$ gives $\tilde K\ge\beta K$ and $\tilde\ell\ge\beta\ell$, and
$\ell^+$ is a weighted mean of $\tilde\ell$ and of weights $\tilde K_i\ge\beta K_i\ge\beta\ell$. (vii) The first
claim is (6d)–(6e), and the second is Theorem 6(g). ∎

What the proposition does not establish:

- **The direction step is stated, not derived as a minimizer.** $U^+$ is not the minimizer of $\Phi$ on $\hat C_s$,
  and whether it always lowers the profiled criterion on $\hat C_s$ is not proved (no rise in a thousand random
  feasible states, check script part 12). What is proved is (iv) and (v), at fixed $D$ and $C_0$. By (v) an error of $U$ decays by the factor
  $1-\rho(1-\tau_j/\tau_i)$ per update, slower than the weights by $\tau_i/(\tau_i-\tau_j)$, and without bound when the
  spectrum has no gap at the cut. Under drift of the eigenvectors the rule lags (Table 5), with no error bound.
- **The diagonal step is moment matching, not the minimizer of Theorem 6(d).** The two coincide at an eigenbasis by
  (vii). The condition $\operatorname{diag}Y^{-1}=\operatorname{diag}M_s$ is the one Gaussian maximum-likelihood factor
  analysis imposes on its uniquenesses (here $\ell D$) at a stationary point, and here it follows from Theorem 6(d), (f),
  (g), and no factor-analysis source was opened. As an iteration with (6a)–(6c), (6e) is the classical alternation,
  and its convergence is not proved.
- **Positivity is not a lower bound.** With blocks inside the retained span the level decays as $\beta^t$.
- **The weights are not Rayleigh quotients at the current basis.** By (i) $K_i$ is a running average of Rayleigh
  quotients at past bases, and attaching $K^+$ to $U^+$ is an approximation of order $\rho^2$ per update.

## 6. Status of every piece

**Table 2. Labels.**

| piece | label | basis |
|---|---|---|
| criterion $\Phi$ | choice | singled out by Proposition 3 under the group of Lemma 2 |
| premise: apply the inverse second moment | choice | inherited from the optimizer's design |
| target $\bar T_t$ and decay $\beta$ | choice | (1) |
| estimator $M_t$ for $\bar T_t$ | derived where Lemma 1 applies | fails for $\hat Y_t$ (gap (8)), for $D$ from the same rows, and for $\bar T_t$ against $T_{t+1}$ |
| family (3) and $k$ | choice | |
| constraint $K_i\ge\ell$ | derived | Proposition 4 and Corollary 7 |
| existence of a minimizer | derived on the closure | Proposition 5; positive diagonal part and uniqueness open |
| one sweep per update, warm-started | choice | convergence of the tracking open |
| one-step target $\hat C_s$ with $N$ for the unstored average | approximation | drops the complement's deviation from $\ell(I-\Pi)$, the span–complement coupling and the off-diagonal of $U^\top CU$ |
| weights and level (6a) | derived | Proposition 8(i) |
| clip (6b) | derived | Proposition 8(ii) |
| directions (6c) | choice | fixed points and stability derived (Proposition 8(iv), (v)); descent not proved; behaviour under drift open |
| $K^+$ attached to $U^+$ | approximation | order $\rho^2$ per update |
| diagonal (6d)–(6e) | derived as the condition of Theorem 6(g) | equals Theorem 6(d) at an eigenbasis (Proposition 8(vii)); convergence of the alternation open |
| averaging form of the diagonal step | choice | heavy-tailed per-block statistic |
| damping $\delta=10^{-8}$ | numerical guard | |
| start: first nonzero block, prior $N=I$ at its own diagonal $D_0$, $m=D_0$, no debiasing | choice | the first block's state is derived (Theorem 6(f)) |
| block read at the pre-block state | derived | the measurability Lemma 1 requires |
| application (7) | derived | exact rewriting of $\operatorname{step}(\bar G,Y)$; no damping by Proposition 8(vi) |
| overall scale of $Y$ | derived for an exact $\operatorname{msign}$ | removed by the merged Frobenius normalization (Lemma 2, Theorem 6(e)); the polar iteration's own input normalization was not traced |
| two Cholesky-QR passes in float32 | numerical choice | orthonormality bounded by a unit test only |

## 7. Finite samples

Lemma 1 covers a $Y$ fixed before the data. Write $C_0$ for the whitened target, $C$ with $\bar T_t$ in place of $M_t$.

**Lemma 9 (gap).** For any estimator, and with value $\operatorname{tr}(\hat Y\bar T_t)-d$ if $\hat Y$ satisfies
Theorem 6(a) on $M_t$,

$$\Phi(\hat Y;\bar T_t)-\Phi(\hat Y;M_t)=\operatorname{tr}\bigl(\hat Y(\bar T_t-M_t)\bigr). \tag{8}$$

*Proof.* The $\log\det$ terms cancel, and $\operatorname{tr}(\hat YM_t)=d$ by Theorem 6(a). ∎ The held-out scale
$\operatorname{tr}(\hat Y\bar T_t)/d$ of an in-sample solution is therefore one plus the gap per coordinate.

**Proposition 10 (first-order gap).** Assume (A1)–(A3). Let $C_0$ have eigenvalues $\tau_i$, of which $I$ indexes the
$k$ largest, with complement mean $\bar\tau$. Let $\hat Y$ retain the $k$ largest eigenvalues of $C$ with the scalars
of Theorem 6(a). Let $v_{ij}$ be the variance of $(C-C_0)_{ij}$ in that eigenbasis and $v_c$ that of the complement's
trace. To second order in $C-C_0$, valid when $v_{ij}\ll(\tau_i-\tau_j)^2$ across the cut,

$$\mathbb E\operatorname{tr}\bigl(\hat Y(\bar T_t-M_t)\bigr)\approx\underbrace{\sum_{i\in I}\frac{v_{ii}}{\tau_i^2}}_{\text{weights}}
+\underbrace{\sum_{i<j\in I}\frac{2v_{ij}}{\tau_i\tau_j}}_{\text{rotations in the span}}
+\underbrace{\frac{v_c}{(d-k)\bar\tau^2}}_{\text{level}}
+\underbrace{\sum_{i\in I}\sum_{j\notin I}\frac{2v_{ij}(\tau_i-\bar\tau)}{\tau_i\bar\tau(\tau_i-\tau_j)}}_{\text{directions out of the span}}. \tag{9}$$

Under (A3g), $v_{ij}=\tau_i\tau_j/n$ off the diagonal and twice that on it, and (9) becomes

$$\frac2n\Bigl[k+\tfrac{k(k-1)}2+\tfrac{\sum_{j\notin I}\tau_j^2}{(d-k)\bar\tau^2}+\sum_{i\in I}\sum_{j\notin I}\frac{\tau_j}{\bar\tau}\,\frac{\tau_i-\bar\tau}{\tau_i-\tau_j}\Bigr]. \tag{9g}$$

*Proof.* Let $\theta$ be local coordinates of (3) at the population minimizer, $H$ the Hessian of $\Phi(\,\cdot\,;\bar T_t)$
and $b:=\nabla_\theta\operatorname{tr}\bigl(Y(\theta)(M_t-\bar T_t)\bigr)$. Linearity of (2) in $M_t$ gives
$\hat\theta-\theta\approx-H^{-1}b$, so the mean gap is $\operatorname{tr}(H^{-1}\operatorname{Cov}b)$. At an eigenbasis
$H$ is diagonal in the coordinates $1/K_i$, $w$ and one rotation angle per pair of eigenvectors, so only the variances
of the components of $b$ enter. For $i\in I$, $j\notin I$ the angle has

$$H=\frac{2(\tau_i-\bar\tau)(\tau_i-\tau_j)}{\tau_i\bar\tau},\qquad b=\frac{2(\tau_i-\bar\tau)}{\tau_i\bar\tau}\,(C-C_0)_{ij}. \qquad ∎$$

For independent blocks with normalized weights $\alpha_s\propto\beta^{t-s}$, $v_{ij}$ is the variance over blocks of
the block's entry times $\sum_s\alpha_s^2$. The effective rows per block $r_{\rm eff}$ of a pair is the ratio of the
value $\tau_i\tau_j/r$ for independent Gaussian rows to that variance over blocks. If the ratio is the same for all
pairs, (9) is (9g) with $n=r_{\rm eff}/\sum_s\alpha_s^2$, and over $t$ updates

$$\frac1{\sum_s\alpha_s^2}=\frac{(1+\beta)(1-\beta^t)}{(1-\beta)(1+\beta^t)} .$$

A flat complement makes every summand of the last term of (9g) equal to one, and (9g) is then $2/n$ times the number of
parameters, with $k(d-k)$ of them for the directions out of the span. The summands are convex in $\tau_j$, so the
flat complement gives the smallest value of (9g) among complements of equal mean, and a summand diverges as
$\tau_j\to\tau_i$. The gap from a $D$ computed from the data and the gap of the selection are not derived. For $k=0$
and $D=\operatorname{diag}M_t$ under (A3g), the gap of $D$ alone is $2d/(n-2)$ in mean.

**Proposition 11 (cross-fitted scalars).** Let $\hat U$ and $D$ be measurable before a set of fresh blocks, $C'$ their
whitened average, and $C_0'$ its conditional mean given $\hat U$, the whitened form of a matrix $T'\succ0$. Write
$a_i':=\hat u_i^\top C_0'\hat u_i$, $\tilde K_i:=\hat u_i^\top C'\hat u_i$ and $\tilde\ell:=\operatorname{tr}((I-\hat\Pi)C')/(d-k)$.

- (i) $\mathbb E[\tilde K_i\mid\hat U]=a_i'$ and $\mathbb E[\tilde\ell\mid\hat U]=\operatorname{tr}((I-\hat\Pi)C_0')/(d-k)$,
  the minimizers of $\Phi(\,\cdot\,;T')$ over $(K,\ell)$ at $\hat U$ by Theorem 6(a).
- (ii) For any scalars $(K,\ell)$ at $\hat U$, $\Phi(Y;T')$ exceeds its minimum over scalars at $\hat U$ by exactly
  $\sum_if(a_i'/K_i)+(d-k)\,f\bigl(\operatorname{tr}((I-\hat\Pi)C_0')/((d-k)\ell)\bigr)$.
- (iii) For any row law, $\mathbb E[a_i'/\tilde K_i\mid\hat U]\ge1$ and likewise for the level, so the expected scale
  $\operatorname{tr}(\tilde YT')/d$ is at least one. Under (A3g) with $n'$ fresh rows the first mean is $n'/(n'-2)$.

*Proof.* (i) is linearity. (ii) substitutes into the expression in the proof of Theorem 6(a). (iii) is Jensen's
inequality for $x\mapsto1/x$, and $n'\tilde K_i/a_i'\sim\chi^2_{n'}$ under (A3g). ∎

Its target $T'$ is the mean of the fresh blocks, which equals $\bar T_t$ only without drift. For independent rows the
leave-one-out form of (i) is equations (9)–(10) of Bartz (arXiv 1611.00798). By (iii), a measured scale below one
implies a scoring target other than the one the scalars were fitted to.

## 8. Relation to the current optimizer

The current optimizer (`kl-lowrank-polar-lora`) keeps the family (3) and differs from the rule of Section 5 in four
places, none covered by a result above.

- $(U,K)$ come from a Nyström sketch that is recomputed and re-seeded every 200 steps, not from (6c).
- The level is fixed at $\ell=1$.
- The weights are Ritz values of the sketch's reconstruction, floored, not $u_i^\top Cu_i$.
- $D=q+\delta\max_jq_j$ with $q$ the running diagonal. By the model variance after Theorem 6, the retained directions
  then add their variance on top of a diagonal that already contains it, so it is counted twice.

## 9. Open gaps

- **Directions under drift.** The step (6c) lags when the eigenvectors move, and no bound relates its error to the
  drift.
- **The joint minimizer over $(D,U,K,\ell)$.** It exists on the closure (Proposition 5). Whether it has a positive
  diagonal part (no Heywood case) and whether it is unique is open.
- **The target.** The metric built from $\bar T_t$ is applied to a gradient with second moment $T_{t+1}$, and the
  cross-fitted scale (Table 3) differs from one by more than its noise. No result here relates $\bar T_t$ to $T_{t+1}$.
- **Convergence of the alternation**, at a fixed target and as a tracker at constant $\rho$.
- **Rank.** Whether $k$ leaves headroom against a dense metric is not addressed.

## 10. Measurements

None of these measurements is the reason for any rule. Tables 3 and 4 come from one replay on six sides of the third
layer with one seed and six interleaved row streams, read at update 250, with fits on three streams and a scoring
target that is the running average of two other streams.

- *(9g), flat* takes a flat complement and independent rows at the effective count of the fit average.
- *(9), flat* and *(9), fitted spectrum* use the measured variance over blocks, at a flat complement and at the
  spectrum of the fit. The second is the quantity Proposition 10 states.
- *Block bootstrap* resamples whole blocks and refits, with no expansion.
- *Cross-fitted* takes the sketch-based basis with scalars from the blocks after its refresh, and *same window*
  scores those scalars against held-out blocks of the same window, which removes the drift between window and running
  average.

**Table 3. In-sample held-out scale $\operatorname{tr}(\hat Y\bar T)/d$ minus one, and the cross-fitted scale**
(standard error in parentheses).

| side | $d$ | (9g), flat | (9), flat | (9), fitted spectrum | block bootstrap | measured | cross-fitted | same window |
|---|---|---|---|---|---|---|---|---|
| `up_proj.B` | 8192 | 0.023 | 0.328 | 0.41 | 0.161 | 0.275 (.042) | 1.108 (.031) | 1.119 (.033) |
| `gate_proj.B` | 8192 | 0.023 | 0.289 | 0.36 | 0.142 | 0.231 (.037) | 1.092 (.031) | 1.113 (.035) |
| `down_proj.A` | 8192 | 0.023 | 0.037 | 0.05 | 0.056 | 0.054 (.036) | 0.817 (.035) | 0.831 (.032) |
| `q_proj.A` | 2048 | 0.022 | 0.366 | 0.47 | 0.082 | 0.108 (.058) | 0.894 (.056) | 0.890 (.043) |
| `q_proj.B` | 2048 | 0.022 | 0.901 | 1.17 | 0.245 | 0.431 (.084) | 1.076 (.051) | 1.054 (.028) |
| `v_proj.B` | 512 | 0.018 | 1.407 | 1.56 | 0.887 | 1.392 (.234) | 1.158 (.050) | 1.134 (.052) |

(9g) is below the measured gap on every side. (9) at the fitted spectrum is above it by more than three standard
errors on `up_proj.B`, `gate_proj.B` and both `q_proj` sides. The block bootstrap is below it by more than two on
`up_proj.B`, `gate_proj.B`, `q_proj.B` and `v_proj.B`. No variant predicts the measured gap on all sides, and with
the effective rows of Table 4 the validity condition of (9) fails.

**Table 4. Effective rows per block of 256, by type of pair.**

| side | out of span | within span | diagonal | level |
|---|---|---|---|---|
| `up_proj.B` | 18 | 11 | 11 | 0.1 |
| `gate_proj.B` | 21 | 10 | 6.5 | 0.0 |
| `down_proj.A` | 160 | 148 | 103 | 0.1 |
| `q_proj.A` | 16 | 12 | 5.6 | 0.0 |
| `q_proj.B` | 6.6 | 3.8 | 3.1 | 0.1 |
| `v_proj.B` | 3.2 | 3.3 | 3.2 | 0.9 |

**Table 6. The fitted level in sample, held out, and cross-fitted** (same replay, rows of step 250). In-sample ℓ is the
level of Theorem 6(a) on the fit blocks; held-out / in-sample is the held-out complement mean over it (above one = the
in-sample level is biased low); cross-fitted ℓ̃ is Proposition 11(i) on fresh blocks, median (range) over 27 windows.

| side | in-sample ℓ | held-out / in-sample | cross-fitted ℓ̃ |
|---|---|---|---|
| `down_proj.A` | 0.391 | 1.06 | 0.56 (0.48–0.64) |
| `gate_proj.B` | 0.732 | 1.26 | 0.86 (0.75–1.09) |
| `q_proj.A` | 0.284 | 1.12 | 0.39 (0.31–0.50) |
| `q_proj.B` | 0.236 | 1.49 | 0.34 (0.24–0.38) |
| `up_proj.B` | 0.551 | 1.29 | 0.64 (0.51–0.67) |
| `v_proj.B` | 0.189 | 3.62 | 0.63 (0.33–0.69) |

The in-sample level is biased low on every side, as the level and out-of-span terms of (9) predict, but removing the
bias does not reach the current optimizer's ℓ = 1 (Section 8): the cross-fitted level is 0.34–0.86. On the tracker of
Section 5 in training (the candidate's lr-0.12 run, 38 sides, the deployed level against Proposition 11(i) on batches at
the mean of the next 40 iterates, both as level over the mean eigenvalue so the two scales cancel) the bias has the
opposite sign: cross-fitted over deployed has median 0.69 (range 0.36–0.93) at step 250 and 0.95 (0.56–1.02) at step
500, split-half floor ≤ 0.031. Estimation bias of the level therefore does not account for ℓ = 1 under either estimator.

**Directions by per-update descent.** The signal-to-noise ratio of the direction gradient built from 43 updates is
between 0.005 and 0.19 on five of the six sides, measured for the objective $L$. This is the reason for tracking the
minimizer rather than descending on per-update gradients.

**Table 5. Simulation of (6a)–(6c) at fixed $D$** (check script part 12, $d=40$, Gaussian blocks, population criterion
above its minimum, mean over four seeds, standard error in parentheses).

| target | rule (6a)–(6c) | exact top-$k$ minimizer on the same running average |
|---|---|---|
| stationary | 0.359 (.003) | 0.469 (.004) |
| eigenvectors rotating at every update | 6.47 (.15) | 4.75 (.10) |

## Provenance

- Identities, Monte Carlo of (9) and (9g), the criteria of Section 2, Proposition 4, the moment-matching identity of
  Proposition 8(vii) and the simulations of Table 5: `python scripts/diag/check_dside_coherent.py` (float64, CPU).
- Section 5, code: `lora_playground/optim.py`, `LowRankCurvatureWhitenLoRA._oi_observe` (with `_oi_first_state`,
  `_oi_clip`, `_oi_commit`). The diagonal step (6d)–(6e) is specified here and implemented under
  `--lowrank_track_diag`.
- Section 8: `_refresh_members` in the same file.
- Table 6: `results/scale_gap/3.*.json` (`insample[step 250].ell_insample`, `.level_ratio`; `fresh[].ell_fresh`);
  the tracker in training: `python results/t_vs_gn/level_xfit.py cand <ckpt> <shares> <out>`
  (`results/t_vs_gn/level_xfit_cand_{250,500}.json`).
- Tables 3 and 4: `results/scale_gap/summary.txt` (rows of step 250). Direction signal-to-noise:
  `results/online_family/summary.txt`.
- Sources read: arXiv 1311.0851 (Section 5.1); arXiv 1611.00798 (equations (9)–(10)).
