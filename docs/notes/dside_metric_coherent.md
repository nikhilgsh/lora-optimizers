# The d-side preconditioner as the minimizer of one criterion

One side of an adapter has width $d$ and receives, at update $s$, a block of gradient rows $Z_s\in\mathbb R^{r\times d}$
with $S_s:=Z_s^\top Z_s$. The optimizer multiplies the gradient by a $d\times d$ inverse metric $Y$. We state one
estimation problem for $Y$, solve it, derive a per-update rule from it, and give the status of every detail of the
code that implements that rule.

## 1. Model, family and criterion

**Target.** Let $T_s:=\mathbb E[S_s\mid\mathcal F_{s-1}]$ be the second moment of block $s$ given the past
$\mathcal F_{s-1}$, with the rows treated as having mean zero. With a decay $\beta$ between zero and one and
$\rho:=1-\beta$, the target and its running estimate at update $t$ are

$$T:=\rho\sum_{s\le t}\beta^{t-s}T_s,\qquad M:=\rho\sum_{s\le t}\beta^{t-s}S_s .$$

The decay defines which average of the $T_s$ is estimated, and its value is a modelling choice.

**Premise (A0).** The matrix the optimizer should apply is the inverse of $T$. The premise is inherited from the
design of the optimizer and is not argued here. The step applies $Y$ in total, half before the polar step and half
after, which does not by itself imply the premise.

**Family.** Let $D$ be a positive diagonal matrix, $U\in\mathbb R^{d\times k}$ have orthonormal columns $u_i$,
$\Pi:=UU^\top$, $K=\operatorname{diag}(K_i)$ be positive weights and $w>0$. The family is

$$Y=D^{-1/2}RD^{-1/2},\qquad R:=w(I-\Pi)+UK^{-1}U^\top,\qquad \ell:=1/w,\qquad N:=R^{-1}=\ell(I-\Pi)+UKU^\top. \tag{1}$$

We call $\ell$ the level. The whitened estimate $C$ is $M$ with $D^{-1/2}$ applied on both sides, with eigenvalues
$\lambda_1\le\dots\le\lambda_d$ and eigenvectors $v_i$. The constrained family adds $K_i\ge\ell$ for every $i$, so that
the model covariance $D^{1/2}ND^{1/2}$ is a diagonal matrix plus a positive semidefinite matrix of rank $k$. The
constraint is a modelling choice, and Section 4 states what depends on it.

**Criterion.** For a positive definite matrix $A$,

$$\Phi(Y;A):=\operatorname{tr}(YA)-\log\det Y,\qquad \Phi(Y;T)-d-\log\det T=2\,\mathrm{KL}\bigl(N(0,T)\,\|\,N(0,Y^{-1})\bigr). \tag{2}$$

$\Phi(\,\cdot\,;A)$ is strictly convex, its minimizer is the inverse of $A$, and it is linear in $A$. For independent
Gaussian rows it is the negative log-likelihood of the precision $Y$ up to scale, and Donoho, Gavish and Johnstone
(arXiv 1311.0851, Section 5.1) list it as the entropy loss. Taking $\Phi$ is a modelling choice: Proposition 4
states what characterizes it among the alternatives, and the choice is listed among the open gaps.

**The problem** is to minimize $\Phi(Y;T)$ over the constrained family, and the estimator minimizes $\Phi(Y;M)$ over
it. Table 1 lists what each result assumes beyond (A0).

**Table 1. Assumptions by result.**

| assumption | used by | status in the code |
|---|---|---|
| (A1) $M\succ0$ | Theorem 2 | fails with certainty while $rt<d$, since $\operatorname{rank}M\le rt$ after $t$ blocks; the per-update rule does not need it (Table 3) |
| (A2) $D$ and $Y$ fixed before the data | every use of "unbiased" | violated: the whitening diagonal is a running diagonal of the same rows |
| $\mathbb E[S_s\mid\mathcal F_{s-1}]=T_s$, nothing else | Lemma 1 | definition of $T_s$ |
| (A3) independent blocks of common mean with finite fourth moments, any dependence inside a block | Proposition 7 | $T_s$ drifts; weights are not uniform (count formula in Section 5) |
| (A3g) (A3) with independent Gaussian rows, $n$ in total | (5g), Proposition 8(iii), the sufficiency clause of Section 5 | violated by construction, see below |
| $\hat U$ measurable before the fresh blocks, and $T'\succ0$ | Proposition 8 | holds for blocks after a refresh |

(A3g) fails by construction. With $\nabla$ the minibatch gradient of the adapted weight matrix, the blocks of the two
factors are $B^\top\nabla$ and $(\nabla A^\top)^\top$ up to scale, so the $r$ rows are linear images of one $\nabla$.
The violation of (A2) has a known size in one case: for $k=0$ and $D=\operatorname{diag}M$ under (A3g),
$\Phi(Y;M)$ underestimates $\Phi(Y;T)$ by $2d/(n-2)$ in mean, the parameter count of $D$.

## 2. Unbiasedness

**Lemma 1 (unbiasedness).** If $Y_s$ is $\mathcal F_{s-1}$-measurable, then
$\mathbb E[\Phi(Y_s;S_s)\mid\mathcal F_{s-1}]=\Phi(Y_s;T_s)$. Under (A2), $\mathbb E\,\Phi(Y;M)=\mathbb E\,\Phi(Y;T)$.

*Proof.* $\Phi(Y_s;S_s)-\Phi(Y_s;T_s)=\operatorname{tr}\bigl(Y_s(S_s-T_s)\bigr)$ has conditional mean zero, and the
second claim sums the first with weights $\rho\beta^{t-s}$. ∎

The lemma requires no independence, identical distribution, Gaussianity or equal weights. It applies to the updates
$K^+$ and $\ell^+$ of rule (6), which read block $s$ at a state fixed before it. It applies neither to a $\hat Y$
computed from $M$ (Section 5) nor to a member whose $D$ is computed from $M$.

## 3. The minimizer within the family

Let $c_i:=u_i^\top Cu_i$ and $f(x):=x-\log x-1$, which is convex and vanishes only at its minimizer $x=1$.

**Theorem 2 (minimizer).** Assume (A1) and $0<k<d$. Parts (a)–(e) and (g) concern family (1) without the constraint.

- **(a) Weights and level, at any $U$ and $D$.** The unique minimizer of $\Phi(Y;M)$ over $(K,w)$ is
  $K_i=c_i$ and $\ell=\operatorname{tr}((I-\Pi)C)/(d-k)$, and there $\operatorname{tr}(YM)=d$.
- **(b) Directions, at any $D$, $K$, $w$.** Some minimizer over $U$ has eigenvectors of $C$ as columns. With $w$
  fixed, a minimizer over $(U,K)$ is the eigenvectors with the $k$ largest $f(w\lambda_i)$ and $K_i=\lambda_i$.
- **(c) Selection and level, at any $D$.** A minimizer over $(U,K,w)$ exists. Up to relabelling equal eigenvalues,
  its complement is a run $\lambda_{j+1},\dots,\lambda_{j+d-k}$ with mean $\ell_j$ as level. The retained set is the $k$
  largest $f(\lambda_i/\ell_j)$, and $j\in\{0,\dots,k\}$ minimizes the function $\Gamma$ of (3).
- **(d) Diagonal, at any $R$.** With $g_j:=D_j^{-1/2}$, $\Phi=g^\top(R\circ M)g-\sum_j\log g_j^2-\log\det R$ is
  strictly convex and coercive on positive $g$. Its unique minimizer is characterized by a unit diagonal of $YM$. A
  positive diagonal of $M$ suffices for this part.
- **(e) Gauge.** $(D,w,K)$ and $(D/w,\,1,\,wK)$ give the same $Y$, so the level is the scale of $D$.
- **(f) Constrained family, at any $D$.** A minimizer over $(U,K,w)$ subject to $K_i\ge\ell$ is the eigenvectors of the
  $k$ largest eigenvalues with $K_i=\lambda_i$ and $\ell$ the mean of the others.
- **(g) Diagonal at an eigenbasis.** If the $u_i$ are eigenvectors of $C$ and $K_i$ their eigenvalues, the condition
  of (d) holds if and only if the model covariance and $M$ have the same diagonal.

$$\Gamma(j):=(d-k)\log\ell_j-\sum_{i=j+1}^{j+d-k}\log\lambda_i=\Phi-d-\log\det M\ \ge 0,\qquad \ell_j:=\frac1{d-k}\sum_{i=j+1}^{j+d-k}\lambda_i. \tag{3}$$

*Proof.*

- (a) With $\eta_i:=1/K_i$, $\Phi=w\operatorname{tr}((I-\Pi)C)+\sum_i\eta_ic_i-(d-k)\log w-\sum_i\log\eta_i+\sum_j\log D_j$.
  This function is strictly convex in $(w,\eta)$ with the stated stationary point, and (A1) makes $c_i$ and the
  trace positive. Substituting gives $\operatorname{tr}(RC)=(d-k)+k$.
- (b) Let $R$ have eigenpairs $(\gamma_a,q_a)$, so $\operatorname{tr}(RC)=\sum_{a,b}\gamma_a\lambda_b(q_a^\top v_b)^2$
  with a doubly stochastic matrix of squares. By Birkhoff's theorem the sum is smallest at a permutation $\pi$. The
  member $\sum_a\gamma_av_{\pi(a)}v_{\pi(a)}^\top$ of (1) has the same $\log\det$ and no larger trace.
- (b), fixed $w$. For a member aligned with eigenvectors, with retained index set $I$, part (a) gives $K_i=\lambda_i$ and
  $\Phi=w\operatorname{tr}C-d\log w+\sum_j\log D_j-\sum_{i\in I}f(w\lambda_i)$.
- (c) For each of the finitely many $I$ the last expression is coercive in $w$, so a joint minimizer $(I,w)$ exists,
  $w$ solves (a), and $I$ is optimal for that $w$. Since $f$ is convex, the $d-k$ smallest $f(\lambda_i/\ell)$ are
  consecutive in the sorted spectrum. Substituting (a) gives (3), and concavity of the logarithm gives $\Gamma\ge0$.
- (d) $\operatorname{tr}(YM)=g^\top(R\circ M)g$. The Schur product theorem applied to $(R-\lambda_{\min}(R)I)\circ M$
  gives $R\circ M\succeq\lambda_{\min}(R)\operatorname{diag}(M)\succ0$. The gradient in $\log g_j$ is twice $(YM)_{jj}$
  minus two. Part (e) is a substitution in (1).
- (f) The constraint makes the $1/K_i$ the $k$ smallest eigenvalues of $R$, so the permutation of (b) pairs them with
  the $k$ largest $\lambda_i$. At that alignment $\Phi$ is convex in $(w,\eta)$, and its minimizer (a) satisfies the
  constraint, because each of the $k$ largest eigenvalues is at least the mean of the others.
- (g) $N$ and $C$ share eigenvectors and agree on the span of $U$, so $RC-I=(C-N)/\ell$, and $(YM)_{jj}=(RC)_{jj}$. ∎

Summed over $j$, condition (d) gives $\operatorname{tr}(YM)=d$, which with the weight equations of (a) is the level
equation, so the level is not a separate block once $D$ solves (d). By (g), a member at unit level with
$D=\operatorname{diag}M$ gives coordinate $j$ the model variance $M_{jj}\bigl(1+\sum_i(K_i-1)U_{ji}^2\bigr)$.

**Scope of the theorem.** Every part is algebra on the given $M$ and $D$. An M-estimator reading requires (A2).

- Proved: (a) and (d) are unique blockwise minimizers. (b), (c) and (f) give global minimizers at a given $D$, unique
  up to repeated $\lambda_i$, ties in $f$ and ties of $\Gamma$ over $j$. Alternating (c) with (d) never raises $\Phi$.
- Part (f) is the solution of probabilistic PCA, quoted from Tipping and Bishop (1999, their equations (7), (8)) in
  `results/eigvec_justification/derivation.md`. The paper was not opened here.
- Open: a joint minimizer over $(D,U,K,w)$. With the constraint that problem is Gaussian maximum-likelihood factor
  analysis. The family is not closed, since an entry of $\ell D$ can tend to zero (the Heywood case), and $\Phi$ is
  not jointly convex. No factor-analysis source was checked for existence or uniqueness.

**Proposition 3 (other criteria, same directions).** Two further criteria share the unrestricted minimizer of $\Phi$:

$$L(Y;A):=\lVert I-A^{1/2}YA^{1/2}\rVert_F^2,\qquad \Psi(Y;A):=\operatorname{tr}(YAY)-2\operatorname{tr}Y .$$

At fixed $D$ and $w$, a minimizer of $L(Y;M)$ over $(U,K)$ is the eigenvectors of $C$ with the $k$ largest
$|1-w\lambda_i|$ and $K_i=\lambda_i$. At $D=I$ and fixed $w$, a minimizer of $\Psi(Y;M)$ is the eigenvectors with the
$k$ largest $(w\lambda_i-1)^2/\lambda_i$ and $K_i=\lambda_i$.

*Proof.* With $X_U:=U(K^{-1}-wI)U^\top$, $L=\lVert(I-wC)-C^{1/2}X_UC^{1/2}\rVert_F^2$. By the Eckart–Young theorem the
best symmetric approximant of $I-wC$ of rank $k$ is its part on the $k$ eigenvalues of largest modulus, which is
$C^{1/2}X_UC^{1/2}$ for the corresponding eigenvectors and $K_i=\lambda_i$. For $\Psi$, $\operatorname{tr}(R^2C)$ is
treated as in Theorem 2(b), and a retained index lowers $\Psi$ by the stated amount. ∎

All three criteria return eigenvectors of $C$ with $K_i=\lambda_i$. $\Psi$ is linear in $A$, so Lemma 1 holds for it.
$L$ is quadratic in $A$: its plug-in is biased up, and an unbiased estimate requires two estimates $M_a$, $M_b$ with
$\mathbb E[M_a\otimes M_b]=T\otimes T$. Table 2 lists where the three differ, which is in the selection and the diagonal
for all of them and in the level for $L$.

**Table 2. Where the criteria differ** (sums over the complement of the retained set; the $\Psi$ column is for $D=I$).

| | $\Phi$ | $L$ | $\Psi$ |
|---|---|---|---|
| retained set at level $\ell$ | $k$ largest $f(\lambda_i/\ell)$ | $k$ largest $\lvert1-\lambda_i/\ell\rvert$ | $k$ largest $(\lambda_i/\ell-1)^2/\lambda_i$ |
| level | $\sum\lambda_i/(d-k)$ | $\sum\lambda_i^2/\sum\lambda_i$ | $\sum\lambda_i/(d-k)$ |
| diagonal condition | $(YM)_{jj}=1$ | $(YM)_{jj}=(YMYM)_{jj}$ | $(YMY)_{jj}+(Y^2M)_{jj}=2Y_{jj}$ |
| weights at a basis that is not an eigenbasis | $K_i=c_i$ | $\sum_m(u_i^\top Cu_m)^2(K_m^{-1}-w)=c_i-w\,u_i^\top C^2u_i$ | $K_i=c_i$ |

**Proposition 4 (what characterizes $\Phi$).** Let $F(Y;A)=\langle E(Y),A\rangle+h(Y)$ with $E$ and $h$ continuous on
positive definite matrices. Suppose that $F(\,\cdot\,;A)$ is minimized at the inverse of $A$ for every $A$, and that
for every invertible $B$ the difference $F(B^\top YB;B^{-1}AB^{-\top})-F(Y;A)$ depends on $B$ only. Then
$F=\gamma\Phi+\text{const}$ with $\gamma>0$.

*Proof.* Comparing the parts linear in $A$ gives $E(B^\top YB)=B^\top E(Y)B$. At $Y=I$, $E(I)$ commutes with every
rotation, so $E(I)=\gamma I$ and $E(Y)=\gamma Y$. The remainder $\chi(B):=h(B^\top YB)-h(Y)$ is additive over products.

A continuous additive $\chi$ vanishes on the compact orthogonal group and is linear in the logarithms of a positive
diagonal matrix, with equal coefficients by permutation. The singular value decomposition gives
$\chi(B)=\kappa\log|\det B|$, so $h(Y)=\tfrac\kappa2\log\det Y+\text{const}$, and stationarity at the inverse of $A$
gives $\kappa=-2\gamma$. ∎

The invariance says that the value does not depend on the coordinates in which the rows are written. $\Psi$ is
linear but not invariant, and $L$ is invariant but not linear. Whether the invariance should be required of a
criterion for this optimizer, whose diagonal and polar step are tied to coordinates, is not argued here.

## 4. Selection: unit level, fitted level and the constraint

**Corollary 5 (exact eigenpairs of $C$ at one $D$).**

- (i) *Unit level, no constraint.* By Theorem 2(b) the minimizer over $(U,K)$ is the $k$ largest $f(\lambda_i)$ with
  $K_i=\lambda_i$. Since $f$ is unbounded near zero, this rule favours the small eigenvalues of a noisy $C$.
- (ii) *Fitted level, no constraint.* The minimizer is the scan of Theorem 2(c). It is the $k$ largest eigenvalues
  if and only if $j=0$ minimizes $\Gamma$, for instance when the $d-k$ smallest eigenvalues are equal.
- (iii) *Constrained family.* The minimizer is the $k$ largest eigenvalues at the fitted level, by Theorem 2(f).

In a simulation with Gaussian rows and $D=\operatorname{diag}M$, which violates (A2), rule (i) retained an eigenvalue
below one in every trial, both for a flat complement with six large eigenvalues and for an identity covariance.

Rule (ii) returned the largest eigenvalues in every trial of the first case and bottom eigenvalues in every trial of
the second, where its population criterion was worse than that of (iii). The sizes and values are in the check script.
Only the constrained minimizer (iii) always returns the $k$ largest eigenvalues, and Section 6 derives the
per-update rule against it.

## 5. Finite samples

The unbiasedness lemma covers a $Y$ fixed before the data. The minimizer $\hat Y$ of $\Phi(\,\cdot\,;M)$ depends on $M$,
so $\Phi(\hat Y;M)$ underestimates $\Phi(\hat Y;T)$. Write $C_0$ for the whitened target, $C$ with $T$ in place of $M$.

**Lemma 6 (gap).** For any estimator, and with value $\operatorname{tr}(\hat YT)-d$ if $\hat Y$ satisfies Theorem 2(a) on $M$,

$$\Phi(\hat Y;T)-\Phi(\hat Y;M)=\operatorname{tr}\bigl(\hat Y(T-M)\bigr). \tag{4}$$

*Proof.* The $\log\det$ terms cancel, and $\operatorname{tr}(\hat YM)=d$ by (a). ∎ The held-out scale
$\operatorname{tr}(\hat YT)/d$ of an in-sample solution is therefore one plus the gap per coordinate.

**Proposition 7 (first-order gap).** Assume (A1)–(A3). Let $C_0$ have eigenvalues $\tau_i$, of which $I$ indexes the $k$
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
and $b:=\nabla_\theta\operatorname{tr}\bigl(Y(\theta)(M-T)\bigr)$. Linearity of (2) in $M$ gives
$\hat\theta-\theta\approx-H^{-1}b$, so the mean gap is $\operatorname{tr}(H^{-1}\operatorname{Cov}b)$. At an eigenbasis $H$
is diagonal in the coordinates $1/K_i$, $w$ and one rotation angle per pair of eigenvectors, so only the variances
of the components of $b$ enter. For $i\in I$, $j\notin I$ the angle has

$$H=\frac{2(\tau_i-\bar\tau)(\tau_i-\tau_j)}{\tau_i\bar\tau},\qquad b=\frac{2(\tau_i-\bar\tau)}{\tau_i\bar\tau}\,(C-C_0)_{ij}. \qquad ∎$$

For weights $\alpha_s$ summing to one over independent blocks, $v_{ij}$ is the variance over blocks of the block's
entry times $\sum_s\alpha_s^2$. We define the effective rows per block $r_{\rm eff}$ as the ratio of the value
$\tau_i\tau_j/r$ for independent Gaussian rows to that variance over blocks. When the ratio is the same for all
pairs, (5) is (5g) with $n=r_{\rm eff}/\sum_s\alpha_s^2$, and running-average weights over $t$ updates give
$1/\sum_s\alpha_s^2=(1+\beta)(1-\beta^t)/\bigl((1-\beta)(1+\beta^t)\bigr)$.

A flat complement makes every summand of the last term of (5g) equal to one, and (5g) is then $2/n$ times the number
of parameters: $k$ weights, $k(k-1)/2$ rotations and $k(d-k)$ directions out of the span. Under (A3g) the directions
therefore carry almost all of the gap. The summands are convex in $\tau_j$, so the flat complement gives the
smallest value of (5g) among complements of equal mean, and a summand diverges as $\tau_j\to\tau_i$. The gap of a $D$
computed from the data (beyond the case of Section 1) and the gap of the selection are not derived.

**Proposition 8 (cross-fitted scalars).** Let $\hat U$ be measurable before a set of fresh blocks, $C'$ their whitened
average, and $C_0'$ its conditional mean given $\hat U$, the whitened form of a matrix $T'\succ0$. Write
$a_i':=\hat u_i^\top C_0'\hat u_i$, $\tilde K_i:=\hat u_i^\top C'\hat u_i$ and $\tilde\ell:=\operatorname{tr}((I-\hat\Pi)C')/(d-k)$.

- (i) $\mathbb E[\tilde K_i\mid\hat U]=a_i'$ and $\mathbb E[\tilde\ell\mid\hat U]=\operatorname{tr}((I-\hat\Pi)C_0')/(d-k)$. These
  means are the minimizers of $\Phi(\,\cdot\,;T')$ over $(K,w)$ at $\hat U$, by Theorem 2(a) applied to $T'$.
- (ii) For any scalars $(K,\ell)$ at $\hat U$, $\Phi(Y;T')$ exceeds its minimum over scalars at $\hat U$ by exactly
  $\sum_if(a_i'/K_i)+(d-k)\,f\bigl(\operatorname{tr}((I-\hat\Pi)C_0')/((d-k)\ell)\bigr)$.
- (iii) For any row law, $\mathbb E[a_i'/\tilde K_i\mid\hat U]\ge1$ and likewise for the level, so the expected
  scale $\operatorname{tr}(\tilde YT')/d$ is at least one. Under (A3g) with $n'$ fresh rows the first mean is
  $n'/(n'-2)$, and the scale exceeds one by $2k/((n'-2)d)$ and a level term of order $1/(n'd)$.

*Proof.* (i) is linearity. (ii) substitutes into the expression in the proof of Theorem 2(a). (iii) is Jensen's
inequality for $x\mapsto1/x$, and $n'\tilde K_i/a_i'\sim\chi^2_{n'}$ under (A3g). ∎

The proposition describes the estimator that takes the directions from the running average up to a refresh and the
scalars from the blocks after it. Its target $T'$ is the mean of those blocks, which equals the target $T$ of
Section 1 only without drift. For independent rows the leave-one-out form of (i) is equations (9)–(10) of Bartz
(arXiv 1611.00798). Cross-fitting removes the excess (ii) of the scalars and leaves that of $\hat U$ and the
selection. By (iii), a scale below one in expectation implies a scoring target or diagonal other than that of the fit.

**Remark (eigenvectors of $M$, and when not).** Let a projector $\Pi(C)$ onto the retained span depend on the data
through $C$ only and satisfy $\Pi(QCQ^\top)=Q\Pi(C)Q^\top$ for orthogonal $Q$. Take $Q=VSV^\top$ with $V$ an eigenbasis
of $C$ and $S$ a diagonal sign matrix. Then $QCQ^\top=C$, so $V^\top\Pi V$ commutes with every $S$ and is diagonal, and
eigenvectors of $C$ span $\Pi$ (the class of Ledoit and Wolf, arXiv 1207.5322, Section 3.1). The argument fixes
neither which eigenvectors nor the weights. Its hypotheses fail here: $D$ singles out the coordinate axes, and blocks
arrive one by one, so dependence through $C$ only is a restriction that sufficiency of $M$ under (A3g) cannot lift.

## 6. The per-update rule

The state $(D,U,K,\ell)$ models the whitened running average by $N$ of (1). With $\tilde Z$ the whitened block $Z_s$,
the rule replaces the unstored average in $M_s=\beta M_{s-1}+\rho S_s$ by $N$, which defines
$\hat C_s:=\beta N+\rho\tilde Z^\top\tilde Z$. Every statistic of block $s$ is read at the state before block $s$, and
$\operatorname{qr}$ denotes the orthonormal factor with a positive diagonal in the triangular one:

$$K_i^+=\beta K_i+\rho\lVert\tilde Zu_i\rVert^2,\qquad
\ell^+=\beta\ell+\rho\,\frac{\lVert\tilde Z\rVert_F^2-\lVert\tilde ZU\rVert_F^2}{d-k},\qquad
U^+=\operatorname{qr}\Bigl(UK+\tfrac\rho\beta\tilde Z^\top\tilde ZU\Bigr). \tag{6}$$

**Proposition 9 (what rule (6) computes).**

- (i) $(K^+,\ell^+)$ is the exact minimizer of $\Phi(\,\cdot\,;\hat C_s)$ over $(K,w)$ at $U$, and
  $\ell^+=(\operatorname{tr}\hat C_s-\sum_iK_i^+)/(d-k)$. Both are linear in $S_s$, and by the unbiasedness lemma the
  conditional mean of $K_i^+$ is $\beta K_i$ plus $\rho$ times the Rayleigh quotient of the whitened $T_s$ at $u_i$.
- (ii) $UK+\tfrac\rho\beta\tilde Z^\top\tilde ZU=\hat C_sU/\beta$, so $U^+$ is one step of orthogonal iteration on $\hat C_s$.
- (iii) Replace $\tilde Z^\top\tilde Z$ by a fixed $C_0$ with distinct eigenvalues $\tau_i$. The fixed points of (6)
  are the eigenvector subsets of $C_0$ with $K$ their eigenvalues and $\ell$ the mean of the others.
- (iv) At a fixed point of (iii), a perturbation of column $i$ toward a complement eigenvector $v_j$ is multiplied by
  $\beta+\rho\tau_j/\tau_i$ per step. Only the span of the $k$ largest eigenvalues is a stable fixed point.
- (v) $K^+\ge\beta K$ and $\ell^+\ge\beta\ell$, so the state stays positive without (A1) when $U$ is orthonormal.

*Proof.* (i) is Theorem 2(a) with $u_i^\top Nu_i=K_i$ and $\operatorname{tr}((I-\Pi)N)=(d-k)\ell$. (ii) uses $NU=UK$.
(iii) A fixed point has $C_0U=U\Theta$ with $\Theta$ upper triangular, and $\Theta=U^\top C_0U$ is symmetric, hence
diagonal. (iv) $\hat C_s(v_i+\varepsilon v_j)=\tau_iv_i+\varepsilon(\beta\tau_i+\rho\tau_j)v_j$. (v) $\lVert\tilde ZU\rVert_F\le\lVert\tilde Z\rVert_F$. ∎

Two consequences follow. By (i), the tracked $K_i$ is a running average of Rayleigh quotients at the past bases,
read before each block, and not $u_i^\top Cu_i$ at the current basis. By (iv), an error of $U$ decays by the factor
$1-\rho(1-\tau_j/\tau_i)$ per update, so the directions forget more slowly than the weights by $\tau_i/(\tau_i-\tau_j)$,
without bound when the spectrum has no gap at the cut.

Table 3 gives the status of every detail of the code that runs (6). Its diagonal is $D_q:=q/q_{\max}+\delta$, where
$q$ is the running average of the squared entries of the rows and $\delta$ a damping constant.

**Table 3. Status of each detail of the per-update rule as coded.**

| detail | status |
|---|---|
| $K^+$ and $\ell^+$ of (6); positivity of the state | follows from the criterion: Proposition 9(i), (v) |
| block $s$ is read at the state before it and committed after the step | follows: the measurability Lemma 1 requires |
| $U^+$ computed as the QR factor of $U+\tfrac\rho\beta\tilde Z^\top\tilde ZUK^{-1}$ | exact: a positive column scaling keeps the QR factor |
| one power step per block, on $\beta N$ in place of $\beta M_{s-1}$ | approximations, no error bound; $N$ discards the complement's deviation from $\ell(I-\Pi)$, the coupling between span and complement and the off-diagonal of $U^\top CU$ |
| $K^+$ attached to $U^+$ | approximation of order $\rho^2$ per update |
| directions forget at the rate of Proposition 9(iv), not at $\rho$ | open: no bound under drift of the eigenvectors |
| convergence of the stochastic recursion at constant $\rho$ | open |
| the $k$ largest eigenvalues | follows for the constrained family: Theorem 2(f), Proposition 9(iv); $K_i\ge\ell$ is not enforced |
| the step applies $K_i/\ell$ at unit level, that is $\ell Y$ | open: relies on the step rule ignoring a side's scale, not verified here |
| rows are whitened by $D_q$ times a scalar, read before block $s$ | modelling choice; violates (A2); not Theorem 2(d) for $k>0$; open |
| the step applies the current $D_q$; $(U,K,\ell)$ is carried across changes of $D_q$ without re-basing | open: Proposition 9 is at fixed $D$ |
| $\beta$ (curvature decay to the power of the update stride), $k$, $\delta$ | free modelling choices |
| start: the sketch-based optimizer runs to its first refresh at update 64 or later, whose $(U,K)$ with $\ell=1$ is the initial state | free choices (start update, initial level); the initial state is in another diagonal (Section 7); transient not bounded: open |
| two Cholesky-QR passes in float32; $U^\top U=I$ as stored | numerical choice; orthonormality is bounded by a unit test only |

## 7. Relation to the sketch-based optimizer

The default optimizer keeps a randomized sketch and refreshes $(U,K)$ periodically. It differs from the exact
unit-level rule of Corollary 5 in the following ways, and no result above covers any of them.

- (a) At each refresh the sketch is reset to the rank-$k$ model with an identity complement applied to new probes.
  After the first refresh the sketched matrix is a running average of that model and the later blocks, not $C$.
- (b) Rows are whitened by the raw running diagonal frozen at the last refresh, while the step applies $D_q$.
- (c) The weights are Ritz values of a Nyström reconstruction on the sketch's span, floored, not $u_i^\top Cu_i$.
- (d) The $k$ largest $f$ are selected among the Ritz values of the sketch's span, not among the $d$
  eigenvalues of $C$. A range finder favours directions of large eigenvalue, so the small eigenvalues that the exact
  unit-level rule retains in simulation need not appear among its Ritz values. That effect was not measured here.
- (e) $U$ is stored in 8-bit integers with per-block scales, and the sketch in 16-bit floats.
- (f) Its constants are free choices: the number of extra probe columns and the resulting cap on $k$, the refresh
  interval, the warm-up refreshes and the floor on the Ritz values. While $rt<d$ it relies on the sketch and that floor.

## 8. Open gaps

- **The criterion.** $\Phi$, $\Psi$ and $L$ share the minimizer of (A0) and differ as in Table 2. Proposition 4
  separates $\Phi$ only if the invariance is required. *Placeholder: the choice is to be argued from the error of the
  polar step at finite $r/d$, computed for all three; no result yet.*
- **The diagonal.** The diagonal conditions of Table 2 are different equations, and the coded $D_q$ satisfies none
  of them when $k>0$. Solved at one fixed basis on `up_proj.B`, the conditions of $\Phi$ and $L$ move $D$ in
  opposite directions (the last table of `results/online_linear/derivation.md`).
- **The in-sample gap.** (5g) underestimates the gap on every side. The measured block-level variances correspond
  to between 3 and 160 effective rows per block, and (5) with them is of the size of the observed gap on four sides
  and above it on the two `q_proj` sides. With so few effective rows (5) is outside its range of validity.
- **The target.** The cross-fitted scale follows the drift between the fresh window and the running average
  (Table 4). Either the fresh blocks must carry the time weights of $T$, or the target is redefined as the second
  moment that the next update meets. No result here chooses, nor relates $T$ to that moment.
- **The per-update rule.** Every row of Table 3 marked open: the direction memory, the diagonal that is neither
  solved nor re-based, the start update and initial state, the scale $\ell Y$, convergence.
- **(A1), the constraint and the joint minimizer.** $M$ is singular while $rt<d$. $K_i\ge\ell$ is a modelling choice
  whose effect was simulated in one setting only. Existence of a joint minimizer over $D$ is open.

## 9. Checks

Table 4 reports one replay on six sides of the third layer with one seed and six interleaved row streams, read at
update 250. All fits use three streams. The scoring target is the running average of two other streams, itself an
estimate. Every entry is a measurement on one run and is not the reason for any rule.

- *(5g)* takes a flat complement and independent rows at the effective count of the fit average.
- *Block variance* is (5) with the measured variance over blocks, at a flat complement. $r_{\rm eff}$ is the measured
  effective rows per block for pairs across the cut.
- *Cross-fitted* takes the sketch-based basis with scalars from the blocks after its refresh. *Drift* is the scale
  predicted from the held-out fresh window against the held-out running average.
- *Held-out $\Phi$* is per coordinate at each member's best scale, for the sketch-based optimizer and for rule (6),
  with no standard error. The comparison under $L$ is in `results/online_linear/derivation.md`.

**Table 4. Held-out scale $\operatorname{tr}(YT)/d$ (standard error in parentheses) and held-out $\Phi$.**

| side | $d$ | in-sample scale minus one: (5g) | measured | block variance | $r_{\rm eff}$ | cross-fitted scale | drift | $\Phi$: sketch-based | rule (6) |
|---|---|---|---|---|---|---|---|---|---|
| `up_proj.B` | 8192 | 0.023 | 0.275 (.042) | 0.328 | 18 | 1.108 (.031) | 1.119 (.033) | .745 | .738 |
| `gate_proj.B` | 8192 | 0.023 | 0.231 (.037) | 0.289 | 21 | 1.092 (.031) | 1.113 (.035) | .961 | .955 |
| `down_proj.A` | 8192 | 0.023 | 0.054 (.036) | 0.037 | 160 | 0.817 (.035) | 0.831 (.032) | .256 | .229 |
| `q_proj.A` | 2048 | 0.022 | 0.108 (.058) | 0.366 | 16 | 0.894 (.056) | 0.890 (.043) | .274 | .194 |
| `q_proj.B` | 2048 | 0.022 | 0.431 (.084) | 0.901 | 6.6 | 1.076 (.051) | 1.054 (.028) | .343 | .267 |
| `v_proj.B` | 512 | 0.018 | 1.392 (.234) | 1.407 | 3.2 | 1.158 (.050) | 1.134 (.052) | 1.016 | .927 |

## Provenance

- Identities, (5) against Monte Carlo with independent, heavy-tailed and dependent rows and with running-average
  weights, the selection simulation and the fixed points of (6): `python scripts/diag/check_dside_coherent.py` (float64).
- Table 3: `_oi_init`, `_oi_observe`, `_oi_commit`, `_oi_seed` of `LowRankCurvatureWhitenLoRA` in
  `lora_playground/optim.py` (`--lowrank_track oi`). Section 7: `_refresh_members` there.
- Table 4: `results/scale_gap/summary.txt` (rows of step 250) and, for $\Phi$,
  `results/online_linear/summary.txt` (members `polon`, `adfd_noD`).
- Sources read: arXiv 1311.0851 (Section 5.1); arXiv 1207.5322 (Section 3.1); arXiv 1611.00798 (equations (9)–(10)).
