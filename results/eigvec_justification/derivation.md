# Sample eigenvectors as the directions of the d-side metric at finite sample size

Notation follows `docs/notes/dside_metric_derivation.md`. $D$ is held fixed, $C := D^{-1/2}TD^{-1/2}$ is the target in
whitened coordinates with eigenvalues $\lambda_1\ge\dots\ge\lambda_d>0$, and the family is

$$\mathcal F_D=\{\,Y = wI + UWU^\top\,\},\qquad w>0,\quad U\in\mathbb R^{d\times k}\ \text{orthonormal},\quad W=K^{-1}-wI\ \text{diagonal}.$$

The data are blocks $\tilde Z_s\in\mathbb R^{r\times d}$ with $M_s:=\tilde Z_s^\top\tilde Z_s$, $\mathbb E M_s=C$, and the
sample average is $\bar M=\sum_s\omega_sM_s$ with eigenpairs $(\hat\lambda_i,\hat u_i)$, $\hat\lambda_1\ge\dots\ge\hat\lambda_d$.
For a set of $k$ sample eigenvectors write

$$a_i:=\hat u_i^\top C\,\hat u_i,\qquad \bar a:=\frac1{d-k}\sum_{i\ \text{discarded}}a_i,\qquad
\bar{\hat\lambda}:=\frac1{d-k}\sum_{i\ \text{discarded}}\hat\lambda_i .$$

Two criteria are treated: the linear criterion $\mathcal K(Y):=\operatorname{tr}(YC)-\log\det Y$ and the quadratic
criterion $L(Y)=\lVert I-C^{1/2}YC^{1/2}\rVert_F^2$ of the note.

Each result is marked **proved** (proof here), **cited** (statement quoted from a source that was read, hypotheses
compared with ours), **simulated** or **measured**.

## 0. Answer

1. Fixing the directions to sample eigenvectors is a derived rule under three assumptions, not a judgement call.
   (a) At the population level both criteria are minimized over $\mathcal F_D$ by eigenvectors of $C$
   (Props. 1, 4). (b) The sample eigenvectors are the exact minimizer of the plug-in criterion, which for
   $\mathcal K$ is unbiased at every fixed $Y$ (Prop. 1). (c) If nothing is known about the orientation of the
   eigenvectors of $C$ in the whitened coordinates, every estimator that is a function of $\bar M$ and respects that
   symmetry has the sample eigenvectors, and for $\mathcal K$ the Bayes estimator inside $\mathcal F_D$ has them at
   every sample size (Props. 6, 7).
2. The sample size is priced in, through the scalars and not through the directions. Given sample directions, the
   optimal weights are $a_i$ (for $\mathcal K$) and the optimal level variance is $\bar a$, not $\hat\lambda_i$ and
   $\bar{\hat\lambda}$ (Props. 2, 3). The quantities $a_i$ depend on the sample size through the overlap of sample
   and population eigenvectors, and they are what the cross-step statistics estimate without bias.
3. The class "functions of $\bar M$" loses nothing when the blocks are independent Gaussian rows (Prop. 8): the
   block-level unbiased objective then equals, after conditioning on $\bar M$, an objective whose minimizer is again
   the sample eigenvectors. A fit of the directions from individual blocks can gain only from structure that
   $\bar M$ does not carry.
4. That structure is present in the captured rows. One block of 256 rows carries the information of 4 to 131
   independent Gaussian rows per direction, depending on the side (Table 5). The three sides on which the batch fit
   of the directions gains about 0.016 are the three with 10 to 19 effective rows per block, and the two sides with
   84 and 131 show a gain of at most 0.006.

## 1. The linear criterion: probabilistic PCA

**Proposition 1 (minimizer of the linear criterion; proved).** Let $A\succ0$ have eigenvalues
$\alpha_1\ge\dots\ge\alpha_d$, and let $\bar{\mathcal F}_D$ be $\mathcal F_D$ with the weights $K_i>0$ otherwise free.
Over $\bar{\mathcal F}_D$ the function $Y\mapsto\operatorname{tr}(YA)-\log\det Y$ attains its minimum at a $Y$ that
commutes with $A$, with

$$U=\text{$k$ eigenvectors of }A,\qquad K_i=\alpha_i\ \text{(retained)},\qquad \frac1w=\frac1{d-k}\sum_{i\ \text{discarded}}\alpha_i ,$$

and with minimum value $d+\log\det A+(d-k)\,E(I)$, where $I$ is the discarded index set and
$E(I):=\log\bigl(\tfrac1{d-k}\sum_{I}\alpha_i\bigr)-\tfrac1{d-k}\sum_I\log\alpha_i\ \ge 0$.

1. Some minimizing $I$ is a set of $d-k$ consecutive indices.
2. Under the additional constraint $K_i\ge 1/w$ for all $i$, the minimizing $I$ is the bottom window
   $\{k+1,\dots,d\}$, so $U$ is the top-$k$ eigenvectors.
3. Without the constraint the bottom window need not be optimal: for $\alpha=(1,1,0.01)$ and $k=1$, discarding
   $\{1,1\}$ gives $E=0$ and discarding $\{1,0.01\}$ gives $E=1.62$.

*Proof.* Let $y_1\le\dots\le y_d$ be the eigenvalues of $Y$. The term $\log\det Y$ depends on them only. By the von
Neumann trace inequality, $\operatorname{tr}(YA)\ge\sum_i y_i\alpha_i$ for the two orderings above, with equality
when $Y$ and $A$ share eigenvectors paired in opposite order. For every $Y\in\bar{\mathcal F}_D$ the matrix with the
same eigenvalues placed on the eigenvectors of $A$ lies in $\bar{\mathcal F}_D$, because membership is a condition on
the eigenvalues alone ($d-k$ of them equal). Hence a minimizer commutes with $A$. On that set the objective is
$\sum_{\text{ret}}(y_i\alpha_i-\log y_i)+\sum_I(w\alpha_i-\log w)$, which is convex in $(y,w)$ with the stated
stationary point and value.

For item 1 replace one element of $I$ by a variable $x$ and let $S$, $B$ be the sums of $\alpha$ and $\log\alpha$ over
the other $m-1$ elements, $m=d-k$. Then $E=f(x):=\log\frac{S+x}{m}-\frac{B+\log x}{m}$ with
$f'(x)=\frac1{S+x}-\frac1{mx}$, which is negative for $x<S/(m-1)$ and positive beyond. If an index $p\notin I$ lies
between $i,i'\in I$, then $f(\alpha_p)\le\max\{f(\alpha_i),f(\alpha_{i'})\}$, so exchanging $p$ with the worse of the
two does not increase $E$. Repeating closes every gap.

For item 2, the constraint reads $\alpha_i\ge\frac1{d-k}\sum_I\alpha_j$ for retained $i$. If $\alpha_d$ were retained
it would be at most every discarded eigenvalue and hence at most their mean, with equality only if all of them equal
$\alpha_d$, in which case exchanging changes nothing. So $d\in I$, and by item 1 the window is the bottom one. ∎

**Agreement with Tipping and Bishop (cited, read).** With $\Sigma_{\text{model}}:=Y^{-1}=\sigma^2I+\mathsf W\mathsf W^\top$,
$\sigma^2=1/w$ and $\mathsf W\mathsf W^\top=U(K-\sigma^2I)U^\top$, the function of Proposition 1 at $A=S$ is
$-\tfrac2N$ times their log-likelihood (4) up to a constant. Tipping and Bishop (1999, *J. R. Statist. Soc. B* 61,
611–622) state:

- eq. (7): "the likelihood (4) is maximized when $\mathsf W_{ML}=U_q(\Lambda_q-\sigma^2I)^{1/2}R$, where the $q$ column
  vectors in the $d\times q$ matrix $U_q$ are the principal eigenvectors of $S$";
- eq. (8): "$\sigma^2_{ML}=\frac1{d-q}\sum_{j=q+1}^d\lambda_j$ ... the variance 'lost' in the projection, averaged over
  the lost dimensions";
- Appendix A.2, after eq. (20): "the minimization of $E$ leads only to the requirement that the discarded
  $\lambda_j$ be adjacent within the spectrum of the ordered eigenvalues of $S$. However, equation (14) also requires
  that $\lambda_j>\sigma^2$ ... so ... the smallest eigenvalue must be discarded."

Their $E$ is the $E(I)$ above. *Hypotheses.* Their model has $\mathsf W\mathsf W^\top\succeq0$, which is the constraint
of item 2; our family allows weights below the level variance, for which only the window statement of item 1 holds.
Their result is for the Gaussian likelihood of i.i.d. vectors; Proposition 1 is the same algebra for any $A\succ0$
and needs no distributional assumption. Their proof of global optimality goes through the stationary points;
the proof above goes through the trace inequality and covers non-stationary competitors directly.

**Consequence for the algorithm.** $\mathcal K$ is linear in $C$, so $\operatorname{tr}(Y\bar M)-\log\det Y$ is
unbiased for $\mathcal K(Y)$ at every $Y$ that does not depend on the data, under $\mathbb E\bar M=C$ alone. By
Proposition 1 with $A=\bar M$ its exact minimizer over $\mathcal F_D$ with weights at least the level variance is the
top-$k$ sample eigenvectors with $K_i=\hat\lambda_i$ and level variance $\bar{\hat\lambda}$. With $A=C$ the same
proposition says that the population optimum is the top-$k$ eigenvectors of $C$.

**Proposition 2 (optimism of the plug-in member; proved).** Let $\hat Y$ be the plug-in member just described. Then

$$\mathcal K(\hat Y)-\bigl[\operatorname{tr}(\hat Y\bar M)-\log\det\hat Y\bigr]
=\sum_{i\le k}\Bigl(\frac{a_i}{\hat\lambda_i}-1\Bigr)+(d-k)\Bigl(\frac{\bar a}{\bar{\hat\lambda}}-1\Bigr), \tag{O}$$

and among all members with the same directions the minimum of $\mathcal K$ is at $K_i=a_i$, $1/w=\bar a$, with

$$\mathcal K(\hat Y)-\min_{K,w}\mathcal K=\sum_{i\le k}h\!\Bigl(\frac{a_i}{\hat\lambda_i}\Bigr)+(d-k)\,h\!\Bigl(\frac{\bar a}{\bar{\hat\lambda}}\Bigr),
\qquad h(x):=x-1-\log x\ \ge 0 . \tag{X}$$

In expectation the retained sample eigenvalues are too large and the plug-in level variance is too small:

$$\mathbb E\sum_{i\le k}\hat\lambda_i\ \ge\ \sum_{i\le k}\lambda_i\ \ge\ \sum_{i\le k}a_i,\qquad
\mathbb E\,\bar{\hat\lambda}\ \le\ \frac1{d-k}\sum_{i>k}\lambda_i\ \le\ \bar a . \tag{B}$$

*Proof.* (O) is $\operatorname{tr}(\hat Y(C-\bar M))$ written in the sample eigenbasis. (X) follows by inserting the
two sets of scalars into $\sum_{i\le k}(a_i/K_i+\log K_i)+(d-k)(w\bar a-\log w)$. For (B), Ky Fan's maximum principle
gives $\sum_{i\le k}\hat\lambda_i=\max_V\operatorname{tr}(V^\top\bar MV)$ over orthonormal $V$, so its expectation is
at least $\max_V\operatorname{tr}(V^\top CV)=\sum_{i\le k}\lambda_i$, and the same principle applied to $C$ bounds
$\sum_{i\le k}a_i$. The second chain is the first one subtracted from $\mathbb E\operatorname{tr}\bar M=\operatorname{tr}C
=\sum_ia_i$. ∎

(B) holds for every distribution with $\mathbb E\bar M=C$ and gives signs only. Sizes need a model.

**Proposition 3 (size of the bias in the spiked model; cited, with one line of algebra).** Donoho, Gavish and
Johnstone (arXiv:1311.0851, Sec. 1.1) state for i.i.d. Gaussian rows, $d/N\to\gamma\in(0,1]$ and population
eigenvalues $\ell_1>\dots>\ell_q>1=\ell_{q+1}=\dots$ that, for $\ell>1+\sqrt\gamma$,

$$\hat\lambda_i\to\lambda(\ell_i)=\ell_i+\frac{\gamma\ell_i}{\ell_i-1}\ \ (1.3),\qquad
\langle u_i,\hat u_i\rangle^2\to c^2(\ell_i)=\frac{1-\gamma/(\ell_i-1)^2}{1+\gamma/(\ell_i-1)}\ \ (1.6),$$

and that for $\ell\le1+\sqrt\gamma$ the sample eigenvalue sticks to the bulk edge and $c=0$. Their Table 2 gives the
optimal shrinker of the entropy loss $L^{\text{ent}}(A,B)=\operatorname{tr}(B^{-1}A-I)-\log\det(B^{-1}A)$, which is
$\mathcal K$ up to a constant, as $\ell c^2+s^2$ with $s^2=1-c^2$. Substituting (1.6),

$$a_i\ \to\ \ell_ic^2+s^2=\frac{\ell_i(\ell_i-1)}{\ell_i-1+\gamma}=\frac{\ell_i^2}{\lambda(\ell_i)},\qquad
\frac{a_i}{\hat\lambda_i}\to\Bigl(\frac{\ell_i-1}{\ell_i-1+\gamma}\Bigr)^2 . \tag{S}$$

So the sample eigenvalue overstates the optimal weight by the factor $(1+\gamma/(\ell-1))^2$, the optimal weight lies
below the population eigenvalue, and a direction below the threshold has $a=1$, the level.

*Hypotheses.* Holds: none exactly. Fails: the bulk of $C$ is not flat (it is modelled below as a power law), the top
weights are not separated, the rows are not i.i.d. Gaussian (Table 5), and $\gamma$ must be computed with the effective
number of rows. (S) is used as a formula to check against simulation (Table 2) and not as a claim about the layers.
For a general bulk the limit of $a_i$ as a function of $\hat\lambda_i$ is the Ledoit–Péché function quoted by Ledoit
and Wolf (arXiv:1207.5322, eq. (3.4)), $a_i\approx\hat\lambda_i/\lvert1-c-c\hat\lambda_i\breve m_F(\hat\lambda_i)\rvert^2$;
that statement was read and is taken on trust.

**The cross-fitted correction (proved, with cited precedent).** By (X) the optimal scalars on the sample directions
are $a_i$ and $\bar a$. For blocks that are independent of $U$,

$$\hat a_i=\sum_s\omega_s\lVert\tilde Z_s\hat u_i\rVert^2,\qquad
\hat{\bar a}=\frac1{d-k}\sum_s\omega_s\bigl(\lVert\tilde Z_s\rVert_F^2-\lVert\tilde Z_sU\rVert_F^2\bigr)$$

are unbiased for $a_i$ and $\bar a$. These are the linear statistics (7) of the note; no pair of steps is needed
for $\mathcal K$. For Gaussian rows the relative standard error of $\hat a_i$ from $n_f$ blocks is $\sqrt{2/(n_fr)}$.

This is the sample-splitting estimator of the eigenvalue map. Ledoit and Wolf (Bernoulli 24, 2018, Lemma 7.1; JMVA
186, 2021, Table 1, rows "Inverse Stein" and "Stein") give the finite-sample optimum in the class of estimators with
sample eigenvectors as $\hat u_i^\top\Sigma\hat u_i$ for $\operatorname{tr}(\tilde S^{-1}\Sigma)-\log\det(\tilde S^{-1}\Sigma)$,
which is $\mathcal K$. Bartz (arXiv:1611.00798, eqs. (9)–(10)) estimates it by leave-one-out,
$n^{-1}\sum_t(\hat v_i^{\text{loo}(t)\top}x_t)^2$, and notes that independence of $\hat v_i^{\text{loo}(t)}$ and $x_t$
makes it unbiased. Abadir, Distaso and Žikeš (2014) and Lam (Ann. Statist. 44, 2016, "NERCOME") are the
sample-splitting versions; only the abstract of Lam was read, which states asymptotic optimality of the split
estimator for Frobenius-norm nonlinear shrinkage, and neither paper is relied on here.

Unbiasedness at fixed $Y$ and cross-fitting are different properties. The plug-in criterion is unbiased at every fixed
$Y$ and its minimizer is still optimistic by (O), because the minimizer depends on the same $\bar M$.

## 2. The quadratic criterion

**Proposition 4 (global optimum of $L$ at fixed $D$; proved).** For fixed $w>0$,

$$\min_{U,K}L\bigl(wI+U(K^{-1}-wI)U^\top\bigr)=\sum_{i\notin S(w)}(1-w\lambda_i)^2 ,$$

where $S(w)$ holds the $k$ indices with the largest $\lvert1-w\lambda_i\rvert$. The minimum is attained at the
eigenvectors $u_i$, $i\in S(w)$, of $C$ with $K_i=\lambda_i$.

*Proof.* $C^{1/2}YC^{1/2}=wC+B$ with $B:=C^{1/2}UWU^\top C^{1/2}$. As $U$, $W$ vary, $B$ ranges over all symmetric
matrices of rank at most $k$, since $C^{-1/2}BC^{-1/2}$ is symmetric of rank at most $k$ for any such $B$. So the
problem is the best rank-$k$ approximation of the symmetric matrix $I-wC$ in Frobenius norm, which by Eckart–Young is
its truncation to the $k$ eigenvalues largest in absolute value. Then $UWU^\top=\sum_{i\in S}(\lambda_i^{-1}-w)u_iu_i^\top$,
so $K_i=\lambda_i>0$. ∎

This strengthens Corollary 4 and Proposition 5 of the note from stationarity to a global statement at fixed $D$: the
minimum of $L$ over $\mathcal F_D$ is at an invariant subspace of $C$, and the non-convexity in $U$ does not hide a
better non-eigenvector subspace. A necessary condition for the top-$k$ set is $w(\lambda_k+\lambda_d)\ge2$ at
$w=S_1/S_2$. Applied to $\bar M$ in place of $C$ (when $\bar M\succ0$), the proposition says that the sample
eigenvectors are the exact minimizer of the plug-in estimate of $L$.

**Position of $L$ among the published losses (checked against the sources).** With $A$ the truth and $B=Y^{-1}$ the
estimate, $L=\lVert A^{1/2}B^{-1}A^{1/2}-I\rVert_F^2$. It is not one of the 26 losses of Donoho–Gavish–Johnstone
(their Table 1 has the pivots $A-B$, $A^{-1}-B^{-1}$, $A^{-1}B-I$, $B^{-1}A-I$, $A^{-1}B+B^{-1}A-2I$,
$A^{-1/2}BA^{-1/2}-I$, $\log(A^{-1/2}BA^{-1/2})$). It is their $L^{F,6}$ with covariance and precision exchanged, and it
has the eigenvalues, not the singular values, of the pivot of $L^{F,4}$. It is not one of the 12 losses of
Ledoit–Wolf (2021) either; their "Inverse Quadratic" is $\lVert\tilde S^{-1}\Sigma-I\rVert_F$ and their "Disutility" is
$\operatorname{tr}[(\tilde S^{-1}-\Sigma^{-1})^2\Sigma]$. $L$ is orthogonally invariant and sum-decomposable in the
sense of DGJ Definitions 1–2, so their Theorem 1 (stated for any such loss family) applies. $\mathcal K$ is in both
lists (DGJ entropy loss; LW "Inverse Stein").

**Proposition 5 (optimal scalars for $L$ on given directions; proved).** For orthonormal $u_1,\dots,u_k$ and
$P=I-UU^\top$, the scalars $(y_i=K_i^{-1},w)$ minimizing $L$ solve the linear system of Proposition 7 of the note
with atoms $u_iu_i^\top$ and $P$:
$\Psi_{ij}=(u_i^\top Cu_j)^2$, $\Psi_{iP}=u_i^\top CPCu_i$, $\Psi_{PP}=\operatorname{tr}(PCPC)$, $\psi_i=u_i^\top Cu_i$,
$\psi_P=\operatorname{tr}(PC)$. If $u_i^\top Cu_j=0$ for $i\ne j$, then with $a_i=u_i^\top Cu_i$ and
$a_{2,i}=u_i^\top C^2u_i$,

$$y_i=w+\frac{a_i-w\,a_{2,i}}{a_i^2}. \tag{W}$$

In the one-spike model with level $w=1$ this is $y=1-\ell(\ell-1)c^2/(\ell c^2+s^2)^2$, which equals the reciprocal of
the DGJ $L^{F,6}$ shrinker (their Table 2, $1+(\ell-1)c^2/(c^2+\ell s^2)^2$) evaluated at $1/\ell$, and for
$\ell\le1+\sqrt\gamma$ it gives $y=w$.

*Proof.* The system is the normal equation of a quadratic. With vanishing cross terms the equation for $y_i$ is
$a_i=w\,a_{2,i}+(y_i-w)a_i^2$. ∎

Three differences from $\mathcal K$ follow. The weights are coupled through $(u_i^\top Cu_j)^2$ and need products of
two independent blocks, which is why the note's fit uses pairs. The solution can be negative: at $\ell=7$,
$c^2=0.6$, (W) gives $y=-0.19$ (`check.txt`). And for large $\ell$ the optimal weight is $K\approx\ell/(1-\gamma)$,
above the sample eigenvalue, whereas for $\mathcal K$ it is $\ell^2/\lambda(\ell)$, below the population eigenvalue
(Table 2).

## 3. Equivariance: when the directions are forced

**The symmetry in our setting.** Both criteria are invariant under $T\mapsto ATA^\top$, $X\mapsto A^{-\top}XA^{-1}$ for
every invertible $A$. The family $\{D^{-1/2}YD^{-1/2}\}$ is invariant only under positive diagonal scalings and signed
permutations of the coordinates, because $D$ is diagonal. The structure is therefore two-stage.

- *Scale.* Under $Z\mapsto Z\Delta$ with $\Delta$ positive diagonal, a scale-equivariant rule has
  $D(Z\Delta)=\Delta^2D(Z)$. This holds for $D=D_0\,g$ with $D_0=\operatorname{diag}\hat\Sigma$ and any function $g$ of
  the sample correlation matrix. Equivariance fixes $D$ up to that function and no further. The rule
  $D=D_0\exp(\theta v)$ of the note is of this form, up to the fixed scale $\tau$ and the floor.
- *Rotation.* With $D$ given, the remaining problem is to estimate $C_D^{-1}$ from whitened rows. It is invariant
  under rotations of the whitened coordinates if the model is closed under them. The statement that applies is
  therefore "equivariant under rotations in $D$-whitened coordinates, $D$ treated as given". It is an assumption
  about $C_D$: after the diagonal is removed, no orientation of its eigenvectors is known in advance. $D$ is the
  only part of the estimator that uses the coordinate axes.

**Assumption R (rotation-closed model).** The law of the whitened blocks under $OCO^\top$ equals the law of
$(\tilde Z_sO^\top)_s$ under $C$, for every orthogonal $O$. *Status:* holds for $\tilde Z_s=X_sC^{1/2}$ with
$X_sO\overset d=X_s$, which allows dependent rows and a random scale per block; untested on the layers.

**Proposition 6 (equivariant functions of $\bar M$; proved; class as in the literature).** If
$\hat Y(O\bar MO^\top)=O\hat Y(\bar M)O^\top$ for all orthogonal $O$, then $\hat Y(\bar M)$ is diagonal in the
eigenbasis of $\bar M$ and constant on each eigenspace. If in addition $\hat Y\in\mathcal F_D$ and the sample
eigenvalues are distinct, then $\hat Y=wI+\sum_{i\in S}(y_i-w)\hat u_i\hat u_i^\top$ for some set $S$ of at most $k$
sample eigenvectors.

*Proof.* Let $\bar M=V\Lambda V^\top$ and $O=VEV^\top$ with $E$ diagonal of signs. Then $O\bar MO^\top=\bar M$, so
$V^\top\hat YV$ commutes with every $E$ and is diagonal; on a repeated eigenvalue the same argument with a full
rotation of the eigenspace gives a multiple of the identity. If $\hat Y\in\mathcal F_D$, at least $d-k$ of its
eigenvalues equal $w$, so $\hat Y-wI$ is diagonal in $V$ with at most $k$ nonzero entries. ∎

Ledoit and Wolf (arXiv:1207.5322, Sec. 3.1) define the class the same way and state "The class of
rotation-equivariant estimators of the covariance matrix is constituted of all the estimators that have the same
eigenvectors as the sample covariance matrix; for example, see Perlman (2007, Section 5.4)", and (Bernoulli 2018,
after Definition 2.1) "Such rotation equivariance is appropriate in the general case where the statistician has no
a priori information about the orientation of the eigenvectors of the covariance matrix." Proposition 6 is a
restriction to a class. The next proposition says when the restriction costs nothing.

**Proposition 7 (Bayes and minimax; proved).** Assume R, that the estimator is a function of $\bar M$, and a prior
on $C$ with $OCO^\top\overset d=C$ for all $O$ (no information on orientation).

1. *$\mathcal K$, inside the family.* The estimator that minimizes the posterior expected $\mathcal K$ over
   $\bar{\mathcal F}_D$ has $U$ equal to $k$ sample eigenvectors, at every $d$ and every sample size. Its retained
   weights are $\mathbb E[a_i\mid\bar M]$ and its level variance is the mean of $\mathbb E[a_i\mid\bar M]$ over a
   consecutive window of the discarded directions.
2. *$L$, unconstrained.* The symmetric $Y$ minimizing the posterior expected $L$ is diagonal in the sample
   eigenbasis, with diagonal $y$ solving $\bar\Psi y=\bar\psi$, $\bar\Psi_{ij}=\mathbb E[(\hat u_i^\top C\hat u_j)^2\mid\bar M]$,
   $\bar\psi_i=\mathbb E[a_i\mid\bar M]$.
3. *$L$, inside the family.* The set of minimizers over $\mathcal F_D$ is invariant under sign changes of the sample
   eigenvectors. If the minimizer is unique it uses $k$ sample eigenvectors. Uniqueness is not proved.
4. *Minimax.* For any estimator $\delta(\bar M)$ with symmetric values, $\bar\delta(M):=\int O^\top\delta(OMO^\top)O\,\mathrm dO$
   is equivariant and $\sup_OR(OCO^\top,\bar\delta)\le\sup_OR(OCO^\top,\delta)$ for the risk $R$ of either criterion.

*Proof.* The joint law of $(C,\bar M)$ is invariant under $(OCO^\top,O\bar MO^\top)$, so the posterior of
$\tilde C:=V^\top CV$ given $\bar M$ is invariant under $\tilde C\mapsto E\tilde CE$ for sign matrices $E$. Hence
$\mathbb E[\tilde C\mid\bar M]$ is diagonal with entries $\mathbb E[a_i\mid\bar M]$, and
$\mathbb E[\tilde C_{bc}\tilde C_{da}\mid\bar M]$ vanishes unless the four indices pair up.

Item 1: the posterior expected criterion is $\operatorname{tr}(Y\,\mathbb E[C\mid\bar M])-\log\det Y$, and
Proposition 1 applies with $A=\mathbb E[C\mid\bar M]$, whose eigenvectors are the sample eigenvectors.

Item 2: expanding $\operatorname{tr}(YCYC)$ in the sample eigenbasis and keeping the paired index patterns,

$$\mathbb E[L\mid\bar M]=d-2\sum_iY_{ii}\bar\psi_i+\sum_{i,j}Y_{ii}Y_{jj}\bar\Psi_{ij}
+\sum_{i\ne j}Y_{ij}^2\,\mathbb E\bigl[\tilde C_{ii}\tilde C_{jj}+\tilde C_{ij}^2\mid\bar M\bigr].$$

The last coefficients are positive, so the off-diagonal entries vanish at the minimum, and $\bar\Psi$ is positive
definite as the mean of Hadamard squares of positive definite matrices.

Item 3: the posterior expected loss is invariant under $Y\mapsto VEV^\top YVEV^\top$, which maps $\mathcal F_D$ to
itself, so a unique minimizer is fixed by all $E$ and is diagonal in $V$; Proposition 6 finishes. Item 4: both
criteria are convex in $Y$ and invariant, so Jensen's inequality and Assumption R give
$R(C,\bar\delta)\le\int R(OCO^\top,\delta)\,\mathrm dO$. ∎

Bun, Bouchaud and Potters (arXiv:1610.08104, Sec. 5.4, eqs. (5.28)–(5.29)) state the squared-error version of item
2, "the MMSE estimator of $C$ is diagonal in the same basis as $E$", with the caveat that the assumption "is not
optimal when the components of $E$ reveal some non-trivial structures".

Why item 3 is open: for two sample eigenvectors $i,j$ with equal posterior means, replacing the retained direction
$\hat u_i$ by $(\hat u_i+\hat u_j)/\sqrt2$ changes the display above by a multiple of
$\operatorname{Cov}(\tilde C_{ii},\tilde C_{jj})+2\,\mathbb E\tilde C_{ij}^2-\operatorname{Var}(\tilde C_{ii})$ (posterior
moments), which vanishes for a posterior that is isotropic in the plane and has no fixed sign otherwise. In the
limit of a concentrated posterior Proposition 4 gives the eigenvector solution.

**Selection (cited).** DGJ Theorem 1 with their Lemma 4 ("the optimal shrinker collapses the bulk to 1" for each of
the 26 losses) says that in the spiked model only sample eigenvalues beyond the bulk edge receive a weight different
from the level. For $L$, which is outside the 26, the condition of their Theorem 1 is checked directly: the function
$G(\ell,\eta)=(1-\ell)^2+(1-\eta^{-1})^2$ is minimized at $\eta=1$. So with a flat bulk the retained directions are
the largest sample eigenvalues above $(1+\sqrt\gamma)^2$, and retaining more gains nothing in the limit.
*Hypotheses not met:* flat bulk, fixed number of spikes. DGJ Theorem 2 (the scalar shrinker attains the oracle over
all equivariant rules) is proved by them for Frobenius and Stein losses only and is not used.

**What "priced in" means.** Under Assumption R and no orientation prior, a finite sample changes the eigenvalue map
(weights $a_i$ or the solution of Proposition 5, and the level) and leaves the directions at the sample
eigenvectors. The cost of the directions is then not a tunable loss; it is the gap between the best member on the
sample eigenvectors and the best member on the population eigenvectors, tabulated in Section 5.

## 4. What the class discards, and when leaving it can pay

**Proposition 8 (Gaussian blocks carry nothing beyond $\bar M$; proved).** Let the rows be i.i.d. $N(0,C)$, the
weights uniform and $N$ the number of rows.

1. $\bar M$ is a complete sufficient statistic. Every estimator built from the individual blocks has the same risk as
   a randomized estimator built from $\bar M$.
2. For fixed symmetric $Y$ the unique unbiased estimator of $L(Y)$ that is a function of $\bar M$ is
   $$\tilde L(Y)=d-2\operatorname{tr}(Y\bar M)+\alpha\operatorname{tr}(Y\bar MY\bar M)-\beta\operatorname{tr}(Y\bar M)^2,\qquad
   \alpha=\frac{N^2}{(N+2)(N-1)},\quad\beta=\frac{N}{(N+2)(N-1)},$$
   and it is the conditional expectation given $\bar M$ of the cross-step estimator of the note.
3. Over $\{wI+UWU^\top: w>0\}$ with $W$ free, $\tilde L$ and the plug-in estimate $L(Y;\bar M)$ have the same
   minimizing rays $\{cY\}$, which by Proposition 4 consist of eigenvectors of $\bar M$ with $K\propto\hat\lambda$.

*Proof.* Item 1 is the Wishart exponential family and the Rao–Blackwell argument. Item 2: for a Wishart average,
$\mathbb E\operatorname{tr}(Y\bar MY\bar M)=(1+\tfrac1N)Q+\tfrac1NN_1^2$ and
$\mathbb E\operatorname{tr}(Y\bar M)^2=N_1^2+\tfrac2NQ$ with $N_1=\operatorname{tr}(YC)$, $Q=\operatorname{tr}(YCYC)$;
solving gives $\alpha,\beta$, and Lehmann–Scheffé gives uniqueness and the conditional expectation. Item 3: with
$n_1=\operatorname{tr}(Y\bar M)$ and $q=\operatorname{tr}(Y\bar MY\bar M)$,
$\min_c\tilde L(cY)=d-n_1^2/(\alpha q-\beta n_1^2)$ and $\min_cL(cY;\bar M)=d-n_1^2/q$, both decreasing in $n_1^2/q$. ∎

So for Gaussian blocks the unbiased block-level fit of the directions is the plug-in eigenvector solution plus
noise that is independent of $C$ given $\bar M$. The gain measured on three sides at 100 blocks is therefore not a
contradiction of Section 3; it shows that one hypothesis fails on those sides. The candidates are Gaussian
sufficiency (within-block dependence, heavy tails), a common second moment across steps (drift, non-uniform weights),
and uniqueness in item 3 of Proposition 7. Table 5 measures the first.

**Risk of fitted directions and the crossover (derived in a local quadratic model; not a theorem).** Let $U_0$ be the
sample-eigenvector member, $g$ and $H$ the gradient and Hessian of the criterion in the directions at $U_0$, and
$\hat g_n$ an unbiased gradient from $n$ blocks with covariance $\Sigma_n$. For the step $U_0-\eta H^{-1}\hat g_n$,

$$\mathbb E\,\Delta=-\eta\,\mathsf S+\tfrac12\eta^2(\mathsf S+\mathsf V_n),\qquad \mathsf S:=g^\top H^{-1}g,\quad
\mathsf V_n:=\operatorname{tr}(H^{-1}\Sigma_n).$$

$\mathsf S/2$ is the price of the sample directions in this model. A full step ($\eta=1$) gains
$\tfrac12(\mathsf S-\mathsf V_n)$, positive iff $\mathsf S/\mathsf V_n>1$. The best step $\eta=\mathsf S/(\mathsf S+\mathsf V_n)$
gains $\tfrac12\mathsf S^2/(\mathsf S+\mathsf V_n)$ and requires the ratio to be known. The gradient is a U-statistic
of degree two in the blocks, so $\mathsf V_n=\mathsf A/n+\mathsf B/\binom n2$; with $p=k(d-k)$ direction parameters,
$\mathsf B=p\,\bar v$ for a mean noise-to-curvature ratio $\bar v$ of one pair. In the pair-dominated regime the
crossover is

$$n^\star\approx\sqrt{2\,p\,\bar v/\mathsf S}, \tag{N}$$

growing as $\sqrt{dk}$ and falling as the price $\mathsf S$ grows. The comparison with the measurements is in
Section 5.

## 5. Numbers

*(filled in below from the files of this directory; commands in `run.sh`)*
