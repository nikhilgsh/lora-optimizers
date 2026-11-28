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
4. The captured rows are not of that kind. By a fourth-moment measure, one block of 256 rows is worth 4 to 131
   independent Gaussian rows per direction, depending on the side (Table 5). The three sides on which the batch fit
   of the directions gains about 0.016 are the three with 10 to 19 effective rows per block, and the two sides with
   84 and 131 show a gain of at most 0.006. In simulation a block-level fit gains nothing on Gaussian blocks and
   gains 0.007 to 0.012 when each block carries a random scale (Table 4). Which structure the layers have is open.
5. In the Gaussian simulation at the nominal shapes the sample directions cost 0.009 to 0.010 in $J$ against the
   unreachable population eigenvectors, proportionally to $d/(n\,r)$, and the plug-in scalars cost at most 0.0014
   more (Tables 1, 3). Both costs grow by an order of magnitude at the measured effective rows.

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

In the one-spike model with level $w=1$ this is $y=1-\ell(\ell-1)c^2/(\ell c^2+s^2)^2$, which is the
DGJ $L^{F,6}$ shrinker (their Table 2, $1+(\ell-1)c^2/(c^2+\ell s^2)^2$) with $\ell$ replaced by $1/\ell$, as the
exchange of covariance and precision requires, and for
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
   weights are $\mathbb E[a_i\mid\bar M]$, and its level variance is the mean of $\mathbb E[a_i\mid\bar M]$ over the
   discarded directions, which form a consecutive window in the order of these posterior means.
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
weights uniform and $N>d$ the number of rows.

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
$\min_c\tilde L(cY)=d-n_1^2/(\alpha q-\beta n_1^2)$ and $\min_cL(cY;\bar M)=d-n_1^2/q$, both decreasing in $n_1^2/q$ (the first denominator is positive because $q\ge n_1^2/d$ and $\alpha/\beta=N>d$). ∎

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

All simulations draw Gaussian rows $z=C^{1/2}x$ with $C$ diagonal, which is without loss by rotation invariance.
The spectrum is not the layer's: its top 256 values are the fitted weights $K$ of the saved F1 member of the named
side at step 250 (units in which the fitted level is 1), and its bulk is $\lambda_j=K_{\min}(j/k)^{-\alpha}$ with
$\alpha$ solved from $S_2/S_1=1$, so no parameter is tuned (`make_spectrum`). Blocks have $r$ rows and
$\gamma:=d/(n\,r)$. Files and commands: `run.sh`.

**Table 1. Price of the directions (simulated; `sim_2048.txt`, `sim_8192.txt`).** "pop" is the member on the
population eigenvectors with optimal scalars, which no estimator reaches. "F\*" is the member on the top-$k$ sample
eigenvectors with oracle weights and level (Proposition 5). The price is their difference in $J$. "ovl" is
$\lVert U_{\text{pop}}^\top\hat U\rVert_F^2/k$. Where two seeds were run they agree to 0.001 in every cell shown.

| spectrum | $d$ | $r$ | $n$ | $\gamma$ | $J$ pop | $J$ F\* | price | ovl |
|---|---|---|---|---|---|---|---|---|
| `q_proj.B` | 2048 | 256 | 25 | 0.32 | 0.162 | 0.197 | 0.034 | 0.91 |
| `q_proj.B` | 2048 | 256 | 50 | 0.16 | 0.162 | 0.180 | 0.018 | 0.94 |
| `q_proj.B` | 2048 | 256 | 100 | 0.08 | 0.162 | 0.171 | 0.009 | 0.97 |
| `q_proj.B` | 2048 | 256 | 200 | 0.04 | 0.162 | 0.167 | 0.005 | 0.98 |
| `q_proj.B` | 2048 | 256 | 400 | 0.02 | 0.162 | 0.165 | 0.002 | 0.99 |
| `q_proj.B` | 2048 | 10 | 100 | 2.05 | 0.162 | 0.321 | 0.159 | 0.71 |
| `q_proj.B` | 2048 | 10 | 400 | 0.51 | 0.162 | 0.215 | 0.052 | 0.87 |
| `q_proj.A` | 2048 | 256 | 100 | 0.08 | 0.127 | 0.137 | 0.010 | 0.95 |
| `q_proj.A` | 2048 | 84 | 100 | 0.24 | 0.127 | 0.155 | 0.028 | 0.89 |
| `up_proj.B` | 8192 | 256 | 100 | 0.32 | 0.147 | 0.157 | 0.010 | 0.90 |
| `up_proj.B` | 8192 | 16 | 100 | 5.12 | 0.147 | 0.249 | 0.103 | 0.47 |

- For $\gamma\le0.32$ the price is proportional to $\gamma$ (0.034, 0.018, 0.009, 0.005, 0.002 as $n$ doubles), about
  $0.11\,\gamma$ on the `q_proj.B` spectrum. Exponential weights with the same $1/\sum_s\omega_s^2$ give the same
  values to 0.001.
- With the nominal 256 independent rows per block and $n=100$, the price is 0.009 to 0.010 on all three spectra.
  That is about half of the measured F1 − F0 on the sides where it is nonzero (0.013 to 0.021), although F0 is a
  fitted subspace and cannot beat the population eigenvectors. So 256 independent Gaussian rows per block, on this
  spectrum model, do not describe those sides.
- With $r$ set to the measured effective rows (Table 5) the price is 0.10 to 0.16 on the two low-$r_{\text{eff}}$
  spectra and 0.03 on `q_proj.A`. It bounds any gain from the directions from above, and the measured gains are a
  tenth to a fifth of it. The simulated $J$ of F\* does not match the measured F1 (0.32 against 0.25 on `q_proj.B`,
  0.16 against 0.23 on `q_proj.A`, 0.25 against 0.36 on `up_proj.B`), so this model orders the sides and does not
  calibrate them.
- The necessary condition of Proposition 4 for the top-$k$ set, $w(\lambda_k+\lambda_d)\ge2$, holds on all three
  spectra (2.66 to 3.39).
- With all $d$ weights free on the sample eigenvectors, $J$ is 0.033 at $r=256$, $n=100$ on the `q_proj.B` spectrum,
  against 0.171 for rank $k$ plus level. On this spectrum the rank restriction costs far more than the directions.

**Table 2. Spiked-model formulas (simulated, flat bulk; `sim_2048.txt`, first block).** $d=2048$, $k=256$, $r=256$,
$n=100$, $\gamma=0.08$, top weights of `q_proj.B`, bulk equal to 1. Predictions are (1.3), (1.6) and (S); $c^2$ is
measured as the share of $\hat u_i$ inside the population top-$k$ span because neighbouring weights are not separated.

| $\ell$ | $\hat\lambda$ | (1.3) | $c^2$ | (1.6) | $a$ | (S) | $K^\star/\ell$ under $L$ |
|---|---|---|---|---|---|---|---|
| 54.83 | 54.62 | 54.91 | 0.999 | 0.998 | 54.76 | 54.75 | 1.088 |
| 14.69 | 14.67 | 14.77 | 0.994 | 0.994 | 14.55 | 14.60 | 1.078 |
| 6.25 | 6.39 | 6.34 | 0.984 | 0.982 | 6.21 | 6.15 | 1.078 |
| 3.72 | 3.81 | 3.83 | 0.965 | 0.961 | 3.67 | 3.61 | 1.069 |
| 2.46 | 2.48 | 2.59 | 0.911 | 0.912 | 2.43 | 2.33 | 1.084 |

The optimal weight under $\mathcal K$ is $a<\ell<\hat\lambda$, within 4% of (S). Under $L$ the oracle weight is
$K^\star\approx\ell/(1-\gamma)=1.087\,\ell$, above the sample eigenvalue. The two criteria correct the sample
eigenvalue in opposite directions. With the power-law bulk the same qualitative picture holds and the flat-bulk
formulas are off by up to 20% at the bottom of the retained set (`sim_2048.txt`, detail blocks).

**Table 3. Optimism of the plug-in scalars and the cross-fitted correction (simulated).** All columns use the top-$k$
sample eigenvectors. "plug" has $K=\hat\lambda$ and the sample level; "oracle" has the scalars of Proposition 2
(for $\mathcal K$) or 5 (for $L$); "x-fit" estimates them from 48 fresh blocks: linear statistics for $\mathcal K$,
and for $L$ the two coefficients $(w,\kappa)$ of the note from 24 disjoint pairs. $\mathcal K/d$ is
$(\operatorname{tr}(YC)-\log\det(YC)-d)/d$.

| spectrum, $r$, $n$ | $\gamma$ | median $\hat\lambda_i/a_i$ | level variance plug / oracle / x-fit | $\mathcal K/d$ plug / oracle / x-fit | $J$ plug / oracle / x-fit | $J$, $k{+}1$ scalars from 24 pairs |
|---|---|---|---|---|---|---|
| `q_proj.B`, 256, 100 | 0.08 | 1.015 | 0.650 / 0.668 / 0.668 | 0.1841 / 0.1837 / 0.1837 | 0.1715 / 0.1714 / 0.1714 | 0.1715 |
| `q_proj.B`, 256, 25 | 0.32 | 1.06 | 0.624 / 0.693 / 0.694 | 0.2189 / 0.2136 / 0.2136 | 0.1979 / 0.1966 / 0.1967 | 0.1967 |
| `q_proj.B`, 10, 400 | 0.51 | 1.09 | 0.603 / 0.712 / 0.713 | 0.2488 / 0.2354 / 0.2357 | 0.2176 / 0.2147 / 0.2150 | 0.2576 |
| `q_proj.B`, 10, 100 | 2.05 | 1.38 | 0.450 / 0.842 / 0.843 | 0.5892 / 0.3694 / 0.3696 | 0.3397 / 0.3215 / 0.3236 | 0.3582 |
| `up_proj.B`, 256, 100 | 0.32 | 1.10 | 0.710 / 0.728 / 0.728 | 0.1379 / 0.1374 / 0.1374 | 0.1582 / 0.1568 / 0.1569 | 0.1569 |
| `up_proj.B`, 16, 100 | 5.12 | 3.03 | 0.576 / 0.799 / 0.798 | 0.2840 / 0.2140 / 0.2141 | 0.3011 / 0.2494 / 0.2511 | 0.2655 |

- The signs are those of (B): the plug-in weights are too large and the plug-in level variance too small.
- The bias is small at the nominal shapes ($\gamma\le0.32$: at most 0.005 in $\mathcal K/d$ and 0.0014 in $J$) and
  large when the effective rows are few ($\gamma\ge2$: the plug-in level variance is 53% to 72% of the optimum and
  $\mathcal K/d$ rises by 0.07 to 0.22).
- The cross-fitted scalars recover the oracle to 0.0003 in $\mathcal K/d$ in every row. For $L$ the two fitted
  coefficients come within 0.002 of the oracle with all $k$ weights. Refitting all $k$ weights of $L$ from 24 pairs
  is worse than the plug-in at $\gamma\ge0.5$ on the `q_proj.B` spectrum, as in Table 4 of the note; from all 1128
  pairs it matches the oracle (0.3234 against 0.3215).
- At $\gamma=5.12$ the oracle solution for $L$ is not positive definite (189 of 256 oracle weights are negative and
  $\kappa=-1.2$), whereas the fitted $K$ of the layer are positive. This is a second sign that Gaussian rows at the
  measured $r_{\text{eff}}$ overstate the noise of the layer's eigenvectors.
- The unconstrained window of Proposition 1 on the sample spectrum is the bottom one for $\gamma\le0.32$, starts to
  move at $\gamma\approx0.5$ to $1$, and is the top one for $\gamma\ge2$, where the smallest sample eigenvalues
  collapse. The constraint $K_i\ge1/w$ is what keeps the plug-in selection at top-$k$ there.

**Table 4. Directions fitted from the blocks against sample eigenvectors (simulated, $d=256$, $k=32$;
`fit_256.txt`).** The `q_proj.B` spectrum shrunk eightfold. Start: top-$k$ sample eigenvectors. "cross": L-BFGS on
the unbiased cross-step objective over the member $w(I+HH^\top)^{-1}$, read after 10 and 300 iterations. "plug":
the same on the plug-in objective. "normalized": top-$k$ eigenvectors of the average of blocks each divided by its
trace. Every entry is the true $J$ of the directions with oracle scalars, averaged over seeds, so only the
directions differ.

| blocks | $r$ | $n$ | seeds | start | cross, 10 it. | cross, 300 it. | plug, 300 it. | normalized |
|---|---|---|---|---|---|---|---|---|
| Gaussian | 32 | 25 | 2 | 0.2019 | 0.2023 | 0.2022 | 0.2019 | 0.2022 |
| Gaussian | 32 | 100 | 2 | 0.1772 | 0.1772 | 0.1772 | 0.1772 | 0.1774 |
| Gaussian | 2 | 50 | 2 | 0.3490 | 0.3552 | 0.3560 | 0.3604 | 0.3594 |
| Gaussian | 2 | 100 | 2 | 0.2795 | 0.2834 | 0.2862 | 0.2794 | 0.2932 |
| Gaussian | 2 | 200 | 2 | 0.2314 | 0.2328 | 0.2321 | 0.2314 | 0.2408 |
| Gaussian | 2 | 400 | 2 | 0.2044 | 0.2045 | 0.2044 | 0.2044 | 0.2097 |
| Gaussian × block scale | 2 | 50 | 4 | 0.3826 | 0.3760 | 0.3753 | 0.3930 | 0.3613 |
| Gaussian × block scale | 2 | 100 | 4 | 0.3213 | 0.3094 | 0.3231 | 0.3219 | 0.2962 |
| Gaussian × block scale | 2 | 200 | 4 | 0.2562 | 0.2455 | 0.2539 | 0.2562 | 0.2386 |
| Gaussian × block scale | 2 | 400 | 4 | 0.2215 | 0.2142 | 0.2143 | 0.2215 | 0.2089 |

The block scale is one log-normal factor per block with log-standard deviation 0.75 and mean 1, so $\mathbb EM_s=C$
and Assumption R hold, and $\bar M$ is no longer sufficient.

- *Gaussian blocks.* The cross-step fit does not lower $J$ in any of the 16 runs (mean change 0.000 to +0.006), at
  2 or at 32 rows per block, as Proposition 8 predicts. The plug-in fit stays at the sample eigenvectors except at
  $n=50$ with $r=2$, where $N<d$, the sample average is singular and the optimizer drifts.
- *Blocks with a common random scale.* The cross-step fit lowers $J$ after 10 iterations in all 16 runs, by 0.003 to
  0.019 and by 0.007 to 0.012 on average, and loses most of the gain by 300 iterations for $n\le200$. So leaving the
  class pays here, by about the size measured on the layers, and needs early stopping.
- *Normalized blocks.* Eigenvectors of the trace-normalized average lower $J$ by 0.013 to 0.025 on average under the
  block scale, about twice the cross-step fit, with no fit. Under Gaussian blocks with 2 rows they raise it by up to
  0.014. This is a simulation of one noise model and not a result about the layers.

**Table 5. Effective rows per block (measured; `block_noise.txt`, `scripts/diag/eigvec_block_noise.py`).** For a
direction $u_i$ of the algorithm's member of step 128 and the 271 blocks of later steps,
$x_{s,i}=\lVert\tilde Z_su_i\rVert^2$ is one block's estimate of $u_i^\top Cu_i$. For $r$ independent Gaussian rows
$\operatorname{Var}(x_{s,i})/\mathbb E[x_{s,i}]^2=2/r$, and $r_{\text{eff},i}:=2\,\mathbb E^2/\operatorname{Var}$ with the
variance taken from differences of consecutive steps. The second column first divides each block by its trace. The
last two columns are copied from `results/family_floor/summary.txt` (step 250) and the in-memory table of
`results/online_family/summary.txt` (gain = $J_\times$ of the top-256 start minus $J_\times$ after 30 scaled sweeps).

| side ($d$) | median $r_{\text{eff}}$, raw | median $r_{\text{eff}}$, trace-normalized (10%–90%) | variation coefficient of the block trace | $d/(100\,r_{\text{eff}})$ | F1 − F0 | batch-fit gain at 25 / 50 / 100 blocks |
|---|---|---|---|---|---|---|
| `q_proj.B` (2048) | 4.1 | 9.7 (7.2–12.7) | 0.89 | 2.1 | +0.020 | −0.008 / +0.008 / +0.016 |
| `up_proj.B` (8192) | 12.7 | 16.0 (10.3–22.3) | 0.34 | 5.1 | +0.017 | −0.004 / +0.008 / +0.017 |
| `gate_proj.B` (8192) | 12.9 | 18.6 (10.2–27.3) | 0.43 | 4.4 | +0.013 | −0.009 / +0.005 / +0.016 |
| `q_proj.A` (2048) | 18.5 | 84.3 (54.9–104.1) | 0.38 | 0.24 | −0.001 | −0.031 / −0.014 / +0.006 |
| `down_proj.A` (8192) | 73.4 | 130.6 (104.6–155.5) | 0.26 | 0.63 | −0.001 | −0.015 / −0.004 / +0.004 |
| `v_proj.B` (512) | 3.1 | 3.7 (2.6–4.5) | 0.23 | 1.4 | −0.032 | −0.035 / −0.021 / −0.018 |

- No side has blocks that behave as 256 independent Gaussian rows. For such rows the variation coefficient of the
  block trace would be 0.001 to 0.006.
- The three sides with $d/(100\,r_{\text{eff}})\ge2$ are the three with a positive F1 − F0 and with a batch-fit gain of
  0.016 to 0.017 at 100 blocks. The two sides below 1 have F1 − F0 of zero and a gain of at most 0.006. `v_proj.B`
  has $k=d/2$, where the note already records that the fit objective over-fits, and does not follow the ordering.
- This is an ordering of six sides, not a law. The statistic is a marginal fourth moment along 256 fixed directions
  and includes any change of the second moment between consecutive steps. It does not separate few effective rows
  from heterogeneity across blocks, and Table 4 shows that the two have different consequences: Gaussian blocks with
  few rows give no gain from a block-level fit, heterogeneous blocks do.

**Crossover against the measurements.** Three comparisons with (N), none of them a validation.

1. *Measured crossover.* The batch fit changes sign between 25 and 50 blocks on `up_proj.B`, `gate_proj.B` and
   `q_proj.B`, between 50 and 100 on `q_proj.A` and `down_proj.A`, and not below 100 on `v_proj.B`.
2. *Raw signal-to-noise table.* The summary's $n^\star$ from the raw gradient norm is 192, 212, 585 on the first three
   sides and 99, 18 on the next two. It is too large by a factor of 4 to 23 on the first group and orders the two
   groups the wrong way round. The raw norm is not the $H^{-1}$-weighted ratio $\mathsf S/\mathsf V_n$ of the model;
   that ratio was not measured, and the sweeps are preconditioned and stopped at 30, which is not a full step.
3. *Shape.* With $\mathsf V_n\propto1/n^2$, as the summary's variance column shows between 11 and 43 updates, the
   full-step gain is $G_\infty(1-(n^\star/n)^2)$. Fitting the two parameters to the gains at 50 and 100 blocks on
   `up_proj.B` gives $G_\infty=0.020$, $n^\star=39$, and predicts −0.028 at 25 blocks against −0.004 measured. The
   asymptote agrees with F1 − F0 (0.017 to 0.021); the fall-off below the crossover is gentler than the model's,
   as expected of a line-searched, early-stopped fit.

## 6. Statement for the note

**Assumption E (orientation).** After whitening by $D$, nothing is known in advance about the orientation of the
eigenvectors of $C$, and the law of the whitened blocks is closed under rotations (Assumption R).

Under E, and for an estimator that depends on the data through the running average $\bar M$:

- the directions are sample eigenvectors (Proposition 6), and for the linear criterion they are the Bayes choice
  inside the family at every sample size (Proposition 7);
- the sample size enters through the weights and the level, whose optimum is $\hat u_i^\top C\hat u_i$ and its mean
  over the discarded directions, estimated without bias from steps that did not form $U$ (Proposition 2);
- if the blocks are independent Gaussian rows, no estimator built from the individual blocks does better than one
  built from $\bar M$ (Proposition 8).

**Where it fails.**

1. *Flat bulk, or directions below the detection threshold.* A sample eigenvector whose population eigenvalue is
   below $1+\sqrt\gamma$ times the level (flat-bulk model) has no overlap with its population eigenvector, and its
   optimal weight equals the level (Proposition 3). Retaining it gains nothing; with plug-in weights it costs.
2. *Structure aligned with the coordinates.* If the eigenvectors of $C$ are localized on few coordinates after
   whitening, E is false and a coordinate-aware estimator can win. The family uses coordinates only through $D$.
3. *Blocks that are not exchangeable Gaussian rows.* Then $\bar M$ is not sufficient, and a fit that reads the
   individual blocks can win once $\mathsf S/\mathsf V_n>1$ in the model of Section 4. Table 5 shows that the layers'
   blocks are of this kind.
4. *Few effective rows.* The rule stays optimal in its class and its price grows, as $0.11\,\gamma$ for small
   $\gamma$ on the simulated spectrum (Table 1), with $\gamma$ computed from effective rows.

**How the algorithm can tell, without a constant.**

- *Scalars.* Compare the forward estimate on held-out steps at the plug-in scalars and at the cross-fitted ones,
  and keep the lower; the difference estimates (X). This is the acceptance rule the note already uses for the level.
- *Number of directions.* A retained direction whose cross-fitted weight is within its standard error of the
  cross-fitted level is below threshold. The standard error is that of $\hat a_i$ across the held-out blocks, which
  also absorbs the non-Gaussian block noise.
- *Directions.* The block-level fit pays when the held-out decrease of the forward estimate exceeds its own
  standard error across held-out pairs, which estimates $\mathsf S/\mathsf V_n>1$ directly. The batch table of
  `results/online_family/summary.txt` applies this rule; it moves at most 1.2% of the subspace up to step 250.
- *Regime.* $r_{\text{eff}}$ of Table 5 is computed from the same linear statistics as the cross-fitted weights. A value
  far below $r$ says that $\gamma$ must be computed with $r_{\text{eff}}$ and that failure 3 is in play.
- *Orientation.* E predicts leverage scores $(UU^\top)_{jj}$ spread as for a random subspace (mean $k/d$). A
  concentrated profile is evidence against E. Not computed here.

## 7. Open

- **$L$ inside the family.** Item 3 of Proposition 7 needs uniqueness. No proof and no counterexample.
- **Which non-Gaussian structure the layers have.** Table 5 measures a fourth moment. Whether the gain of the batch
  fit comes from heterogeneity across blocks (as in Table 4), from drift, or from within-block dependence is not
  separated. The top-$k$ eigenvectors of a trace-normalized average, scored by $J_\times$ on the captured rows, would
  test the first; it was not run.
- **Calibration.** The simulated $J$ does not reproduce the measured F1 at the measured $r_{\text{eff}}$, and the bulk
  of the spectrum is a model. The prices of Table 1 at $r=r_{\text{eff}}$ come from a model that orders the sides and
  are not predictions for them.
- **The ratio $\mathsf S/\mathsf V_n$** in the metric of the Hessian was not measured; the comparison with the raw
  table fails.
- **General bulk.** Proposition 3 is for a flat bulk. The Ledoit–Péché function for a general bulk is quoted and
  not checked against the simulation.
- **$D$.** Everything is at fixed $D$. The joint problem over $D$ and $U$ has only the diagonal symmetry, and no
  optimality of the sample eigenvectors is claimed for it.
- **Non-uniform weights and drift.** Proposition 8 is for uniform weights and a common $C$.
- **Seeds and sizes.** Table 4 is one small shape with 2 to 4 seeds. The $d=8192$ rows of Tables 1 and 3 are one
  seed each.

## Sources

Read in the cited sections: Tipping and Bishop 1999 (Sec. 3, App. A); Donoho, Gavish and Johnstone,
arXiv:1311.0851 (Sec. 1–6, 8); Ledoit and Wolf, arXiv:1207.5322 (Sec. 3); Ledoit and Wolf, Bernoulli 24 (2018)
3791–3832 (Def. 2.1, Sec. 3.3.2, Lemma 7.1); Ledoit and Wolf, JMVA 186 (2021) 104796 (Sec. 2, Tables 1–3); Bun,
Bouchaud and Potters, arXiv:1610.08104 (Sec. 5.4, 6.1); Bartz, arXiv:1611.00798 (Sec. 3–4). Search-result summary of
the abstract only: Lam, Ann. Statist. 44 (2016) 928–953. Not read, named for attribution only: Abadir, Distaso and
Žikeš 2014; Perlman 2007; Stein 1975, 1986; Ledoit and Péché 2011. Fetched and not used: Benaych-Georges and
Nadakuditi, arXiv:0910.2120. The DGJ supplement, which holds the proofs of their Table 2 and Lemma 4, was not read;
the two entries of Table 2 used here (entropy loss and $L^{F,6}$) were re-derived (Propositions 2 and 5).

## Provenance

- `python scripts/diag/eigvec_justification.py check` → `check.txt`: Proposition 1 (window formula against L-BFGS
  over the family, three spectra, differences below $4\cdot10^{-7}$, and the best window is not the bottom one in
  any of the three), Proposition 4 (the Eckart–Young value is attained in two of three trials and is 0.014 below
  the best of 20 starts in the third; never exceeded), (W), and items 2–3 of Proposition 8.
- `bash results/eigvec_justification/run.sh` regenerates every table file. Seeds are fixed in the script.
