# Diagonal plus rank-$k$ d-side metric: derivation from the step-quality objective

The d-side metric of `kl-lowrank-polar-lora` models a gradient second moment by a diagonal plus a rank-$k$ part.
Each rule that sets a block of the model is either derived from the step-quality objective $J$ of (2) or is a
restriction with a stated reason and a stated cost in $J$. A derived rule satisfies a stationarity condition of
$J$, which is necessary for a minimum and not sufficient. Scores appear only as checks of predictions.

## 1. Setting and target

For one side of one adapted layer, step $s$ supplies a block of rows $Z_s\in\mathbb R^{r\times d}$ built from the
factor gradient, with $r$ the LoRA rank and $d$ the width of the side. The optimizer keeps the running average
$\hat\Sigma := \sum_s\alpha_s Z_s^\top Z_s$ with nonnegative weights $\alpha_s$ that sum to one.

Every fixed number of steps, at a *refresh*, it recomputes a rank-$k$ approximation of the whitened running
average from a *sketch*, which is the product of that matrix with a $d\times(k+p)$ probe matrix. The steps between
two refreshes form an *interval*.

The target is the expectation of the running average over the minibatch draws, normalized by
$\tau := \max_j\hat\Sigma_{jj}$, which is treated as a fixed scale, and floored at $\varepsilon = 10^{-8}$,

$$T \;:=\; \frac1\tau\,\mathbb E\Bigl[\sum_s \alpha_s\, Z_s^\top Z_s\Bigr] + \varepsilon I . \tag{1}$$

The expectation in (1) is the time-averaged population second moment. It differs from the population second moment
at the current weights by the lag of the running average. The lag is priced in, since the rows of past steps are
the only samples of the second moment.

The optimizer applies an inverse metric $X$ from the family

$$\mathcal F \;=\; \bigl\{\,D^{-1/2}\,Y\,D^{-1/2} \;:\; Y = w\,P + U K^{-1} U^\top ,\ P := I-UU^\top\bigr\},$$

where $D$ is a positive diagonal, $U\in\mathbb R^{d\times k}$ has orthonormal columns $u_i$, $K$ is a positive
diagonal of $k$ weights, and the positive scalar $w$ is the level of the complement of the basis $U$. We write
$C := D^{-1/2}\,T\,D^{-1/2}$ for the target in the coordinates whitened by $D$.

The *baseline* is the member with unit level, $D=D_0:=\operatorname{diag}(\hat\Sigma)/\tau+\varepsilon$, and $U$,
$K$ from the sketch.

The step-quality objective is

$$J(X) \;:=\; 1-\frac{N}{\sqrt{d\,Q}},\qquad N := \operatorname{tr}(XT),\quad Q := \operatorname{tr}(XTXT) . \tag{2}$$

For a momentum vector $m$ with $\mathbb E[mm^\top]=T$, the traces $N$, $Q$ and $d$ equal $\mathbb E[m^\top Xm]$,
$\mathbb E[m^\top XTXm]$ and $\mathbb E[m^\top T^{-1}m]$. Objective (2) is therefore one minus the cosine, in the
$T$ inner product, between the step $Xm$ and the step $T^{-1}m$, with the inner product and the squared norms
averaged separately over $m$.

By the Cauchy–Schwarz inequality applied to $T^{1/2}XT^{1/2}$, $J$ is nonnegative and below one for positive
definite $X$.

**Floor.** The objective requires no damping of the target. $N$ and $Q$ are polynomials in $T$ and contain no
inverse of $T$, so $J$ is finite and continuous at every $T\succeq0$ with $Q>0$, singular $T$ included. Replacing
$T$ by $T+\eta I$ changes the traces by exactly

$$N \mapsto N+\eta\operatorname{tr}X,\qquad Q\mapsto Q+2\eta\operatorname{tr}(X^2T)+\eta^2\operatorname{tr}(X^2),$$

and both changes vanish with $\eta$. The floor $\varepsilon$ in (1) and in $D_0$ is therefore a numerical guard.
It keeps $D_0$ positive on coordinates whose gradient is zero, so that the whitening divides by a nonzero number,
and it is not a parameter of the model.

## 2. Least-squares form and stationarity

**Proposition 1 (least-squares form).** Let

$$L(X) := \lVert I - T^{1/2}XT^{1/2}\rVert_F^2,\qquad \varphi(J) := d\,\bigl(1-(1-J)^2\bigr).$$

For every positive definite $X$, the minimum of $L(cX)$ over positive $c$ is $\varphi(J(X))$, attained at $c=N/Q$.
Let $\mathcal G$ be a set of positive definite matrices closed under multiplication by positive scalars. If $L$
attains its minimum over $\mathcal G$ at $X^\star$, then $X^\star$ minimizes $J$ over $\mathcal G$.

*Proof.* Expanding the norm gives

$$L(cX)=d-2cN+c^2Q,\qquad \min_{c>0}L(cX)=d-\frac{N^2}{Q}=\varphi(J(X))\quad\text{at } c=\frac NQ .$$

For $X\in\mathcal G$ the matrix $cX$ lies in $\mathcal G$, so
$\varphi(J(X^\star))\le L(X^\star)\le\min_{c}L(cX)=\varphi(J(X))$, and $\varphi$ increases on the range of $J$. ∎

A minimizer of $L$ also satisfies $N=Q$, so the converse of Proposition 1 holds only after rescaling. $\mathcal F$
is closed under positive rescaling because $w$ and $K$ are both free.

**Assumption A0 (interior minimizer).** $L$ attains a minimum over $\mathcal F$ at a point with $w>0$ and $K$, $D$
positive. *Status:* not proved.

**Proposition 2 (stationarity).** If $L$ has a local minimum over $\mathcal F$ at an interior point $X$, then for every
tangent direction $\delta X$ of $\mathcal F$ at $X$,

$$\bigl\langle \delta X,\; T - T X T \bigr\rangle = 0 . \tag{3}$$

*Proof.* By symmetry of $T$ and $X$,

$$
L(X)=d-2\operatorname{tr}(XT)+\operatorname{tr}(XTXT),\qquad
\mathrm dL = -2\,\bigl\langle\delta X,\;T-TXT\bigr\rangle . \qquad∎
$$

Condition (3) is necessary and not sufficient, since $L$ is not convex in $U$.

## 3. The condition for each block

Let $R := C - C\,Y\,C$ be the residual in whitened coordinates, and let $a_j := (YC)_{jj}$ and $b_j := (YCYC)_{jj}$.

**Corollary 3 (five conditions).** Condition (3) is equivalent to the following five conditions.

1. *Level.* The direction $\delta Y = P$ requires $\operatorname{tr}(PR)$ to vanish.
2. *Weights.* The directions $\delta Y = u_iu_i^\top$ require $u_i^\top R\,u_i$ to vanish for each $i$.
3. *Diagonal.* The variation $D\mapsto D\exp(\Delta)$ with $\Delta$ diagonal requires $a_j=b_j$ for each $j$.
4. *Directions, out of the span.* A variation $\delta U=P\,\delta U$ requires $P\,R\,U\,(K^{-1}-wI)$ to vanish.
5. *Directions, inside the span.* A rotation $\delta U=U\Omega$ with $\Omega$ skew requires
   $(U^\top RU)_{ij}\,(K_i^{-1}-K_j^{-1})$ to vanish for $i\ne j$.

The derivatives behind the diagonal and the direction items are

$$
\frac{\partial L}{\partial\Delta_j} = 2\,(a_j-b_j),\qquad
\langle\delta Y,R\rangle=2\operatorname{tr}\bigl(\delta U^\top R\,U(K^{-1}-wI)\bigr). \tag{4}
$$

*Proof.* The level and weight items are (3) in whitened coordinates with the stated $\delta Y$, since
$\mathrm dL=-2\langle\delta Y,R\rangle$. For the diagonal,

$$
\delta X=-\tfrac12(\Delta X+X\Delta),\qquad \mathrm dL=2\operatorname{tr}\bigl(\Delta\,X(T-TXT)\bigr),\qquad
XT=D^{-1/2}\,YC\,D^{1/2},
$$

so $XT$ has the diagonal of $YC$, and likewise $XTXT$ has the diagonal of $YCYC$. For the directions write
$Y=wI+U(K^{-1}-wI)U^\top$, which gives the second identity of (4), and insert the two kinds of $\delta U$. ∎

Expanding the level item with
$\operatorname{tr}(PCYC)=w\operatorname{tr}(PCPC)+\operatorname{tr}(K^{-1}U^\top CPCU)$ gives the level at frozen
weights,

$$
w=\frac{a-e}{b},\qquad a := \operatorname{tr}(PC),\quad b := \operatorname{tr}\bigl((PCP)^2\bigr),\quad
e := \operatorname{tr}\bigl(K^{-1}U^\top C\,P\,C\,U\bigr). \tag{5}
$$

**Corollary 4 (invariant basis).** Suppose the columns of $U$ are eigenvectors of $C$ with eigenvalues
$\lambda_1,\dots,\lambda_k$, and let $\Lambda:=\operatorname{diag}(\lambda_i)$. Let $S_1$ and $S_2$ be the sums of
the remaining $d-k$ eigenvalues and of their squares.

- The two direction items hold for every $K$ and $w$.
- The weights item holds if and only if $K=\Lambda$.
- The level item with $K=\Lambda$ gives $w=S_1/S_2$, and at that point $L=(d-k)-S_1^2/S_2$.

*Proof.* $CU=U\Lambda$ gives

$$
PCU=0,\qquad e=0,\qquad PRU=0,\qquad u_i^\top Ru_j=\Bigl(\lambda_i-\frac{\lambda_i^2}{K_i}\Bigr)\delta_{ij},
\qquad a=S_1,\qquad b=S_2 .
$$

The value of $L$ follows from $\operatorname{tr}(YC)=\operatorname{tr}(YCYC)=k+S_1^2/S_2$. ∎

Corollary 4 leaves two blocks open, which eigenvalues to retain and the diagonal.

**Proposition 5 (choice of eigenvalues).** Let $\lambda_1\ge\dots\ge\lambda_d$ be the eigenvalues of $C$, all
positive, and for a set $I$ of $d-k$ indices and for the consecutive sets $I_j$ let

$$
\nu(I) := \frac{\bigl(\sum_{i\in I}\lambda_i\bigr)^2}{\sum_{i\in I}\lambda_i^2},\qquad
I_j:=\{j+1,\dots,j+d-k\},\quad 0\le j\le k .
$$

By Corollary 4 the invariant basis that retains the eigenvalues outside $I$ has $L=(d-k)-\nu(I)$.

1. Some maximizer of $\nu$ is one of the consecutive sets $I_j$.
2. For $j<k$ let $A_1$, $A_2$ be the sums of $\lambda_i$ and $\lambda_i^2$ over $I_j\cup I_{j+1}$, and let $\mu$
   and $\mu'$ be the largest and smallest eigenvalue of that union. If

$$(A_1^2+A_2)(\mu+\mu')\;\ge\;2A_1\,(A_2+\mu\mu') \qquad\text{for every } 0\le j<k, \tag{S}$$

   then $I_k$ maximizes $\nu$, which is the choice that retains the $k$ largest eigenvalues.

*Proof.* Fix a set with sums $A_1$, $A_2$ and remove one element of value $x$. The remaining set has
$\nu=g(x):=(A_1-x)^2/(A_2-x^2)$, and $g'(x)$ has the sign of $xA_1-A_2$, so $g$ decreases strictly up to
$x=A_2/A_1$ and increases strictly beyond.

For the first item, let $I$ maximize $\nu$ and suppose an index $p\notin I$ lies between two indices $i<p<i'$ of
$I$. Apply $g$ to $I\cup\{p\}$. Since $\lambda_p$ lies between $\lambda_{i'}$ and $\lambda_i$, strict monotonicity
on each side of $A_2/A_1$ gives $g(\lambda_p)\le\max\{g(\lambda_i),g(\lambda_{i'})\}$, with equality only if
$\lambda_p$ equals one of the two eigenvalues.

A strict inequality contradicts the maximality of $I$. Under equality $p$ is exchanged with an index of equal
eigenvalue, which leaves $\nu$ unchanged and closes the gap.

For the second item, apply $g$ to $I_j\cup I_{j+1}$, for which removing $\mu$ leaves $I_{j+1}$ and removing
$\mu'$ leaves $I_j$. The difference $g(\mu)-g(\mu')$ has the sign of
$(\mu-\mu')\bigl[(A_1^2+A_2)(\mu+\mu')-2A_1(A_2+\mu\mu')\bigr]$, so (S) gives
$\nu(I_j)\le\nu(I_{j+1})$ for every $j<k$, and the first item completes the argument. ∎

Condition (S) is a structural assumption on the spectrum. As $\mu'$ tends to zero it reads
$\mu\ge2A_1A_2/(A_1^2+A_2)$, which holds when the largest eigenvalue of the union is at least twice the
self-weighted mean $A_2/A_1$. Condition (S) can fail, and the largest-eigenvalue choice is then not optimal in
general, as for

$$
(\lambda_1,\lambda_2,\lambda_3)=(1,\,1,\,0.01),\quad k=1:\qquad L=0 \text{ retaining } \lambda_3,\qquad
L=0.98 \text{ retaining } \lambda_1 .
$$

**Corollary 6 (diagonal at an invariant basis).** Under the hypotheses of Corollary 4 with $K=\Lambda$, let
$H:=PCP$, $h_j:=H_{jj}$ and $q_j:=(H^2)_{jj}$. Then

$$
a_j=w\,h_j+(UU^\top)_{jj},\qquad b_j=w^2q_j+(UU^\top)_{jj},\qquad
\frac{\partial L}{\partial\Delta_j}=2w\,(h_j-w\,q_j),
$$

and the diagonal item holds if and only if $h_j=w\,q_j$ for every $j$.

*Proof.* $YC=wH+UU^\top$ and $HU=0$, so $(YC)^2=w^2H^2+UU^\top$. ∎

The diagonal item is not implied by the other four, and $D_0$ does not satisfy it in general. Summing
$h_j=w\,q_j$ over $j$ returns the level $w=S_1/S_2$. The diagonal condition depends on the data through the linear
statistic $h$ and the quadratic statistic $q$, each with $d$ entries.

## 4. The level by two coefficients

The optimizer's weights are sketch estimates of eigenvalues of the running average and not the eigenvalues of
$C$. With the weights frozen, the set $\{wP+UK^{-1}U^\top : w>0\}$ is not closed under rescaling, so the level (5),
which minimizes $L$, need not minimize $J$. For an invariant basis and frozen $K\neq\Lambda$ the level (5) is
$S_1/S_2$, whereas the level that minimizes $J$ is

$$w_J=\frac{S_1}{S_2}\cdot\frac{\sum_i(\lambda_i/K_i)^2}{\sum_i\lambda_i/K_i},$$

which follows from maximizing $(wS_1+\sum_i\lambda_i/K_i)/\sqrt{w^2S_2+\sum_i(\lambda_i/K_i)^2}$ over $w$.

The positive definite part of the span of fixed atoms is closed under rescaling, so Proposition 1 applies to it.

**Proposition 7 (level on a span of atoms).** Fix $D$, $U$, $K$ and symmetric atoms $B_1,\dots,B_n$, and let
$Y=\sum_i \xi_iB_i$. Then $L$ is a convex quadratic in $\xi$ whose minimizers solve $\Psi\xi=\psi$ with
$\Psi_{ij}:=\operatorname{tr}(B_iCB_jC)$ and $\psi_i:=\operatorname{tr}(B_iC)$. For the atoms $B_1=P$ and
$B_2=UK^{-1}U^\top$ with $\xi=(w,\kappa)$ the system is

$$
\begin{pmatrix} b & e\\ e & g\end{pmatrix}\begin{pmatrix} w\\ \kappa\end{pmatrix}
=\begin{pmatrix} a\\ f\end{pmatrix},\qquad
f:=\operatorname{tr}\bigl(K^{-1}U^\top CU\bigr),\quad
g:=\operatorname{tr}\bigl(K^{-1}U^\top CU\,K^{-1}U^\top CU\bigr), \tag{6}
$$

with $a$, $b$, $e$ from (5). If a solution has $Y\succ0$, it minimizes $J$ over the positive definite part of the
span. For (6) with $w,\kappa>0$ the metric $P+(\kappa/w)\,UK^{-1}U^\top$ has the same $J$.

*Proof.* $L=d-2\sum_i \xi_i\psi_i+\sum_{ij}\xi_i\xi_j\Psi_{ij}$, and $\Psi$ is the Gram matrix of the matrices
$C^{1/2}B_iC^{1/2}$. Proposition 1 applies to the positive definite part of the span, and $J$ is invariant to the
factor $w$. ∎

For an invariant basis with $K=\Lambda$, (6) returns the level of Corollary 4 and leaves the weights unscaled.
Proposition 7 does not show that the solution is positive.

## 5. Estimation from the gradient stream

The quantities in (6) are linear in $C$ ($a$, $f$) or quadratic in $C$ ($b$, $e$, $g$). They are estimated from
rows that arrive after $D$, $U$ and $K$ are fixed.

**Assumption A1 (independent steps, common second moment).** Write $\tilde Z_s := Z_s(\tau D)^{-1/2}$. The blocks
$\tilde Z_s$ of the steps used are independent of each other and of $D$, $U$ and $K$, and they share one second
moment $M:=\mathbb E[\tilde Z_s^\top\tilde Z_s]$.

*Status of A1:* an approximation along a training trajectory, where the second moment drifts, consecutive steps
share the weights, and $D_0$ is updated by the same rows. *Test:* untested directly. Section 7 compares fits from
these estimators with fits from held-out streams.

Let $\omega_s$ be the weights of the running average over the steps used, renormalized to $\sum_s\omega_s=1$, let
$c_2:=\sum_{s\ne t}\omega_s\omega_t=1-\sum_s\omega_s^2$, let $V_s:=\tilde Z_sU$, and for $s\ne t$ let
$G_{st}:=\tilde Z_sP\tilde Z_t^\top=\tilde Z_s\tilde Z_t^\top-V_sV_t^\top$. The estimators are

$$
\hat a=\sum_s\omega_s\bigl(\lVert\tilde Z_s\rVert_F^2-\lVert V_s\rVert_F^2\bigr),\qquad
\hat f=\sum_s\omega_s\lVert V_sK^{-1/2}\rVert_F^2, \tag{7}
$$

$$
\hat b=\frac1{c_2}\sum_{s\ne t}\omega_s\omega_t\lVert G_{st}\rVert_F^2,\qquad
\hat e=\frac1{c_2}\sum_{s\ne t}\omega_s\omega_t\operatorname{tr}\bigl(K^{-1}V_s^\top G_{st}V_t\bigr),\qquad
\hat g=\frac1{c_2}\sum_{s\ne t}\omega_s\omega_t\lVert V_sK^{-1}V_t^\top\rVert_F^2 . \tag{8}
$$

**Proposition 8 (expectation of the estimators).** Write $b(M)$, $e(M)$, $g(M)$ for the quantities of (5) and (6)
evaluated at $C=M$.

1. Under A1 the estimators (7) and (8) are unbiased for $a$, $f$, $b$, $e$, $g$ at $C=M$. The same holds when the
   sums in (8) run over any fixed set of pairs of distinct steps with weights that sum to one.
2. If the blocks are independent with second moments $M_s$ and $\bar M:=\sum_s\omega_sM_s$, the estimators (7)
   remain unbiased at $C=\bar M$, and

$$\mathbb E\,\hat b-b(\bar M)\;=\;\frac1{c_2}\sum_s\omega_s^2\,\bigl[\,b(\bar M)-b(M_s)\,\bigr], \tag{9}$$

   and likewise for $\hat e$ and $\hat g$. For uniform weights the right-hand side is at most zero. For non-uniform
   weights it takes either sign.

*Proof.* The estimators (7) are linear in $\tilde Z_s^\top\tilde Z_s$. Each of $b$, $e$, $g$ is $\beta(M,M)$ for a
symmetric bilinear form $\beta$, and each summand of (8) has expectation $\beta(M_s,M_t)$ by independence, which
proves item 1.

For item 2, $\sum_{s\ne t}\omega_s\omega_t\beta(M_s,M_t)=\beta(\bar M,\bar M)-\sum_s\omega_s^2\beta(M_s,M_s)$, and
subtracting $c_2\,\beta(\bar M,\bar M)$ gives (9). Each of $b$, $e$, $g$ is a squared Frobenius norm of a linear
image of $M$ and hence convex, so for $\omega_s=1/n$ over $n$ steps Jensen's inequality bounds (9) above by zero.

For the sign, take $d=1$, $k=0$, where $b(M)=M^2$ and

$$
\omega=(0.9,\,0.1),\quad (M_1,M_2)=(1,3):\quad \mathbb E\,\hat b-b(\bar M)=+1.56,\qquad
(M_1,M_2)=(3,1):\quad \mathbb E\,\hat b-b(\bar M)=-4.84 . \qquad∎
$$

Three further qualifications bound what Proposition 8 delivers.

- **Floor.** With $E:=\varepsilon D^{-1}$ and $C=M+E$, the linear quantities gain known terms such as
  $\operatorname{tr}(PE)$. The quadratic quantities gain a known term and a cross term that is linear in $M$, as in
  $b(C)=b(M)+2\operatorname{tr}(PMPE)+\operatorname{tr}(PEPE)$. Each cross term has its own linear estimator.
- **Interval and memory.** The estimators target the average of the second moment over the steps used. That
  average equals the whitened target (1) only if the second moment is constant over the memory of the running
  average.
- **Own-step products.** A product of one step with itself adds that step's sampling noise to a quadratic
  estimator, which is why (8) pairs different steps only.

The same pairing estimates the traces of (2) for any $Y$ that does not depend on the steps used,

$$
\hat N=\sum_s\omega_s\operatorname{tr}\bigl(\tilde Z_sY\tilde Z_s^\top\bigr),\qquad
\hat Q=\frac1{c_2}\sum_{s\ne t}\omega_s\omega_t\bigl\lVert\tilde Z_sY\tilde Z_t^\top\bigr\rVert_F^2,\qquad
\hat J := 1-\frac{\hat N}{\sqrt{d\,\hat Q}} . \tag{10}
$$

Under A1, $\hat N$ and $\hat Q$ are unbiased for $\operatorname{tr}(YM)$ and $\operatorname{tr}(YMYM)$ by
Proposition 8. The ratio $\hat J$, the *forward estimate*, is not unbiased, and neither is the solution of (6) with
estimated entries. Both biases are of second order in the estimation errors and are not bounded here.

### 5.1 The diagonal

By Corollary 6 the exact diagonal step requires the $d$ quadratic statistics $q_j$. The diagonal is therefore
restricted to one direction that the linear statistic determines.

**Restriction D (one direction).** With $\hat C_0 := D_0^{-1/2}\hat\Sigma D_0^{-1/2}/\tau$ and the sketch basis
$U$, let $\hat h_j := (P\hat C_0P)_{jj}$ and let $v_j := \log\hat h_j-\tfrac1d\sum_i\log\hat h_i$. The diagonal is

$$D \;=\; D_0\exp(\theta\,v),\qquad\theta\in\mathbb R . \tag{11}$$

**Assumption A2 (reason for the restriction).** The pairs of steps of one interval do not determine the $d$
statistics $b_j$ accurately enough for a step along the estimated $\log(b_j/a_j)$ to lower $J$. *Test:* Table 5.

The direction $v$ and the step $\theta$ have different standing.

- **Direction.** The fixed-point step $D_j\leftarrow D_j\,b_j/a_j$ is a descent direction of $L$ by (4), since
  $\log(b_j/a_j)$ has the sign of $b_j-a_j$ for positive $a_j$, $b_j$. By Corollary 6 its multiplier on a
  coordinate with vanishing $(UU^\top)_{jj}$ is $w\,q_j/h_j$.
- **Linear replacement.** $q_j=h_j^2+\sum_{i\ne j}H_{ij}^2$. Replacing $q_j$ by its first term, the only part that
  the linear statistic determines, turns the multiplier into $w\,h_j$, which is (11) at $\theta=1$ up to a
  constant factor. The replacement is not an approximation with a bound, so $\theta=1$ is not derived.
- **Step.** $\theta$ is fitted by the forward estimate (10), which is the objective itself up to the bias of the
  ratio. Neither the sign nor the size of $\theta$ is predicted.

Three provisions keep the fitted metric independent of the rows that score it.

1. *Refit inside the objective.* For a trial $\theta$ the rank part $(U,K)$ is recomputed in the coordinates (11)
   from the running average as stored at the refresh, so the trial metric does not depend on later rows.
2. *Separate rows for each fit.* The steps after the refresh are split into three interleaved parts. The
   coefficients of Proposition 7 are fitted on the first part and $\theta$ minimizes $\hat J$ on the second.
3. *Held-out acceptance.* The new $\theta$ is kept only if $\hat J$ on the third part is strictly lower than at
   the current $\theta$. The accepted $\theta$ is carried to the next refresh.

### 5.2 The directions

**Corollary 9 (gradient for the directions).** Write $Y=wI+UWU^\top$ with $W:=K^{-1}-wI$, and let $c=N/Q$ be the
scale of Proposition 1. As functions of an unconstrained $U$,

$$
\frac{\partial L}{\partial U}=-4\,R\,U\,W,\qquad
\frac{\partial\,\varphi(J)}{\partial U}=-4c\,\bigl(C-c\,CYC\bigr)\,U\,W .
$$

Under A1 and for $Y$ independent of the steps used, the two products are estimated without bias by

$$
\widehat{CU}=\sum_s\omega_s\tilde Z_s^\top V_s,\qquad
\widehat{CYCU}=\frac1{c_2}\sum_{s\ne t}\omega_s\omega_t\,\tilde Z_s^\top\bigl(\tilde Z_sY\tilde Z_t^\top\bigr)V_t .
$$

*Proof.* The first gradient is the second identity of (4) with $\mathrm dL=-2\langle\delta Y,R\rangle$. The
second is the first evaluated at $cY$, because the derivative of $\min_cL(cY)$ with respect to $U$ is taken at the
minimizing $c$. Unbiasedness is Proposition 8, since $CYC$ is bilinear in $C$. ∎

**Restriction U (sample directions).** $U$ spans the leading $k$ eigenvectors of the sample matrix, which is
$\hat C_0$ with $D$ in place of $D_0$, computed by the warm-started sketch. By Corollary 4 an invariant subspace of
$C$ satisfies the two direction items. The sample matrix replaces $C$, and its eigenvectors are not those of $C$.

**Assumption A3 (reason for the restriction).** One interval holds 16 to 24 disjoint consecutive pairs of steps.
Those pairs do not determine a step along the gradient for the directions that lowers $J$, nor a refit of the $k$
per-direction weights that lowers $J$.

*Test of A3:* Table 4.

The difference between the sample directions and the joint minimum of $J$ over $\mathcal F$ is priced in as
infeasible at batch size 16. Section 7 gives the size of the difference.

## 6. Resulting algorithm

Each line is either derived, with the result and the assumptions it uses, or a restriction, with its reason.

| block | rule | justification |
|---|---|---|
| target | the time-averaged population second moment (1) | priced in (the lag of the running average, since past rows are the only samples) |
| floor | $\varepsilon=10^{-8}$ relative to $\tau$, in $D_0$ and in (1) | derived (Section 1, the objective requires no damping) |
| directions $U$ | leading eigenvectors of the sample matrix in the coordinates of $D$, by the warm-started sketch | derived for an invariant subspace of $C$ (Cor. 4), then restriction U (A3), with the joint minimum priced in |
| choice among the sketch's $k+p$ eigenpairs | the $k$ largest eigenvalues | derived (Prop. 5) under (S) and for an invariant basis |
| weights $K$ | the eigenvalue estimates of the sketch | derived for an invariant basis (Cor. 4), then restriction (A3, no per-direction refit) |
| level | $(w,\kappa)$ from (6) with the estimators (7) and (8), deployed as $P+(\kappa/w)UK^{-1}U^\top$, and a larger span of atoms only if $\hat J$ on held-out steps is strictly lower | derived (Prop. 7, Prop. 8) under A1 |
| level of a new basis | the coefficients fitted for the previous basis, until the new basis has rows of its own | restriction (no rows exist that are independent of a basis just computed) |
| diagonal direction | $D=D_0\exp(\theta v)$ of (11) | restriction D (A2, one direction in place of $d$ entries) |
| diagonal step $\theta$ | minimizer of the forward estimate (10) with the refit inside and held-out acceptance | derived (Prop. 8) under A1, up to the bias of the ratio |

## 7. Checks

**Scoring.** One training run of Llama-3.2-1B at batch size 16 is split into six streams by step index modulo six,
each with its own running average at the time constant of the original. Metrics are fitted on three or four
streams. With $C'$ and $C''$ the whitened running averages of the two remaining streams, the score is

$$J_\times(Y) \;:=\; 1-\frac{\tfrac12\operatorname{tr}\bigl(Y(C'+C'')\bigr)}{\sqrt{d\,\operatorname{tr}(YC'YC'')}} ,$$

whose traces are unbiased for those of (2) by the argument of Proposition 8, when the two streams are independent
with mean $C$. No fit reads the two scoring streams. All values are $J_\times$ against the target (1) for layer 3,
in the configurations below.

| table | fit streams | step | probe seed | eigenvalue choice of the baseline |
|---|---|---|---|---|
| 1 | three | 250 | 1 | largest |
| 2 | three | 200, a refresh | 0 | both shown |
| 3, 4, 5, 6 | four | 200 | 0 | ranking by $\lambda-1-\log\lambda$ |

**Table 1. Level and diagonal.** The prediction is that each fitted block lowers $J_\times$ or leaves it
unchanged. The level column selects by held-out $\hat J$ among the baseline, the two atoms of (6) and the three
atoms $I$, $UU^\top$, $UK^{-1}U^\top$.

| side (width $d$) | baseline | with the level | with the level and the diagonal step | fitted $\theta$ | joint optimum |
|---|---|---|---|---|---|
| `up_proj.B` (8192) | 0.395 | 0.393 | 0.367 | −1.61 | 0.342 |
| `gate_proj.B` (8192) | 0.144 | 0.142 | 0.139 | −0.72 | 0.123 |
| `down_proj.A` (8192) | 0.481 | 0.481 | 0.473 | −0.95 | 0.441 |
| `q_proj.A` (2048) | 0.303 | 0.290 | 0.262 | +0.92 | 0.226 |
| `q_proj.B` (2048) | 0.348 | 0.337 | 0.298 | +0.95 | 0.234 |
| `v_proj.B` (512) | 0.211 | 0.168 | 0.171 | +0.06 | 0.197 |

The joint optimum is the member of $\mathcal F$ with the lowest unbiased fit objective on four pooled streams,
found by L-BFGS over $D$, $U$, $K$ from several starts, so it reads one stream more than the other columns. Probe
seed 0 agrees within 0.002 on the four sides for which it has the diagonal column. Three readings follow.

- The fitted $\theta$ is negative on the 8192-wide sides and positive on the `q_proj` sides, so the linear
  replacement of Section 5.1 does not predict the step.
- On `v_proj.B` the diagonal step raises the score by 0.003, and the joint optimum scores above both fitted
  columns, which shows that its fit objective over-fits at $k=d/2$.
- The joint optimum is below the algorithm by 0.016 to 0.064 on the other five sides. That difference is the
  price of restrictions D and U.

**Table 2. Choice of eigenvalues and inheritance of the level.** The selection result predicts that the
largest-eigenvalue choice scores at most the ranking by $\lambda-1-\log\lambda$. The inheritance is checked by
comparing the coefficients fitted for the previous basis with three-atom coefficients fitted in hindsight on the
scoring streams.

| side | ranking by $\lambda-1-\log\lambda$ | largest eigenvalues | inherited level | level in hindsight |
|---|---|---|---|---|
| `up_proj.B` | 0.400 | 0.399 | 0.398 | 0.398 |
| `gate_proj.B` | 0.150 | 0.150 | 0.148 | 0.148 |
| `down_proj.A` | 0.470 | 0.471 | 0.472 | 0.470 |
| `q_proj.A` | 0.301 | 0.300 | 0.289 | 0.288 |
| `q_proj.B` | 0.350 | 0.348 | 0.337 | 0.336 |
| `v_proj.B` | 0.214 | 0.211 | 0.166 | 0.165 |

- The selection prediction holds on five sides, and `down_proj.A` is 0.001 above.
- The inherited level is within 0.002 of the hindsight level on every side.
- At the refresh of step 128 the largest difference between the two levels is 0.009, on `v_proj.B`.

Among the consecutive windows of the sketch's $k+p$ eigenvalue estimates, the window that maximizes $\nu$ of the
sample complement is the top one on all six sides. That check covers the conclusion of Proposition 5 on the sample
spectrum and does not evaluate (S) on the spectrum of $C$.

**Table 3. Reference points.** The exact column uses the leading eigenvectors and eigenvalues of the pooled
sample matrix at $D_0$ with unit level, so its difference from the baseline isolates the sketch and the ranking.

The pooled alternating scheme takes 30 sweeps per refresh. One sweep is a direction step along the out-of-span
gradient of Corollary 9 with column $i$ divided by $u_i^\top Cu_i$, the level and $k$ weights by their normal
equations, and a diagonal step along $\log(b_j/a_j)$. All statistics are cross products of two pooled pairs of
streams.

| side | baseline | exact top-$k$ at $D_0$, level 1 | joint optimum | pooled alternating scheme | feasible floor | dense inverse |
|---|---|---|---|---|---|---|
| `up_proj.B` | 0.392 | 0.392 | 0.353 | 0.355 | pending | 0.218 |
| `gate_proj.B` | 0.144 | 0.143 | 0.136 | 0.138 | pending | 0.211 |
| `down_proj.A` | 0.466 | 0.456 | 0.445 | 0.446 | pending | 0.222 |
| `q_proj.A` | 0.295 | 0.278 | 0.239 | 0.245 | pending | 0.085 |
| `q_proj.B` | 0.341 | 0.340 | 0.247 | 0.288 | pending | 0.110 |
| `v_proj.B` | 0.191 | 0.214 | 0.194 | 0.218 | pending | 0.247 |

- **Gradient of Corollary 9.** The prediction is that descent along the derived gradients with pooled statistics
  reaches the joint optimum. The scheme ends within 0.006 of it on four sides.
- **Exceptions.** On `q_proj.B` the scheme ends 0.041 above the joint optimum and is still falling over its last
  twenty sweeps. On `v_proj.B` it ends above the baseline.
- **Feasible floor.** The feasible floor is the best member of $\mathcal F$ whose directions are those of the
  sample average. Its column is a placeholder, and no value is available.
- **Dense inverse.** A dense inverse metric fitted on the four pooled streams scores below the joint optimum on
  four sides and above it on `gate_proj.B` and `v_proj.B`. On those four sides a metric outside $\mathcal F$
  scores below the best member of $\mathcal F$ found.

**Table 4. Fits from the pairs of one interval.** The fits check A3. Each fit is solved on half of the pairs and
accepted by $\hat J$ on the other half. The last column is the share of the subspace that the accepted direction
step moves, $1-\lVert U^\top U_{\text{new}}\rVert_F^2/k$.

| side | baseline | weights and level refitted | plus a direction step | share of the subspace moved |
|---|---|---|---|---|
| `up_proj.B` | 0.392 | 0.409 | 0.410 | 0.000 |
| `gate_proj.B` | 0.144 | 0.155 | 0.156 | 0.000 |
| `down_proj.A` | 0.466 | 0.505 | 0.491 | 0.001 |
| `q_proj.A` | 0.295 | 0.322 | 0.319 | 0.000 |
| `q_proj.B` | 0.341 | 0.345 | 0.345 | 0.000 |
| `v_proj.B` | 0.191 | 0.191 | 0.261 | 0.006 |

The held-out line search returns a zero step or a step that moves at most 0.006 of the subspace, and neither
refit column scores below the baseline at the precision shown.

On `up_proj.B` and `q_proj.B` the subspace of the joint optimum has an overlap of 0.62 and 0.82 with the leading
sample subspace at its own diagonal, so reaching it requires a far larger move.

**Table 5. Direction of the diagonal step.** The entries check A2. Each entry is the change of $J_\times$ when one
diagonal step along the stated direction is added to the scheme without it.

| side | estimated $\log(b_j/a_j)$, pooled statistics | estimated $\log(b_j/a_j)$, interval pairs | $\log\hat h_j$, interval pairs |
|---|---|---|---|
| `up_proj.B` | −0.029 | −0.003 | −0.025 |
| `gate_proj.B` | −0.005 | +0.001 | −0.001 |
| `down_proj.A` | −0.009 | −0.002 | −0.001 |
| `q_proj.A` | −0.001 | −0.001 | −0.001 |
| `q_proj.B` | −0.004 | 0.000 | 0.000 |
| `v_proj.B` | +0.003 | +0.003 | +0.007 |

A2 is supported on `up_proj.B`, where the estimated direction loses most of its gain when the pooled statistics
are replaced by interval pairs. On the other sides every entry is within 0.01 of zero, so Table 5 does not test A2
there.

**Table 6. Sign constraint of the joint optimum.** The joint optimum was computed with every weight $K_i^{-1}$ at
most the level $w$. If the gain of the joint subspace is not produced by that constraint, removing the constraint
leaves the score unchanged.

| side | weights at most the level | weights free | top-$k$ at the optimum's diagonal, weights and level refitted |
|---|---|---|---|
| `up_proj.B` | 0.353 | 0.353 | 0.378 |
| `q_proj.B` | 0.247 | 0.247 | 0.270 |

No weight of the constrained optimum lies at the constraint. The last column keeps the optimum's diagonal and
replaces its subspace by the leading eigenvectors of the pooled sample matrix, which raises the score, so part of
the gain of the joint optimum comes from its subspace.

## 8. Open gaps

- **A0.** Existence of an interior minimizer of $L$ over $\mathcal F$ is assumed.
- **A1.** Independence across steps and the common second moment are untested directly. Proposition 8 gives the
  bias (9) under drift and no bound on it, and the bias of the ratio $\hat J$ is not bounded.
- **(S).** Condition (S) is not evaluated on the spectrum of $C$. Table 2 checks its conclusion on the sample
  spectrum only.
- **Sample basis.** The results for an invariant basis of $C$ carry no bound for the sample directions, and the
  feasible floor of Table 3 is pending.
- **Diagonal direction.** No result shows that $v$ is the best single direction, and the sign of $\theta$ is not
  predicted. A2 is tested on one side.
- **Inheritance.** That the level fitted for one basis suits the next is not derived. Table 2 is its only check.
- **Convergence.** $L$ is not convex in $U$, and the pooled alternating scheme of Table 3 does not reach the joint
  optimum on `q_proj.B` and `v_proj.B`.
- **Scope of the checks.** All checks replay the gradient rows of one run at layer 3. None is a training-loss
  comparison.

## Provenance

- Float64 checks at $d=40$ of every proposition and corollary, with both signs of (9) and with the selection
  result by enumeration over all complements at a smaller width: `python scripts/diag/check_dside_metric_note.py`.
- Residuals of Corollary 3 and the estimators of Section 5: `lora_playground/metric_conditions.py`,
  `tests/test_metric_conditions.py`.
- Gradient and pair formulas of Corollary 9: `python scripts/diag/consistent_alt.py --selftest`.
- Table 1: `scripts/diag/dmm_dirs.py`, `results/dmm_dirs/<side>_s1.txt`, columns `polon`, `fam_fwd`, `d1_nm`,
  `family best`.
- Table 2: `scripts/diag/dmm_derived.py`, `results/dmm_derived/<side>_s0.txt`, columns `kl`, `top`, `fam`,
  `hind_shrink`, and the `scan` lines.
- Table 3: `scripts/diag/family_cross_optimum.py`, `results/family_cross_optimum/summary.txt` (columns `polon p4`,
  `top-256 lvl1`, `opt_c`, `dense4`), and `results/consistent_alt/summary.txt`, row
  `D dir(scaled)+wl+diag(grad) x30`.
- Tables 4 and 5: `scripts/diag/consistent_alt.py`, `results/consistent_alt/summary.txt`, rows `R wl`,
  `R dir+wl`, `R dir+wl+diag(grad)`, `R dir+wl+diag(logh)`, `D wl`, `D wl+diag(grad)`.
- Table 6: `scripts/diag/family_free_weights.py`, `results/family_free_weights/<side>.log`.
- Captured rows: `/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16_400`.
