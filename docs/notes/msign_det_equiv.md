# Deterministic equivalent of the polar step of signal plus separable noise

The mean polar step of a signal plus separable Gaussian noise has a deterministic equivalent, derived here and checked
by Monte Carlo.

- At first order in the signal it multiplies the signal entrywise in the joint eigenbasis of the two noise covariances
  (Corollary 5). The multiplier is an integral over $s$ of a damped row factor times a damped column factor, whose
  dampings $a(s)$, $b(s)$ solve two coupled scalar equations (4).
- It reduces to the linear prediction $(\tau C_r)^{-1/2}M$ of Proposition 2 of `polar_step_flow.md` as
  $d_{\rm eff}/r\to\infty$, with a first correction of relative size $r/d_{\rm eff}$ (Corollary 6).
- Without linearizing in the signal, the same derivation gives the split of the unit step into signal and noise
  (Proposition 3, Section 6).
- The Monte Carlo of Section 7 matches it within the Monte Carlo error on every case tested, up to $r/d_{\rm eff}=1.6$,
  where the linear prediction misses single-direction gains by up to a factor of 2.5.

## 1. Setup and symbols

Work in the $Y$-whitened column coordinates of `polar_step_flow.md` §3. One step of the factor is $F\,Y^{1/2}$ with

$$F:=(XX^\top)^{-1/2}X,\qquad X:=M+N\in\mathbb R^{r\times d},\qquad r\le d .$$

| symbol | shape | meaning |
|---|---|---|
| $M=\bar GY^{1/2}$ | $r\times d$ | signal, deterministic |
| $N=C^{1/2}ZT^{1/2}$ | $r\times d$ | noise, $Z$ with i.i.d. $\mathcal N(0,1)$ entries |
| $C:=C_r$ | $r\times r$ | row covariance of the noise, $C\succ0$, eigenvalues $c_i$ |
| $T:=\nu\Psi$, $\Psi=Y^{1/2}C_dY^{1/2}$ | $d\times d$ | column covariance of the noise including the momentum factor $\nu$, eigenvalues $t_j$ |
| $\tau:=\operatorname{tr}T=\nu\operatorname{tr}\Psi$ | scalar | the noise scale of Proposition 2 |
| $d_{\rm eff}:=(\operatorname{tr}T)^2/\operatorname{tr}(T^2)$ | scalar | effective noise dimension, (A3) of `polar_step_flow.md` |
| $s>0$ | scalar | integration variable of the inverse square root |
| $Q:=(NN^\top+s^2)^{-1}$, $\tilde Q:=(N^\top N+s^2)^{-1}$ | $r\times r$, $d\times d$ | resolvents of the noise alone |
| $Q_X:=(XX^\top+s^2)^{-1}$, $\tilde Q_X:=(X^\top X+s^2)^{-1}$ | $r\times r$, $d\times d$ | resolvents of signal plus noise |

The covariance of the noise is $\mathbb E[N_{ij}N_{kl}]=C_{ik}T_{jl}$, which is (A1) of `polar_step_flow.md` for the
Nesterov input. Since $Z$ is Gaussian, rotating rows by the eigenvectors of $C$ and columns by those of $T$ leaves $Z$
i.i.d. Gaussian, so every formula below may be read with $C=\operatorname{diag}(c_i)$, $T=\operatorname{diag}(t_j)$
and $M$ replaced by its rotated copy $M'$.

## 2. Integral form and first-order expansion

**Lemma 1 (integral form).** If $XX^\top\succ0$,

$$F=\frac2\pi\int_0^\infty Q_XX\,ds=\frac2\pi\int_0^\infty X\tilde Q_X\,ds .$$

*Proof.*

$$\begin{aligned}
P^{-1/2}&=\frac2\pi\int_0^\infty(P+s^2)^{-1}ds\quad(P\succ0)
&&\text{per eigenvalue }\lambda>0:\ \int_0^\infty\frac{ds}{\lambda+s^2}=\frac{\pi}{2\sqrt\lambda}\\
(XX^\top+s^2)^{-1}X&=X(X^\top X+s^2)^{-1}
&&\text{push-through: }X(X^\top X+s^2)=(XX^\top+s^2)X,\ s>0
\end{aligned}$$

Apply the first line with $P=XX^\top$ and multiply by $X$ on the right. The integrand is $O(s^{-2})$ at infinity and
bounded at $s=0$, so the integral converges. ∎

For $r<d$ and Gaussian $N$, $XX^\top\succ0$ almost surely. At $r=d$ the condition still holds almost surely, but the
smallest singular value of $X$ approaches zero and $F$ is discontinuous there, so the expansion below is used only for
$r<d$.

**Lemma 2 (first-order response).** Write $F(M+N)=F_0+F_1[M]+F_2[M,M]+\dots$ with $F_k$ homogeneous of degree $k$ in
$M$. Then $\mathbb E F_0=\mathbb E F_2=0$ and

$$\mathbb E[F]=\frac2\pi\int_0^\infty\mathbb E\bigl[s^2QM\tilde Q-QNM^\top N\tilde Q\bigr]ds+O(\|M\|^3).\qquad(1)$$

*Proof.* Each line is exact.

$$\begin{aligned}
dQ_X[M]&=-Q(MN^\top+NM^\top)Q
&&d(P^{-1})=-P^{-1}(dP)P^{-1}\\
d(Q_XX)[M]&=QM-QMN^\top QN-QNM^\top QN
&&\text{product rule at }X=N\\
QN&=N\tilde Q
&&\text{push-through}\\
N^\top QN&=N^\top N\tilde Q=I_d-s^2\tilde Q
&&\text{push-through, then }(N^\top N+s^2)\tilde Q=I_d\\
d(Q_XX)[M]&=QM-QM(I_d-s^2\tilde Q)-QNM^\top N\tilde Q=s^2QM\tilde Q-QNM^\top N\tilde Q
&&\text{substitute}
\end{aligned}$$

The law of $N$ is invariant under $N\to-N$, and $F(-X)=-F(X)$ gives $F_k(-N)=(-1)^{k+1}F_k(N)$. So $F_0$ and $F_2$
are odd in $N$ and have zero mean, while $F_1$ is even. ∎

The chain stated in the task is correct as written. Two points sharpen it.

- The even-order terms vanish in expectation, not only the zeroth, so the remainder in (1) is cubic. The antithetic
  estimate $\tfrac12[F(N+\varepsilon M)-F(N-\varepsilon M)]$ isolates $F_1$ up to $O(\varepsilon^3)$.
- At $r=d$ the expectation of $F$ picks up a contribution from the singular set that no Taylor expansion sees
  ($r=d=1$: $\mathbb E\operatorname{sign}(m+n)=2\phi(0)m$ while the derivative of $\operatorname{sign}$ is zero almost
  everywhere).

The identity in (1) is also checked on single draws against a finite difference of $F$, to relative error $10^{-9}$
(`check_terms.py`, Provenance). In the thin SVD $N=U\operatorname{diag}(\sigma)V^\top$ it reads

$$F_1[M]=U\bigl[K\circ(M'-M'^\top)\bigr]V^\top+U\operatorname{diag}(\sigma)^{-1}U^\top M(I_d-VV^\top),\qquad M':=U^\top MV,\quad K_{ij}:=\frac1{\sigma_i+\sigma_j},$$

with the $M'^\top$ part coming from the second term of (1) and the rest from the first.

## 3. The deterministic equivalent

The derivation needs one tool, Gaussian integration by parts (Stein's lemma) for the Kronecker covariance:

$$\mathbb E\bigl[N_{ij}\,f(N)\bigr]=\sum_{k,l}C_{ik}T_{jl}\,\mathbb E\Bigl[\frac{\partial f}{\partial N_{kl}}\Bigr],\qquad
\frac{\partial Q_X}{\partial N_{kl}}=-Q_X\bigl(e_ke_l^\top X^\top+Xe_le_k^\top\bigr)Q_X .\qquad(2)$$

Every Stein term below is one of three kinds. A term with a normalized trace such as $\operatorname{tr}(CQ_X)$ is of
order one and is kept. A term with no trace is smaller by a factor of order $1/d$ in operator norm and is dropped. A
term whose trace is linear in $N$, for example $\operatorname{tr}(CQ_XMN^\top Q_X)$, has zero mean at $M=0$ and
contributes only through a covariance, and is dropped. Replacing $\mathbb E[\operatorname{tr}(TQ)Q]$ by
$\operatorname{tr}(T\,\mathbb EQ)\,\mathbb EQ$ uses the concentration of normalized traces of resolvents, with variance
of order $1/d^2$ for Gaussian entries (assumption (D3) below).

**Proposition 3 (resolvents and the mean step, information-plus-noise model).** Define the scalars $\delta(s)$,
$\tilde\delta(s)$ and the matrices

$$\bar Q:=\bigl[s^2(I_r+\tilde\delta C)+M(I_d+\delta T)^{-1}M^\top\bigr]^{-1},\qquad
\bar{\tilde Q}:=\bigl[s^2(I_d+\delta T)+M^\top(I_r+\tilde\delta C)^{-1}M\bigr]^{-1},$$

$$\delta=\operatorname{tr}(C\bar Q),\qquad\tilde\delta=\operatorname{tr}(T\bar{\tilde Q}).\qquad(3)$$

Under (D1)–(D4), $\mathbb EQ_X\approx\bar Q$, $\mathbb E\tilde Q_X\approx\bar{\tilde Q}$, and

$$\mathbb E[Q_XX]\approx\bar QM(I_d+\delta T)^{-1},\qquad
\mathbb E[F]\approx\frac2\pi\int_0^\infty\bar Q(s)\,M\,\bigl(I_d+\delta(s)T\bigr)^{-1}ds .$$

Each $\approx$ drops terms of relative order $1/d$, namely the trace-free and covariance Stein terms.

*Derivation.* The first block gives $\mathbb E[Q_XX]$ in terms of $\mathbb EQ_X$, the second gives $\mathbb EQ_X$.

$$\begin{aligned}
\mathbb E[Q_XN]&=-\mathbb E[Q_XCQ_XXT]-\mathbb E[\operatorname{tr}(CQ_X)\,Q_XXT]
&&\text{(2) on }\textstyle\sum_cQ_{ac}N_{cb}\\
&\approx-\delta\,\mathbb E[Q_XX]\,T
&&\text{drop the trace-free term, (D3)}\\
\mathbb E[Q_XX]&=\mathbb E[Q_X]M+\mathbb E[Q_XN]\approx\mathbb E[Q_X]M(I_d+\delta T)^{-1}
&&X=M+N,\ \text{solve}\\[4pt]
\mathbb E[NX^\top Q_X]&=\operatorname{tr}T\,C\,\mathbb EQ_X-\mathbb E[\operatorname{tr}(TX^\top Q_XX)\,CQ_X]-\mathbb E[C\,Q_XXTX^\top Q_X]
&&\text{(2) on }\textstyle\sum_jN_{aj}(X^\top Q_X)_{jb}\\
X^\top Q_XX&=I_d-s^2\tilde Q_X
&&\text{push-through}\\
\mathbb E[NX^\top Q_X]&\approx s^2\tilde\delta\,C\,\mathbb EQ_X
&&\text{drop the trace-free term, (D3)}\\
\mathbb E[MX^\top Q_X]&=M\,\mathbb E[Q_XX]^\top\approx M(I_d+\delta T)^{-1}M^\top\,\mathbb EQ_X
&&\text{first block, transposed}\\
I_r&=s^2\mathbb EQ_X+\mathbb E[MX^\top Q_X]+\mathbb E[NX^\top Q_X]
&&(XX^\top+s^2)Q_X=I_r\\
\mathbb EQ_X&\approx\bigl[s^2(I_r+\tilde\delta C)+M(I_d+\delta T)^{-1}M^\top\bigr]^{-1}=\bar Q
&&\text{solve}
\end{aligned}$$

The same steps with the roles of rows and columns exchanged give $\bar{\tilde Q}$. Lemma 1 turns $\mathbb E[Q_XX]$
into $\mathbb E[F]$. ∎

The system (3) is Theorem 2.4 of Hachem, Loubaton and Najim (2007) at $z=-s^2$, specialized to the separable variance
profile $\sigma_{ij}^2=c_it_j$.

- Their diagonal functions become $\psi_i=1/(s^2(1+c_i\tilde\delta))$ and $\tilde\psi_j=1/(s^2(1+t_j\delta))$, and
  their matrix $T(z)$ is $\bar Q$.
- Their theorem gives existence and uniqueness of the solution, and their Theorem 2.5 the convergence of the normalized
  traces of $Q_X$ and $\tilde Q_X$.
- The bilinear statement $\mathbb E[Q_XX]\approx\bar QM(I_d+\delta T)^{-1}$ is derived above and is not part of their
  theorems.

**First order in $M$.** Two consequences of the Stein calculus fix what (1) contributes at first order.

**Lemma 4 (the two terms of (1)).** With $\bar Q_0:=s^{-2}(I_r+\tilde\delta C)^{-1}$ and
$\bar{\tilde Q}_0:=s^{-2}(I_d+\delta T)^{-1}$, the solution of (3) at $M=0$,

$$\mathbb E\bigl[s^2QM\tilde Q\bigr]\approx s^2\bar Q_0M\bar{\tilde Q}_0,\qquad
\mathbb E\bigl[QNM^\top N\tilde Q\bigr]=O(1/d)\cdot s^2\bar Q_0M\bar{\tilde Q}_0 .$$

*Derivation of the first term.*

$$\begin{aligned}
s^2QM\tilde Q&=QM-QMN^\top QN
&&s^2\tilde Q=I_d-N^\top QN\\
\mathbb E[QMN^\top QN]&\approx\delta\,\mathbb E[Q]MT-\delta\,\mathbb E[QMN^\top QN]\,T
&&\text{(2) on the last }N\text{, keep the two trace terms}\\
\mathbb E[QMN^\top QN]&\approx\delta\,\bar Q_0MT(I_d+\delta T)^{-1}
&&\text{solve}\\
\mathbb E[s^2QM\tilde Q]&\approx\bar Q_0M\bigl[I_d-\delta T(I_d+\delta T)^{-1}\bigr]=\bar Q_0M(I_d+\delta T)^{-1}=s^2\bar Q_0M\bar{\tilde Q}_0
&&\text{substitute}
\end{aligned}$$

*Derivation of the second term.* Let $\mathcal K(B):=\mathbb E[QNBN\tilde Q]$ for $B\in\mathbb R^{d\times r}$, so the
second term of (1) is $\mathcal K(M^\top)$. Stein's lemma (2) on the first $N$ gives five terms. The one with a trace
is $-\delta\,\mathcal K(TB)$, two trace-free terms combine through $N\tilde QN^\top=I_r-s^2Q$, a fourth is a
covariance, and the fifth is trace-free:

$$\begin{aligned}
\mathcal K\bigl((I_d+\delta T)B\bigr)&\approx s^2\,\mathbb E\bigl[QCQ\,B^\top T\tilde Q\bigr]-\mathbb E\bigl[QCQ\,NTBN\tilde Q\bigr]
&&\text{(2), covariance term dropped}
\end{aligned}$$

At the scale $s^2\sim\tau\bar c$ that dominates the integral, $\|Q\|$ and $\|\tilde Q\|$ are of order
$1/(\tau\bar c)$, so the right side is of order $\|M\|\,\|T\|/\tau^2$ up to factors of $\bar c$, while
$s^2\bar Q_0M\bar{\tilde Q}_0$ is of order $\|M\|/\tau$. Per probe $e_ku_l^\top$ their ratio is
$\approx c_kt_ls^2/\bigl((s^2+ac_k)(s^2+bt_l)\bigr)\le\min(t_l/a,\,s^2/(ab))$, that is
$O(\min(t_l/\tau,1/r))$: of order $1/d$ for typical directions and up to $1/r$ along spiked ones. On the real
sides it is at most 0.72% of the gain (`results/msign_audit/audit_t2.log`). ∎

The second term of (1) therefore drops out of the leading order. The measured ratio
$\|\mathbb E[\text{second term}]\|_F/\|\mathbb E F_1\|_F$ is close to $1/d$, not $1/r$ (Table 1). In particular the
zero gain of the exact Jacobian on the symmetric directions inside the row space (Remark 3 of `polar_step_flow.md`)
does not reach the mean step at leading order, since those directions are random and the $M'^\top$ term of the SVD form
averages to its diagonal part.

**Corollary 5 (first-order deterministic equivalent).** Put $a(s):=s^2\tilde\delta(s)$ and $b(s):=s^2\delta(s)$. At
$M=0$ the system (3) becomes two scalar equations,

$$a=s^2\operatorname{tr}\bigl[T(s^2+bT)^{-1}\bigr]=\sum_j\frac{s^2t_j}{s^2+bt_j},\qquad
b=s^2\operatorname{tr}\bigl[C(s^2+aC)^{-1}\bigr]=\sum_i\frac{s^2c_i}{s^2+ac_i},\qquad(4)$$

and to first order in $M$

$$\mathbb E[F]\approx\frac2\pi\int_0^\infty\Phi_r(s)\,M\,\Phi_d(s)\,ds,\qquad
\Phi_r(s):=s\,(s^2+a(s)C)^{-1},\qquad\Phi_d(s):=s\,(s^2+b(s)T)^{-1}.\qquad(5)$$

In the eigenbases of $C$ and $T$ the response is an entrywise product,

$$\mathbb E[F]'_{ij}\approx W_{ij}M'_{ij},\qquad
W_{ij}:=\frac2\pi\int_0^\infty\frac{s^2\,ds}{\bigl(s^2+a(s)c_i\bigr)\bigl(s^2+b(s)t_j\bigr)} .\qquad(6)$$

*Proof.* Set $M=0$ in (3), multiply the two trace equations by $s^2$, and insert Lemma 4 into (1). ∎

The response map is a sum of Kronecker products $\Phi_r\otimes\Phi_d$ over $s$, not a single one, because $a$ and $b$
vary with $s$. Every term is diagonal in the joint eigenbasis of $C$ and $T$, so the sum is too.

For each $s$, (4) has a unique positive solution (Hachem, Loubaton and Najim 2007, Theorem 2.4), with
$0<a\le\operatorname{tr}T$ and $0<b\le\operatorname{tr}C$. `de.py` solves it as one scalar root in $a$ and
integrates (6) by Gauss–Legendre quadrature in $\theta$, with $s=\sqrt{\tau\bar c}\tan\theta$ and $\bar c$ the
mean of the $c_i$.

## 4. Assumption ledger

| label | assumption | status |
|---|---|---|
| (D1) | $N$ is Gaussian with Kronecker covariance $C\otimes T$, independent of $M$ | assumed, as (A1) and (A8c) of `polar_step_flow.md`, untested for $C_r$ |
| (D2) | $r,d\to\infty$ with $r/d$ fixed in $(0,1)$, Monte Carlo cases at $r/d$ in $[0.1,0.67]$ | assumed, finite-size error measured in Section 7 |
| (D3) | $\|C\|$, $\|T\|/\bar t$, $\|M\|^2/\tau$ bounded, and $c_i$, $t_j$ bounded below relative to their means, so normalized resolvent traces concentrate | assumed, holds for the spectra of Section 7 |
| (D4) | first order in $M$, used by Corollary 5 but not by Proposition 3 | exact up to $O(\|M\|^3)$ by Lemma 2 |
| (D5) | $r<d$ strictly | assumed, at $r=d$ Lemma 2 misses the singular-set contribution |
| (D6) | the dropped Stein terms are $O(1/d)$ relative | derived by power counting, not proved, the second term of (1) measured at about $1/d$ (Table 1) |

- The convergence of normalized traces under (D2)–(D3) is proved by Hachem, Loubaton and Najim (2007, Theorem 2.5)
  under weaker moment conditions than Gaussianity.
- The bilinear forms $\mathbb E[Q_XX]$ and $\mathbb E[QM\tilde Q]$ are derived here by Stein's lemma with power
  counting, the standard route for Gaussian entries, but not a proof with explicit error bounds.
- The separable-model references of Paul and Silverstein and of Couillet and Liao were not read for this note.

## 5. Limits

**Corollary 6 (linear limit and first correction).** With $\tau=\operatorname{tr}T$,

$$W_{ij}=(\tau c_i)^{-1/2}\Bigl[1+\frac{1}{d_{\rm eff}}\sum_k\frac{(2\sqrt{c_i}+\sqrt{c_k})\sqrt{c_k}}{2(\sqrt{c_i}+\sqrt{c_k})^2}-\frac{t_j}{\tau}\sum_k\frac{\sqrt{c_k}}{\sqrt{c_i}+\sqrt{c_k}}+O\bigl((r/d_{\rm eff})^2\bigr)\Bigr].\qquad(7)$$

Each sum has $r$ terms of order one, so the corrections are of relative order $r/d_{\rm eff}$ and $r\,t_j/\tau$. As
$d_{\rm eff}/r\to\infty$ and $r\|T\|/\tau\to0$, $W_{ij}\to(\tau c_i)^{-1/2}$ and $\mathbb E[F]\to(\tau C)^{-1/2}M$,
which is the first-order form of Proposition 2.

*Derivation.* Expand (4) and (6) in $bt_j/s^2$, which is small at the scale $s^2\sim\tau\bar c$ under the stated limit.

$$\begin{aligned}
a&=\tau-\frac{b}{s^2}\operatorname{tr}(T^2)+O\bigl((b\|T\|/s^2)^2\tau\bigr)
&&\text{(4), expand in }bt_j/s^2\\
\frac b{s^2}&=\sum_k\frac{c_k}{s^2+\tau c_k}+O(r/d_{\rm eff})
&&\text{(4) at }a=\tau\\
W_{ij}&=\frac2\pi\int_0^\infty\Bigl[\frac{1}{s^2+\tau c_i}+\frac{c_i\,(b/s^2)\operatorname{tr}T^2}{(s^2+\tau c_i)^2}-\frac{(b/s^2)\,t_j}{s^2+\tau c_i}\Bigr]ds
&&\text{(6), first order}\\
\frac2\pi\int_0^\infty\frac{ds}{(s^2+p)(s^2+q)}&=\frac{1}{\sqrt{pq}(\sqrt p+\sqrt q)}
&&\text{partial fractions}
\end{aligned}$$

The second integral of the third line is $-\partial_p$ of the fourth line at $p=\tau c_i$, $q=\tau c_k$, and summing
over $k$ gives (7). `check_limits.py` confirms that the error of (7) against (6) falls as $(r/d_{\rm eff})^2$ and the
error of the linear prediction as $r/d_{\rm eff}$ (Table 4). ∎

**$C\propto I$.** With $C=cI_r$, $\Phi_r(s)=s/(s^2+a(s)c)$ is a scalar for each $s$, but it does not factor out of the
integral, which leaves a single matrix function of $\Psi$ acting on the columns:

$$\mathbb E[F]\approx M\,\Omega_d,\qquad\Omega_d:=\frac2\pi\int_0^\infty\frac{s^2}{s^2+a(s)c}\,(s^2+b(s)T)^{-1}ds,\qquad
(\Omega_d)_{jj}'\approx(\tau c)^{-1/2}\Bigl[1+\frac{3r}{8d_{\rm eff}}-\frac{r\,t_j}{2\tau}\Bigr].$$

The response is not a scalar multiple of $M$ unless $\Psi\propto I$ as well. Column directions with large noise
variance $t_j$ get a smaller gain than the linear prediction, and directions with small $t_j$ a larger one.

**$\Psi\propto I$.** With $T=tI_d$, $d_{\rm eff}=d$ and $\Phi_d(s)=s/(s^2+b(s)t)$ is a scalar, which leaves a matrix
function of $C$ acting on the rows:

$$\mathbb E[F]\approx\Omega_r\,M,\qquad\Omega_r:=\frac2\pi\int_0^\infty\frac{s^2}{s^2+b(s)t}\,(s^2+a(s)C)^{-1}ds,\qquad
(\Omega_r)_{ii}'\approx(\tau c_i)^{-1/2}\Bigl[1-\frac1{2d}\sum_k\frac{c_k}{(\sqrt{c_i}+\sqrt{c_k})^2}\Bigr].$$

The linear prediction overstates every row gain, most for rows with small noise variance $c_i$.

**Both isotropic.** With $C=cI_r$, $T=tI_d$ and $x:=ac$, $y:=bt$, the equations (4) give $x-y=ct(d-r)$ and

$$x=\tfrac12\Bigl[ct(d-r)-s^2+\sqrt{\bigl(s^2-ct(d-r)\bigr)^2+4s^2ctd}\Bigr],\qquad
\mathbb E[F]\approx M\,\frac2\pi\int_0^\infty\frac{s^2\,ds}{(s^2+x)(s^2+y)}=\frac{M}{\sqrt{\tau c}}\Bigl[1-\frac r{8d}+O\bigl((r/d)^2\bigr)\Bigr].$$

## 6. Signal and noise shares of the unit step

Since $FF^\top=I_r$ exactly, $\mathbb E\|F\|_F^2=r$ splits into the energy of the mean and of the fluctuation,

$$r=\|\mathbb EF\|_F^2+\mathbb E\|F-\mathbb EF\|_F^2,\qquad
\chi:=\frac{\|\mathbb EF\|_F^2}{r}\in[0,1],$$

with $\chi$ the signal share of the unit step and $1-\chi$ its noise share. Proposition 3 gives $\mathbb EF$ without
linearizing in $M$, so its value of $\chi$ holds at any signal strength. In the linear limit $\bar Q\to(s^2+\tau
C+MM^\top)^{-1}$ and $\delta T\to0$, so $\mathbb E F\to(S^2+\tau C)^{-1/2}M$ with $S^2=MM^\top$, and

$$\chi_{\rm lin}=\frac1r\operatorname{tr}\bigl[(S^2+\tau C)^{-1}S^2\bigr]=\frac1r\sum_k\frac{\rho_k}{1+\rho_k}\quad\text{under (A4)},$$

which is the per-row split of `polar_step_flow.md` §3. The row-by-row matrix version is
$\mathbb E[F]\,\mathbb E[F]^\top$, the $r\times r$ signal part of $I_r$. Table 3 compares $\chi$ from Proposition 3,
from Monte Carlo and from the linear limit. Only the mean is predicted, so the second moment of the fluctuation enters
only through the identity $FF^\top=I_r$, and its row and column structure is not derived here.

## 7. Self-check

All cases use geometric spectra $c_i\propto\kappa_C^{-(i-1)/(r-1)}$ and $\psi_j\propto\kappa_\Psi^{-(j-1)/(d-1)}$, with
condition numbers $\kappa_C$, $\kappa_\Psi$, random orthogonal eigenbases and $\nu=0.071$. The Monte Carlo draws
$N$ exactly and computes $F$ by an SVD in float64.

**Table 1 (second term of (1)).** On one draw per row the SVD form of (1) matches the finite difference of $F$ to
relative error $10^{-9}$. The last columns compare the mean of the second term with the mean first-order response over
4000 draws.

| $r$ | $d$ | identity error, one draw | $\|\mathbb E[\text{second term}]\|_F/\|\mathbb E F_1\|_F$ | $1/d$ | $1/r$ |
|---|---|---|---|---|---|
| 32 | 48 | 7e-10 | 0.021 | 0.021 | 0.031 |
| 32 | 96 | 3e-10 | 0.009 | 0.010 | 0.031 |
| 32 | 320 | 2e-10 | 0.003 | 0.003 | 0.031 |
| 8 | 96 | 2e-10 | 0.007 | 0.010 | 0.125 |
| 64 | 96 | 8e-10 | 0.013 | 0.010 | 0.016 |

**Table 2 (first-order response map, Corollary 5).** Columns:

- $r/d_{\rm eff}$, the ratio controlling the linear prediction;
- $M$: `gauss` is an i.i.d. Gaussian matrix, and `topC_botPsi` is the rank-one matrix $u_iv_j^\top$ with $u_i$ the top
  eigenvector of $C$ and $v_j$ the bottom eigenvector of $\Psi$, and similarly for the others;
- $e_{\rm MC}:=\|\mathrm{SE}\|_F/\|\mathbb E[F_1]_{\rm MC}\|_F$, the Monte Carlo error of the estimated response, with
  $\mathrm{SE}$ the entrywise standard error of the mean;
- $e_{\rm DE}:=\|\mathbb E[F_1]_{\rm MC}-\mathbb E[F_1]_{\rm DE}\|_F/\|\mathbb E[F_1]_{\rm MC}\|_F$, the error of (5);
- $e_{\rm lin}$, the same error for $(\tau C)^{-1/2}M$;
- $g:=\langle M,\mathbb E[F_1]\rangle/\|M\|_F^2$, the gain along $M$, for Monte Carlo, (5) and the linear prediction.

$\mathbb E[F_1]_{\rm MC}$ is the mean of $[F(N+\varepsilon M)-F(N-\varepsilon M)]/(2\varepsilon)$ with
$\varepsilon=10^{-5}$. An $e_{\rm DE}$ close to $e_{\rm MC}$ means the deterministic equivalent is exact within the
Monte Carlo error.

| $r$ | $d$ | $\kappa_C$ | $\kappa_\Psi$ | $r/d_{\rm eff}$ | $M$ | draws | $e_{\rm MC}$ | $e_{\rm DE}$ | $e_{\rm lin}$ | $g_{\rm MC}$ | $g_{\rm DE}$ | $g_{\rm lin}$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 48 | 10 | 100 | 1.60 | gauss | 16000 | 0.009 | 0.010 | 0.432 | 2.917 | 2.918 | 2.186 |
| 32 | 48 | 10 | 100 | 1.60 | topC_topPsi | 16000 | 0.012 | 0.016 | 0.545 | 0.745 | 0.754 | 1.152 |
| 32 | 48 | 10 | 100 | 1.60 | botC_botPsi | 16000 | 0.006 | 0.012 | 0.555 | 8.192 | 8.109 | 3.642 |
| 32 | 48 | 10 | 100 | 1.60 | botC_topPsi | 16000 | 0.014 | 0.013 | 1.482 | 1.467 | 1.469 | 3.642 |
| 32 | 48 | 10 | 100 | 1.60 | topC_botPsi | 16000 | 0.010 | 0.015 | 0.442 | 2.065 | 2.042 | 1.152 |
| 32 | 48 | 10 | 10 | 0.95 | gauss | 16000 | 0.008 | 0.008 | 0.220 | 1.637 | 1.640 | 1.659 |
| 32 | 48 | 10 | 10 | 0.95 | topC_topPsi | 16000 | 0.010 | 0.012 | 0.316 | 0.655 | 0.660 | 0.863 |
| 32 | 48 | 10 | 10 | 0.95 | botC_botPsi | 16000 | 0.006 | 0.006 | 0.256 | 3.667 | 3.666 | 2.728 |
| 32 | 48 | 10 | 10 | 0.95 | botC_topPsi | 16000 | 0.011 | 0.010 | 0.789 | 1.525 | 1.526 | 2.728 |
| 32 | 48 | 10 | 10 | 0.95 | topC_botPsi | 16000 | 0.009 | 0.010 | 0.209 | 1.091 | 1.086 | 0.863 |
| 32 | 96 | 1 | 10 | 0.47 | gauss | 16000 | 0.005 | 0.005 | 0.105 | 0.615 | 0.615 | 0.611 |
| 32 | 96 | 1 | 10 | 0.47 | topC_topPsi | 16000 | 0.006 | 0.009 | 0.258 | 0.486 | 0.489 | 0.611 |
| 32 | 96 | 1 | 10 | 0.47 | botC_botPsi | 16000 | 0.004 | 0.004 | 0.131 | 0.703 | 0.702 | 0.611 |
| 32 | 96 | 1 | 10 | 0.47 | botC_topPsi | 16000 | 0.006 | 0.009 | 0.258 | 0.486 | 0.489 | 0.611 |
| 32 | 96 | 1 | 10 | 0.47 | topC_botPsi | 16000 | 0.004 | 0.004 | 0.131 | 0.703 | 0.702 | 0.611 |
| 32 | 96 | 10 | 10 | 0.47 | gauss | 16000 | 0.005 | 0.005 | 0.116 | 1.154 | 1.154 | 1.155 |
| 32 | 96 | 10 | 10 | 0.47 | topC_topPsi | 16000 | 0.007 | 0.010 | 0.171 | 0.522 | 0.526 | 0.611 |
| 32 | 96 | 10 | 10 | 0.47 | botC_botPsi | 16000 | 0.003 | 0.004 | 0.142 | 2.253 | 2.249 | 1.933 |
| 32 | 96 | 10 | 10 | 0.47 | botC_topPsi | 16000 | 0.007 | 0.008 | 0.376 | 1.405 | 1.413 | 1.933 |
| 32 | 96 | 10 | 10 | 0.47 | topC_botPsi | 16000 | 0.005 | 0.005 | 0.108 | 0.685 | 0.684 | 0.611 |
| 32 | 96 | 1 | 1 | 0.33 | gauss | 16000 | 0.005 | 0.005 | 0.047 | 0.366 | 0.366 | 0.383 |
| 32 | 96 | 1 | 1 | 0.33 | topC_topPsi | 16000 | 0.005 | 0.005 | 0.048 | 0.365 | 0.366 | 0.383 |
| 32 | 96 | 1 | 1 | 0.33 | botC_botPsi | 16000 | 0.005 | 0.005 | 0.048 | 0.366 | 0.366 | 0.383 |
| 32 | 96 | 1 | 1 | 0.33 | botC_topPsi | 16000 | 0.005 | 0.005 | 0.048 | 0.366 | 0.366 | 0.383 |
| 32 | 96 | 1 | 1 | 0.33 | topC_botPsi | 16000 | 0.005 | 0.005 | 0.048 | 0.365 | 0.366 | 0.383 |
| 32 | 96 | 10 | 1 | 0.33 | gauss | 16000 | 0.005 | 0.005 | 0.061 | 0.678 | 0.679 | 0.715 |
| 32 | 96 | 10 | 1 | 0.33 | topC_topPsi | 16000 | 0.005 | 0.005 | 0.027 | 0.373 | 0.374 | 0.383 |
| 32 | 96 | 10 | 1 | 0.33 | botC_botPsi | 16000 | 0.004 | 0.004 | 0.079 | 1.123 | 1.123 | 1.211 |
| 32 | 96 | 10 | 1 | 0.33 | botC_topPsi | 16000 | 0.004 | 0.004 | 0.079 | 1.122 | 1.123 | 1.211 |
| 32 | 96 | 10 | 1 | 0.33 | topC_botPsi | 16000 | 0.005 | 0.005 | 0.026 | 0.373 | 0.374 | 0.383 |
| 32 | 320 | 10 | 10 | 0.14 | gauss | 16000 | 0.002 | 0.003 | 0.036 | 0.639 | 0.639 | 0.638 |
| 32 | 320 | 10 | 10 | 0.14 | topC_topPsi | 16000 | 0.004 | 0.004 | 0.053 | 0.319 | 0.319 | 0.335 |
| 32 | 320 | 10 | 10 | 0.14 | botC_botPsi | 16000 | 0.002 | 0.002 | 0.044 | 1.110 | 1.109 | 1.060 |
| 32 | 320 | 10 | 10 | 0.14 | botC_topPsi | 16000 | 0.003 | 0.004 | 0.107 | 0.958 | 0.960 | 1.060 |
| 32 | 320 | 10 | 10 | 0.14 | topC_botPsi | 16000 | 0.002 | 0.002 | 0.033 | 0.347 | 0.346 | 0.335 |
| 256 | 512 | 10 | 10 | 0.70 | gauss | 500 | 0.035 | 0.035 | 0.167 | 0.496 | 0.496 | 0.499 |
| 256 | 512 | 10 | 10 | 0.70 | topC_topPsi | 500 | 0.046 | 0.046 | 0.239 | 0.215 | 0.214 | 0.265 |
| 256 | 512 | 10 | 10 | 0.70 | botC_botPsi | 500 | 0.025 | 0.026 | 0.201 | 1.047 | 1.049 | 0.839 |
| 256 | 512 | 10 | 10 | 0.70 | botC_topPsi | 500 | 0.047 | 0.048 | 0.576 | 0.533 | 0.532 | 0.839 |
| 256 | 512 | 10 | 10 | 0.70 | topC_botPsi | 500 | 0.035 | 0.036 | 0.164 | 0.316 | 0.314 | 0.265 |
| 256 | 2048 | 10 | 10 | 0.18 | gauss | 500 | 0.015 | 0.015 | 0.046 | 0.249 | 0.249 | 0.249 |
| 256 | 2048 | 10 | 10 | 0.18 | topC_topPsi | 500 | 0.022 | 0.022 | 0.068 | 0.125 | 0.125 | 0.133 |
| 256 | 2048 | 10 | 10 | 0.18 | botC_botPsi | 500 | 0.010 | 0.009 | 0.055 | 0.444 | 0.444 | 0.419 |
| 256 | 2048 | 10 | 10 | 0.18 | botC_topPsi | 500 | 0.021 | 0.021 | 0.134 | 0.370 | 0.370 | 0.419 |
| 256 | 2048 | 10 | 10 | 0.18 | topC_botPsi | 500 | 0.014 | 0.014 | 0.042 | 0.138 | 0.138 | 0.133 |

Over all 45 rows, $e_{\rm DE}$ exceeds the Monte Carlo floor by at most $\sqrt{e_{\rm DE}^2-e_{\rm MC}^2}=0.011$,
reached at $r/d_{\rm eff}=1.6$ with $d=48$. That residual is of the order $1/d$ expected from the dropped Stein terms.
With $C\propto I$ and $\Psi\propto I$ both, the response is a scalar multiple of $M$, and the rank-one rows show the
column-only and row-only structure of Section 5.

**Table 3 (signal share, Proposition 3).** $M=\kappa G$ with $G$ a fixed Gaussian matrix scaled to
$\|G\|_F^2=r\tau\bar c$, so $\kappa^2$ is of the order of the row signal-to-noise ratio $\rho_k$. Errors are defined as
in Table 2 but for $\mathbb E[F]$ itself, estimated with the antithetic pair $N,-N$. $\chi$ is computed from the
estimated or predicted mean.

| $r$ | $d$ | $r/d_{\rm eff}$ | $\kappa$ | $e_{\rm MC}$ | $e_{\rm DE}$ | $e_{\rm lin}$ | $\chi_{\rm MC}$ | $\chi_{\rm DE}$ | $\chi_{\rm lin}$ |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 48 | 0.95 | 0.3 | 0.0061 | 0.0064 | 0.1866 | 0.1089 | 0.1091 | 0.1071 |
| 32 | 48 | 0.95 | 1.0 | 0.0030 | 0.0035 | 0.1061 | 0.4891 | 0.4887 | 0.4638 |
| 32 | 48 | 0.95 | 3.0 | 0.0009 | 0.0018 | 0.0593 | 0.8654 | 0.8642 | 0.8171 |
| 32 | 96 | 0.47 | 0.3 | 0.0039 | 0.0044 | 0.1007 | 0.1161 | 0.1161 | 0.1148 |
| 32 | 96 | 0.47 | 1.0 | 0.0020 | 0.0023 | 0.0556 | 0.5245 | 0.5240 | 0.5083 |
| 32 | 96 | 0.47 | 3.0 | 0.0005 | 0.0008 | 0.0197 | 0.8872 | 0.8867 | 0.8698 |
| 32 | 320 | 0.14 | 0.3 | 0.0021 | 0.0022 | 0.0315 | 0.1176 | 0.1175 | 0.1170 |
| 32 | 320 | 0.14 | 1.0 | 0.0011 | 0.0011 | 0.0167 | 0.5440 | 0.5438 | 0.5386 |
| 32 | 320 | 0.14 | 3.0 | 0.0002 | 0.0003 | 0.0046 | 0.8996 | 0.8995 | 0.8955 |

Here $\kappa_C=\kappa_\Psi=10$. The deterministic equivalent tracks $\chi$ to within $0.0012$ in every row, while
$\chi_{\rm lin}$ understates it by up to $0.05$ at $r/d_{\rm eff}=0.95$.

**Table 4 (limits, no Monte Carlo).** Relative Frobenius distance of $W$ from the linear weights $(\tau c_i)^{-1/2}$
and from the corrected weights (7), at $r=32$ and $\kappa_C=\kappa_\Psi=10$.

| $d$ | $r/d_{\rm eff}$ | distance from linear weights | distance from (7) |
|---|---|---|---|
| 48 | 0.95 | 0.216 | 0.076 |
| 96 | 0.47 | 0.114 | 0.019 |
| 320 | 0.14 | 0.035 | 0.0017 |
| 1000 | 0.045 | 0.011 | 0.00018 |
| 3200 | 0.014 | 0.0036 | 0.00002 |

For $C=I_r$, $T=I_d$, the ratio of $W$ to the linear weight is 0.9076 at $d=48$ against $1-r/(8d)=0.9167$, and
0.9873 at $d=320$ against 0.9875.

## 8. Not verified

- The bilinear deterministic equivalents of Proposition 3 and Lemma 4 rest on Stein's lemma with power counting
  (D6), not on a proof with error bounds.
- Uniqueness of the solution of (4) is taken from Hachem, Loubaton and Najim (2007), and `de.py` finds one root in
  $(0,\operatorname{tr}T]$ without checking for others.
- Non-Gaussian or heavy-tailed noise, and noise that is not separable, are not tested.
- The full fluctuation covariance of $F$ (an $rd\times rd$ object) is not derived. Section 9 gives its column marginal
  $\mathbb E[F^\top F]$, and its total energy $r(1-\chi)$ follows from Section 6.

## 9. Second moment of the step

The column second moment of the step is a projection, and its deterministic equivalent is a soft projection onto the
top of the noise spectrum that does not depend on $C_r$ (Proposition 7). The signal changes it only at second order
(Proposition 8).

**Exact identities.** With $\Pi$ the orthogonal projection onto the row space of $X$, each line is exact.

$$\begin{aligned}
F^\top F&=X^\top(XX^\top)^{-1/2}(XX^\top)^{-1/2}X=X^\top(XX^\top)^{-1}X=:\Pi
&&\text{definition of }F,\ XX^\top\succ0\\
FF^\top&=I_r,\qquad\operatorname{tr}\Pi=r
&&\text{same}\\
\Pi&=\lim_{s\to0}\bigl(I_d-s^2\tilde Q_X\bigr)
&&X^\top X\tilde Q_X=I_d-s^2\tilde Q_X\ \text{and}\ X^\top X(X^\top X+s^2)^{-1}\to\Pi\\
\Pi\bigl(C^{1/2}ZT^{1/2}\bigr)&=\Pi\bigl(ZT^{1/2}\bigr)
&&C^{1/2}\ \text{invertible, so the row spaces agree}
\end{aligned}$$

The last line makes $\mathbb E[\Pi]$ at $M=0$ independent of $C$ and of $\nu$. In the eigenbasis of $\Psi$, flipping
the sign of column $j$ of $Z$ preserves its law and flips the sign of $\Pi_{jk}$ for every $k\ne j$, so at $M=0$
$\mathbb E[\Pi]$ is exactly diagonal in that basis. In original coordinates the step is $\Delta=FS^\top$ with $S$ any
square root of $Y=SS^\top$, so its column second moment is $\mathbb E[\Delta^\top\Delta]=S\,\mathbb E[\Pi]\,S^\top$.

**Proposition 7 (pure noise).** Let $r<\operatorname{rank}\Psi$ and let $\kappa>0$ solve

$$\sum_j\frac{\psi_j}{\psi_j+\kappa}=r .\qquad(8)$$

Under (D1)–(D3) and (D7) below, at $M=0$,

$$\mathbb E[\Pi]\approx\Psi(\Psi+\kappa I_d)^{-1},\qquad\operatorname{tr}\bigl[\Psi(\Psi+\kappa I_d)^{-1}\bigr]=r .$$

*Derivation.* The first block takes $s\to0$ in the fixed point, the second justifies swapping that limit with the
deterministic equivalent.

$$\begin{aligned}
s^2\,\mathbb E\tilde Q&\approx s^2\bar{\tilde Q}_0=(I_d+\delta T)^{-1}
&&\text{Proposition 3 at }M=0\\
\delta&=\sum_i\frac{c_i}{s^2+ac_i},\qquad a=\sum_j\frac{t_j}{1+\delta t_j}
&&\text{(3) with }a=s^2\tilde\delta\\
\delta_0\,a_0&=r,\qquad\sum_j\frac{\delta_0t_j}{1+\delta_0t_j}=r
&&s\to0;\ \text{the }c_i\text{ cancel}\\
I_d-(I_d+\delta_0T)^{-1}&=T(T+\kappa_TI_d)^{-1}=\Psi(\Psi+\kappa I_d)^{-1}
&&\kappa_T:=1/\delta_0=\nu\kappa
\end{aligned}$$

The left side of (8) increases from 0 to $\operatorname{rank}\Psi$ as $\kappa$ decreases from $\infty$ to 0, so (8) has
exactly one solution when $r<\operatorname{rank}\Psi$, and $\delta_0$, $a_0$ are finite. For the exchange of limits,

$$\begin{aligned}
\Pi-(I_d-s^2\tilde Q)&=\Pi\,s^2(N^\top N+s^2)^{-1}\,\Pi,\qquad
\bigl\|\Pi\,s^2(N^\top N+s^2)^{-1}\Pi\bigr\|\le\frac{s^2}{\lambda_{\min}(NN^\top)+s^2}
&&\text{eigen-decomposition of }N^\top N\\
\bigl\|(I_d+\delta(s)T)^{-1}-(I_d+\delta_0T)^{-1}\bigr\|&=O(s^2)
&&\delta(s)\ \text{smooth at }s=0
\end{aligned}$$

So for any fixed $s$ well below the hard edge, the error of $\mathbb E[\Pi]$ against $\Psi(\Psi+\kappa)^{-1}$ is the
error of the deterministic equivalent at that $s$ plus $O(s^2/\lambda_{\min})$. This needs (D7): with high probability
$\lambda_{\min}(NN^\top)$ stays at a positive fraction of $\nu\kappa$ as $r,d\to\infty$. ∎

The same surrogate is Theorem 2 of Dereziński, Liang, Liao and Mahoney (2020), written as
$\mathbb E[I-\Pi]\approx(\gamma\Psi+I)^{-1}$ with $\operatorname{tr}=d-r$, for $X=Z\Psi^{1/2}$ with sub-Gaussian
rows. Their non-asymptotic bound $(1\pm C_\rho/\sqrt{\operatorname{tr}\Psi/\|\Psi\|})$ holds only when the stable rank
$\operatorname{tr}\Psi/\|\Psi\|$ exceeds $r$. Four of the five real sides fall below $r$ (Table 6), so those cases rest on
the argument above and on the Monte Carlo.

**Soft projection.** Compare the weights of the two forms on direction $j$, both with trace $r$.

- The polar step gives weight $\psi_j/(\psi_j+\kappa)<1$, so a noise spike is capped at weight one.
- The linear form of Proposition 2 gives $\mathbb E[F_{\rm lin}^\top F_{\rm lin}]=r\Psi/\operatorname{tr}\Psi$,
  whose weight $r\psi_j/\operatorname{tr}\Psi$ grows without bound in $\psi_j$.
- Directions with $\psi_j\ll\kappa$ get polar weight $\psi_j/\kappa$, which exceeds the linear weight because (8)
  gives $r<\operatorname{tr}\Psi/\kappa$.

**Proposition 8 (signal correction).** Since $\Pi(-X)=\Pi(X)$ and the law of $N$ is symmetric, the first-order term
of $\Pi$ in $M$ is odd in $N$ and has zero mean, so

$$\mathbb E[\Pi_X]=\mathbb E[\Pi_N]+O(\|M\|^2).$$

The $s\to0$ limit of Proposition 3 gives the correction at all orders,

$$\begin{aligned}
\mathbb E[\Pi_X]&\approx I_d-\mathcal G^{-1},\qquad\mathcal G:=I_d+\delta T+M^\top(aC)^{-1}M
&&s^2\bar{\tilde Q}=\bigl[(I_d+\delta T)+M^\top(s^2+aC)^{-1}M\bigr]^{-1}\\
\delta&=\operatorname{tr}\bigl(C\,[aC+M(I_d+\delta T)^{-1}M^\top]^{-1}\bigr),\qquad a=\operatorname{tr}\bigl(T\mathcal G^{-1}\bigr)
&&(3)\text{ at }s\to0
\end{aligned}$$

Equivalently $\mathbb E[\Pi_X]\approx T_M(T_M+\kappa_T)^{-1}$ with $T_M:=T+M^\top C^{-1}M/(\delta a)$ and
$\kappa_T=1/\delta$. At $M=0$, $\delta a=r$, so the signal enters as its column Gram whitened by the row noise, divided
by about $r$. Numerically the trace stays $r$ to $10^{-12}$, and the shift scales as $\|M\|^2$ for small $M$ (a factor
of 9 between $\|M\|$ and $3\|M\|$ at small $\|M\|$) and saturates once $\chi$ approaches one-half (Table 5).

**Assumption (D7), hard edge.** $\lambda_{\min}(NN^\top)$ stays at a positive fraction of $\nu\kappa$ with high
probability. Status: assumed, and the Monte Carlo agreement at $r/d$ up to $2/3$ is consistent with it.

### Check of Propositions 7 and 8

**Table 5 (synthetic, $r=32$, 16000 draws).** Spectra as in Section 7 with $\kappa_C=10$. $\kappa_{\rm sig}$ scales
the signal as in Table 3. Columns:

- srank$/r$: stable rank $\operatorname{tr}\Psi/\|\Psi\|$ over $r$;
- $e_{\rm diag}$, $\mathrm{se}_{\rm diag}$: $\|\mathrm{diag}(E_{\rm MC}-E_{\rm DE})\|/\|\mathrm{diag}E_{\rm MC}\|$ and the
  same norm of the Monte Carlo standard error, with $E=\mathbb E[\Pi]$ in the $\Psi$ eigenbasis;
- $e_{\rm full}$, $\mathrm{se}_{\rm full}$: the same for the whole matrix;
- off$_{\rm MC}$, off$_{\rm floor}$, off$_{\rm DE}$: off-diagonal Frobenius mass over $\|E\|_F$ for Monte Carlo, for its
  noise alone, and for the deterministic equivalent;
- $e_{\rm noise}$: the full-matrix error of the pure-noise form $\Psi(\Psi+\kappa)^{-1}$, which ignores the signal.

| $r$ | $d$ | $r/d_{\rm eff}$ | srank$/r$ | $\kappa_{\rm sig}$ | $e_{\rm diag}$ | se$_{\rm diag}$ | max$\lvert z\rvert$ | $e_{\rm full}$ | se$_{\rm full}$ | off$_{\rm MC}$ | off$_{\rm floor}$ | off$_{\rm DE}$ | $e_{\rm noise}$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 48 | 0.95 | 0.59 | 0.0 | 0.0044 | 0.0011 | 7.4 | 0.0067 | 0.0052 | 0.0050 | 0.0051 | 0.0000 | 0.0067 |
| 32 | 48 | 0.95 | 0.59 | 0.3 | 0.0035 | 0.0011 | 7.3 | 0.0063 | 0.0053 | 0.0738 | 0.0052 | 0.0747 | 0.0844 |
| 32 | 48 | 0.95 | 0.59 | 1.0 | 0.0031 | 0.0010 | 5.3 | 0.0062 | 0.0049 | 0.2679 | 0.0048 | 0.2695 | 0.3010 |
| 32 | 48 | 0.95 | 0.59 | 3.0 | 0.0017 | 0.0007 | 5.1 | 0.0043 | 0.0031 | 0.4737 | 0.0030 | 0.4744 | 0.5124 |
| 32 | 96 | 0.47 | 1.18 | 0.0 | 0.0040 | 0.0014 | 6.6 | 0.0104 | 0.0099 | 0.0096 | 0.0098 | 0.0000 | 0.0104 |
| 32 | 96 | 0.47 | 1.18 | 0.3 | 0.0040 | 0.0015 | 6.1 | 0.0108 | 0.0099 | 0.1631 | 0.0098 | 0.1634 | 0.1734 |
| 32 | 96 | 0.47 | 1.18 | 1.0 | 0.0029 | 0.0013 | 5.0 | 0.0082 | 0.0076 | 0.5729 | 0.0075 | 0.5732 | 0.6081 |
| 32 | 96 | 0.47 | 1.18 | 3.0 | 0.0012 | 0.0008 | 4.0 | 0.0035 | 0.0034 | 0.7690 | 0.0034 | 0.7691 | 0.8112 |
| 32 | 320 | 0.14 | 3.91 | 0.0 | 0.0024 | 0.0018 | 3.6 | 0.0203 | 0.0202 | 0.0201 | 0.0201 | 0.0000 | 0.0203 |
| 32 | 320 | 0.14 | 3.91 | 0.3 | 0.0023 | 0.0018 | 3.2 | 0.0193 | 0.0195 | 0.3367 | 0.0194 | 0.3363 | 0.3432 |
| 32 | 320 | 0.14 | 3.91 | 1.0 | 0.0021 | 0.0015 | 3.7 | 0.0101 | 0.0100 | 0.8480 | 0.0100 | 0.8480 | 0.8665 |
| 32 | 320 | 0.14 | 3.91 | 3.0 | 0.0009 | 0.0008 | 3.4 | 0.0036 | 0.0037 | 0.9340 | 0.0036 | 0.9340 | 0.9549 |
| 32 | 48 | 1.60 | 0.33 | 0.0 | 0.0063 | 0.0010 | 11.7 | 0.0077 | 0.0045 | 0.0045 | 0.0044 | 0.0000 | 0.0077 |
| 32 | 48 | 1.60 | 0.33 | 0.3 | 0.0052 | 0.0010 | 11.9 | 0.0071 | 0.0048 | 0.1266 | 0.0047 | 0.1280 | 0.1674 |
| 32 | 48 | 1.60 | 0.33 | 1.0 | 0.0044 | 0.0009 | 9.3 | 0.0068 | 0.0045 | 0.3092 | 0.0044 | 0.3111 | 0.3977 |
| 32 | 48 | 1.60 | 0.33 | 3.0 | 0.0024 | 0.0007 | 8.1 | 0.0047 | 0.0029 | 0.4807 | 0.0029 | 0.4813 | 0.5744 |

At $M=0$ the off-diagonal mass equals its noise floor, as the sign-flip argument requires, and the per-draw identity
$\Pi(C^{1/2}ZT^{1/2})=\Pi(Z\Psi^{1/2})$ holds to $10^{-15}$. The diagonal error is resolved above the Monte Carlo
error at $r=32$. It is a finite-size bias of the deterministic equivalent, which puts slightly too much weight on the
top directions and too little on the bottom ones, and it halves when $r$ and $d$ double together:

| $r$ | $d$ | $\kappa_\Psi$ | $e_{\rm diag}$ | $\mathrm{se}_{\rm diag}$ |
|---|---|---|---|---|
| 32 | 96 | 10 | 0.0044 | 0.0020 |
| 64 | 96 | 10 | 0.0022 | 0.0011 |
| 128 | 192 | 10 | 0.0013 | 0.0008 |

**Table 6 (real sides, pure noise).** The five sides of `results/msign_mc/` at step 250, rule "cand", at the
candidate's own level ("own") and at $\ell=1$ ("l1"), rebuilt with the loaders of `results/msign_mc/mc.py` and
checked against its stored $d_{\rm eff}$. Columns as in Table 5, plus max$|z|$ and rms $z$ of the per-direction
$z=(\text{MC}-\text{DE})/\mathrm{SE}$ and the Monte Carlo trace (exactly $r$).

| side | level | $d$ | $d_{\rm eff}/r$ | srank$/r$ | draws | $e_{\rm diag}$ | se$_{\rm diag}$ | max$\lvert z\rvert$ | rms $z$ | trace |
|---|---|---|---|---|---|---|---|---|---|---|
| L3_q_proj_A | own | 2048 | 2.79 | 0.46 | 1024 | 0.0022 | 0.0021 | 3.4 | 1.03 | 256.00 |
| L3_q_proj_A | l1 | 2048 | 2.85 | 0.46 | 1024 | 0.0022 | 0.0021 | 3.6 | 1.03 | 256.00 |
| L3_q_proj_B | own | 2048 | 2.29 | 0.63 | 1024 | 0.0021 | 0.0021 | 3.4 | 1.04 | 256.00 |
| L3_q_proj_B | l1 | 2048 | 2.28 | 0.63 | 1024 | 0.0021 | 0.0021 | 3.6 | 1.04 | 256.00 |
| L3_down_proj_A | own | 8192 | 6.31 | 0.36 | 512 | 0.0035 | 0.0034 | 4.2 | 1.01 | 256.00 |
| L3_down_proj_A | l1 | 8192 | 6.37 | 0.36 | 512 | 0.0034 | 0.0034 | 4.3 | 1.01 | 256.00 |
| L3_up_proj_B | own | 8192 | 6.69 | 1.30 | 512 | 0.0034 | 0.0033 | 4.2 | 1.01 | 256.00 |
| L3_up_proj_B | l1 | 8192 | 6.76 | 1.31 | 512 | 0.0034 | 0.0033 | 4.5 | 1.01 | 256.00 |
| L3_v_proj_B | own | 512 | 0.66 | 0.22 | 2048 | 0.0013 | 0.0011 | 3.7 | 1.20 | 256.00 |
| L3_v_proj_B | l1 | 512 | 0.67 | 0.23 | 2048 | 0.0013 | 0.0011 | 3.5 | 1.20 | 256.00 |

The deterministic equivalent is within the Monte Carlo error on every side and level, including the four whose stable
rank is below $r$. Only `v_proj_B`, at $d=512$, shows a resolved bias, with rms $z=1.2$.

**Table 7 (real sides, real signal).** Same draws with $X=M+N$ and the real $M=\bar GS$. Columns:

- $\chi_{\rm MC}$: $\|\mathbb E F\|_F^2/r$, which includes the estimation noise of $\bar G$ (the split-share estimate
  of `mc.py` is near 0.04–0.05);
- shift: $\|\mathrm{diag}(E_M-E_0)\|/\|\mathrm{diag}E_0\|$, Monte Carlo and Proposition 8;
- $e_{\rm sig}$, $e_{\rm noise}$: diagonal error of Proposition 8 and of the pure-noise form, with se the Monte Carlo
  error;
- $\operatorname{tr}\Psi\Pi$ shift: the relative change of $\operatorname{tr}(\Psi\,\mathbb E\Pi)$, Monte Carlo and
  Proposition 8;
- rowC shift: the relative change of the row-weighted cost $\mathbb E\operatorname{tr}(\tilde CF\Psi F^\top)$ of
  Section 10, Monte Carlo only.

| side | level | $\chi_{\rm MC}$ | shift MC | shift DE | $e_{\rm sig}$ | $e_{\rm noise}$ | se | $\operatorname{tr}\Psi\Pi$ shift MC | DE | rowC shift MC |
|---|---|---|---|---|---|---|---|---|---|---|
| L3_q_proj_A | own | 0.217 | 0.0189 | 0.0189 | 0.0020 | 0.0193 | 0.0021 | -0.0082 | -0.0082 | -0.0015 |
| L3_q_proj_A | l1 | 0.217 | 0.0190 | 0.0189 | 0.0021 | 0.0195 | 0.0021 | -0.0088 | -0.0088 | -0.0021 |
| L3_q_proj_B | own | 0.224 | 0.0522 | 0.0522 | 0.0021 | 0.0541 | 0.0021 | -0.0397 | -0.0397 | -0.0472 |
| L3_q_proj_B | l1 | 0.225 | 0.0520 | 0.0520 | 0.0021 | 0.0540 | 0.0021 | -0.0395 | -0.0395 | -0.0470 |
| L3_down_proj_A | own | 0.214 | 0.0236 | 0.0236 | 0.0034 | 0.0242 | 0.0033 | -0.0076 | -0.0074 | +0.0003 |
| L3_down_proj_A | l1 | 0.216 | 0.0224 | 0.0223 | 0.0034 | 0.0228 | 0.0033 | -0.0069 | -0.0068 | +0.0007 |
| L3_up_proj_B | own | 0.221 | 0.0870 | 0.0869 | 0.0034 | 0.0928 | 0.0033 | -0.0729 | -0.0729 | -0.0649 |
| L3_up_proj_B | l1 | 0.221 | 0.0870 | 0.0871 | 0.0034 | 0.0934 | 0.0033 | -0.0729 | -0.0730 | -0.0654 |
| L3_v_proj_B | own | 0.247 | 0.0677 | 0.0677 | 0.0012 | 0.0699 | 0.0011 | -0.0446 | -0.0446 | -0.1531 |
| L3_v_proj_B | l1 | 0.247 | 0.0680 | 0.0680 | 0.0013 | 0.0703 | 0.0011 | -0.0451 | -0.0450 | -0.1538 |

Proposition 8 tracks the signal shift to within the Monte Carlo error. The shift of $\operatorname{tr}(\Psi\,\mathbb E\Pi)$
is between $-0.7\%$ and $-7\%$ even with the inflated $\chi\approx0.22$, so the pure-noise form is the leading term of
the noise cost.

## 10. Noise column second moment and the level

The design question is whether the soft projection makes the $\ell=1$ versus candidate difference in the noise
curvature cost larger than the linear form does. Under (A5)–(A6) of `polar_step_flow.md`, $H_d\propto C_d$, and per
side the merged Frobenius rule fixes $\|\Delta\|_F$ (A8b). The cost per unit squared step norm is then

$$\mathcal C:=\frac{\mathbb E\operatorname{tr}(\Delta C_d\Delta^\top)}{\mathbb E\|\Delta\|_F^2}
=\frac{\operatorname{tr}(\Psi\,\mathbb E\Pi)}{\operatorname{tr}(S^\top S\,\mathbb E\Pi)},$$

with the row curvature set to the identity. Three versions are compared:

- the polar step, with $\mathbb E\Pi=\Psi(\Psi+\kappa)^{-1}$ (Proposition 7) or its Monte Carlo value;
- the linear form, with $\mathbb E\Pi\propto\Psi$;
- the polar step with row curvature $H_r\propto C_r$ (rowC), with numerator $\mathbb E\operatorname{tr}(\tilde CF\Psi
  F^\top)$, $\tilde C=C_r/\bar c$, by Monte Carlo. Under the linear form the row weighting cancels in $\mathcal C$.

**Table 8 (spike cap and cost).** Columns:

- $\psi_1/\bar\psi$: the top noise eigenvalue over the mean;
- $h_1$: the weight of the top direction, $\psi_1/(\psi_1+\kappa)$ for the polar step and $r\psi_1/\operatorname{tr}\Psi$
  for the linear form;
- top-10 mass: the share of $\operatorname{tr}\mathbb E\Pi=r$ on the ten top directions;
- $\mathcal C$ for the polar step (deterministic equivalent and Monte Carlo), the linear form, and polar rowC.

| side | level | $\psi_1/\bar\psi$ | $h_1$ polar | $h_1$ linear | top-10 polar | top-10 linear | $\mathcal C$ polar DE | polar MC | linear | polar rowC |
|---|---|---|---|---|---|---|---|---|---|---|
| L3_q_proj_A | own | 17.3 | 0.754 | 2.167 | 0.023 | 0.042 | 0.0002799 | 0.0002798 | 0.0003484 | 0.0002959 |
| L3_q_proj_A | l1 | 17.3 | 0.753 | 2.167 | 0.023 | 0.041 | 0.0002667 | 0.0002666 | 0.0003289 | 0.0002814 |
| L3_q_proj_B | own | 12.7 | 0.705 | 1.586 | 0.026 | 0.051 | 2.974e-05 | 2.973e-05 | 3.894e-05 | 3.298e-05 |
| L3_q_proj_B | l1 | 12.7 | 0.706 | 1.591 | 0.026 | 0.051 | 3.012e-05 | 3.011e-05 | 3.956e-05 | 3.338e-05 |
| L3_down_proj_A | own | 89.0 | 0.761 | 2.780 | 0.015 | 0.027 | 9.751e-05 | 9.751e-05 | 0.000123 | 9.963e-05 |
| L3_down_proj_A | l1 | 88.1 | 0.759 | 2.754 | 0.015 | 0.027 | 0.0001048 | 0.0001047 | 0.0001317 | 0.0001069 |
| L3_up_proj_B | own | 24.7 | 0.469 | 0.772 | 0.017 | 0.027 | 0.0002016 | 0.0002016 | 0.0002429 | 0.0002104 |
| L3_up_proj_B | l1 | 24.4 | 0.466 | 0.763 | 0.017 | 0.027 | 0.0001954 | 0.0001952 | 0.0002347 | 0.0002035 |
| L3_v_proj_B | own | 8.9 | 0.951 | 4.458 | 0.037 | 0.139 | 0.002637 | 0.002637 | 0.00529 | 0.004383 |
| L3_v_proj_B | l1 | 8.7 | 0.949 | 4.343 | 0.037 | 0.136 | 0.002528 | 0.002527 | 0.004954 | 0.004169 |

**Table 9 (ratio $\mathcal C_{\ell=1}/\mathcal C_{\rm own}$ per side).**

| side | polar DE | polar MC | linear | polar rowC |
|---|---|---|---|---|
| L3_q_proj_A | 0.9529 | 0.9529 | 0.9441 | 0.9511 |
| L3_q_proj_B | 1.0129 | 1.0129 | 1.0158 | 1.0120 |
| L3_down_proj_A | 1.0744 | 1.0740 | 1.0704 | 1.0726 |
| L3_up_proj_B | 0.9691 | 0.9686 | 0.9662 | 0.9673 |
| L3_v_proj_B | 0.9585 | 0.9585 | 0.9365 | 0.9512 |

- The soft projection caps the top direction at weight 0.47–0.95, where the linear form puts 0.77–4.5, and it lowers
  $\mathcal C$ by 17–50% relative to the linear form at the same step norm.
- The $\ell=1$/own ratio of $\mathcal C$ moves by at most 2.2% between the polar and linear forms on any side, and the
  polar ratio is the closer to one of the two on four of five sides. Per side, the column second moment does not make
  the level difference larger under the polar step.
- The per-side noise-cost model of this section therefore does not reproduce the full-network ratio of about 1.14 under
  the polar step against 1.00 under the linear form. Ingredients outside this model are untested here: the shared pair
  scale of the merged rule, row curvature not proportional to $C_r$, cross-factor curvature (A0), and the mean part of
  the step.

## References

- W. Hachem, P. Loubaton, J. Najim, "Deterministic equivalents for certain functionals of large random matrices",
  *Ann. Appl. Probab.* 17 (2007), 875–930, arXiv:math/0507172. Theorem 2.4 (system (2.3)–(2.5)) and Theorem 2.5 were
  read for this note.
- D. Paul, J. W. Silverstein, "No eigenvalues outside the support of the limiting empirical spectral distribution of a
  separable covariance matrix", *J. Multivariate Anal.* 100 (2009). Not read.
- R. Couillet, Z. Liao, *Random Matrix Methods for Machine Learning*, Cambridge University Press (2022). Not read.
- M. Dereziński, F. Liang, Z. Liao, M. W. Mahoney, "Precise expressions for random projections: low-rank approximation
  and randomized Newton", NeurIPS 2020, arXiv:2006.10653. Theorems 1 and 2 were read for Section 9.

## Provenance

Environment `ffcv-pl`, CPU only, `OMP_NUM_THREADS` at most 4.

- Section 2 identity and Table 1: `python results/msign_de/check_terms.py` (log `results/msign_de/check_terms.log`).
- Tables 2 and 3: `python results/msign_de/de.py --draws 16000 --seed 0 --part first --cases <i>` for the $r=32$
  cases, `--part full` for Table 3, and `--draws 4000 --seed 1 --big --part first --cases <i>` for $r=256$ (500 draws
  each), with output in `results/msign_de/selfcheck_*.jsonl` and tables printed by `python results/msign_de/summarize.py`.
- Table 4 and the isotropic check: `python results/msign_de/check_limits.py` (log `results/msign_de/check_limits.log`).
- Source text of Hachem, Loubaton and Najim (2007): `results/msign_de/refs/hln2007.txt`, and of Dereziński et al.
  (2020): `results/msign_de/refs/surrogate_proj_2006.10653.txt`.
- Table 5: `SM_DRAWS=16000 python results/msign_de/second_moment.py synth` (`second_moment_synth.json`). The
  finite-size table of Section 9 comes from an inline run of `de_pi_noise` against 8000 draws, not saved as a script.
- Tables 6–9: `CUDA_VISIBLE_DEVICES="" MC_DEVICE=cpu SM_DRAWS=<n> python results/msign_de/second_moment.py real <stem>`
  with $n=1024$ (q_proj), 2048 (v_proj) and 512 (down_proj, up_proj), writing `second_moment_<stem>.json`. Tables
  printed by `python results/msign_de/second_moment.py summary` (`second_moment_summary.md`).
