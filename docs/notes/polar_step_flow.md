# Fluctuation flow of the one-sided polar step on one adapter factor

This note derives, for one adapter factor, the progress of the averaged iterate and the fluctuation cost of the
one-sided polar step with Nesterov momentum and a column-side metric $Y$, in the SDE regime where the step size is
small against the momentum's averaging.

The object that ranks two metrics is the tuned finite-horizon loss $L^\star$ of Section 5b, minimized over one
learning rate shared by all factors of the model. The scale-free ratio $J(Y)$ of Proposition 5 is its steady-state
limit, valid only once every fast mode has relaxed and when the stationary cost charged to the slow modes is
negligible. The model-level ratio $J_{\rm tot}$ ranks tuned losses only under a further assumption, (A7-tot).

$J$ depends on $Y$ only through the signal-to-noise ratios of the $r$ row directions in the metric $Y$, which the
criterion $\Phi$ of the d-side metric note does not see. The derivation identifies what should rank the full-$\Phi$
rule against the candidate rule, and it does not fix the sign of that comparison (Section 7).

> **Status of the measured comparisons (under re-audit).** Several comparisons cited in this note and in its
> provenance built the candidate's metric from the full-$\Phi$ checkpoint's tracked state $(U,K,\ell)$ with the
> candidate's diagonal, not from the candidate's own tracked state. They are being recomputed with both rules' real
> states from one trajectory (`results/reaudit/`).
>
> Until then, treat the following as unverified: the gain-profile and
> shortfall numbers behind Section 5f, the $J$ and $L^\star$ rankings, the flatness orderings, the paired whole-network
> step test and the $A/B$ split. The derivations themselves are unaffected.

## 1. Setting

Fix one adapter factor $X\in\mathbb R^{r\times d}$, where $r$ is the LoRA rank, $d$ the width of the side, and the
rows of $X$ are the $r$ rank directions. All other factors are held fixed, which is the per-block assumption (A0) of
Section 2.

- $\bar X$ is the averaged iterate, and $\bar G\in\mathbb R^{r\times d}$ is the mean gradient of the loss in $X$ at
  $\bar X$. The mean gradient at an individual iterate $X_t$ adds the restoring force $H(X_t-\bar X)$ of Section 4,
  which is not progress.
- $G_t=\bar G+\xi_t$ is the minibatch gradient at step $t$, with $\xi_t$ the minibatch noise.
- $Y\in\mathbb R^{d\times d}$ is the positive definite column-side metric applied by the optimizer.
- $m_t$ and $n_t$ are the momentum and its Nesterov input, as in the optimizer:

$$m_t=\beta m_{t-1}+(1-\beta)G_t,\qquad n_t=\beta m_t+(1-\beta)G_t .$$

The update of the factor is $\Delta_t=-\varepsilon_t f(n_t)$ with the polar map

$$f(G):=(GYG^\top)^{-1/2}GY ,$$

and $\varepsilon_t>0$ is the scalar set by the merged Frobenius rule, which divides each side by its own Frobenius
norm and then gives the pair one shared scale $s_{\rm pair}$.

**Lemma 1 (the polar map is a gradient).** For $G$ of full row rank,

$$f(G)=\nabla_G\,\|GY^{1/2}\|_* ,$$

with $\|\cdot\|_*$ the nuclear norm (sum of singular values).

*Proof.* For $Z$ of full row rank, $\nabla_Z\|Z\|_*=(ZZ^\top)^{-1/2}Z$. With $Z=GY^{1/2}$ the chain rule gives
$\nabla_G\|GY^{1/2}\|_*=(GYG^\top)^{-1/2}GY^{1/2}Y^{1/2}$. ∎

So $f$ is the gradient of a convex function and its Jacobian is symmetric positive semidefinite. The rows of $f(G)$
are orthonormal in the metric $Y^{-1}$, since $f(G)Y^{-1}f(G)^\top=I_r$, so the polar step gives every row direction
unit size in $Y^{-1}$ whatever its strength in $G$.

## 1b. Rules compared and known orderings

Both compared rules apply the polar map $f$ with a metric from the family

$$Y=D^{-1/2}N^{-1}D^{-1/2},\qquad N=\ell(I-UU^\top)+UKU^\top ,$$

with $D$ a positive diagonal, $U\in\mathbb R^{d\times k}$ orthonormal, $K$ a diagonal of weights $K_i\ge\ell$, and
$\ell>0$ the level of the complement. The diagonal of $N$ is

$$N_{jj}=\ell+\sum_i(K_i-\ell)U_{ji}^2 ,$$

where the sum is the leverage of coordinate $j$, the share of the tracked span on $j$ weighted by $K_i-\ell$.

The oi tracker is the per-update rule of the d-side metric note (its Section 5), which updates $(K,\ell)$ in closed
form, advances $U$ by one step of orthogonal iteration and moves $D$, once per update, on the running second moment.
The rules differ in $D$.

- **Candidate rule.** The tracker with $D=q$, the running diagonal of the gradient second moment that polon uses,
  and with rebasing, which carries $(U,K,\ell)$ into the coordinates whitened by the current $q$.
- **Full-$\Phi$ rule.** The tracker with the diagonal step $D_j=m_j/N_{jj}$ at fixed $(U,K,\ell)$, with $m$ the raw
  running diagonal, and without rebasing.
- **polon**, the current one-sided recipe, uses the same $D=q$ with $(U,K)$ re-estimated by a periodic Nyström
  sketch instead of the tracker.

The general step of the optimizer on the $A$ factor is

$$W_A=C_B^{-1/2}\operatorname{msign}\bigl(C_B^{-1/2}\hat M\hat Q^{-1/2}\bigr)\hat Q^{-1/2},\qquad\operatorname{msign}(Z):=(ZZ^\top)^{-1/2}Z ,$$

with $\hat M$ the momentum, $\hat Q$ the d-side metric and $C_B$ the r-side whitener. All three rules are one-sided,
$C_B=I$, and with $Y=\hat Q^{-1}$ the step becomes $\operatorname{msign}(\hat MY^{1/2})Y^{1/2}=f(\hat M)$, the polar
map of Section 1. This is premise (P) of Section 2.

Three orderings are known. Orderings (2) and (3) come from short runs of `meta-llama/Llama-3.2-1B` at rank $r=256$ and batch size
16, read at the last evaluation (Provenance).

1. Metrics of the $T^{-1}$ type, with $T$ the second moment of the gradient rows, beat the identity d-side metric.
2. The candidate rule beats polon.
3. The candidate rule beats the full-$\Phi$ rule, by about 0.0017 in eval loss.

## 2. Assumptions

Each assumption states the condition it places on the training run, its status and the results that use it.
Measured statuses have a provenance entry. Section 5c defines the one-mode quantities in (M1)–(M3).

- **(P) One-sided step.** The r-side whitener is the identity, $C_B=I$ (Section 1b).
  - Status: a property of the configuration of all three rules.
  - Used by: every result.
- **(A0) Per block.** The loss change of a step is the sum of per-factor terms.
  - Status: adopted as the working assumption. The cross-factor curvature is large in absolute terms, and a paired
    step test found the full-$\Phi$ and candidate steps paying it nearly equally.
  - Used by: every result. The ranking paragraph of Section 5b states what a common cross-factor cost does to each
    ranking object.
- **(A1) Kronecker noise.** The noise is independent across steps, with covariance

$$\mathbb E[\xi_{ij}\xi_{kl}]=(C_r)_{ik}(C_d)_{jl},\qquad C_r\in\mathbb R^{r\times r},\ C_d\in\mathbb R^{d\times d}\ \text{positive semidefinite}.$$

  - Status: measured on the column side, where $C_d$ is proportional to the sampled-target Fisher direction by
    direction, and untested for $C_r$.
  - Used by: Proposition 2 and every result built on it.
- **(A2) Slow mean.** $\bar G$ changes little over the averaging window of the momentum, apart from the restoring
  term of Section 4.
  - Status: untested. $\bar G$ also moves with the partner factor and with $Y$.
  - Used by: Proposition 2, Lemma 4.
- **(A3) Concentration.** With $\Psi:=Y^{1/2}C_dY^{1/2}$, the effective noise dimension

$$d_{\rm eff}:=\frac{(\operatorname{tr}\Psi)^2}{\operatorname{tr}(\Psi^2)}$$

  satisfies $d_{\rm eff}\gg r$, together with three further conditions.
  - The stable rank $\operatorname{tr}\Psi/\|\Psi\|$, with $\|\cdot\|$ the operator norm, is much larger than $r$. It
    controls the largest singular value of the deviation of the Gram $\zeta_tY\zeta_t^\top$ from its mean (the Gram
    in operator norm), which $d_{\rm eff}$ controls only on average.
  - The signal avoids the top directions of $\Psi$, in the sense $r\,\psi_s/\operatorname{tr}\Psi\ll1$, with
    $\psi_s$ the Rayleigh quotient of $\Psi$ at $Y^{1/2}\bar G^\top$.
  - The noise is light-tailed.
  - Status: measured for full Φ at step 400 (lr 0.08 pilot, 10 sides; `results/t_vs_gn/jfun.log`): $d_{\rm eff}/r$ is
    0.96 and 1.4 on the value-projection $B$ sides (refuted there), 2.6–4.0 on q_proj, 5.8–9.6 on down/up.
  - Used by: Proposition 2 and every result built on it.
- **(A4) Common row basis.** $\bar GY\bar G^\top$ and $C_r$ commute.
  - Status: untested.
  - Used by: the per-row forms, namely the ratios $\rho_k$, the second form of Proposition 5 and Corollary 6.
  - Proposition 2 and Lemma 4 hold without it.
- **(A5) Local quadratic with Kronecker curvature.** Near the averaged iterate, with $H_r$ and $H_d$ positive
  semidefinite,

$$L(\bar X+\delta)=L(\bar X)+\langle\bar G,\delta\rangle+\tfrac12\langle\delta,H_r\,\delta\,H_d\rangle .$$

  - Status: measured on the column side, where the Kronecker block matches the direct curvature along the real
    displacements to within a factor of two per factor, and untested for $H_r$.
  - Used by: Lemma 4 and every result built on it.
- **(A6) Noise proportional to curvature, and the SDE regime.** $C_r\otimes C_d=c\,H_r\otimes H_d$ for a scalar
  $c>0$, and $\varepsilon\lambda_{\max}\ll1-\beta$, with $\lambda_{\max}$ the largest eigenvalue of the
  preconditioned curvature $PH$ of Section 4.
  - Status: the column-side proportionality is measured, with $c$ constant within each layer, and the step size is
    measured far below the edge on every factor tested. The row side is untested.
  - Used by: Lemma 4 and every result built on it.
- **(A7) Common progress curve.** With $\pi$ the progress of Section 5 and $F$ the fluctuation cost of Lemma 4, let

$$\pi_1:=\pi/\varepsilon,\qquad F_1:=F/\varepsilon .$$

  At horizon $t_{\rm h}$ the loss of either metric is $L_0-\mathcal G(\varepsilon\pi_1t_{\rm h})+\varepsilon F_1$,
  with the same concave $\mathcal G$ for both metrics, $\mathcal G$ being the loss drop as a function of the distance
  the averaged iterate travels. The tuned loss then depends on the metric only through $F_1/\pi_1=1/(4J)$.
  - Status: assumed. It requires the two mean paths to coincide up to speed, while different metrics give different
    mean directions $A\bar GY$.
  - Used by: the reading of $J$ as a ranking of tuned losses (Proposition 5, Section 5b). $L^\star$ does not use it.
- **(A7-tot) Common progress curve on the summed progress.** One concave $\mathcal G$, shared by all factors $X$ and
  both rules, gives the model's loss as $L_0-\mathcal G\bigl(\sum_X\varepsilon_X\pi_{1,X}t_{\rm h}\bigr)+\sum_X\varepsilon_XF_{1,X}$.
  - Status: assumed.
  - Used by: the reading of $J_{\rm tot}$ (Section 7) as a ranking of tuned losses.
- **(A8) Simplifications of the linear reduction and the fluctuation cost.**
  - Status: untested unless stated.
  - Used by: Proposition 2 and every result built on it.
  - (A8a) $Y$ and $A$ are quasi-static over the relaxation time $1/(\varepsilon\lambda)$ of the fluctuations,
    although they drift at the tracker's decay.
  - (A8b) $\varepsilon_t=s_{\rm pair}/\|f(n_t)\|_F$ is deterministic and independent of $n_t$, which holds to
    leading order under (A3).
  - (A8c) $Y$ is independent of $\zeta_t$, and in Section 5d the gain fluctuation $\eta_t$ is independent of the
    gradient noise, although both are built from the same gradients.
  - (A8d) The polar map is exact, while the optimizer uses a polar iteration.
  - (A8e) The drift Jacobian equals $P$, neglecting the dependence of $A$ on the mean through $S^2$. Per step that
    dependence has rank of order $r^2$ and relative size about $r/d$.
  - Over a horizon the dependence of (A8e) accumulates, since the fast modes drain $S^2$ and $A$ grows, which is the
    failure of (A9).
- **(A9) Fixed quadratic over the horizon.** $H$, $P$ and $\bar G$ stay fixed for $t_{\rm h}$ steps, and the river
  is represented by the slow modes.
  - Status: false for $P$ under the polar step. $A=(S^2+\tau C_r)^{-1/2}$ grows as the fast modes drain $S^2$, so the
    slow modes speed up.
  - A toy with exact polar steps beats Proposition 7 by 16% at the longest horizon, matching $A$ re-evaluated at the
    relaxed mean.
  - A river whose gradient persists because the valley floor curves is not a quadratic mode, and the slow modes are
    only its local proxy.
  - Used by: Proposition 7 and $L^\star$.
- **(A10) Per-factor step size.** Each factor's $\varepsilon$ is tuned on its own.
  - Status: an idealization that can flip the ranking. The model-level $L^\star$ of Section 5b replaces it with one
    shared learning rate.
  - Used by: Proposition 7 read per factor.
- **(A11) Fluctuation from zero.** The fluctuation is zero at the start of the horizon.
  - Status: a convention for comparing two metrics from one starting point. Section 5b states the replacement for a
    horizon that starts mid-training.
  - Used by: Proposition 7.
- **(A12) Undelayed restoring force.** Lemma 4 replaces the restoring term $\sum_ka_kH\delta_{t-k}$ of the Nesterov
  input by $H\delta_t$.
  - Status: an approximation of relative size about $\varepsilon\lambda\beta^2/(1-\beta)$ (Section 4), small under
    the condition of (A6).
  - Used by: Lemma 4 and every result built on it.
- **(A13) Shared tracker state.** The two rules share $(U,K,\ell)$, and $m=q$.
  - Status: an idealization. In the runs the candidate tracks $(U,K,\ell)$ in coordinates whitened by $q$ with
    rebasing, and the full-$\Phi$ rule in coordinates whitened by its own $D$.
  - Used by: the relation $Y_\Phi=\Lambda Y_{\rm cand}\Lambda$ of Section 7.
- **(M1) Valley speed.** The minimum of a fast mode moves at $u=\theta\,v_{\rm river}$ per step, or by a drift of the
  partner factor or the data.
  - $v_{\rm river}=\varepsilon\mu_{\rm river}g_{\rm river}$ is the velocity of the averaged iterate along the river
    in $X$, in units of $X$-distance per step. It equals $\varepsilon\sqrt{\mu_{\rm river}}\,\gamma_{\rm river}$,
    with $\gamma=\sqrt\mu\,g$ the gradient in the coordinates of Section 5b.
  - The turn rate $\theta$ is the displacement of the fast mode's minimum per unit distance along the river, a
    dimensionless slope. It is common to the compared metrics, while $v_{\rm river}$ depends on the metric.
  - On a floor with radius of curvature $R_{\rm f}$, $\theta=s/R_{\rm f}$ at arc length $s$ from where the mode's
    axis was fixed, so $u$ grows along the path. This is in tension with (M2), which then holds only over windows in
    which $s$ changes little.
  - Status: assumed. Used by: Proposition 8, Corollary 9.
- **(M2) Constant speed.** $u$ is constant over the relaxation time $\tau_{\rm rel}:=1/(\varepsilon\mu h)$.
  - Status: assumed. Used by: Sections 5c and 5d.
- **(M3) Speed limit.** With $V\in\mathbb R^{r\times d}$ the motion of the minimum per step, $\|VY^{-1/2}\|<\varepsilon$
  in operator norm. Each row of the polar step moves at most $\varepsilon$ in the norm of $Y^{-1}$ (Lemma 1), and
  beyond this limit the lag grows without bound.
  - Status: untested. Used by: Proposition 8.

## 3. The polar step as a linear map

**Momentum noise.** The Nesterov input is a linear filter of the gradients,

$$n_t=\sum_{k\ge0}a_kG_{t-k},\qquad a_0=(1-\beta)(1+\beta),\qquad a_k=(1-\beta)\beta^{k+1}\ (k\ge1),$$

with $\sum_ka_k=1$. Under (A1) and (A2), $n_t=\bar G+\zeta_t$ with $\operatorname{Cov}(\zeta_t,\zeta_{t+j})=R(j)\,C_r\otimes C_d$,
where the autocorrelation of the filter is

$$R(j):=\sum_{k\ge0}a_ka_{k+|j|},\qquad\sum_{j\in\mathbb Z}R(j)=\Bigl(\sum_ka_k\Bigr)^2=1 .$$

Its value at lag zero is the noise reduction of the momentum,

$$\nu:=R(0)=\sum_{k\ge0}a_k^2=(1-\beta)^2\Bigl[(1+\beta)^2+\frac{\beta^4}{1-\beta^2}\Bigr],$$

which at the run's $\beta=0.9$ is $\nu\approx0.071$.

The support of $R$, about $1/(1-\beta)$ steps, is the momentum window.

**Proposition 2 (linear reduction).** Define the signal and noise Grams of the input in the metric $Y$,

$$S^2:=\bar GY\bar G^\top,\qquad \tau:=\nu\operatorname{tr}(YC_d),\qquad A:=(S^2+\tau C_r)^{-1/2}.$$

Under (P), (A1)–(A3), (A8c) and (A8d), to leading order in $r/d_{\rm eff}$,

$$f(n_t)=A\,n_t\,Y .$$

*Derivation.* Expand the Gram of the input:

$$\begin{aligned}
n_tYn_t^\top&=\bar GY\bar G^\top+\bar GY\zeta_t^\top+\zeta_tY\bar G^\top+\zeta_tY\zeta_t^\top
&&\text{exact}\\
\mathbb E\,[\zeta_tY\zeta_t^\top]&=\nu\operatorname{tr}(YC_d)\,C_r=\tau C_r
&&\text{(A1), (A8c)}\\
n_tYn_t^\top&=S^2+\tau C_r\,\bigl(1+O(\sqrt{r/d_{\rm eff}})\bigr)
&&\text{(A3): the fluctuation of }\zeta_tY\zeta_t^\top\text{ and the cross terms}
\end{aligned}
$$

and substitute into $f(n_t)=(n_tYn_t^\top)^{-1/2}n_tY$. ∎

The reduction turns the polar step into a linear Kronecker preconditioner, $\Delta_t=-\varepsilon_t\,A\,n_t\,Y$.
The row-side factor $A$ is a damped inverse square root whose damping $\tau C_r$ is the momentum noise measured in
the metric $Y$. The noise inside the polar map's input produces this damping, and nothing adds it. $Y$ therefore acts
on both sides, directly on the columns and through $S^2$ and $\tau$ on the rows.

**Remark 3 (what (A3) drops).** Two corrections are neglected.

- When $r/d_{\rm eff}$ is not small, the spectrum of $\zeta_tY\zeta_t^\top$ spreads about $\tau C_r$ (Marchenko and
  Pastur), and $A$ must be replaced by the deterministic equivalent of the polar map of signal plus noise. This is
  not derived here.
- By Lemma 1 the exact Jacobian of $f$ at the actual input $n_tY^{1/2}$ has zero gain on symmetric perturbations
  inside its row space, which the linear map of Proposition 2 does not reproduce.
- These are $r(r+1)/2$ of the $rd$ directions.
- In the noise-dominated regime that subspace is random and changes every step. The zero gain changes the drift but not the injected noise energy, since
  $\mathbb E\|f(n_t)Y^{-1/2}\|_F^2=r$ exactly.

**Per row direction.** Under (A4), let $e_k$ be the common eigenvectors, with $S^2e_k=s_k^2e_k$ and $C_re_k=c_ke_k$,
and define the row signal-to-noise ratio in the metric $Y$,

$$\rho_k:=\frac{s_k^2}{\tau c_k}.$$

Row direction $k$ of $f(n_t)$ has unit size in $Y^{-1}$ (Section 1), split as

$$e_k^\top f(n_t)=\sqrt{\frac{\rho_k}{1+\rho_k}}\;\hat g_k+\sqrt{\frac{1}{1+\rho_k}}\;\hat\zeta_{k,t},$$

with $\hat g_k:=e_k^\top\bar GY/s_k$ the unit signal direction and $\hat\zeta_{k,t}:=e_k^\top\zeta_tY/\sqrt{\tau c_k}$
the noise direction of unit mean square size, both measured in $Y^{-1}$.

A row with $\rho_k\ll1$ spends almost its whole unit step on noise. The metric $Y$ moves rows across $\rho_k=1$,
since both $s_k^2$ and $\tau$ depend on $Y$.

## 4. Fluctuation cost

Write $P$ for the linear map $X\mapsto AXY$ of Proposition 2, which is symmetric positive semidefinite in the
Frobenius inner product since $A$ and $Y$ are, and $H$ for $\delta\mapsto H_r\delta H_d$. Let
$\delta_t:=X_t-\bar X$.

**Restoring force.** The Nesterov input averages gradients taken at past iterates, so its mean moves by
$\sum_ka_kH\delta_{t-k}$, which (A12) replaces by $H\delta_t$. Since $\delta$ changes by a relative amount of order
$\varepsilon\lambda$ per step along a mode of curvature $\lambda$ of $PH$, the error of the replacement is the mean
delay of the filter times that rate:

$$\sum_ka_kH\delta_{t-k}=H\delta_t\Bigl(1+O\bigl(\varepsilon\lambda\textstyle\sum_kk\,a_k\bigr)\Bigr),\qquad\sum_kk\,a_k=\frac{\beta^2}{1-\beta}.$$

**Lemma 4 (stationary fluctuation).** Under (P), (A1)–(A6), (A8) and (A12), to leading order in $\varepsilon$, the
stationary covariance of $\delta_t$ and the fluctuation cost $F:=\mathbb E\,L(X_t)-L(\bar X)$ are

$$\Sigma=\frac{\varepsilon c}{2}\,P,\qquad F=\tfrac12\langle H,\Sigma\rangle=\frac{\varepsilon}{4}\operatorname{tr}(AC_r)\operatorname{tr}(YC_d).$$

*Derivation.*

$$\begin{aligned}
\delta_{t+1}&=\delta_t-\varepsilon\,P\bigl(H\delta_t+\zeta_t\bigr)
&&\text{Proposition 2, (A2), (A5), (A12)}\\
\textstyle\sum_{j\in\mathbb Z}\operatorname{Cov}(\zeta_t,\zeta_{t+j})&=\textstyle\sum_jR(j)\,C_r\otimes C_d=C_r\otimes C_d
&&\text{the filter's gain at zero frequency}\\
PH\Sigma+\Sigma HP&=\varepsilon\,P\,(C_r\otimes C_d)\,P
&&\text{(A6): }\delta_t\text{ relaxes slowly against the momentum window}\\
PH\Sigma+\Sigma HP&=\varepsilon c\,PHP
&&\text{(A6)}\\
\Sigma&=\tfrac{\varepsilon c}{2}P
&&\text{substitution, with no commutation of }P\text{ and }H\\
F&=\tfrac{\varepsilon c}{4}\operatorname{tr}(PH)=\tfrac{\varepsilon}{4}\operatorname{tr}(AC_r)\operatorname{tr}(YC_d)
&&\operatorname{tr}(A\otimes Y\cdot H_r\otimes H_d)\text{ and }cH=C_r\otimes C_d
\end{aligned}
$$

∎

The noise that sets $\Sigma$ is the per-gradient covariance $C_r\otimes C_d$, not the momentum-reduced
$\nu\,C_r\otimes C_d$. Correlated momentum steps inject the same noise per unit of learning rate as uncorrelated
ones, as for a linear update. Momentum enters $F$ only through $A$, that is, through $\tau=\nu\operatorname{tr}(YC_d)$.

## 5. The trade-off functional

The averaged iterate decreases the loss by the first-order progress of the mean step,

$$\pi:=-\langle\bar G,\mathbb E\,\Delta_t\rangle=\varepsilon\operatorname{tr}(AS^2).$$

**Proposition 5 (progress per unit fluctuation cost).** Under the assumptions of Lemma 4,

$$\frac{\pi}{F}=4J,\qquad J(Y):=\frac{\nu\operatorname{tr}(AS^2)}{\tau\operatorname{tr}(AC_r)},$$

and under (A4) in addition

$$J=\nu\,\frac{\sum_kw_k\rho_k}{\sum_kw_k},\qquad w_k:=\sqrt{\frac{c_k}{1+\rho_k}} .$$

*Derivation.*

$$\begin{aligned}
\frac\pi F&=\frac{4\operatorname{tr}(AS^2)}{\operatorname{tr}(AC_r)\operatorname{tr}(YC_d)}=\frac{4\nu\operatorname{tr}(AS^2)}{\tau\operatorname{tr}(AC_r)}
&&\text{Lemma 4 and }\tau=\nu\operatorname{tr}(YC_d)\\
\operatorname{tr}(AS^2)&=\sum_k\frac{s_k^2}{\sqrt{s_k^2+\tau c_k}}=\sqrt\tau\sum_k\sqrt{c_k}\,\frac{\rho_k}{\sqrt{1+\rho_k}}
&&\text{(A4)}\\
\tau\operatorname{tr}(AC_r)&=\sum_k\frac{\tau c_k}{\sqrt{s_k^2+\tau c_k}}=\sqrt\tau\sum_k\frac{\sqrt{c_k}}{\sqrt{1+\rho_k}}
&&\text{(A4)}
\end{aligned}
$$

and the factors $\sqrt\tau$ cancel. ∎

Properties used below:

- $J$ is invariant to $Y\mapsto aY$ for $a>0$, since every $\rho_k$ is, so the merged Frobenius scale and the
  learning rate drop out. Under (A7) the metric with the larger $J$ trains better, and Section 5b states when this
  agrees with $L^\star$.
- $Y$ enters $J$ only through the row ratios $\rho_k$. The criterion $\Phi(Y;T)$ depends on the data only through
  $T=\tfrac1r\bigl(\bar G^\top\bar G+\operatorname{tr}(C_r)C_d\bigr)$, a sum in which the noise dominates.
- Whatever the split of $T$ between $\bar G$ and $C_d$, $\Phi(\,\cdot\,;T)$ has the minimizer $T^{-1}$.
- For $r=1$, $J=\nu\rho_1=\bar GY\bar G^\top/(c_1\operatorname{tr}(YC_d))$ and $\nu$ cancels. The polar step is then
  a linear preconditioner $Y$ up to a scalar that the tuned learning rate absorbs.
- For a linear step $\Delta=-\varepsilon\,nY$ the same derivation gives $J_{\rm lin}=\nu\sum_kc_k\rho_k/\sum_kc_k$.
  The polar step differs only in its weights $w_k$, which discount the rows with high $\rho_k$.
- $J$ ranks given metrics, but its free maximizer is degenerate. For $r=1$ the maximizer over positive semidefinite
  $Y$ concentrates on the single direction $C_d^{-1}\bar G^\top$.
- $J$ treats $\bar G$ as fixed (A2), while a metric concentrated on today's mean gradient fails once the mean
  gradient turns. $J$ is therefore a ranking criterion within a family, not a design objective.

**Corollary 6 (the inverse-noise metric against the identity).** Under the assumptions of Proposition 5, let the factor
have a single row and let

$$C_d=\sum_j\lambda_jq_jq_j^\top,\qquad g_j:=\bar Gq_j,\qquad\bar\lambda:=\tfrac1d\sum_j\lambda_j .$$

Then $J(C_d^{-1})\ge J(I)$ if and only if

$$\sum_jg_j^2\,\frac{\bar\lambda}{\lambda_j}\;\ge\;\sum_jg_j^2 .$$

*Proof.* $J(C_d^{-1})\propto\sum_jg_j^2/\lambda_j\,/\,d$ and $J(I)\propto\sum_jg_j^2/\sum_j\lambda_j$, and the ratio
of the two is the stated inequality. ∎

The inverse-noise metric wins when the mean gradient sits on directions of below-average noise. In the river-valley
picture of the loss, low-curvature directions carry a persistent gradient (the river), and the iterate fluctuates in
the high-curvature directions (the valley). Under (A6) the directions of below-average noise are those of
below-average curvature, the river directions, which agrees with ordering (1) of Section 1b.

## 5b. Finite horizon

Under (A5) the progress can be computed per mode of the preconditioned curvature, and the finite horizon gives the
step size an interior optimum, so the comparison at the tuned learning rate follows without (A7).

**Setting.** Start the horizon at $X_0:=\bar X$, so that $\bar G$ is the mean gradient there. Hold $P$, $H$ and
$\bar G$ fixed for $t_{\rm h}$ steps (A9), start the fluctuation at zero (A11), and leave the step size
$\varepsilon$ free per factor (A10). Let

$$M:=P^{1/2}HP^{1/2}=\sum_i\lambda_ib_ib_i^\top,\qquad \gamma_i:=\bigl\langle b_i,P^{1/2}\bar G\bigr\rangle,\qquad \omega_i(\varepsilon t):=1-e^{-2\varepsilon\lambda_it}.$$

Under (A1), (A5) and (A6), $M=(A^{1/2}H_rA^{1/2})\otimes(Y^{1/2}H_dY^{1/2})$, so its eigenvalues are products of the
eigenvalues of the two factors.

**Proposition 7 (loss after $t_{\rm h}$ steps).** Under (P), (A1)–(A6), (A8), (A9), (A11) and (A12), to leading order
in $\varepsilon\lambda_i$, the loss change is

$$\mathcal L(\varepsilon;Y):=\mathbb E\,L(X_{t_{\rm h}})-L(X_0)=-\sum_i\frac{\gamma_i^2}{2\lambda_i}\,\omega_i(\varepsilon t_{\rm h})+\frac{\varepsilon c}{4}\sum_i\lambda_i\,\omega_i(\varepsilon t_{\rm h}).$$

*Derivation.* In the coordinates $z=P^{-1/2}(X-X_0)$ the mean obeys $z_{t+1}=z_t-\varepsilon(Mz_t+P^{1/2}\bar G)$.
The fluctuation obeys the same recursion driven by $P^{1/2}\zeta_t$, whose zero-frequency covariance is
$P^{1/2}(C_r\otimes C_d)P^{1/2}=cM$ (Lemma 4). Per mode $i$:

$$\begin{aligned}
\bar z_i(t)&=-\frac{\gamma_i}{\lambda_i}\bigl(1-e^{-\varepsilon\lambda_it}\bigr)
&&\text{linear recursion, continuous-time limit}\\
\gamma_i\bar z_i+\tfrac12\lambda_i\bar z_i^2&=-\frac{\gamma_i^2}{2\lambda_i}\,\omega_i(\varepsilon t)
&&(1-e)^2-2(1-e)=-(1-e^2)\\
\operatorname{Var}z_i(t)&=\varepsilon^2c\lambda_i\sum_{s<t}(1-\varepsilon\lambda_i)^{2s}=\frac{\varepsilon c}{2}\,\omega_i(\varepsilon t)
&&\text{to leading order in }\varepsilon\lambda_i\\
\tfrac12\lambda_i\operatorname{Var}z_i(t)&=\frac{\varepsilon c}{4}\lambda_i\,\omega_i(\varepsilon t)
&&
\end{aligned}
$$

and the loss change is the sum over modes. ∎

Both terms carry the same factor $\omega_i$, which separates two kinds of mode.

- **Slow modes** ($2\varepsilon\lambda_it_{\rm h}\ll1$) give the drop $\varepsilon t_{\rm h}\gamma_i^2$, linear in
  the horizon and dependent on $P$, at a fluctuation cost $\tfrac c2\varepsilon^2t_{\rm h}\lambda_i^2$ that has not
  yet built up.
- **Fast modes** ($2\varepsilon\lambda_it_{\rm h}\gg1$) give the one-time drop $\gamma_i^2/(2\lambda_i)$, the squared
  gradient over twice the curvature along the mode, which does not improve with more steps. They pay the full
  stationary cost $\tfrac{\varepsilon c}{4}\lambda_i$.

The functional $J$ of Proposition 5 counts first-order progress $\varepsilon\gamma_i^2$ on every mode and the
stationary cost on every mode. It therefore credits the fast modes with progress that saturates after a few
relaxation times, and it charges the slow modes a cost they have not paid.

**Per-factor tuned loss.** $\mathcal L$ depends on the metric and the step size only through $\varepsilon P$, so it is
invariant to $Y\mapsto aY$. Because the drop saturates while the cost grows with $\varepsilon$, it has an interior
minimum in $\varepsilon$, and the metric with the lower

$$L^\star_{t_{\rm h}}(Y):=\min_{\varepsilon>0}\mathcal L(\varepsilon;Y)$$

is the one Proposition 7 predicts to train better at a tuned learning rate.

**Scale of the noise.** Under (A6) $H=(C_r\otimes C_d)/c$, so the eigenvalues of $P^{1/2}(C_r\otimes C_d)P^{1/2}$ and
the rescaled step are

$$\kappa_i:=c\lambda_i,\qquad\tilde\varepsilon:=\varepsilon/c .$$

Substituting, $\mathcal L$ is $c$ times a function of $(\gamma,\kappa,t_{\rm h},\tilde\varepsilon)$. The ranking
therefore needs the absolute minibatch noise covariance at the run's batch size, not the scale of $H$.

**Stability.** The minimizer must also respect $\varepsilon\lambda_{\max}\ll1-\beta$ (A6). When the slow modes
dominate, the minimizer is pushed to that constraint, and the tuned learning rate is then set by stability, not by
Proposition 7.

**Steady state.** Mid-training the fast modes have had many relaxation times. Take $\gamma_i\approx0$ on every fast
mode, which holds when their minima do not move and $\bar G$ is taken at $\bar X$, so their stationary cost is already
paid. In that regime $J$, with $A$ evaluated at the same $\bar G$, has no fast-mode progress to over-credit.

Section 5c treats a fast-mode gradient that persists, on which $J$ credits progress that only maintains a standing lag.
Proposition 7 matters for horizons that start before the fast modes relax. A horizon that starts mid-training
replaces (A11) by

$$\operatorname{Var}z_i(t)=\operatorname{Var}_{0,i}\,e^{-2\varepsilon\lambda_it}+\tfrac{\varepsilon c}{2}\,\omega_i(\varepsilon t),$$

with $\operatorname{Var}_{0,i}$ the variance of $z_i$ at the start of the horizon.

**Ranking object.** Two rules are ranked by the model-level tuned loss, which replaces the per-factor step size of
(A10) by one learning rate shared by all factors $X$:

$$L^\star_{t_{\rm h}}:=\min_{\mathrm{lr}>0}\sum_X\mathcal L_X\bigl(\varepsilon_X(\mathrm{lr})\bigr),\qquad\varepsilon_X\propto\frac{s_{\rm pair}}{\|f(n_X)\|_F},\quad s_{\rm pair}\propto\mathrm{lr},$$

with $\mathcal L_X$ the loss change of Proposition 7 for factor $X$. The prediction is the sign of
$L^\star_{t_{\rm h}}(\text{cand})-L^\star_{t_{\rm h}}(\Phi)$.

- $J$ is the steady-state limit of $L^\star_{t_{\rm h}}$ only when every fast mode has relaxed ($\gamma_i\approx0$,
  no moving valley) and the stationary cost $J$ charges the slow modes is negligible. Reading $J$ as a ranking of
  tuned losses then uses (A7).
- $J_{\rm tot}$ of Section 7 is the model-level ratio, and it ranks tuned losses only under (A7-tot).
- A cross-factor cost common to both rules, as the paired test behind (A0) found, cancels in the difference of the two
  values of $L^\star_{t_{\rm h}}$. It does not cancel in the ratios $J$ or $J_{\rm tot}$, whose denominators it
  enters.

## 5c. Moving valley

Proposition 7 treats the gradient on a fast mode as a one-time drop still to be collected. Mid-training the averaged
iterate has had many relaxation times to collect it, so a gradient that persists there must be regenerated. This
section models the regeneration as a moving minimum.

Write one mode with gain $\mu$ (its entry of $P$), curvature $h$ and step size $\varepsilon$, and let its minimum move
at speed $u$ per step:

$$L=\tfrac12h\,(x-x^\star_t)^2,\qquad x^\star_t=x^\star_0+ut .$$

(M1)–(M3) of Section 2 state the assumptions on $u$.

**Proposition 8 (tracking lag).** Under (M1)–(M3), (A1), (A6), (A8) and the linear step of Proposition 2, let
$\delta^{\rm lag}_t:=x_t-x^\star_t$, with $\mu$ taken from the self-consistent $A$. Its stationary mean is
$\bar\delta^{\rm lag}=-u/(\varepsilon\mu h)$, and the mean gradient at the averaged iterate, the standing lag loss
and the fluctuation cost of the mode are

$$g=h\bar\delta^{\rm lag}=-\frac{u}{\varepsilon\mu},\qquad L_{\rm lag}=\tfrac12h\bigl(\bar\delta^{\rm lag}\bigr)^2=\frac{g^2}{2h},\qquad F=\frac{\varepsilon c}{4}\,\mu h .$$

The self-consistency arises because the lag gradients enter $S^2$, so $A$ and the lag are solved together. In
coordinates with $Y=I$ and $C_r=I$, with $\bar G$ the matrix of lag gradients,

$$\bar G=-\frac{A^{-1}V}{\varepsilon},\qquad A^2=\frac{I-VV^\top/\varepsilon^2}{\tau},$$

which has a solution only under the speed limit (M3).

*Derivation.* $\delta^{\rm lag}_{t+1}=(1-\varepsilon\mu h)\delta^{\rm lag}_t-u-\varepsilon\mu\,\xi_t$, and the stationary
mean follows. The fluctuation about $\bar\delta^{\rm lag}$ is the one of Lemma 4. For the matrix form, the stationary
mean step $-\varepsilon A\bar G$ equals the motion $V$, and substituting $\bar G$ into $A^{-2}=\bar G\bar G^\top+\tau I$
gives $A^2$. ∎

The persistent gradient $g$ does not depend on $h$, and $u=\varepsilon\mu|g|$ identifies the speed from the measured
gradient at the averaged iterate. The term $g^2/(2h)$ of Proposition 7 is therefore a loss paid at every step, not a
drop still to come.

**Corollary 9 (optimal fast-mode gain).** Under the assumptions of Proposition 8 and at fixed $u$, $L_{\rm lag}+F$ is
minimized over $\mu$ at

$$(\varepsilon\mu)^3=\frac{4u^2}{c\,h^2},\qquad\text{where}\qquad L_{\rm lag}=\tfrac12F .$$

*Proof.* Setting the derivative to zero,

$$L_{\rm lag}=\frac{u^2}{2\varepsilon^2\mu^2h},\qquad\partial_\mu(L_{\rm lag}+F)=-\frac{u^2}{\varepsilon^2\mu^3h}+\frac{\varepsilon ch}{4}=0,$$

and substituting the root into $L_{\rm lag}$ and $F$ gives both claims. ∎

A mode with $L_{\rm lag}<\tfrac12F$ at the current gain is fluctuation-dominated and gains from a smaller $\mu$, and
one with $L_{\rm lag}>\tfrac12F$ is lag-dominated and gains from a larger $\mu$. Two restrictions apply.

- Under the polar step $\mu$ is not free per mode, since $A$ and the scale-free comparison set it jointly. Corollary
  9 applies as stated only to rows with $\rho_k\ll1$, where $A\approx(\tau C_r)^{-1/2}$ does not depend on the lag.
- When the minimum moves with the river (M1), $u=u(Y)$ depends on the metric through $v_{\rm river}$, so "fixed $u$"
  holds only within one metric.

**Other sources of a persistent gradient at $\bar X$.** Three sources produce a gradient at the averaged iterate on a
fast mode, and they differ in signature, in how $g$ scales and in the data that separates them.

| source | signature | scaling of $g$ | data needed |
|---|---|---|---|
| (a) moving minimum, including a curved river (the direction of $g$ rotates with the river direction) | stable sign across averaged iterates further apart than $\tau_{\rm rel}$, and drift of $\bar X$ along the mode equal to $\varepsilon\mu\lvert g\rvert$ | $g\propto1/\mathrm{lr}$ at a fixed external $u$, and independent of lr when $u$ comes from the river | per-mode $\mu$ and $h$ from $P^{1/2}HP^{1/2}$, and averaged iterates at spacing beyond $\tau_{\rm rel}$ |
| (b) averaging window shorter than $\tau_{\rm rel}$ | zero mean across averaged iterates, decorrelating as $e^{-\Delta t/\tau_{\rm rel}}$ | $g$ shrinks as the averaging window grows | averaged iterates at spacings below and above $\tau_{\rm rel}$ |
| (c) non-quadratic loss | $\nabla L(\bar X)$ differs from the time-averaged gradient at the iterates by $\tfrac12\nabla^3L[\Sigma]$ | $g\propto\mathrm{lr}/\text{batch size}$ | runs at two learning rates or two batch sizes |

Section 7 states what these sources imply for the two rules.

## 5d. A gain that varies over time

Each rule rebuilds $Y$, hence $\mu$, at every step. Write

$$\mu_t=\bar\mu\,(1+\eta_t),\qquad\mathbb E\eta_t=0,\qquad\operatorname{Var}\eta_t=\sigma_\eta^2\ll1 .$$

Let $r_\eta(j)$ be the autocorrelation of $\eta$ at lag $j$, $\tau_\eta$
its correlation time, and $\tau_{\rm rel}=1/(\varepsilon\bar\mu h)$ the relaxation time of the mode.

**Proposition 10 (cost of a varying gain).** Under (M1)–(M3), (A1), (A6) and (A8), to second order in $\eta$, the two standing costs of Proposition 8 grow as follows.

| regime | fluctuation cost | lag loss |
|---|---|---|
| jitter, $\tau_\eta\ll$ momentum window | $F\,(1+\nu\sigma_\eta^2)$ | $L_{\rm lag}$ |
| fast variation, momentum window $\ll\tau_\eta\ll\tau_{\rm rel}$ | $F\,(1+\sigma_\eta^2)$ | $L_{\rm lag}$ |
| slow variation, $\tau_\eta\gg\tau_{\rm rel}$ | $F$ | $L_{\rm lag}\,(1+3\sigma_\eta^2)$ |

*Derivation.*

- For $\tau_\eta\ll\tau_{\rm rel}$ the variance $\sigma^2_t$ of the mode decays at the rate $2\varepsilon\mu_th$ and is fed by
  the zero-frequency power of $\varepsilon\mu_t\zeta_t$. Averaging the decay over $\eta$ at fixed $\sigma^2_t$ gives the
  rate $2\varepsilon\bar\mu h$.
- With $R$ the filter autocorrelation of Section 3, the source and its excess over the constant-gain source are

$$\text{source}=\varepsilon^2ch\bar\mu^2\sum_jR(j)\bigl(1+\sigma_\eta^2r_\eta(j)\bigr),\qquad\text{excess}=\sigma_\eta^2\sum_jR(j)\,r_\eta(j),$$

  using $\sum_jR(j)=1$.
- When $\eta$ is constant over the momentum window, $r_\eta\approx1$ on the support of $R$ and the excess is
  $\sigma_\eta^2$. When $\eta$ is white, $r_\eta(j)$ vanishes off $j=0$ and the excess is $R(0)\sigma_\eta^2=\nu\sigma_\eta^2$.
  The lag responds to the mean gain only.
- Slow variation: both quantities follow $\mu_t$ quasi-statically. $F\propto\mu_t$ averages to $F$, and
  $L_{\rm lag}\propto\mu_t^{-2}$ averages to

$$L_{\rm lag}\,\mathbb E(1+\eta)^{-2}=L_{\rm lag}(1+3\sigma_\eta^2)+O(\eta^3).$$

∎

For an Ornstein–Uhlenbeck $\eta$ with correlation time beyond the momentum window, the intermediate regime is

$$L_{\rm lag}=L_{\rm lag,0}\,(1+3\sigma_\eta^2\chi),\qquad F=F_0\Bigl(1+\sigma_\eta^2\,\frac{\tau_{\rm rel}}{\tau_{\rm rel}+2\tau_\eta}\Bigr),\qquad\chi:=\frac{\tau_\eta}{\tau_\eta+\tau_{\rm rel}},$$

with the last two table rows as its limits.

A slowly wandering gain is free for the fluctuation and costs through the lag, and a jittering gain does the opposite.
Per-instant criteria see neither, since both depend on the statistics of $\mu_t$ along the path.

## 5e. The D–tracker feedback loop

The full-$\Phi$ diagonal depends on the tracker's $N$, which is fitted in coordinates whitened by that diagonal, so
the two form a closed loop. The candidate's diagonal is external. Two results bound what the loop can do.

**Identity (correlation form).** While the damping guard is inactive, $D_j=m_j/N_{jj}$ gives

$$Y_\Phi=m^{-1/2}\,\tilde N^{-1}\,m^{-1/2},\qquad \tilde N:=\operatorname{diag}(N)^{-1/2}\,N\,\operatorname{diag}(N)^{-1/2},$$

so the full-$\Phi$ diagonal is the raw running diagonal $m$ and the tracker enters only through the correlation matrix
$\tilde N$.

**Linearized loop.** At the population fixed point under a stationary second moment, the full-$\Phi$ Jacobian has
eigenvalues at or near one only along gauge directions, the rescaling $(D,K,\ell)\to(cD,K/c,\ell/c)$ and near-gauge
directions of coordinates absorbed into the span of $U$, which leave $Y$ unchanged. Its slowest mode that moves $Y$ is
no slower than the candidate's.

Simulating both rules' update equations with independent blocks reproduces the
smoother full-$\Phi$ diagonal and its positively correlated increments (a start-up transient), but not a larger
motion of $Y$.

**Measured decomposition.** On the same momenta, with Φ's correlation part $\tilde N_\Phi$ held, swapping the diagonal
($m$ against $q$) changes the step-to-step motion of $Y$ along the momentum by at most two percent; with the
candidate's correlation part held it changes it by 11–17% on v_proj B (`results/alt_drift/derivation.md:339-340`).
Swapping $\tilde N_\Phi$ for the candidate's removes the whole excess on every factor measured (6 sides, candidate
trajectory, lr 0.05).

The extra
motion of $Y_\Phi$ therefore lives in the full-$\Phi$ tracker's correlation structure, and its production driver is
not one the independent-block analysis contains.

**Which part of the correlation moves.** On the same dumps, rotation of $U$ carries almost all of the motion of
$Y_\Phi$ (changes of $K$ and $\ell$ are 0.7–5% of it). For the candidate, $K$ and $\ell$ carry 44–48% of the $U$ part on
q_proj, about 9% on v_proj and 6% on down_proj (`results/alt_drift/derivation.md:362-367`). Two mechanisms were tested and refuted.

- Re-expressing the full-$\Phi$ state by each step's change of diagonal (the candidate's rebase) leaves the motion of
  $Y_\Phi$ unchanged to within one percent, so the absent rebase is not the cause.
- The full-$\Phi$ whitening does not narrow the eigenvalue gap at the edge of the tracked set but widens it, and the
  motion is not concentrated on high-leverage coordinates.

What differs is the dynamic range of the tracked spectrum: $K_{\max}/\ell$ is several times the candidate's on the
down-projection sides and tens of times on the query-projection sides. On the down- and value-projection sides $U$
rotates about as much under both rules, and the larger contrast turns the same rotation into a larger change of $Y$.

On the query-projection sides the candidate's whitened spectrum is nearly flat and its $U$ barely moves, while the
full-$\Phi$ $U$ also rotates several times more. Whether this motion costs loss is the question of Proposition 10,
which needs its correlation time.

## 5f. Optimal gain per mode and the signal-to-noise of the drift

This section derives the gain that minimizes the loss after the horizon, mode by mode, and states the measurement
that tests whether the inverse second moment $T^{-1}$ is that optimum.

**Setting.** Work in an eigenbasis of the curvature $H$ of one factor, mode $i$ with curvature $h_i$, persistent mean
gradient $g_i$ at the averaged iterate, and noise variance $ch_i$ per gradient under (A6). Let $\mu_i$ be the gain the
metric applies along the mode and define the per-gradient signal-to-noise ratio of the mode and its horizon-scaled form

$$\mathrm{SNR}_i:=\frac{g_i^2}{c\,h_i},\qquad a_i:=4\,\mathrm{SNR}_i\,t_{\rm h}.$$

- **(S1) Shared eigenbasis.** The metric's gain is diagonal in the eigenbasis of $H$, so modes do not mix. Status: an
  approximation; for a real metric $\mu_i$ is read as the Rayleigh quotient of the gain along the eigenvector.
- **(S2) Noise-dominated rows.** Every row has $\rho_k\ll1$, so $A\approx(\tau C_r)^{-1/2}$ does not depend on $\bar G$
  and the gains are free up to one common scale. Status: measured (median $\rho_k$ well below one on every factor).
- **(S3) Consumable gradient.** The persistent gradient $g_i$ measured at the start of the horizon is the initial
  gradient of a fixed quadratic, which the mode consumes as it relaxes. Status: assumed.
  - If the mode's minimum moves instead (Section 5c), the condition $L_{\rm lag}=\tfrac12F$ gives $\mu_i^\star=4\,\mathrm{SNR}_i/(\varepsilon h_i)$ at every
  $a_i$, without the logarithmic cap below, which departs from $T^{-1}$ more strongly.

**Proposition 11 (optimal gain).** Under (S1), (S2), (S3) and the finite-horizon assumptions of Section 5b, write $x_i:=2\varepsilon\mu_ih_it_{\rm h}$.
The loss contribution of mode $i$ after $t_{\rm h}$ steps is

$$L_i=\frac{c}{8t_{\rm h}}\bigl(1-e^{-x_i}\bigr)\bigl(x_i-a_i\bigr),$$

minimized at the root $x^\star(a_i)$ of

$$e^{x}+x=1+a_i,\qquad\text{so that}\qquad \mu_i^\star=\frac{x^\star(a_i)}{2\varepsilon h_it_{\rm h}} .$$

*Derivation.* By Proposition 7 with $\gamma_i^2=\mu_ig_i^2$ and $\lambda_i=\mu_ih_i$,

$$\begin{aligned}
L_i&=-\frac{g_i^2}{2h_i}\,\omega_i+\frac{\varepsilon c}{4}\mu_ih_i\,\omega_i,\qquad\omega_i=1-e^{-x_i}
&&\text{Proposition 7}\\
&=\frac{c}{8t_{\rm h}}\,\omega_i\,(x_i-a_i)
&&\frac{\varepsilon c}{4}\mu_ih_i=\frac{c\,x_i}{8t_{\rm h}},\quad\frac{g_i^2}{2h_i}=\frac{c\,a_i}{8t_{\rm h}}\\
\partial_xL_i=0&\iff e^{-x}(x-a_i)+1-e^{-x}=0\iff e^{x}+x=1+a_i
&&
\end{aligned}$$

and the root is unique since the left side increases in $x$. ∎

The two limits give the inverse-curvature metric and its signal-to-noise correction.

| regime | $x^\star$ | optimal gain $\mu_i^\star$ |
|---|---|---|
| $a_i\ll1$ (signal accumulates slowly against the noise) | $a_i/2$ | $\mathrm{SNR}_i/(\varepsilon h_i)$ |
| $a_i\gg1$ | $\log a_i$ to leading order | $\log(4\,\mathrm{SNR}_it_{\rm h})/(2\varepsilon h_it_{\rm h})$ |

Since $T\propto H$ under (A6), the inverse second moment applies $\mu_i\propto1/h_i$. Proposition 11 multiplies that by
$x^\star(a_i)$, which grows with the mode's signal-to-noise ratio, linearly for $a_i\ll1$ and logarithmically for
$a_i\gg1$. So $T^{-1}$ is optimal exactly when $x^\star(a_i)$ is the same on every mode, and a metric that applies
$T^{-1}$ accurately over-shrinks the modes whose signal-to-noise ratio is above the average. The conclusion depends on
the horizon through $a_i$: a longer horizon or a larger batch raises every $a_i$ and moves the optimum toward
$T^{-1}$.

**Corollary 12 (shortfall of a metric).** A metric with gains $\mu_i$ falls short of the optimum by

$$\Delta L(\mu)=\min_{\varepsilon}\sum_iL_i(\mu_i)-\sum_iL_i(\mu_i^\star)\;\ge0,$$

with the common scale minimized because the learning rate is tuned. Comparing $\Delta L$ for the two rules' gains
predicts both the sign and the size of the loss gap, in units of $c$, from per-mode $h_i$, $\mathrm{SNR}_i$ and $t_{\rm h}$
alone.

**Restrictions found in audit.**

- Under the polar step the modes are pairs (row $k$, column $j$) with gain $\mu_{kj}=\alpha_ky_j$, where
  $\alpha_k$ comes from $A\approx(\tau C_r)^{-1/2}$ and is fixed by the noise, so a metric chooses only the column gains
  $y_j$. The reachable optimum solves, per column, $y_j^\star=\arg\min_y\sum_kL_{kj}(\varepsilon\alpha_ky)$, and $T^{-1}$ is
  optimal within that family when the distribution of $a_{kj}$ over $k$ is the same for every column $j$.
- (S3) holds only on slow modes ($\tau_{\rm rel}\gtrsim t_{\rm h}$). On fast modes the gradient that persists is the
  moving-valley lag of Section 5c, which depends on the measuring rule's own gain. There the rule-independent input is
  the valley speed $u=\varepsilon\mu|g|$, and the update from the current gain $\mu_0$ is
  $\mu^\star/\mu_0=(2L_{\rm lag}/F)^{1/3}$.
- The common scale in Corollary 12 must be the shared learning rate at model level, as for $L^\star$ in Section 5b, not a
  per-factor minimum.
- Modes with no signal take zero optimal gain and contribute pure cost, so they dominate $\Delta L$ and their
  bias-corrected signal estimates control it. At production signal-to-noise most signal modes have $a_i\gg1$, where
  $x^\star$ varies only logarithmically, so the shortfall of $T^{-1}$ may be small.
- Which rule applies the flatter gain profile along the curvature modes is an empirical question. The diagonal
  reweighting of Section 7 gives the full-$\Phi$ rule more gain on high-leverage coordinates, while its larger tracked
  contrast gives it less gain along the top tracked directions.

**The measurement this licenses.** Each input must be free of the restoring force and of the noise.

- $h_j$ and the eigenvectors: the sampled-target Fisher of the factor at a checkpoint.
- The noise $ch_j$: the variance of the raw minibatch gradient projected on mode $j$, which also tests (A6).
- The persistent signal $g_j^2$: the product of the two half-window means of the raw minibatch gradient projected on
  the fixed eigenvectors, unbiased for a constant drift and pooled over modes in curvature bins. The raw gradient is
  used, not the momentum, whose noise is correlated over the momentum window.
- The gains $y_j$ for each rule: the Rayleigh quotient of its metric along each eigenvector.

**Predictions on record.**

1. The pooled signal is nonzero in most curvature bins.
2. The projected gradient variance is proportional to $h_j$ within its sampling error.
3. The sign of $d\log\mathrm{SNR}/d\log h$ is measured. A positive sign makes the reachable optimum flatter than
   $T^{-1}$ and a negative sign steeper.
4. The rule whose measured gain profile $y_jh_j$ lies closer to the optimum of item 3 has the smaller model-level
   shortfall, and the difference matches the measured gap in sign and within a factor of three.

## 5g. River speed under a metric misaligned with the valley

Sections 5c–5f treat each mode separately. This section asks how fast the averaged iterate moves along a valley when
the metric's eigenbasis is not that of the curvature, the case of a valley that turns faster than the metric's memory.

**Setting.** Let $\hat t\in\mathbb R^d$ (unit) be the river direction, $N\in\mathbb R^{d\times k}$ (orthonormal, $N^\top\hat
t=0$) the stiff subspace with curvature $H_N\succ0$, and
$$L(w)=\tfrac12(N^\top w)^\top H_N(N^\top w)-s\,\hat t^\top w,\qquad w_{t+1}=w_t-\varepsilon M\nabla L(w_t),$$
with $M\succ0$ the linear map of Proposition 2 held fixed. Write $M_{tt}=\hat t^\top M\hat t$, $M_{tN}=\hat t^\top MN$,
$M_{NN}=N^\top MN$.

**Proposition 13 (river speed).** If $\varepsilon M^{1/2}NH_NN^\top M^{1/2}\prec2$, the stiff coordinates converge and the
loss falls at the rate
$$R=-\frac{\Delta L}{\text{step}}=\varepsilon s^2\bigl(M_{tt}-M_{tN}M_{NN}^{-1}M_{Nt}\bigr)=\frac{\varepsilon s^2}{\bigl[(P^\top MP)^{-1}\bigr]_{tt}},\qquad P=[\hat t,N].$$
$R$ does not depend on $H_N$. A metric aligned with the valley ($M_{tN}=0$) gives $R=\varepsilon s^2M_{tt}$ whatever gain
it puts on $N$; misalignment costs the fraction $M_{tN}M_{NN}^{-1}M_{Nt}/M_{tt}$.

*Derivation.* At the fixed point of the stiff coordinates $u=N^\top w$ the step has no $N$ component,
$N^\top M(NH_Nu-s\hat t)=0$, so $H_Nu=sM_{NN}^{-1}M_{Nt}$. The velocity is $v=\varepsilon M(s\hat t-NH_Nu)$ and
$R=s\hat t^\top v$, which is the Schur complement. The second form is the block-inverse identity. Checked numerically
($d=12$, $k=3$, random $M$): simulated $R$ and the formula agree to $10^{-13}$. ∎

**The curved-valley toy as the two-dimensional case.** With $L=\tfrac h2(y-c(x))^2-sx$, metric $\mathrm{diag}(1,g)$ in
the $(x,y)$ frame and local floor slope $c'$ (the tangent of the angle between the floor and the metric's flat axis),
Proposition 13 gives
$$R=\frac{\varepsilon s^2g}{g+c'^2},\qquad r^\star=y-c(x)=-\frac{c's}{h(g+c'^2)},\qquad\text{stable iff }\varepsilon h(g+c'^2)<2 .$$

| regime | offset $r^\star$ | speed $R$ | mean gradient at $\bar w$ |
|---|---|---|---|
| slow turning, $g\gg c'^2$ | $\approx-c's/(hg)$, grows as $g$ falls | $\approx\varepsilon s^2$, gain-free | mostly along the flat axis |
| fast turning, $c'^2\gg g$ | $\approx-s/(hc')$, gain-free | $\approx\varepsilon s^2g/c'^2$, $\propto g$ | mostly along the metric's stiff axis |

Only the fast-turning regime makes the damped gain cost speed. Its signatures, against two rules that differ in the
gain $g$ on the stiff span:

- (V1) equal mean-gradient energy at $\bar w$ in the stiff span ($r^\star$ gain-free), where slow turning or a minimum
  moving at an external speed (Proposition 8, $g\propto1/\mu$) predicts the ratio $(g_{\rm cand}/g_\Phi)^2$;
- (V2) the mean gradient sits in the metric's (stale) damped span more than in the current top-curvature span, and the
  two spans overlap less than their split-half estimation floor;
- (V3) at higher learning rate the stability bound binds first for the larger gain, so the more damped rule can lead
  early.

**Status.** (V3) matches the short pairs: Φ leads at step 100 by 0.0062 at lr 0.13, by 0.0023 at lr 0.08 and not at
lr 0.05 (`results/dmm_short/{lr13,set,lr05}_{phi,cand}.out`). (V1) at step 1000 does not discriminate, because the two
rules' gain profiles have converged by step 750 (slope of $\log(y_jh_j)$ on $\log h_j$, all 38 sides: Φ 0.53, cand 0.71
at step 250; 0.49, 0.50 at step 750; `results/reaudit/aggregate_all.json`).

Measured on each rule's own run at $\bar w$ over the 40 iterates after the checkpoint, 38 of 224 factors (32 of them
q_proj), at the **untuned lr 0.05** (the tuned optimum of this recipe family on this schedule is 0.12; at lr 0.05 the
eval gap closes to +0.00003 by step 9000). Exploratory only; the same reads at lr 0.12 are being rerun
(`results/t_vs_gn/redo_driver.sh`; audit `results/reaudit/conclusions_audit.md` rows 35–40)
(`results/t_vs_gn/lag_driver_step.sh`, `lag250_finish.sh`, `stale_span.py`):

| quantity | step 250 | step 1000 |
|---|---|---|
| $E_{\rm span}(\Phi)/E_{\rm span}(\text{cand})$, summed over sides | 1.11 | 1.03 |
| same, q_proj A (16 sides) | 0.79 | 0.89 |
| fraction of mean-gradient energy in the current top-$k$ curvature span: q and down sides; v_proj B; up_proj B | 0.90–0.97; 0.66–0.71; 0.52–0.54 | 0.90–0.97; 0.66–0.71; 0.52–0.54 |
| Φ: $f_m$ vs $f_c$, q_proj A; overlap vs floor | 0.949 vs 0.955; 0.81 vs 0.86 | 0.947 vs 0.950; 0.85 vs 0.87 |
| cand: $f_m$ vs $f_c$, q_proj A; overlap vs floor | 0.928 vs 0.956; 0.63 vs 0.83 | 0.957 vs 0.960; 0.83 vs 0.85 |
| $L(\bar w)$ Φ − cand; $F$ Φ − cand | +0.0017; −0.00005 ± 0.0005 | +0.0012; +0.0002 |

- (V1): unknown. The summed ratio mixes each rule's own span, is a sum over a q-heavy subset, and the group ratios run
  0.79–1.12 (q_proj A 0.79, q_proj B 1.12); the gain-profile slopes it was set against come from the candidate's
  trajectory only, and the source of the "1.9" threshold is not recorded.
- (V2), per side only: on q_proj A Φ's damped span tracks the current curvature span to within the estimation floor at
  both steps while the candidate's is staler at step 250 (0.63 against 0.83). On q_proj B both rules' spans fall below
  the floor at both steps (Φ 0.62 vs 0.72, cand 0.62 vs 0.72 at 250), so (V2) does not separate the rules there.
- Whether the minimum moves along the stiff directions at a speed set by the run's own gain is untested: the
  signature in 5c (drift of $\bar w$ along the modes equal to $\varepsilon\mu|g|$) has not been measured.

## 5h. The level and the implicit curvature penalty

The rules differ mainly in the contrast $\lambda_i=K_i/\ell$ between the tracked span and the complement: polon deploys
$\ell=1$ in its correlation coordinates (`lora_playground/optim.py:6803`), the candidate the PPCA level
$\ell=(d-\sum_iK_i)/(d-k)$ (0.2–0.9 by factor at step 1000), and full Φ a factor-analysis contrast stretched above
PPCA. With the level as the only change, polon's arm and the candidate's tracker agree at step 600 of the B16 pilot
(0.4655 vs 0.4655, same-seed rerun range 0.0002 at that step; `docs/notes/dside_session_handoff.md` §3), so the level,
not the update cadence or basis, is the axis that separates them.

**Observed pattern** (single seeds unless stated): the higher-contrast arm leads early and the lead shrinks or reverses
by the end of the schedule: dense − polon −0.0144 at step 500, +0.0003 at step 9000 (B16); Φ − candidate −0.0036 at
step 125, +0.0019 at step 1125 (B128, lr 0.20, all three lrs agree in sign); B16 finals at the tuned lr 0.12 order as
polon 0.34405 < candidate 0.34546 < Φ 0.34606 (σ_AdamW 0.0017 at step 9000).

**Proposition 14 (where the level puts the implicit penalty).** Assume (a) $C=cH$ (§2, (A1)/(A6)), (b) the SDE regime,
(c) a stationary fluctuation covariance in every direction, (d) the linearized step with a fixed step norm under
noise-dominated gradients. In the rule's correlation coordinates let $Y=UK^{-1}U^\top+\ell_{\rm dep}^{-1}P$,
$P=I-UU^\top$, with curvature $h_i\propto K_i$ on the span and $h_b\propto\ell_{\rm true}$ on the complement, and
$\rho=\ell_{\rm true}/\ell_{\rm dep}$. Then
$$\Sigma=\tfrac{\varepsilon c}{2}Y\ \ (\text{exact for any }Y\text{ under (a)}),\qquad
R=\tfrac12\langle H,\Sigma\rangle=\tfrac{\varepsilon c}{4}\langle H,Y\rangle\propto k+(d-k)\rho ,$$
and with $\varepsilon\propto(\operatorname{tr}YCY)^{-1/2}$ and $d-k\gg k$ the total penalty is
$R\propto\sqrt{(d-k)\,\ell_{\rm true}}$, independent of the level. The level sets only the share on the tracked span,
$$s=\frac{k}{k+(d-k)\rho}.$$
*Derivation.* Substituting $\Sigma=\tfrac{\varepsilon c}{2}Y$ into $YH\Sigma+\Sigma HY=\varepsilon YCY$ with $C=cH$ gives an
identity. The two blocks of $\langle H,Y\rangle$ are $\sum_{i\in U}h_i/K_i\propto k$ and $(d-k)h_b/\ell_{\rm dep}\propto(d-k)\rho$;
$\operatorname{tr}YHY\propto k/\bar K+(d-k)\rho^2/\ell_{\rm true}$ is bulk-dominated. ∎

Less contrast ($\rho<1$, polon) moves implicit regularization from the flat bulk onto the sharp directions: their
fluctuations, which carry the penalty, scale with their gain. High contrast suppresses those fluctuations and with them
the pressure against sharpening at the top of the spectrum. The same reallocation moves step budget from the bulk to
the sharp directions, which is the early cost of low contrast.

**Assumption ledger.** (a) measured per side at a pilot checkpoint (memory note `project_t_vs_gauss_newton`); (b)
measured far below the edge at B16 (§2 (A6), pilot); (c) assumed, and the weakest: slow bulk directions may not
equilibrate within the horizon, which shrinks the bulk term and raises $s$; (d) inherited from Proposition 2, known to
be approximate for the polar step ((A9)).

**Status: refuted as the explanation of the level's effect.** The share $s$ does move as stated (lr 0.12, own runs,
38 sides, held-out $T$; `results/t_vs_gn/penalty_share.py`: at step 500 q_proj A $s$ = 0.125 (Φ), 0.145 (candidate),
0.314 (candidate's state with $\ell:=1$); q_proj B 0.131, 0.134, 0.259), but the prediction that follows from it fails,
and so does assumption (d).

1. *Prediction: the lower-contrast arm has a lower top Hessian eigenvalue.* The candidate with $\ell:=1$ as the only
   change against the candidate. Each cell is $\lambda_1$ of the merged-weight Hessian at the raw checkpoint of the
   rule's own lr-0.12 run (all 112 modules, 20 Lanczos steps, Ritz residual ≤ 1e-9, one batch set of 16 sequences);
   ratio = $\ell{=}1$ / candidate, below 1 = the $\ell=1$ arm is flatter
   (`results/t_vs_gn/sharp_merged_{cand,l1}_raw{500,1000,2000}_l1cmp_defl.json`; candidate step 2000 set A from
   `sharp_merged_cand_raw2000_defl.json`).

   | step | set | candidate | $\ell=1$ | ratio |
   |---|---|---|---|---|
   | 500 | A | 270.7 | 273.7 | 1.011 |
   | 1000 | A | 312.7 | 332.9 | 1.064 |
   | 2000 | A | 355.1 | 354.4 | 0.998 |
   | 2000 | B | 345.8 | 357.5 | 1.034 |

   The spread between batch sets at one point and rule is 0.4% (candidate) and 1.0% (Φ) at $\bar w$ of step 500. The
   $\ell=1$ arm is never flatter and is sharper in two of four cells.
2. *Φ against the candidate* (the higher-contrast arm; `results/t_vs_gn/sharp_merged_table.py`): $\lambda_1$ ratio Φ /
   candidate 1.095 ($\bar w$ of step 250, set A), 1.064 and 1.070 ($\bar w$ of step 500, sets A, B), 1.027 (raw step
   2000); deflated trace ratio 1.013±0.008, 1.036±0.012, 0.981±0.010, 1.006±0.009. The $\lambda_1$ direction is the one
   Proposition 14 predicts, but Φ also differs from the candidate in its D-step, so the pair does not isolate the level.
3. *Assumption (d) fails.* At step 250 of the candidate's run (38 sides) the linearized step predicts a first-order
   progress of 1.2e-3 per step against 1.5e-5 measured ($-\langle G,\Delta w\rangle$ over the 39 continuation steps,
   $G$ the mean gradient at $\bar w$). The per-step first-order progress is not constant but ramps linearly from
   −1.0e-4 to +1.25e-4 across the window (step 500: −7e-5 to +8.7e-5); the d-side Gauss–Newton $H_d$ of this note
   accounts for 7% of the ramp's slope, and the gradient changes over the window by 1.70 times its mean. The wall energy
   $L(w_{290})-L(\bar w)$ = 0.0100 (whole network, paired 50 batches) against $\tfrac12\langle H_d,\Sigma\rangle$ = 8e-6
   on the 38 sides, with $\Sigma$ the detrended jitter of the iterates (`results/t_vs_gn/step_model.py`,
   `ramp_curv.py`, `ramp_grad.py`, `prog_noise.py`).
4. *Full length.* The candidate with $\ell=1$ at B16, lr 0.12, step 9000: 0.34478, against the candidate 0.34546 and
   polon 0.34405 (σ_AdamW 0.0017 at step 9000; one seed each). Its lr is not yet bracketed (runs at 0.08 and 0.19).

The bulk carries 0.69–0.83× the tracked span's persistent signal-to-noise (q, down, up; `snr_bulk.py`), a separate
first-order reason for less bulk gain, of size about a 1.3× higher level, short of polon's pin.

## 6. Momentum

Momentum enters only through $\nu$, which sets the noise level $\tau$ that the polar map's normalization sees. Every
$\rho_k$ is proportional to $1/\nu$.

- If $\rho_k\gg1$ for every $k$, then $w_k\approx\sqrt{c_k/\rho_k}$ and
  $J\approx\nu\sum_k\sqrt{c_k\rho_k}/\sum_k\sqrt{c_k/\rho_k}$, which does not depend on $\nu$.
- If $\rho_k\ll1$ for every $k$, then $J\approx\nu\sum_k\sqrt{c_k}\rho_k/\sum_k\sqrt{c_k}$, which does not depend on
  $\nu$ either.
- Only a spectrum of $\rho_k$ that straddles one makes $J$ depend on $\nu$, through the weights $w_k$.

So momentum does not change the fluctuation cost through the noise it averages (Lemma 4). It changes which row
directions the polar map treats as signal.

## 7. What the result says about the compared rules

Both rules use the family of Section 1b and differ in the diagonal $D$.

- The candidate takes $D=q$, so its whitened diagonal is near one. The tracker keeps $\operatorname{tr}N$ equal to the
  whitened trace, so the mean of $N_{jj}$ over $j$ is one.
- $N_{jj}>1$ on coordinates of above-average leverage $\sum_i(K_i-\ell)U_{ji}^2$, and $N_{jj}<1$ on the rest.
- The full-$\Phi$ rule takes $D_j=m_j/N_{jj}$. Under (A13),

$$Y_\Phi=\Lambda\,Y_{\rm cand}\,\Lambda,\qquad \Lambda:=\operatorname{diag}\bigl(N_{jj}^{1/2}\bigr),$$

which up-weights high-leverage coordinates against low-leverage ones. Since $J$ and $L^\star$ are scale-free, only
this relative reweighting matters.

In the steady-state limit, by Proposition 5, the comparison is decided by how $\Lambda$ changes the row ratios
$\rho_k$, that is, by whether the mean gradient is more or less concentrated than the noise on the high-leverage
coordinates. The definitions of the rules do not fix that, so this note identifies the quantity that should rank the
rules and does not predict the outcome.

**What Sections 5c and 5d add.** By the relation $Y_\Phi=\Lambda Y_{\rm cand}\Lambda$, the full-$\Phi$ rule gives
relatively more gain to the high-leverage, high-curvature coordinates. Two predictions follow.

- By Corollary 9, the full-$\Phi$ rule loses on those modes if they are fluctuation-dominated at the run's gain,
  $L_{\rm lag}<\tfrac12F$, and wins if they are lag-dominated. The corollary applies only to rows with $\rho_k\ll1$,
  and with $u=u(Y)$ from (M1).
- Since the comparison is scale-free, the same reweighting takes relative gain off the low-leverage coordinates, so
  the prediction is the sum of $L_{\rm lag}+F$ over both sets at one shared step size.
- By Proposition 10, the rule whose gain wanders more pays $3\sigma_\eta^2L_{\rm lag}$ on its slowly varying part, and
  $\sigma_\eta^2F$ or $\nu\sigma_\eta^2F$ on its fast or jittering part.

**Measured change of $Y$.** The step-to-step change of $Y$ along the momentum is the scale-free

$$\mathrm{dY}_t:=\Bigl\|\frac{m_tY_{t+1}}{\|m_tY_{t+1}\|_F}-\frac{m_tY_t}{\|m_tY_t\|_F}\Bigr\|_F .$$

It was measured at one to eight times larger for the full-$\Phi$ rule than for the candidate, depending on the side,
with positively correlated increments of the log-diagonal.

**From a change of $Y$ to $\eta$.** For a mode with unit direction $x=e\,w^\top$ in $X$, the gain is
$\mu=\varepsilon\,(e^\top Ae)(w^\top Yw)$. Under $\rho_k\ll1$, $A\approx(\tau C_r)^{-1/2}$, and a change $\delta Y_t$
gives, to first order,

$$\eta_t=\frac{w^\top\delta Y_t\,w}{w^\top Y_tw}-\frac{\operatorname{tr}(\delta Y_t\,C_d)}{2\operatorname{tr}(Y_tC_d)}+\frac{\delta\varepsilon_t}{\varepsilon_t}.$$

$\mathrm{dY}_t$ aggregates the change over the momentum's direction and does not give $\eta$ per mode, which requires
this formula on saved metrics. Positively correlated increments rule out the Ornstein–Uhlenbeck relation between the
increment variance and $\sigma_\eta^2$, so $\tau_\eta$ must be measured directly from the autocorrelation $r_\eta$.

**The prediction this note licenses.** If the analysis explains ordering (3), then
$L^\star_{t_{\rm h}}(\text{cand})<L^\star_{t_{\rm h}}(\Phi)$ at the model level (Section 5b). The steady-state
shortcut is $J_{\rm tot}(Y_{\rm cand})>J_{\rm tot}(Y_\Phi)$, read under (A7-tot), with

$$J_{\rm tot}:=\frac{\sum_X\varepsilon_X\pi_{1,X}}{\sum_X\varepsilon_XF_{1,X}},\qquad\varepsilon_X\propto\frac{s_{\rm pair}}{\|f(n_X)\|_F},$$

which is free of the learning rate and of the scale of $Y$. Four requirements make the test able to fail in either
direction.

- $\bar G$, $C_r$ and $C_d$ are computed at an averaged iterate $\bar X$, the mean of the iterates over a window much
  longer than $\tau_{\rm rel}$ of the fastest modes considered.
- At a single checkpoint the restoring force $H\delta_t$ adds to $S^2$ a term of relative size about
  $\varepsilon\lambda/\nu$ against the noise term. It depends on the metric through $P$, so it does not cancel
  between the rules, and a window of $w$ steps reduces it by about $\tau_{\rm rel}/w$.
- $S^2$ is estimated without the plug-in bias $\mathbb E[\hat GY\hat G^\top]=S^2+\tfrac1n\operatorname{tr}(YC_d)C_r$
  of a mean over $n$ gradients, which adds the same amount to every $\rho_k$ and pushes the two values of $J$
  together. A split-half estimate $\operatorname{sym}(\hat G_1Y\hat G_2^\top)$ removes it.
- Per-factor $J$ is informative only where (A3) holds, so $d_{\rm eff}/r$ and the stable rank are reported alongside.

## 8. Open links

- The deterministic equivalent of the polar map for $r/d_{\rm eff}$ of order one (Remark 3).
- The row-side assumptions (A1), (A5) and (A6) on $C_r$ and $H_r$.
- (A7) and (A7-tot), which link $J$ and $J_{\rm tot}$ to the loss at a tuned learning rate. $L^\star_{t_{\rm h}}$
  needs neither, but it rests on (A9), which fails for $P$ under the polar step.
- The merged Frobenius rule couples the factors of a pair through $\varepsilon$, and the weights
  $\varepsilon_XF_{1,X}$ depend on the shape of $Y$ through $\|f\|_F$. $L^\star_{t_{\rm h}}$ and $J_{\rm tot}$
  account for both.
- The quasi-static and independence simplifications (A8), and the undelayed restoring force (A12).
- The production driver of the full-$\Phi$ tracker's extra motion, and its cost through Proposition 10 (Section 5e).

## Provenance

- Section 1b, the general and one-sided step: `lora_playground/optim.py`, docstring of `LowRankCurvatureWhitenLoRA`
  (`around line 5497`).
- Section 1b, the oi tracker and the diagonal step: `docs/notes/dside_metric_coherent.md`, `Sections 2 and 5`, rules
  (6a)–(6e) and application (7).
- Section 5e: `results/alt_drift/derivation.md` (Jacobian and simulation), `results/alt_drift/hybrid_grid.json`
  (decomposition), `results/alt_drift/ntilde_parts.json` (rotation, rebase counterfactual, spectra), on the
  dumps of `results/precond_noise/`.
- Section 1b, ordering (1): established in earlier project runs against DiMuon; the training runs behind it were not
  located in the result directories cited here.
  `results/t_vs_gn/lstar.log` reproduces it per side as a prediction, the per-factor tuned loss of the identity
  metric against the $T^{-1}$-type metrics.
- Section 1b, orderings (2) and (3): `results/dmm_short/set_polon.out`, `set_cand.out`, `set_phi.out`, eval loss at
  the last evaluation. The full-$\Phi$ variants `set_phi32.out`, `set_phi_i8.out` and `set_phi_gns.out` give gaps
  between 0.0011 and 0.0020.
- Section 2, (A0) paired step test: `results/t_vs_gn/cf_pair.log`.
- Section 2, (A1) and (A6) column side, $C_d$ against the sampled-target Fisher and $c$ per layer:
  `results/t_vs_gn/tables.md` (`Tables 1–3`), `results/t_vs_gn/t_vs_gn.json`.
- Section 2, (A5) column-side curvature against the direct curvature: `results/t_vs_gn/cf_dir.log`,
  `results/t_vs_gn/cf_all.log`.
- Section 2, (A6) step size against the edge: `results/t_vs_gn/edge.log`.
- Section 2, (A9) toy with exact polar steps: the script and output were not recorded with this note.
- Section 5, noise dominating $T$: `results/t_vs_gn/tables.md` (Table 1, mean-gradient share of the trace) and
  `results/snr_dir/analysis.txt`.
- Section 7, $\mathrm{dY}_t$ and the increment autocorrelation: `results/precond_noise/full_100_150.json`
  (`ratio_sh_over_main.dYv`, `dlogD_ac1`), defined in `results/precond_noise/analyze.py`.
