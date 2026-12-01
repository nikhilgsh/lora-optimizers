# Optimal d-side metric under the whole-network noisy-quadratic model

This note derives the d-side metric that minimizes the loss in the whole-network noisy-quadratic model of
`polar_step_flow.md` §5i, first for one step and then for a schedule, and checks the closed forms on a synthetic
quadratic of the same structure.

- For one step at a fixed step norm, under the myopic objective that charges injection without the drain, the optimal
  gain along a direction is its signal-to-noise ratio divided by a damped curvature (Proposition 1).
- With uniform signal-to-noise ratio and noise proportional to curvature the gain is the damped inverse
  $(T+\theta I)^{-1}$ of the second moment, and the damping $\theta$ grows as the learning rate falls.
- At small learning rate that damping diverges as $\theta\propto1/\varepsilon$ (Proposition 4), an artifact of the
  one-step objective. Section 11b gives the status of the design rule.
- The cross-layer noise cost enters each factor through one coherence per direction, a Rayleigh quotient of the
  other factors' output-space step kernel (Proposition 2).
- The optimum stays a per-factor damped inverse only when that coherence is flat across the factor's directions. The
  step-250 sign-flip data refute flat coherence, even with separate span and bulk values, so the cost is one global
  output-space quadratic form (Proposition 3b).
- Evaluated at each arm's own state, the one-step model's $\ell=1$/candidate ratios of noise cost and progress match
  the ratios realized over 40-step windows within about one standard error (Section 8). The first-order term at the
  window mean is mostly cancelled curvature and carries no progress ranking.
- Per-step progress and noise scores nonetheless cannot rank rules. They rank the candidate above polon at every
  scored state, while the candidate finishes behind polon in training, and the measured mean gradient they price as
  progress is mostly the restoring gradient of the noise floor (Section 8).
- If progress on a direction is consumed as the direction relaxes, the optimal gain is inverse curvature on directions
  with $\lambda E\gtrsim\tfrac12$ and proportional to signal-to-noise on slower ones (Proposition 6).
- Over a decay schedule the noise injected on fast directions drains, so noise alone asks for little contrast, for the
  whole coherent network as well as for one factor (Propositions 7 and 8).
- The top whole-network modes sit above the linearized momentum edge early in the decay: at step 500 of a linear decay
  from step 0 ($\eta\approx0.94$), both arms have $\varepsilon\lambda_{\max}=2.2\,z_c$, and the ratio falls with the
  decay to $0.12$–$0.17\,z_c$ by step 8500. The edge is shared by all factors along the coherent top mode
  (Proposition 9), and the stationary fluctuation of the linear step has a pole there (Proposition 10).
- Of the three reasons for contrast on the sharp, coherent span, only noise is derived, and it asks for little. The
  stability reason is unsupported: the $\ell=1$ arm sat above the edge at steps 500 to 4500 and finished level with or
  ahead of the candidate, and at step 2000 the real top modes show none of the period-2 oscillation the mean map's
  edge ratio predicts. The saturation reason needs a time-varying optimum under consumed progress, which is not derived
  (Section 9b).

## 1. Setup and symbols

The model is §5i of `polar_step_flow.md`: a linear preconditioned step on a quadratic whose curvature and noise share
one output-space structure. Fix a factor $l$ (one side of one LoRA pair) and work on its column side, with the row-side
whitener $(\tau_lC_{r,l})^{-1/2}$ held fixed (assumption R below).

| symbol | shape | meaning |
|---|---|---|
| $w$ | $n$ | all adapter factors stacked; $w_l$ the block of factor $l$ |
| $J$, $J_l$ | $m\times n$, $m\times d_l$ | Jacobian of the network outputs (all tokens, all logits), and its block for factor $l$ |
| $H_{\rm out}$ | $m\times m$ | softmax curvature per token, positive semidefinite |
| $H=J^\top H_{\rm out}J$ | $n\times n$ | Gauss–Newton curvature; $H_{ll'}=J_l^\top H_{\rm out}J_{l'}$ |
| $c$ | scalar | noise scale: the per-gradient noise covariance is $cH$ |
| $\nu$ | scalar | noise reduction of the Nesterov filter, $0.071$ at $\beta=0.9$ |
| $\varepsilon_t$ | scalar | learning rate $\mathrm{lr}\cdot\eta(t)$; it carries the whole step scale |
| $P=\bigoplus_lP_l$ | $n\times n$ | preconditioner, normalized by the merged Frobenius rule (N) |
| $K_P=JPJ^\top$ | $m\times m$ | output displacement kernel of a preconditioned step; $K_{-l}:=K_P-J_lP_lJ_l^\top$ |
| $u_j$ | $d_l$ | basis of factor $l$ in which $P_l$, $H_{ll}$ and the signal are diagonal (assumption E) |
| $p_j$ | scalar | gain of $P_l$ along $u_j$ |
| $h_j:=u_j^\top H_{ll}u_j$ | scalar | curvature along $u_j$ |
| $v_j$ | scalar | per-gradient noise variance along $u_j$; $v_j=ch_j$ under (A6) |
| $s_j$ | scalar | persistent signal power along $u_j$, $u_j^\top\mathbb E[\bar g_l\bar g_l^\top]u_j$ over the window $P$ is held |
| $\mathrm{SNR}_j:=s_j/v_j$ | scalar | per-gradient signal-to-noise ratio along $u_j$ |
| $T_j:=v_j+s_j$ | scalar | eigenvalue of the gradient second moment, $\approx v_j$ (the step is noise-dominated) |
| $n_j$ | scalar | weight of $u_j$ in the dense-weight Frobenius norm of the pair's step |
| $\lambda_i$ | scalar | eigenvalues of $P^{1/2}HP^{1/2}$, relaxation rates per unit learning rate |
| $E_t:=\sum_{s>t}\varepsilon_s$ | scalar | learning rate remaining after step $t$ |

The merged Frobenius rule fixes the dense-weight norm of each pair's step. The step is about 95% noise (§5h item 8),
so its squared norm is set by the noise, and per pair the constraint reads

$$\nu\sum_j v_jn_jp_j^2=1,\tag{N}$$

summed over the directions of both factors of the pair. The learning rate $\varepsilon$ then carries the step scale,
and $q_j:=\varepsilon p_j$ is the actual gain.

## 2. Assumption ledger

Each line gives the condition, its status and where it is used.

| label | condition | status | used by |
|---|---|---|---|
| (GN) | $H=J^\top H_{\rm out}J$ matches the exact Hessian along steps | measured, 1–5% at step 250 (`results/kp_test/`) | all |
| (A6) | noise covariance $cH$ with one scalar $c$ | measured per layer on the column side, whole-network form at step 250; the $H\circ C$ form of the coherent cost (Proposition 3b) does not need it | Propositions 2, 3, 5 and all output-space forms |
| (Lin) | the step is a linear preconditioner $P$, with the polar map's corrections rule-independent | measured at step 250 (§5h item 8). The deployed gain is $P_{\rm eff}=\Gamma(Y)\circ Y$, with deterministic-equivalent damping $\Gamma$ of 0.40–0.76 on high-noise column directions (`msign_det_equiv.md`); the optima below are for $P_{\rm eff}$, and the metric $Y$ that realizes one must invert $\Gamma$ | all |
| (R) | the row-side whitener is fixed, so the metric chooses only the column gains | derived from (Lin) and $\rho_k\ll1$ | all |
| (E) | one basis diagonalizes $P_l$, $H_{ll}$, the signal and the norm weights | assumed; holds for the family $Y=D^{-1/2}N^{-1}D^{-1/2}$ only when $D$ is flat on the span | closed forms of Sections 4–7 |
| (N) | the step norm per pair is set by its noise part | derived from the 95% noise share, for the form only: `merged_fro_step` (`lora_playground/optim.py:1561-1570`) normalizes each factor to unit Frobenius norm and then applies one merged scale with the A–B cross term $2\langle B^\top dB, dA\,A^\top\rangle$. The A- and B-side noise both come from $G$, so the cross term does not vanish in expectation; (N) as one weighted sum per pair omits the per-factor normalization and this term | all optimizations |
| (SDE) | $\varepsilon\lambda_i\ll1$ | refuted for the top modes early in the decay: $\varepsilon\lambda_{\max}=2.2\,z_c$ of the whole network at step 500 in both arms, falling to $0.12$–$0.17\,z_c$ by step 8500 (Section 9b); holds for the slow modes | Section 3, Propositions 7 and 8; Section 9b replaces it for the top modes |
| (S) | $\varepsilon\lambda_{\max}(P^{1/2}HP^{1/2})\le z_c$ for the linearized step | violated by the mean map at steps 500 and 2000 in both arms and by $\ell=1$ at step 4500, with no final-loss penalty; the real top modes show no period-2 oscillation at step 2000 (one seed, 40 steps), so the mean-map ratio neither supports nor refutes a stability constraint; stochastic edge untested | Proposition 9, Section 9b |
| (Pers) | the signal $\bar g$ persists over the horizon, so progress is linear in the gain | consistent in ratio at each arm's own state over 40 steps; the absolute one-step progress is about two thirds of the start-point progress, through a delayed restoring term; the measured $\bar g$ is mostly noise-floor displacement, so its persistent drift part is not measured (Section 8) | Propositions 1–5, 7, 8 |
| (Cons) | on a direction whose minimum does not move, the gradient is consumed as the direction relaxes | assumed; the alternative to (Pers); the 40-step signal curvature is zero within its spread (§5h item 9), and the own-state progress ratios need no consumption (Section 8) | Proposition 6 |
| (Shape) | $H(t)=s(t)H_0$: fixed eigenbasis, growing scale | measured from step 250 to 500 (§5h item 7) | Section 9, the time dependence of $\lambda_i$ |
| (Flat) | the coherence $\omega_j$ of Proposition 2 is the same for all directions of a factor | refuted at step 250, even with separate span and bulk values (`results/span_coherence/`, Section 5) | Proposition 3 and the explicit form (4'); Proposition 3b replaces them |

## 3. The final-loss objective

Write $w_t=\bar w_t+\delta_t$ with $\bar w_t$ the mean path and $\Sigma_t:=\operatorname{Cov}\delta_t$. Under (GN), (A6),
(Lin) and (SDE), with the momentum filter's unit gain at zero frequency (Lemma 4 of `polar_step_flow.md`), each line of
the recursion is the model of §5i:

$$\begin{aligned}
L_{\rm final}&=L(\bar w_T)+\tfrac12\operatorname{tr}(H\Sigma_T)
&&\text{quadratic model around the mean path}\\
L(\bar w_T)&=L(\bar w_0)-\sum_t\varepsilon_t\,\pi_t(P_t)
&&\pi_t\text{ the progress per unit learning rate}\\
\Sigma_{t+1}&=(I-\varepsilon_tP_tH)\Sigma_t(I-\varepsilon_tHP_t)+\varepsilon_t^2c\,P_tHP_t
&&\text{drain, then injection}
\end{aligned}$$

Unrolling the recursion splits the final fluctuation energy into injected noise that survives to the end and the
initial floor that survives:

$$\tfrac12\operatorname{tr}(H\Sigma_T)=\tfrac c2\sum_t\varepsilon_t^2\operatorname{tr}\bigl(G_tP_tHP_t\bigr)+\tfrac12\operatorname{tr}\bigl(G_{-1}\Sigma_0\bigr),\qquad G_t:=\Phi_t^\top H\Phi_t,\quad\Phi_t:=\prod_{s=T-1}^{t+1}(I-\varepsilon_sP_sH).$$

With $P$ constant, in the eigenbasis of $P^{1/2}HP^{1/2}$ and with $(1-\varepsilon\lambda)^2\approx e^{-2\varepsilon\lambda}$
under (SDE), mode $i$ ends with energy

$$\mathcal E_i=\tfrac c2\lambda_i^2\sum_t\varepsilon_t^2e^{-2\lambda_iE_t}+e^{-2\lambda_iE_{-1}}\mathcal E_i(0).\tag{1}$$

The factor $e^{-2\lambda_iE_t}$ is the share of noise injected at step $t$ that survives to the end. At constant
$\varepsilon$ and $\lambda_iE\gg1$, (1) is the floor $\tfrac14\varepsilon c\lambda_i$, whose sum over modes is
$F=\tfrac{\varepsilon c}{4}\operatorname{tr}(H_{\rm out}K_P)$ of §5i.

The progress term has two forms, and the choice between them decides the optimal gains (Sections 4 and 8).

- Under (Pers), $\pi_t=\bar g^\top P\bar g=\sum_js_jp_j$ per factor, linear in every gain.
- Under (Cons), gradient flow on $\tfrac12h_jx^2$ from a gradient $\sqrt{s_j}$ over a window of learning rate $E$ yields
  $(s_j/(2h_j))(1-e^{-2Eh_jp_j})$, which saturates once the direction relaxes.

The inputs each term needs:

- progress: the persistent signal $s_j$ per direction, and which directions persist over the horizon;
- injection: $c$, $J$ and $H_{\rm out}$ through $K_P$ (Section 5);
- drain and leftover: the relaxation rates $\lambda_i$ of the whole network and the schedule through $E_t$;
- time dependence: the scale $s(t)$ of (Shape), which multiplies every $\lambda_i$.

## 4. One factor, one step

The myopic objective of the brief keeps the progress of one step and that step's injection into the stationary floor,
$\tfrac12\varepsilon^2c\operatorname{tr}(H_{\rm out}K_PH_{\rm out}K_P)$, which is $1/\nu$ times the second-order cost
of the momentum step itself. It drops the drain:

$$\Phi(P)=\varepsilon\,\bar g^\top P\bar g-\tfrac12\varepsilon^2c\operatorname{tr}(H_{\rm out}K_PH_{\rm out}K_P).\tag{$\Phi$}$$

For one factor without cross-layer terms, (E) makes both terms sums over directions, with injection
$\tfrac12\varepsilon^2\sum_jh_jv_jp_j^2$, which holds without (A6).

**Proposition 1 (myopic optimum, one factor).** Under (E) and (N), the maximizer of ($\Phi$) over $p\ge0$ is

$$p_j=\frac{\mathrm{SNR}_j}{\varepsilon\,(h_j+\theta n_j)},\qquad\theta:=\frac{2\mu\nu}{\varepsilon^2},\tag{2}$$

with $\mu$ the multiplier of (N), and $\theta$ fixed by (N) in the range $\theta>-\min_jh_j/n_j$.

*Proof.* The Lagrangian condition and its solution:

$$\begin{aligned}
\varepsilon s_j-\varepsilon^2h_jv_jp_j-2\mu\nu v_jn_jp_j&=0
&&\partial_{p_j}\text{ of }(\Phi)-\mu\,(\mathrm N)\\
p_j&=\frac{\varepsilon s_j}{v_j(\varepsilon^2h_j+2\mu\nu n_j)}=\frac{s_j/v_j}{\varepsilon(h_j+\theta n_j)}
&&\text{divide by }v_j\varepsilon^2
\end{aligned}$$

The objective is concave and (N) is an ellipsoid, so this is a trust-region problem. Its global maximizer is the
stationary point with $h_j+\theta n_j\ge0$ for every $j$ (Moré and Sorensen), and the left side of (N) decreases
in $\theta$ on that range, so $\theta$ is unique. When the direction with the smallest $h_j/n_j$ carries no signal,
the bound is reached before (N) is met (the hard case), and the remaining norm goes onto that direction. ∎

Under (A6), $h_j=T_j/c$ up to the signal share, so (2) is a damped inverse of the second moment weighted by
signal-to-noise:

$$p_j\propto\frac{\mathrm{SNR}_j}{T_j+c\theta n_j}.\tag{2'}$$

- **The parent's damped inverse.** With uniform $\mathrm{SNR}_j$ and $n_j=1$, (2') is $Y^\star\propto(T+\theta_TI)^{-1}$
  with $\theta_T:=c\theta$, as the parent derived.
- **The parent's sketch** $p_i\propto\bar g_i^2/(\varepsilon h_ic_i+\mu n_i^2)$ carries the norm term of a
  deterministic step. Because the step is noise-dominated, the norm term is $\mu\nu v_jn_j$, and (2) follows.
- **Without (A6)** the damping adds to the curvature $h_j$, and the second moment enters only through
  $\mathrm{SNR}_j=s_j/v_j$.
- **Negative damping.** $\theta<0$ exactly when $\varepsilon$ exceeds the learning rate at which the unconstrained
  optimum $p_j=\mathrm{SNR}_j/(\varepsilon h_j)$ meets (N),

$$\varepsilon_0^2:=\nu\sum_jv_jn_j\,\mathrm{SNR}_j^2/h_j^2 .$$

  Above $\varepsilon_0$ the rule forces a longer step than one step can use, and the optimum puts the excess on the
  directions of lowest curvature per unit norm, $Y^\star\propto(T-|\theta_T|I)^{-1}$, with more contrast than $T^{-1}$.
  As $\varepsilon\to\infty$ all the excess goes onto the flattest direction.

The three terms of a 40-step window from the step-250 state (§5h items 9 and 13 of `polar_step_flow.md`, candidate)
show what ($\Phi$) leaves out:

| term over the window | value |
|---|---|
| start-point progress $P_0$ | $8.1\times10^{-2}$ |
| first-order term at the window mean, $T_1$ | $5.5\times10^{-3}$ |
| injected noise curvature | $2.6\times10^{-2}$ |
| drained by the restoring force | $3.0\times10^{-2}$ |

The drain nearly cancels the injection, so at this state the myopic objective, which drops the drain, is the wrong
objective (Section 9). Where the run sits relative to $\varepsilon_0$ is not settled by these terms. Along the step
direction ($\Phi$) is maximized at the fraction $x^\star=\pi/(2\,\text{injection})$ of the run's step, with $\pi$ the
signal progress, and neither tabulated progress term is $\pi$: $T_1$ is mostly cancelled curvature, and $P_0$
includes the restoring term (Section 8).

## 5. Cross-layer terms


The injection in ($\Phi$) couples factors through $K_P=\sum_lJ_lP_lJ_l^\top$. Its derivative in $P_l$ is the factor's
coherent cost,

$$\partial_{P_l}\tfrac12\operatorname{tr}(H_{\rm out}K_PH_{\rm out}K_P)=J_l^\top H_{\rm out}K_PH_{\rm out}J_l=H_{ll}P_lH_{ll}+R_l,\qquad R_l:=J_l^\top H_{\rm out}K_{-l}H_{\rm out}J_l ,$$

where $R_l$ does not depend on $P_l$. Define the coherence of direction $j$ as the Rayleigh quotient of the other
factors' kernel at the direction's output footprint $z_j:=H_{\rm out}^{1/2}J_lu_j$:

$$\omega_j:=\frac{u_j^\top R_lu_j}{h_j}=\frac{z_j^\top\bigl(H_{\rm out}^{1/2}K_{-l}H_{\rm out}^{1/2}\bigr)z_j}{z_j^\top z_j}.$$

$\omega_j$ is a relaxation rate per unit learning rate: $\varepsilon\omega_j$ is how fast the other factors' steps move
the outputs that direction $j$ moves, weighted by $H_{\rm out}$.

**Proposition 2 (myopic optimum with cross-layer terms).** Under (GN), (A6), (E) and (N), within gains diagonal in the
basis $u_j$, the maximizer of ($\Phi$) satisfies

$$p_j=\frac{\bigl(\mathrm{SNR}_j-\varepsilon\omega_j\bigr)_+}{\varepsilon\,(h_j+\theta_ln_j)},\qquad\theta_l:=\frac{2\mu_l\nu}{\varepsilon^2},\tag{3}$$

with one $\theta_l$ per pair, fixed by that pair's (N), and $\omega_j$ evaluated at the other factors' gains.

*Proof.* The Lagrangian condition with the coherent cost, then division by $\varepsilon^2v_j$ with $v_j=ch_j$:

$$\begin{aligned}
\varepsilon s_j-\varepsilon^2c\bigl(h_j^2p_j+u_j^\top R_lu_j\bigr)-2\mu_l\nu v_jn_jp_j&=0
&&(H_{ll}P_lH_{ll})_{jj}=h_j^2p_j\text{ under (E)}\\
p_j\,\varepsilon(h_j+\theta_ln_j)&=\mathrm{SNR}_j-\varepsilon\omega_j
&&c\,u_j^\top R_lu_j/v_j=\omega_j
\end{aligned}$$

The bound $p_j\ge0$ turns the right side into its positive part (KKT). The off-diagonal elements of $R_l$ in the basis
$u_j$ drop out because the gains are restricted to be diagonal there. ∎

So the optimum does not factorize per factor in general. It needs one global object, the output-space kernel
$\tilde K:=H_{\rm out}^{1/2}K_PH_{\rm out}^{1/2}$, and each factor reads it only through $\omega_j$ along its own
footprints.

**Proposition 3 (flat coherence).** If $\omega_j=\omega_l$ for every direction of factor $l$ (Flat), then

$$p_j=\frac{\bigl(\mathrm{SNR}_j-\varepsilon\omega_l\bigr)_+}{\varepsilon\,(h_j+\theta_ln_j)} .$$

With uniform signal-to-noise ratio this is still the damped inverse $(T+\theta_TI)^{-1}$. The coherence then acts only
through the damping, since at a fixed step norm the smaller numerator $\mathrm{SNR}-\varepsilon\omega_l$ needs a
smaller denominator, so $\theta_l$ falls as $\omega_l$ rises. One global scalar replaces $\tilde K$ when one $\omega$
fits every factor. Its value removes the own terms from the injection-weighted mean relaxation rate,

$$\omega\approx\frac{\operatorname{tr}(HPHP)-\sum_jh_j^2p_j^2}{\operatorname{tr}(HP)},$$

since $\operatorname{tr}(HPHP)/\operatorname{tr}(HP)=\sum_i\lambda_i^2/\sum_i\lambda_i$ is the mean of
$\tilde\omega_j=h_jp_j+\omega_j$, not of $\omega_j$.

Without (Flat) the optimum needs the coherence factor $1-\varepsilon\omega_j/\mathrm{SNR}_j$ per direction, which
withdraws gain from directions whose output footprint overlaps what the other factors move.

**Estimating the coherent cost.** Per-factor statistics give the own block $H_{ll}\approx T_l/c$ under (A6). The
cross block needs $\omega_j$, and one Gauss–Newton vector product of the whole network per sample supplies every
factor's $\omega_j$. Take the split-half noise $\zeta=g^{(1)}-g^{(2)}$ (covariance proportional to $cH$), the
preconditioned noise step $x=P\zeta$ and $Hx=J^\top H_{\rm out}Jx$. For diagonal gains,

$$\begin{aligned}
\mathbb E[x_jx_b]&\propto c\,p_jp_bH_{jb}
&&x=P\zeta\\
\frac{\mathbb E[x_j(Hx)_j]}{\mathbb E[\zeta_jx_j]}&=\frac{\sum_bH_{jb}^2p_b}{h_j}=h_jp_j+\omega_j
&&\text{sum over }b\text{, own term separated}
\end{aligned}$$

and subtracting the own term $h_jp_j$ leaves $\omega_j$. Averaged over a factor's directions with weights $\mathbb E[\zeta_jx_j]$,
the same product gives the per-factor scalar $\omega_l$, and averaged over the whole network it gives $\omega$.

**Coherence measured at step 250.** Per-pair sign flips restricted to the tracked span and to the bulk
(`results/span_coherence/analysis.txt`) split the per-step second-order term of the real step. With $Q:=H_{\rm out}$
and $K_P=K_U+K_B$ the span and bulk parts of the output kernel, summed over all factors,

$$\operatorname{tr}(QK_PQK_P)=\operatorname{tr}(QK_UQK_U)+\operatorname{tr}(QK_BQK_B)+2\operatorname{tr}(QK_UQK_B).$$

Coherence ratios, total over the mean with random per-pair signs:

| set | candidate | $\ell=1$ |
|---|---|---|
| span | 8.5 | 12.7 |
| bulk | 19.7 | 18.7 |

The $\ell=1$ arm's extra second-order cost per step splits as follows (shares of the difference):

| part | share |
|---|---|
| span × bulk cross term | 69% |
| span, coherent across pairs | 40% |
| bulk, coherent across pairs | −9% |

- Both sets are strongly coherent across layers, and the bulk more than the span. Per-factor statistics therefore
  underprice bulk gain more than span gain. Under Proposition 2, the coherence price relative to a direction's own
  curvature is roughly twice as high in the bulk.
- The level acts mainly through the span × bulk term: span steps and bulk steps move overlapping output directions. The
  span's coherent part grows mostly with its parameter-space share of the step (1.7 times larger under $\ell=1$), while
  its whitened share is 0.22 in both arms.
- Proposition 3's flat coherence per factor, and any model with one coherence scalar for the span and one for the bulk,
  are refuted at this state. In particular, the flat-coherence form (4') of Section 7 does not apply. The exact
  form (4) still does, with $\tilde\omega_j$ measured.

**Proposition 3b (global form of the optimum).** Under the assumptions of Proposition 2 and in the stacked basis of
all factors' $u_j$, the gains on the active set $\{p_j>0\}$ solve one linear system,

$$\bigl[\varepsilon^2c\,(H\circ H)+2\operatorname{diag}(\mu_{l(j)}\nu v_jn_j)\bigr]\,p=\varepsilon s,\tag{3b}$$

with $(H\circ H)_{jb}=\bigl(u_j^\top J^\top H_{\rm out}Ju_b\bigr)^2$, the squared Gauss–Newton coupling of two directions
of any factors, and $\mu_{l(j)}$ the multiplier of direction $j$'s pair.

*Proof.* With $P$ diagonal in the stacked basis, $\operatorname{tr}(HPHP)=p^\top(H\circ H)p$, so the gradient of the
injection is $\varepsilon^2c(H\circ H)p$. Setting the Lagrangian gradient to zero on the active set gives (3b).
Proposition 2 is the same equation solved for one row at a time. ∎

The coherent cost is thus one global quadratic form, the output-space energy of the preconditioned noise step,

$$p^\top(H\circ C)p=\mathbb E\|JP\zeta\|^2_{H_{\rm out}},\qquad C:=\operatorname{Cov}\zeta ,$$

which equals $c\,p^\top(H\circ H)p$ under (A6). It does not split into per-factor or per-subspace scalars.

- Without (A6) the injection is $\varepsilon^2p^\top(H\circ C)p$, and the system (3b) becomes
  $\bigl[\varepsilon^2(H\circ C)+2\operatorname{diag}(\mu_{l(j)}\nu C_{jj}n_j)\bigr]p=\varepsilon s$.
- A run cannot form $H\circ C$, but it can apply it. The estimator above returns $((H\circ C)p)_j/C_{jj}$ for every
  direction from one Gauss–Newton product per sample, which equals $((H\circ H)p)_j/h_j$ only under (A6). It
  therefore measures the correct row where (A6) fails, as on `v_proj` (`polar_step_flow.md` §5h item 14), provided the system is written
  with $H\circ C$, and that system can be solved by Jacobi iteration on the measurements.
- If the step were normalized in output space instead of by the merged Frobenius rule, with
  $\|J\Delta\|_{H_{\rm out}}$ fixed, the norm term of (3b) would vanish and the optimum would be
  $p\propto(H\circ H)^{-1}s$ on the active set. In that case the coherent cost is the constraint itself. This
  alternative is derived only; it is not tested here.

## 6. Dependence on the learning rate

**Proposition 4 (damping against the learning rate).** Under the assumptions of Proposition 2, $\theta_l$ solves

$$\nu\sum_jv_jn_j\frac{(\mathrm{SNR}_j-\varepsilon\omega_j)_+^2}{\varepsilon^2(h_j+\theta_ln_j)^2}=1 ,$$

and it has three regimes.

- Small $\varepsilon$, where $\theta_ln_j\gg h_j$: $\theta_l\approx\varepsilon^{-1}\bigl(\nu\sum_jv_j\,\mathrm{SNR}_j^2/n_j\bigr)^{1/2}$,
  so $\theta_l\propto1/\varepsilon$ and $p_j\propto\mathrm{SNR}_j/n_j$, the identity metric when the signal-to-noise
  ratio is uniform.
- $\theta_l=0$ at $\varepsilon=\varepsilon_0$ of Section 4 (with $\mathrm{SNR}_j-\varepsilon\omega_j$ in place of
  $\mathrm{SNR}_j$).
- Large $\varepsilon$ without cross-layer terms: $\theta_l\to-\min_jh_j/n_j$.

*Proof.* (N) with (3) substituted gives the equation. Its left side decreases in $\theta_l$, and in the first regime
the denominator is $\varepsilon^2\theta_l^2n_j^2$. ∎

The first regime is an artifact of the one-step objective, which weighs each step's progress against that step's
injection only. As $\varepsilon\to0$ the damping diverges and the gains flatten toward $\mathrm{SNR}_j/n_j$.

- On the real run the myopic $\theta$, evaluated per side, follows the inverse step norm through the late decay
  (`docs/plans/damped_inverse_case.md`, the myopic θ along the decay).
- Against mid-run, it rises about 2× at $\eta\approx0.17$ and about 6× at $\eta\approx0.06$.
- A schedule objective that prices only the noise surviving to the end gives a $\theta$ constant over the run. The
  derivation is in progress in `docs/notes/nonmyopic_metric.md`.

With cross-layer terms the large-$\varepsilon$ regime differs. Once $\varepsilon>\max_j\mathrm{SNR}_j/\omega_j$, every
numerator $(\mathrm{SNR}_j-\varepsilon\omega_j)_+$ vanishes and (3) returns $p=0$, which violates (N). The optimum is
then the minimizer of the copositive form $p^\top(H\circ H)p$ over $p\ge0$ on the product of the per-pair ellipsoids
(N). Moré–Sorensen covers one ellipsoid only, so with several pairs and $\theta_l<0$ a stationary point is not certified
as the global optimum.

The gain ratio of two directions $a$, $b$ is

$$\frac{p_a}{p_b}=\frac{\mathrm{SNR}_a-\varepsilon\omega_a}{\mathrm{SNR}_b-\varepsilon\omega_b}\cdot\frac{h_b+\theta_ln_b}{h_a+\theta_ln_a}.$$

As $\varepsilon$ rises, both factors move away from one when $a$ has the higher signal-to-noise ratio and the lower
curvature.

- The first factor grows because the coherence price $\varepsilon\omega$ cuts the lower-signal direction first.
- The second grows because $\theta_l$ falls and the curvature difference shows.
- For the tracked span against the bulk the two effects oppose, since the span is sharper and carries the higher
  signal-to-noise ratio. Falling damping moves gain toward the flat bulk, and the coherence price moves it toward the
  span. Section 11 shows both in $\ell^\star$.

Under the myopic objective both effects weaken as the learning rate decays, and the optimum moves toward gains
proportional to $\mathrm{SNR}_j/n_j$. Section 9 shows that the schedule objective changes the timing of contrast for
fast modes.

## 7. The level within the family

The family of `polar_step_flow.md` §1b gives, in coordinates whitened by $D$, gain $1/K_i$ on the $k$ tracked
directions and $1/\ell$ on the complement. Take span $U$ and bulk $B$ as the two sets, and let the net marginal
benefit and the norm weight of direction $j$ at the family's optimum be

$$\gamma_j:=\varepsilon v_j\bigl(\mathrm{SNR}_j-\varepsilon\tilde\omega_j\bigr),\qquad\tilde\omega_j:=\frac{(HPH)_{jj}}{h_j}=h_jp_j+\omega_j,\qquad W_j:=\nu v_jn_j .$$

**Proposition 5 (optimal level).** Under the assumptions of Proposition 2, the level maximizing ($\Phi$) within the
family satisfies

$$\ell^\star=\frac{\sum_U\gamma_j/K_j\;\big/\;\sum_UW_j/K_j^2}{\sum_B\gamma_j\;\big/\;\sum_BW_j}.\tag{4}$$

If the span has one value $K$, the bulk one true level $\ell_B$ of $T$, $n_j=1$ and the coherence is flat on each set,

$$\ell^\star=K\,\frac{\ell_B+\theta_T}{K+\theta_T}\cdot\frac{\mathrm{SNR}_U-\varepsilon\omega_U}{\mathrm{SNR}_B-\varepsilon\omega_B},\tag{4'}$$

with $\mathrm{SNR}_U$ the mean over the span and $\mathrm{SNR}_B$ the noise-weighted mean over the bulk.

*Proof.* Parametrize the family by its two scales, $p_j=a/K_j$ on $U$ and $p_j=b$ on $B$, so $\ell=a/b$. The KKT
conditions on $a$ and $b$ with the multiplier of (N) are

$$\sum_U\gamma_j/K_j=2\mu\,a\sum_UW_j/K_j^2,\qquad\sum_B\gamma_j=2\mu\,b\sum_BW_j ,$$

whose ratio is (4). For (4'), (3) with one $K$ and one $\ell_B$ gives the ratio of the optimal gains on the two sets,
$p_U/p_B=(\mathrm{SNR}_U-\varepsilon\omega_U)(\ell_B+\theta_T)/\bigl((\mathrm{SNR}_B-\varepsilon\omega_B)(K+\theta_T)\bigr)$,
which the family matches with $\ell=Kp_U/p_B$. ∎

- At $\varepsilon=\varepsilon_0$, $\theta_T=0$ and $\ell^\star=\ell_B$ times the signal-to-noise ratio of span over
  bulk: the PPCA level of the candidate when the ratio is one. Above $\varepsilon_0$, $\theta_T<0$ and $\ell^\star$ falls
  below $\ell_B$ times that ratio.
- At low learning rate, $\theta_T\to\infty$ and $\ell^\star\to K$ times the same ratio: no contrast in whitened
  coordinates.
- The parent's interpolation $\ell\approx K^{1-\alpha}\ell_B^{\alpha}$ has the same two ends. The derived path
  between them is $K(\ell_B+\theta_T)/(K+\theta_T)$, which is not geometric.
- The bulk-over-span ratio of signal-to-noise enters (4') through its horizon, and two horizons are measured
  (median over 38 sides, candidate, `results/t_vs_gn/snr_bulk_cand.json`):

| signal used | bulk SNR / span SNR |
|---|---|
| persistent, step 250 against step 500 | 0.79 |
| instantaneous, step 250 | 0.31 |

Which of the two horizons governs realized progress is not measured. The explicit form (4') assumes flat coherence
on each set, which the step-250 sign-flip data refute (Section 5). The exact form (4) remains falsifiable, with
$\tilde\omega_j$ measured per direction by the single Gauss–Newton product of Section 5 and $K$, $\ell_B$ and the
signal-to-noise ratios measured per side. The value of $\theta_T$ depends on the objective, and Sections 8 and 9
replace the myopic one. Section 11b gives the status of $\theta$ for the real run.

## 8. Progress over a window

The 40-step windows of §5h item 13 of `polar_step_flow.md` split the first-order term at the window mean $\bar w$ into
the progress at the window's start $w_0$ and a curvature term:

$$T_1=P_0+X,\qquad P_0:=\sum_t\langle g(w_0),\Delta_t\rangle,\qquad X:=\sum_t\langle g(\bar w)-g(w_0),\Delta_t\rangle .$$

$X$ cancels 88–98% of $P_0$, so the ratios of $T_1$ between the arms are not ratios of signal progress, and no
measurement shows the $\ell=1$ arm making less progress than the candidate.

The scorer evaluates the one-step model at each arm's own state (§5h item 18). Each cell is a ratio, $\ell=1$ over
candidate, ± its standard error: the model's one-step progress $\pi$ and injection $N$, beside the realized
start-point progress $P_0$ and noise curvature $T_3$.

| state | one-step $\pi$ | realized $P_0$ | one-step $N$ | realized $T_3$ |
|---|---|---|---|---|
| step 250, scored at the candidate's state | 1.082 ± 0.001 | 1.04 | 1.171 ± 0.001 | 1.155 |
| step 4500 | 1.186 ± 0.074 | 1.15 | 1.267 ± 0.034 | 1.235 |

- At step 4500 both model ratios match the realized ones within one standard error, so progress linear in the gain
  (Pers) is consistent with the windows at each arm's own state. The $\ell=1$ arm has the larger $\pi$ and pays more
  noise.
- In absolute size the one-step progress is 0.65–0.67 of $P_0/40$ at step 4500. The per-step progress
  $-\langle g(w_0),\Delta_t\rangle$ peaks about ten steps into the window, the shape of a momentum-delayed restoring
  term $R=\sum_t\langle Hx_0,\Delta_t\rangle$, with $x_0$ the displacement at the window start.
- The full second-order form $P_0+\tfrac12\sum_{s,t}K_{st}$, with $K_{st}:=\langle g(w_{s+1})-g(w_s),\Delta_t\rangle$,
  reproduces the arm difference of the window loss change at steps 250 and 4500. The diagonal-only form
  $P_0+\tfrac12\sum_tK_{tt}$ has the wrong sign at step 4500, so the window cost needs the momentum-correlated cross
  terms (§5h item 19 of `polar_step_flow.md`).

The noise side of the model is validated on three counts.

- The closed-loop window factor $G(z,W)$ of the momentum-correlated step, with the polar step's injection, predicts
  the late-decay window's second-order cost at 0.86–0.94 of the measured value (`polar_step_flow.md` §5h, window
  noise cost).
- On the same windows, the predicted ratio of all-pairs to diagonal cost is 0.92–1.04 of the measured ratio.
- The noise scale $c$ follows the tokens per step. Its inverse lies between 0.74 and 0.82 of the supervised tokens per step
  (`polar_step_flow.md` §5h, noise scale).

The progress side is not. Two measurements show that per-step scores of progress $\pi$ and noise cost $N$ cannot rank
rules.

- **Ordering gate.** Under the polar step with a fixed input, the scorer gives the candidate more $\pi$ and less $N$
  than polon-like at all 8 scored states (§5h item 23). Every weighting of the two terms ranks the candidate first,
  while in training it finishes behind polon.
- **Floor.** The stationary floor of the restoring gradient, predicted with nothing fitted, accounts for the measured
  $\bar g^\top P\bar g$ at every scored state (§5h item 24). $\pi$ therefore measures mostly restoring, not drift, and
  the matching ratios above say that the restoring term scales between the arms as the model predicts.

Progress that saturates as a direction relaxes is the alternative (Cons). The windows give no evidence for it, and
its optimum is the following.

**Proposition 6 (optimal gain with saturating progress).** Under (E), (N) and (Cons), with a horizon of learning rate
$E$ and progress $\sum_j(s_j/(2h_j))(1-e^{-2Eh_jp_j})$, the gains maximizing progress at the step norm (N) are

$$p_j=\frac{W_0(2\beta_j)}{2E\,h_j},\qquad\beta_j:=\frac{\mathrm{SNR}_j\,E^2h_j}{2\mu\nu n_j},\tag{5}$$

with $W_0$ the principal branch of the Lambert function and $\mu$ fixed by (N).

*Proof.* With $x_j:=2Eh_jp_j$, the relaxation number of direction $j$ over the horizon:

$$\begin{aligned}
s_jE\,e^{-x_j}&=2\mu\nu v_jn_jp_j=\frac{\mu\nu v_jn_j}{Eh_j}x_j
&&\partial_{p_j}\text{ of progress}-\mu\,(\mathrm N)\\
x_je^{x_j}&=\frac{s_jE^2h_j}{\mu\nu v_jn_j}=2\beta_j
&&\text{rearrange, }s_j/v_j=\mathrm{SNR}_j
\end{aligned}$$

and $x_j=W_0(2\beta_j)$, the unique positive root. ∎

The two limits separate the directions by their relaxation within the horizon, with the crossover at
$\lambda E\approx\tfrac12$:

- $\beta_j\ll1$ (the direction does not relax): $p_j\approx\mathrm{SNR}_jE/(2\mu\nu n_j)\propto\mathrm{SNR}_j/n_j$,
  the slope regime, in which one-step progress ranks correctly;
- $\beta_j\gg1$ (it relaxes): $p_j\approx\ln(2\beta_j)/(2Eh_j)$, inverse curvature with a logarithmic correction, which
  is $T^{-1}$ under (A6) and matches Proposition 11 of `polar_step_flow.md`.

Gain beyond relaxation on a fast direction buys no progress and costs norm through (N), and since $v_j\propto h_j$ the
fast directions are the expensive ones. Contrast between sharp and flat directions is the optimal response to that
waste, and it arises without any noise cost.

**Which regime the 40-step windows are in.** The relaxation number of a mode over a window of $W$ steps is
$x=2W\varepsilon\lambda$. Two measurements bound the spectrum of $\varepsilon P^{1/2}HP^{1/2}$ (Section 9b):

- At the top, the noise-averaged mean map at step 500 gives $\varepsilon\lambda_{\max}=2.2\,z_c\approx30$ in both
  arms. Per-factor $H_d$ (`results/t_vs_gn/edge.log`) gave at most $10^{-2}$, and scaling it by the
  sign-flip ratio of second-order terms gave about $0.2$. Both underestimate the coherent top mode by orders of
  magnitude, because the top mode is a cross-layer direction that no single factor's curvature contains.
- At the bottom, the stationary floor over-predicts the fluctuation energy by at least 5× at step 2000 (Section 9b), so
  most of $\operatorname{tr}(HP)$ sits in modes with $2\varepsilon\lambda\cdot2000\lesssim1$.

So the top modes relax within a step and would saturate in any window under (Cons), while most of the trace relaxes
over thousands of steps. The own-state ratios above do not require saturation.

## 9. A decay schedule

**Proposition 7 (leftover on a linear decay).** Let the schedule hold $\varepsilon_0$ for $t_w$ steps and then decay
linearly to zero over $t_d$ steps, with $P$ fixed. Under (SDE), in the continuum limit, mode $i$ ends with

$$\mathcal E_i=\frac{c\varepsilon_0\lambda_i}{4}\,\varphi(z_i),\qquad z_i:=\varepsilon_0t_d\lambda_i,\qquad
\varphi(z):=e^{-z}\bigl(1-e^{-2zt_w/t_d}\bigr)+2z\int_0^1x^2e^{-zx^2}dx .\tag{6}$$

*Proof.* Split (1) at the start of the decay and put $u$ for the steps remaining:

$$\begin{aligned}
\text{hold: }\ \tfrac c2\lambda^2\varepsilon_0^2\int_0^{t_w}e^{-2\lambda\varepsilon_0(t_w-t)-\lambda\varepsilon_0t_d}dt&=\tfrac{c\varepsilon_0\lambda}4e^{-z}\bigl(1-e^{-2zt_w/t_d}\bigr)
&&E_t=\varepsilon_0(t_w-t)+\tfrac12\varepsilon_0t_d\\
\text{decay: }\ \tfrac c2\lambda^2\Bigl(\frac{\varepsilon_0}{t_d}\Bigr)^2\int_0^{t_d}u^2e^{-\lambda\varepsilon_0u^2/t_d}du&=\tfrac{c\varepsilon_0\lambda}4\,2z\int_0^1x^2e^{-zx^2}dx
&&\varepsilon=\varepsilon_0u/t_d,\ E=\varepsilon_0u^2/(2t_d),\ x=u/t_d
\end{aligned}$$

∎

The limits of (6):

- $z\ll1$, a slow mode: $\mathcal E_i\approx\tfrac c2\lambda_i^2\sum_t\varepsilon_t^2$, the injections summed
  without drain;
- $z\gg1$, a fast mode: $\mathcal E_i\approx\tfrac{\sqrt\pi}{8}c\sqrt{\lambda_i\varepsilon_0/t_d}$, the floor frozen
  at the learning rate where the remaining decay can no longer drain it.

With progress linear in the gain (Pers) and the own-curvature cost (6), the first-order condition gives

$$p_j\propto\frac{\bigl(\mathrm{SNR}_j-\psi(z_j)/(4T_{\rm eff})\bigr)_+}{n_j},\qquad\psi(z):=\frac{d}{dz}\bigl(z\varphi(z)\bigr),\qquad T_{\rm eff}:=\frac{\sum_t\varepsilon_t}{\varepsilon_0}.\tag{7}$$

For slow modes $\psi(z)\approx4z(t_w/t_d+\tfrac13)$, and (7) becomes the damped inverse (2) with $\varepsilon$ replaced by
$\sum_t\varepsilon_t^2/\sum_t\varepsilon_t$. For fast modes $\psi(z)\approx\tfrac{\sqrt\pi}4z^{-1/2}\to0$, and the
noise asks for no contrast. Numerically $\psi$ peaks at 0.844 near $z\approx0.47$ for $t_w=t_d$. So the noise price in
(7) never exceeds about $0.21/T_{\rm eff}$, against a per-gradient signal-to-noise ratio of order $3\times10^{-3}$
(the 4–5% signal share at $\nu=0.071$). With $T_{\rm eff}$ in the thousands of steps the price changes the gains by a
few percent on directions of typical signal. This confirms the parent's argument: under (Pers), noise alone favors low
contrast for the final loss. The measured runs decay linearly from step 0, which is $t_w=0$ in (6).

**Whole network.** Proposition 7 prices only a factor's own curvature, but about 90% of the second-order cost is
cross-layer. The bound on the noise price still holds for the whole network under (SDE) and (A6). Summing (6) over the
modes of $P^{1/2}HP^{1/2}$ and differentiating in one gain:

$$\begin{aligned}
\mathcal L&=\sum_i\frac{c\varepsilon_0}{4}\lambda_i\,\varphi(\varepsilon_0t_d\lambda_i)
&&\text{leftover, all modes}\\
\frac{\partial\mathcal L}{\partial p_j}&=\frac{c\varepsilon_0}{4}\sum_i\psi(z_i)\frac{\partial\lambda_i}{\partial p_j}
&&\text{chain rule}\\
&\le\frac{c\varepsilon_0}{4}\,h_j\max_z\psi(z)
&&\frac{\partial\lambda_i}{\partial p_j}=\frac{(HP^{1/2}e_i)_j^2}{\lambda_i}\ge0,\quad\sum_i\frac{\partial\lambda_i}{\partial p_j}=h_j
\end{aligned}$$

with $e_i$ the unit eigenvectors of $P^{1/2}HP^{1/2}$. The noise price per unit signal-to-noise ratio therefore stays
below $0.21/T_{\rm eff}$ for coherent modes too, and on a rank-5 coherent synthetic it reaches 0.064 of the bound
(`results/optimal_metric_audit/audit_checks.log`, check H).

**Proposition 8 (per-step weight with drain).** Let $P_t$ vary, hold the future gains fixed, and stay on one factor
with (E). The marginal final-loss cost of the gain $p_j$ at step $t$ is

$$\frac{\partial\,\tfrac12\operatorname{tr}(H\Sigma_T)}{\partial p_j(t)}=\varepsilon_th_j^2D_j(t)\bigl(\varepsilon_tcp_j-V_j(t)\bigr),\qquad D_j(t):=e^{-2\lambda_jE_t},$$

with $V_j(t)$ the current fluctuation variance of direction $j$. Under (Pers) the optimal gain is

$$p_j(t)=\frac{\mathrm{SNR}_j}{\kappa_j(t)h_j+\theta_t'n_j},\qquad\kappa_j(t):=\varepsilon_tD_j(t)\Bigl(1-\frac{V_j(t)}{\varepsilon_tcp_j}\Bigr).$$

*Proof.* The direction's variance after the step is $(1-\varepsilon_tp_jh_j)^2V_j+\varepsilon_t^2p_j^2ch_j$, and its
share $D_j(t)$ survives to the end with weight $\tfrac12h_j$. Differentiating in $p_j$ and dropping $\varepsilon\lambda$
against one gives the cost, and the first-order condition with the progress $\varepsilon_ts_j$ and (N) gives the gain. ∎

- At the stationary floor $V_j=\tfrac12\varepsilon_tcp_j$, so $\kappa_j=\tfrac12\varepsilon_tD_j$. The myopic
  objective ($\Phi$) has $\kappa_j=\varepsilon_t$ and therefore prices noise twice as high, even before drain. That
  factor holds in the floor convention of ($\Phi$). Priced at the literal step's injection $\nu c$, the myopic price is
  $2\nu\approx0.14$ of the floor price.
- In the hold of a schedule, $\kappa_j\le\tfrac12\varepsilon_0e^{-z_j}$, so fast modes need no contrast.
- During a linear decay, $\varepsilon_tD_j(t)$ peaks $u^\star=(t_d/(2\lambda_j\varepsilon_0))^{1/2}$ steps before the
  end, at $\varepsilon_0(2ez_j)^{-1/2}$. The contrast that noise asks for on a fast mode is near zero in the hold and
  largest late in the decay, the reverse of the myopic order.
- The floor is $\tfrac12\varepsilon_tcp_j$, so $\kappa_j<0$ needs $V_j>\varepsilon_tcp_j$, twice the floor. When the
  fluctuation lags that far behind the falling floor during the decay, extra gain on that direction drains noise that
  would otherwise survive.

Propositions 7 and 8 assume (SDE). Section 9b replaces that assumption for the top modes, which run near the momentum
edge.

## 9b. Stability edge, near-edge fluctuation and the finite-time floor

The runs decay the learning rate linearly from step 0, with $\eta(t)=1-t/9000$. The noise-averaged mean map of the step
gives $\varepsilon\lambda_{\max}(P^{1/2}HP^{1/2})$ along that decay, in units of the momentum edge $z_c=13.57$ defined
below (noise from 128 sequences, median over reads; `results/eos_probe/summary.md`, `eos_probe_summary.json`). The
step's noise is the mean over the $16D$ documents of a B16 step, with $D=3.85$ documents per packed slot
(`results/trace_reconcile/doc_count_check.json`). The deterministic-equivalent gain is homogeneous of degree $-\tfrac12$
in the noise, so the ratios below are the stored per-slot reads times $\sqrt D$:

| step | $\eta$ | candidate | $\ell=1$ |
|---|---|---|---|
| 500 | 0.94 | 2.2 | 2.2 |
| 2000 | 0.78 | 1.7 | 2.5 |
| 4500 | 0.50 | 0.83 | 1.4 |
| 6000 | 0.33 | 0.79 | 0.80 |
| 7500 | 0.16 | 0.39 | 0.43 |
| 8500 | 0.05 | 0.12 | 0.17 |

Per-read spread at step 2000: one further read (`results/flipflop/analyze.log`, $b_{\rm seq}=16D$ documents per step)
gives 1.34 (candidate) and 2.23 ($\ell=1$) against the medians in the table.

By the mean map, early in the decay the top modes run above the deterministic edge, not in the SDE regime. Sharpening
does not keep pace with the decay, so the ratio falls with $\eta$. The real top modes at step 2000 nonetheless show no
period-2 oscillation (Status of (S) below), so the ratio is not evidence of edge-of-stability dynamics.

The same probe gives the Agarwala–Pennington noise kernel norm (momentum version) in its trace form,
$K=\tfrac c2\operatorname{tr}(HP)$, with $c$ measured in run, per arm and step:

| step | 500 | 2000 | 4500 | 6000 | 7500 | 8500 |
|---|---|---|---|---|---|---|
| $K$, candidate | 0.32 | 0.22 | 0.13 | 0.089 | 0.043 | 0.014 |
| $K$, $\ell=1$ | 0.35 | 0.24 | 0.14 | 0.092 | 0.046 | 0.015 |

- $K$ is set by the bulk. The top 20 modes hold 2.6–3.9% of $\operatorname{tr}(HP)$ and contribute at most 0.01.
- The in-run $c$, $5.2$–$5.8\times10^{-5}$, agrees with the floor test's $5.32\times10^{-5}$.
- $c$ tracks the supervised tokens per step (Section 8).
- $D$ comes from document counts. Two independent trace ratios between the mean-map and floor-test pipelines, 1.94
  and 2.10, multiply to 4.07 against $D=3.85$.
- A direct check at candidate step 2000 compares per-document gradients with real B16 gradients, one draw
  (`results/flipflop/lin_cand_lr0.12_dcheck.json`). At $D=3.85$ the Kronecker-model trace of the step covariance is
  within 2% of the direct B16 trace. The implied $D$ depends on the metric of the trace:

  | metric | $P_{\rm eff}$ | $I$ | $K^\top K$ (whitened) |
  |---|---|---|---|
  | implied $D$ | 4.15 | 4.86 | 5.33 |

Three corrections follow from the edge series:

- a stability constraint on $P$;
- the discretization term of the fluctuation, dropped in Lemma 4;
- the finite-time floor in place of the stationary one.

**Stability constraint.** A mode of the linearized step with the Nesterov filter is stable if and only if
$\varepsilon\lambda<z_c:=2(1+\beta)/((1-\beta)(1+2\beta))$, which is 13.57 at $\beta=0.9$ (§4 of `polar_step_flow.md`).
For the whole step this is the constraint

$$\varepsilon\,\lambda_{\max}\bigl(P^{1/2}HP^{1/2}\bigr)\le z_c.\tag{S}$$

Status of (S):

- It is the deterministic edge with $P$ frozen, applied to the linearized polar map. The noise-averaged mean map is
  that linearization.
- The polar step is normalized, so in a toy with one sharp coordinate (§4 of `polar_step_flow.md`, normalized steps)
  crossing (S) produces a bounded period-2 oscillation, not divergence, up to $8\,z_c$. The toy's lag-1 autocorrelation
  $\rho_1$ of the sharp coordinate's step is $-0.37$ at $0.5\,z_c$ and at most $-0.95$ above $z_c$.
- The real run refutes that prediction in both arms (§4 of `polar_step_flow.md`, real-run test, with the table). Over
  the top 20 modes of the frozen mean map, $\rho_1$ is positive on average and shows no dependence on $z$, as along
  random directions and for momentum-filtered noise. The modes above $z_c$ average $\rho_1=+0.41$ (candidate) and $+0.36$
  ($\ell=1$).
- The mean map's linear-stability prediction therefore does not describe how the top directions move. Either its $z$
  overstates the curvature the steps feel along them, or the modes are not in the oscillating regime. The first
  reading fits the small sharpness along the applied step, $\eta\lambda_{\rm dir}$ of order $10^{-4}$ at step 2000
  (`results/eos_probe/summary.md`).
- The edge ratio is therefore not evidence of edge-of-stability dynamics, and it does not decide the stability reason
  in either direction. The test covers one seed and one 40-step window, with eigenvectors frozen at its start while
  the tracker updates.
- (S) cannot see the stochastic edge set by the dispersion of minibatch Hessians, which at batch 16 may bind first.
  That edge is untested.
- Both arms violate (S) at steps 500 and 2000, and the $\ell=1$ arm stays above it through step 4500.
- The $\ell=1$ arm still finished ahead of the candidate at step 9000, 0.34478 against 0.34546 (one seed each). No
  multi-seed spread is measured at step 9000 on this cell; same-seed reruns differ by $3\times10^{-5}$ (candidate) and
  $1.2\times10^{-4}$ ($\ell=1$). Running above the edge therefore cost no final loss, and the data do not support (S)
  as a hard constraint on the metric.

**Proposition 9 (stability price).** With (S) active and multiplier $\sigma\ge0$, the first-order condition of any
objective above gains, for direction $j$, the cost

$$\sigma\varepsilon\,\frac{\partial\lambda_{\max}}{\partial p_j}=\sigma\varepsilon\,\frac{(Hy)_j^2}{\lambda_{\max}},\qquad y:=P^{1/2}v,$$

with $v$ the unit top eigenvector of $P^{1/2}HP^{1/2}$ and $y$ the top mode's displacement in parameter space.

*Proof.* With $D:=P^{1/2}$ diagonal, $\lambda_{\max}=v^\top DHDv$, and the eigenvalue equation gives $(HDv)_j=\lambda_{\max}v_j/\sqrt{p_j}$:

$$\frac{\partial\lambda_{\max}}{\partial p_j}=\frac{v_j(HDv)_j}{\sqrt{p_j}}=\frac{(HDv)_j^2}{\lambda_{\max}} .$$

∎

The price falls only on directions that couple to the top mode through $H$. Two cases show how it binds.

- **Decoupled directions.** When $H$ is diagonal in the gains' basis, $\lambda_{\max}=\max_jp_jh_j$, and (S) caps each
  direction at $p_j\le z_c/(\varepsilon h_j)$. The capped set gets exactly the inverse-curvature profile, which is
  $T^{-1}$ under (A6).
- **A coherent cross-layer top mode.** Suppose the top of $H$ is one output direction $\zeta$ shared by the factors,
  $H\supseteq h_\zeta aa^\top$ with $a_{lj}:=\zeta^\top H_{\rm out}^{1/2}J_lu_j$. Then
  $\lambda_{\max}\approx h_\zeta\sum_{l,j}p_{lj}a_{lj}^2$, and (S) becomes one budget shared by all factors,

$$\varepsilon h_\zeta\sum_{l,j}p_{lj}a_{lj}^2\le z_c .$$

  Each factor's admissible gain along the coherent direction is a fraction of what its own block $H_{ll}$ would allow.
  The multiplier $\sigma$ is one global scalar that per-factor statistics cannot see. This is why per-factor $H_d$
  placed the top modes three orders of magnitude below the edge.

**Where (S) binds.** Read as a constraint, (S) would cap the gain on the top mode early in the decay. The measured
series does not bear that reading out.

- At step 500 both arms sit at $2.2\,z_c$, so lowering contrast on the coherent span did not move the run toward the
  edge there.
- In mid-decay the $\ell=1$ arm sits closer to the edge than the candidate, as moving gain onto the sharp span
  predicts. At step 4500 its $\varepsilon\lambda_{\max}$ is 1.64 times the candidate's.
- At step 6000 the arms are level, and $\ell=1$ is slightly above the candidate at steps 7500 and 8500.
- (S) relaxes in the decay for both arms, sooner for the candidate ($0.83\,z_c$ at step 4500) than for $\ell=1$
  ($1.4\,z_c$).

The $\ell=1$ arm ran above the linearized edge at steps 500 to 4500 without a final-loss penalty, so a stability
reason for contrast would need either the stochastic edge or the attractor model below.

**Self-stabilization.** In the real network the curvature adapts. Progressive sharpening raises $\lambda_{\max}$
toward the edge, and self-stabilization holds it there (Cohen et al. 2021; for preconditioned methods, Cohen et al.
2022). A fixed-$H$ model cannot show either effect. If the run self-stabilizes, (S) is an attractor rather than a
constraint that $Y$ must meet: $Y$ then decides along which directions $H$ stops sharpening, not whether contrast is
needed. Both arms sitting at the same $2.2\,z_c$ at step 500 favors that reading.

**Proposition 10 (fluctuation near the edge).** For one mode of $PH$ with $z=\varepsilon\lambda$ and additive noise
of variance $c\lambda$ per gradient, the Nesterov recursion has stationary energy $\tfrac14\varepsilon c\lambda\,f(z)$
with

$$f(z)=\frac{2\bigl[(1+\beta)+\beta(1-\beta)(1+2\beta)\,z\bigr]}{(1+\beta z)\bigl[2(1+\beta)-(1-\beta)(1+2\beta)\,z\bigr]},\qquad f(0)=1,\quad f\to\infty\text{ as }z\to z_c .\tag{8}$$

*Proof.* The state $(x_t,m_{t-1}/\lambda)$ of §4 of `polar_step_flow.md` evolves by its $2\times2$ matrix plus the
noise vector $\bigl(-\varepsilon(1-\beta^2),(1-\beta)/\lambda\bigr)\xi_t$. Solving the discrete Lyapunov equation
symbolically gives (8), which `results/optimal_metric/near_edge.py` checks against a direct simulation. ∎

| $z$ | 0.1 | 5 | 10.7 | 11.67 | 13 |
|---|---|---|---|---|---|
| $z/z_c$ | 0.0074 | 0.37 | 0.79 | 0.86 | 0.958 |
| $f(z)$ at $\beta=0.9$ | 0.94 | 0.48 | 1.08 | 1.58 | 5.09 |

- Momentum lowers the fluctuation at moderate $z$, to a minimum of 0.47 near $z\approx4$. There the SDE floor
  over-predicts the top modes' energy.
- $f$ returns to one at $z\approx10.5$ and diverges within the last 15% before the edge. Above the edge the linearized
  recursion has no stationary energy and (8) is undefined. That holds for both arms at steps 500 and 2000
  ($1.7$–$2.5\,z_c$) and for $\ell=1$ at step 4500.
- At step 4500 the candidate sits at $0.83\,z_c$, where (8) gives $f\approx1.3$. At step 6000 both arms sit at
  $0.79$–$0.80\,z_c$, where $f\approx1.1$.
- From step 7500 on both arms sit at or below $0.43\,z_c$, where $f$ lies between 0.48 and 0.56.
- The marginal noise price of a top mode carries $f+zf'$, which diverges at the edge. It acts as a soft barrier that
  reinforces (S).
- (8) has additive noise only. Multiplicative noise adds a dispersion term that moves the pole below $z_c$ (the
  stochastic edge). That shift is not derived here.

**Finite-time floor.** The stationary floor $\tfrac{\varepsilon c}4\operatorname{tr}(HP)$ over-predicts the measured
fluctuation energy at step 2000 by a factor of five or more (`results/floor_test/noise_floor/`, as relayed). Under
(1), at constant $\varepsilon$ from a zero start, mode $i$ holds
$\tfrac14\varepsilon c\lambda_if(z_i)\bigl(1-e^{-2\varepsilon\lambda_i\Delta t}\bigr)$ after $\Delta t$ steps. A factor of
five therefore puts most of $\operatorname{tr}(HP)$ in modes with $2\varepsilon\lambda_i\Delta t\lesssim1$, which never
equilibrate.

- The energy of those slow modes grows as $\tfrac12c\lambda_i^2\sum_t\varepsilon_t^2$ and does not drain on the
  schedule. In the gap model of §5h item 5 it belongs to $a$, not to the learning-rate-proportional term $b\,\eta$.
- Their noise price is second order in their gain (proportional to $\lambda_i^2$), so their optimal gain is set by
  progress, which is linear and unsaturated for them: $p_j\propto\mathrm{SNR}_j/n_j$.
- The objective must use (1) from the run's actual start, never $F$.

**Which constraint binds in which phase.** The columns are the three groups of modes of $\varepsilon P^{1/2}HP^{1/2}$:
the top coherent modes ($\varepsilon\lambda>z_c$ early in the decay), the intermediate modes that relax within
the remaining horizon ($\lambda E_t\gtrsim\tfrac12$), and the slow modes ($2\varepsilon\lambda\Delta t\lesssim1$). The
rows follow the measured linear decay from step 0.

| phase | top coherent modes | intermediate modes | slow modes |
|---|---|---|---|
| early decay (step 500, $\eta\approx0.94$) | above (S) in both arms, (8) undefined, progress saturated | progress saturated under (Cons) (Proposition 6) | progress linear, gain $\propto\mathrm{SNR}/n$ |
| mid decay (steps 2000–4500) | above (S) in both arms at step 2000; at step 4500 the candidate below it ($0.83\,z_c$) and $\ell=1$ above it ($1.4\,z_c$) | progress saturated under (Cons) while $\lambda E_t\gtrsim\tfrac12$ | as in early decay |
| late decay | both arms below (S) ($0.80\,z_c$ or less from step 6000), floor frozen at $\tfrac{\sqrt\pi}8c\sqrt{\lambda\varepsilon_0/t_d}$ | noise price peaks at freeze-out, $z\approx0.5$ (Proposition 8) | leftover $\tfrac12c\lambda^2\sum\varepsilon^2$ |

Each of the three reasons for contrast on the coherent span has a different status.

- **Noise.** Under (SDE) and (Pers) the schedule-aware noise price is at most $0.21/T_{\rm eff}$ per unit
  signal-to-noise ratio, for the whole coherent network as well as for one factor (Section 9). Noise alone therefore
  asks for little contrast, and its peak is a small bump on the modes freezing out late in the decay. This holds for
  modes below the edge.
- **Stability.** Unsupported. By the mean map the $\ell=1$ arm sat above the linearized edge through step 4500 yet
  finished level with or ahead of the candidate. The real top modes show no period-2 oscillation at step 2000 (§4 of
  `polar_step_flow.md`, real-run test), so the mean-map edge ratio is evidence neither for nor against a stability
  reason.
  - That reason needs the stochastic edge, a measured curvature along the top directions, or the attractor model.
  - Under the attractor model $Y$ decides where $H$ stops sharpening rather than whether contrast is needed.
- **Saturation.** Requires a time-varying (Cons) optimum with horizon $E_t$, which is not derived. Proposition 6 solves a
  one-shot window with constant gains. Under (Cons) a consumed direction has $s_j\to0$ and gets $p_j\to0$ in every phase,
  so "saturation relaxes as $E_t$ shrinks" needs fresh signal on fast directions, a moving valley (§5c of
  `polar_step_flow.md`) that is not modelled.

The loss gap between the arms fits $a+b\eta$ and closes as $\eta\to0$ (§5h item 5), which bears on the timing of
contrast without settling it. A learning-rate-proportional $b$ is also the signature of a floor difference, the noise
mechanism, so the gap shape does not discriminate between the three reasons.

The 40-step windows show no deficit of start-point progress for the low-contrast arm at any state, though that progress
is mostly restoring (Section 8).

## 10. What a training run can estimate

Columns:

- needed by: the result that uses the quantity;
- estimator: how a run measures it;
- cost: the extra compute per measurement;
- relative SE: the relative standard error after $N$ samples;
- online: whether a run can track it during training.

| quantity | needed by | estimator | cost | relative SE | online? |
|---|---|---|---|---|---|
| $v_j$, $T_j$ | all | running second moment (already kept as $q$ and by the tracker) | none | $(2/N)^{1/2}$ | yes |
| $n_j$ | all | from $D$ and the partner factor | none | exact | yes |
| pooled $\mathrm{SNR}_U$, $\mathrm{SNR}_B$ | (4') | split-half or lagged products pooled over $m$ directions | none extra | $\sqrt2/(\mathrm{SNR}\,N\sqrt m)$ for $N\ll1/\mathrm{SNR}$ | yes, hundreds of steps |
| per-direction $\mathrm{SNR}_j$ | (3), (5), (7) | same, one direction | none extra | $\sqrt2/(\mathrm{SNR}_j N)$ | no |
| $\omega_l$, $\omega$ | Proposition 3 | one Gauss–Newton vector product of $P\zeta$ (Section 5) | one forward and backward | of order $N^{-1/2}$ for a scalar | yes, every few steps |
| $\omega_j$ | Proposition 2 | the same product, per direction | the same | of order one per sample per direction | pooled bins only |
| $\lambda_i$, fast or slow | Propositions 6–8 | Lanczos on $P^{1/2}HP^{1/2}$ | about 20 products, rarely | small | yes, with (Shape) between |
| $\varepsilon\lambda_{\max}$, top mode $y$ | (S), Proposition 9 | power iteration on the noise-averaged mean map | a few products per check | small | yes; it moves with $\eta(t)$ and sharpening, so check every few hundred steps |
| stability multiplier $\sigma$ | Proposition 9 | not estimated: whether (S) constrains the metric is open (Section 9b) | none | none | yes |
| $s(t)$ | time dependence | growth of $\operatorname{tr}T$ | none | small | yes |
| $\theta_l$, $\mu$ | all | solved from (N) | none | follows the inputs | yes |

The hardest quantity is the per-direction persistent signal $s_j$. The signal is about 4–5% of each step's squared
norm, so the per-gradient signal-to-noise ratio is of order $3\times10^{-3}$.

- The best unbiased estimator in a window of $N$ gradients is the pairwise product over distinct steps,
  $\bigl(\|\sum_tg_t\|^2-\sum_t\|g_t\|^2\bigr)/(N(N-1))$ per direction, which split-half and lagged products
  approximate.
- Its relative error is $\sqrt2/(\mathrm{SNR}_jN)$ while $N\ll1/\mathrm{SNR}_j$, so a 10% error on one direction needs
  thousands of steps, longer than the gradient persists.
- The optimizer's own states give $m_j^2-\tfrac{1-\beta}{1+\beta}q_j$ for the signal. A relative error $\delta$ in $q_j$
  becomes a bias of $\tfrac{1-\beta}{1+\beta}\delta/\mathrm{SNR}_j$, about $16\delta$ at $\beta=0.9$.
- Same-step split-half products include the restoring gradient $H\delta_t$, which adds about
  $\tfrac12\varepsilon\lambda_j$ to the measured $\mathrm{SNR}_j$. That is the same order as the thresholds in (3) and (7),
  and products lagged beyond the relaxation time avoid it.
- The instantaneous and persistent span signals differ by a factor of about three relative to the bulk (Section 7).
  Which one the optimum needs depends on the horizon, so the lag of the product must match it.

Pooled over hundreds of directions, as (4') needs, the signal is estimable within hundreds of steps. The per-direction
profile is not, so a practical rule acts on a few pooled sets, such as the tracked span and the bulk.

## 11. Numeric check

The script builds a synthetic network with the structure of Section 1, maximizes each objective numerically, and
compares the closed forms against the numerical optima (`python results/optimal_metric/check.py`, output `check.log`).

- Network: four factors of 16 directions sharing a 40-dimensional output space through a common Jacobian component, so
  half of $\operatorname{tr}(HPHP)$ at the identity metric is cross-layer (the measured share is about 90%).
- Noise $cH$ (A6) and norm (N) with $n_j=1$. Each factor's basis diagonalizes $H_{ll}$ (E).
- Signal-to-noise ratio of median $3\times10^{-3}$, growing slightly with curvature and scattered per direction
  (suite A), or uniform (suites B and C).
- Learning rates as multiples of $\varepsilon_0$, the rate at which the own-curvature optimum meets (N).
- The numerical optimum is the best of several SLSQP restarts.

**Myopic objective.** Each cell is the regret $(\Phi_{\rm num}-\Phi)/|\Phi_{\rm num}|$, zero at the optimum. The
metrics compared are Proposition 2 (exact), Proposition 3 (flat coherence), the parent's damped inverse
$(T+\theta_lI)^{-1}$ with $\theta_l$ optimized per factor, the per-factor optimum that ignores cross-layer terms, the
identity and $T^{-1}$.

| suite | $\varepsilon/\varepsilon_0$ | Prop. 2 | Prop. 3 | damped | per-factor | identity | $T^{-1}$ |
|---|---|---|---|---|---|---|---|
| A, scattered SNR | 0.1 | 0 | 0.009 | 0.29 | 0.026 | 0.30 | 0.84 |
| A, scattered SNR | 1 | 1.6e-4 | 0.052 | 0.69 | 1.18 | 17.8 | 1.11 |
| B, uniform SNR | 0.1 | 0 | 0.024 | 0.019 | 0.19 | 0.87 | 0.36 |
| B, uniform SNR | 1 | 0 | 0.11 | 0.092 | 4.9 | 188 | 4.3 |
| C, uniform SNR, no cross terms | 0.1 to 3 | 0 | 0 | 0 | 0 | 0.22 to 1523 | 0.016 to 18 |

- Proposition 2 matches the numerical optimum to machine precision wherever $\theta>0$. With $\theta<0$ (suite A at
  $\varepsilon\ge\varepsilon_0$) the coupled problem is not convex on the constraint set, Moré–Sorensen does not
  certify the stationary point across several pairs (Section 6), and the fixed point sits up to $1.6\times10^{-4}$
  below the best restart.
- The parent's damped inverse is exactly optimal without cross-layer terms (suite C), with $\theta_l$ equal to
  Proposition 1's to three digits. With cross-layer terms and uniform signal-to-noise ratio it loses up to 12% (suite B),
  the coherence factor of Proposition 2. With scattered signal-to-noise ratio it loses 17% to over 100% (suite A), since it
  cannot weight directions by $\mathrm{SNR}_j$.
- Ignoring the cross-layer price collapses once $\varepsilon\gtrsim0.3\varepsilon_0$.
- The optimum beats the identity and $T^{-1}$ at every learning rate in every suite.

**Damping against the learning rate.** $\theta$ in units of the factor's median $T_j$, median over factors:

| $\varepsilon/\varepsilon_0$ | suite C, Prop. 1 | suite B, damped fit | suite B, Prop. 2 |
|---|---|---|---|
| 0.02 | 47.5 | 29.2 | 37.9 |
| 0.1 | 5.38 | 0.87 | 1.74 |
| 0.3 | 0.724 | 0.0076 | 0.082 |
| 1 | 0.0014 | −0.045 | −0.026 |
| 3 | −0.037 | −0.051 | −0.045 |

The damping falls monotonically with $\varepsilon$ in every suite, crosses zero at $\varepsilon_0$ without cross-layer
terms, and without them stops at $-\min_jT_j$ (Proposition 4). The cross-layer price lowers it at every learning rate, as
Proposition 3 predicts.

**Level within the family (suite A).** Formula (4) matches the numerical optimum of the level to four digits on all
nine interior optima. The explicit form (4') is within 1% at $\varepsilon=0.02\varepsilon_0$ and within 18% at
$0.1\varepsilon_0$. Both effects of Section 6 appear: on factor 0 the level falls toward $\ell_B$ as $\varepsilon$
rises (damping), while on factors 1 and 3 it rises above $K_H$ (the coherence price cuts the low-signal bulk). From
$0.3\varepsilon_0$ the optimum of most factors sits at the search bounds, all bulk gain or none, where (4) as an
interior condition does not apply.

**Saturating progress (Proposition 6), one factor, uniform signal-to-noise ratio.** The script maximizes
$\sum_j(s_j/h_j)(1-e^{-Eh_jp_j})$, which is the (Cons) progress of Section 3 at horizon $E/2$ up to a factor that $\mu$
absorbs. The Lambert solution of that objective matches its numerical optimum to $10^{-13}$ at every horizon, which
checks the algebra of (5) but not the progress model. The columns are the script's relaxation number $\lambda E$ at the
optimum, twice the (Cons) value, the slope $d\log p/d\log h$ of the optimal gains (0 for the identity, −1 for inverse curvature), and the ratio
identity over $T^{-1}$ of the one-step slope and of the progress over the horizon.

| median $\lambda E$ | slope | one-step ratio | horizon ratio |
|---|---|---|---|
| 0.014 | −0.03 | 3.63 | 3.41 |
| 0.22 | −0.22 | 3.63 | 2.25 |
| 2.3 | −0.68 | 3.63 | 0.88 |
| 14 | −0.93 | 3.63 | 0.92 |

The optimal gains move from the identity to inverse curvature as directions saturate. The one-step slope ranks the
identity above $T^{-1}$ at every horizon, while the progress over the horizon reverses the order once the tabulated
$\lambda E$ reaches about one, a (Cons) relaxation number near $\tfrac12$.

**Schedule (Proposition 7), one factor.** The schedule holds $\varepsilon=0.01$ for 1500 steps and decays linearly to
zero over 1500, with progress linear in the gain. Leftover energy (6) matches the exact recursion to 0.3% per mode.
$L_{\rm final}$ relative to the start, lower is better:

| metric | $L_{\rm final}$ |
|---|---|
| numerical schedule optimum | −2.397 |
| rule (7) | −2.397 |
| identity | −2.266 |
| myopic price, no drain | −0.612 |
| $T^{-1}$ | −0.617 |

Rule (7) recovers the schedule optimum. Pricing noise without drain loses three quarters of the achievable decrease,
and so does $T^{-1}$, while the identity comes within 6%. Against the myopic rule, the schedule optimum raises the gain
on fast modes ($z>10$) by 2.9 to 23 times. With linear progress, the drain removes most of the case for contrast, as
Section 9 states.

**Near-edge factor (Proposition 10).** `results/optimal_metric/near_edge.py` solves the Lyapunov equation symbolically
and recovers (8) exactly. Over the range up to $0.88z_c$, a direct simulation of the recursion agrees with (8) within
1.2%, and the table of Section 9b comes from (8).

## 11b. Status of the design rule

The propositions above give a damped inverse $(T+\theta I)^{-1}$ for the myopic objective (Proposition 1) and as limits
of the schedule objective. An audit of the derivation of $\theta$ for the real run (`results/theta_audit/audit.md`,
auditing `results/metric_score_full/derivation.md`) finds that a damped inverse with a derivable $\theta$ is not
supported as derived. Its symbols, per side: $y_j$ is the gain along the eigenvector $e_j$ of $T$ (step $-y_jg_j$),
$\sigma_j:=s_j/v_j$ the signal-to-noise ratio along $e_j$, $\kappa_j$ the measured marginal noise curvature of row $j$
per unit noise, and $\mu$ the multiplier of the step norm.

- **The window objective has zero net noise cost.** Under stationarity the restoring credit of a window equals its
  noise cost at every $z$ (§5h item 19 of `polar_step_flow.md`). The noise term survives only in the final-loss
  objective.
- **The cross-layer cost is a per-row tax, not a global factor.** It enters row $j$ through
  $\bigl[(H\circ C)y\bigr]_j$. One factor $1/(1-\chi)$ with the measured cost share $\chi$ is exact only when every row
  has the same share, and it overcharges stiff directions while undercharging the bulk.
- **The merged Frobenius constraint is per pair.** It weights the $A$-side gains by $B$ and has an $A$–$B$ cross term
  $\xi_j>0$, positive because both factors' noise comes from one gradient, so it is not a fixed norm per side.
- **Flat signal-to-noise is contradicted.** $\sigma_j$ is 1.2–2.3 on the top whole-network modes and zero within
  error on random directions (§5h item 20 of `polar_step_flow.md`).

Under these findings the one-step model's optimum per direction is

$$y_j=\frac{\sigma_j}{\kappa_j+\mu(\nu+\sigma_j)},$$

with a plateau at $\sigma_j/(\mu(\nu+\sigma_j))$ on directions that relax within the remaining schedule. The damped
inverse $(T+\theta I)^{-1}$ is its limit for slow modes with Kronecker noise, no cross term, flat signal-to-noise and
noise proportional to curvature (A6). The optimum is a statement of the myopic model only, since its per-step scores
fail the ordering gate (Section 8).

Measured structure at the candidate's mid-run state (`polar_step_flow.md` §5h, the items on $c$ and on per-side
structure):

- Within a side $\kappa_j\approx a\,\tau_j^{\alpha}$ on the sketched span, with median $\alpha\approx1.5$ and median
  $R^2\approx0.92$. In the bulk, $\kappa_j$ against the diagonal of $T$ has median exponent about 1.2.
- The cross-layer factor of a group, its row of the whole-network noise cost over its own block, is close to uniform
  across layers and not across modules.
- The row-side factor of each side is close to one, so the within-side factor of about 15 between $c$ and the
  calibrated $c_{\rm eff}$ is unexplained.

**The design rule.** The rule carried forward is a damped inverse with fixed form and one level.

- Form $Y\propto(\hat T+\theta I)^{-1}$ with exponent one, by choice rather than by fit to the measured $\alpha$.
- Damping $\theta=G\sqrt{\operatorname{tr}T_{\rm side}}$ per side, with $G$ constant in time. The non-myopic sketch of
  `docs/notes/nonmyopic_metric.md` (in progress) gives this form. The myopic $\theta$ of Proposition 4 is not used,
  because it diverges as the learning rate falls.
- Placement, in raw coordinates or in coordinates whitened by polon's diagonal, is open.
- No model-based ranking of rules is validated. The test is the final-loss evaluator (`results/finalloss_eval/`, in
  progress), and a training sweep is gated on an independent audit (`docs/plans/damped_inverse_case.md`).

**Damped PPCA.** In the family $Y=D^{-1/2}N^{-1}D^{-1/2}$ with $N=\ell(I-UU^\top)+UKU^\top$ (§1b of
`polar_step_flow.md`), damping $N$ to $N+\theta'I$ shifts both the level, $\ell\to\ell+\theta'$, and the span weights,
$K_i\to K_i+\theta'$.
- The candidate deploys the PPCA level $\ell_{\rm PPCA}<1$. The $\ell=1$ arm is therefore approximately the damped
  PPCA metric with $\theta'=1-\ell_{\rm PPCA}$, approximately because $\ell=1$ leaves $K$ unshifted.
- polon deploys $\ell=1$ and adds the damping $\delta$ of §5h item 22 of `polar_step_flow.md`.
- The final eval losses fall in the order of increasing bulk damping. Columns: eval loss at step 9000, one seed per
  arm; same-seed reruns differ by at most $1.2\times10^{-4}$ (`docs/plans/polon_lever_ablations.md`).

| arm | final eval loss |
|---|---|
| candidate (PPCA level) | 0.34546 |
| $\ell=1$ | 0.34478 |
| polon | 0.34405 |

This ordering is consistent with damping as the operative difference. It is not derived from the rule above.

## 12. Not verified

- Whether any model-based score ranks rules by final loss. Per-step scores fail the ordering gate (Section 8), and the
  final-loss evaluator is in progress.
- The drift part of the mean gradient is not separated from the restoring floor at any state.
- Whether any direction's progress saturates (Proposition 6) is not tested. The own-state progress ratios of
  Section 8 do not require it.
- The whole-network spectrum is known only at its top (the edge series of Section 9b) and through the floor ratio at
  its bottom. A Lanczos run on $P^{1/2}HP^{1/2}$ under each rule, at several steps, gives the rest of the spectrum.
- The time-varying optimum under (Cons) over the schedule, which the saturation reason for contrast needs, is not
  derived.
- Whether the run self-stabilizes, which the attractor reading of (S) needs, is not tested beyond the equal edge ratio
  of the two arms at step 500.
- Proposition 9 is not in the numeric check, and neither is the coherent-mode budget form.
- The stochastic edge (minibatch-Hessian dispersion) and its shift of the pole in (8) are not derived or measured.
- The near-edge factor (8) is for a fixed mode with additive noise. The polar step's normalization near the edge is
  outside it and checked only on a toy. The real-run test of the toy's period-2 prediction (step 2000, both arms)
  covers one seed and one 40-step window with eigenvectors frozen at its start.
- The intermediate and slow columns of the phase table of Section 9b assume $H$ fixed through the decay.
- (E) fails for the family when $D$ is not flat on the span. Solving (3b) by Jacobi iteration on the measured
  $((H\circ H)p)_j$ is derived but not run, and its convergence on the real coupling is not shown.
- The coherence data come from one state (step 250) and one split, span against bulk.
- The row side, held fixed by (R), and the coupling of the two factors of a pair through one (N) are not optimized.
- Proposition 8 holds the future gains fixed and treats one factor. The joint time-varying optimum over the schedule is
  not derived.
- Apart from the edge series and the own-state scores at steps 2000 and 4500, the measured inputs come from single
  states: step 250 and the floor ratio at step 2000.

## Provenance

- Model, (A6), (Lin), the step-250 measurements: `docs/notes/polar_step_flow.md` §5h items 5 and 8–11, §5i.
- One-step progress and cost ratios: `results/kp_test/analyze.log` (form `linR`).
- Cross-layer share of the second-order term: `results/signflip/analysis.txt`.
- Span and bulk coherence and the split of the $\ell=1$ extra cost: `results/span_coherence/analysis.txt` (pooled lines).
- Bulk and span signal-to-noise ratios: `results/t_vs_gn/snr_bulk.py`, `snr_bulk_cand.json`; bulk signal share:
  `results/t_vs_gn/level_rho.md`.
- 40-step window terms: `results/decay_split/split.json`, `split_after_7500.txt`; the split $T_1=P_0+X$:
  `t1_relabel.log`; the second-order forms: `window_model.log`.
- Own-state one-step scores: `results/metric_score/own.log`, `own_2000.json`, `own_4500.json`, `analyze_fp32.log`,
  `analyze_s250_fp32.log`.
- Noise-side validation, ordering gate, floor and per-side structure (Sections 8 and 11b), in worktree
  `.claude/worktrees/agent-aa1141f5a2cd097b3` under `results/metric_score_full/`:
  - window factor `analyze_gate1.log`, noise scale `tokens_per_step.log`, `c_reconcile.log`;
  - ordering gate `pareto_fx.log`, floor `floor_check.log`, late myopic θ `theta_late.log`;
  - structure `kappa_tau_s4500_cand.log`, `group_share_s4500_{cand,l1}.log`.
- Scorer audit: `results/polar_score_audit/audit.md`.
- Status of the design rule (Section 11b): `results/theta_audit/audit.md`, checks `checks.py` / `checks.log`; final
  eval losses: `results/long_pair/lin_cand_lr0.12.out`, `lin_cand_l1_lr0.12.out`, and the polon reference in
  `docs/plans/polon_lever_ablations.md`.
- Numeric check: `results/optimal_metric/check.py`, output `check.log`, `check.json`.
- Near-edge factor (8): `results/optimal_metric/near_edge.py`, output `near_edge.log` (symbolic Lyapunov solution,
  scipy Lyapunov and simulation agree, `VERDICT PASS`).
- Edge series $\varepsilon\lambda_{\max}/z_c$ at steps 500–8500, both arms (noise-averaged mean map, noise from 128
  sequences), noise kernel norm $K$ and in-run $c$: `results/eos_probe/summary.md`, `eos_probe_summary.json`; library
  `lora_playground/precond_sharpness.py` at commit 857adf11 (one-sided branch, mean-map edge).
- Documents per packed slot $D$: `results/trace_reconcile/doc_count_check.json`; direct check
  `results/flipflop/lin_cand_lr0.12_dcheck.json`.
- Period-2 test at step 2000 and the per-read edge ratios: `results/flipflop/analyze.py`, `analyze.log`, `summary.json`;
  toy curve `toy_rho1.py`, `toy_rho1.log`.
- Floor over-prediction at step 2000 and the floor test's $c$: `results/floor_test/noise_floor/`.
- Normalized and polar steps above the edge (toy): `results/norm_edge/toy.py`, `toy.log`, `toy_msign.py`,
  `toy_msign.log`.
- Schedule (linear decay from step 0, `--lr_scheduler_type hold_power --hold_frac 0 --decay_power 1`):
  `results/long_pair/lin_cand_l1_lr0.08.out`.
- Audit of this note (re-derivations, independent checks `audit_checks.py` / `audit_checks.log`, script re-runs, and
  the final losses of the two arms): `results/optimal_metric_audit/`.
- Edge of stability and self-stabilization: Cohen et al., "Gradient descent on neural networks typically occurs at the
  edge of stability" (ICLR 2021); Cohen et al., "Adaptive gradient methods at the edge of stability" (2022).
- Trust-region optimality condition: J. J. Moré and D. C. Sorensen, "Computing a trust region step", *SIAM J. Sci.
  Stat. Comput.* 4 (1983), 553–572.
