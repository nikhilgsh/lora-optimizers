# Damping of polon's d-side damped inverse from the final loss

**Objective.** Every step below minimizes one quantity: the expected loss at the last step $T_{\rm run}$ of a run
on the linear decay. This is the non-myopic window cost of `nonmyopic_metric.md` (NM) integrated over the whole
schedule, NM (1). No step uses a per-step loss, a one-step improvement or a matching condition at one direction.

**Status.** Working model: the time-varying noisy quadratic of Section 2.2. Sections 2.7–2.8 are superseded; θ waits for `results/theta_pers_attrib/`.

**Earlier status.**
- The noise term comes from the whole-network Fisher identity $C=H/N_{\rm tok}$ (Proposition 1). The per-side
  coupling factor χ of the earlier derivation, and its threshold, are withdrawn. Its drain premise contradicts that
  identity (`docs/plans/theta_derivation_audit.md` §1b).
- The signal law comes from the band measurement of `results/link_L2/`. The part of the band signal proportional
  to η is the noise floor's restoring gradient, not signal (Proposition 3). The constant part $b$ is the signal, and it
  persists: in bins of relaxation $z$ from 3 to above 30 it keeps 0.6–1.15 of its value between checkpoints, where
  consumption predicts $10^{-5}$–0.25 (`results/link_L2/zbins.py`; cand and ℓ=1). The model is therefore (Pers).
- Under (Pers) with the step norm fixed, the family's optimum is the identity (θ = ∞), which contradicts the measured ordering
  in which T⁻¹-type d-side metrics beat the identity (`polar_step_flow.md` §1). Under (Pers) the unconstrained learning rate is infinite, so the
  learning rate sits at a stability limit (Section 2.7). With that limit, the optimum is interior. The limit is set
  by the top eigenvalue of the whole-network $M$, which the per-side spectra on disk do not contain.
- **No θ from this model is usable yet.** The rule (9) is the consumed-signal limit, which the data exclude. The
  edge-limited rule of Section 2.7 needs $\lambda_{\max}(M)$ as a function of θ, a measurement on checkpoints that do
  not exist (Section 2.7).
- The component check against the floor ablation (Section 4) has the measured sign under both signal laws, with a
  size 33–60× too large. The "identity loses" check cited earlier compares r-side metrics and is withdrawn; the only
  d-side identity evidence is an ordering from short B16 runs (`polar_step_flow.md` §1, ordering 1).

## 0. Per-link accuracy ledger

$e_K:=d\ln\theta/d\ln K$ and $e_Z:=d\ln\theta/d\ln Z$ are the elasticities of Section 0.1. On cand s4500, the local
$e_K$ is $-1.44$ [−1.78, −1.28] and $e_Z$ is 0.30–0.41 (`theta_derivation_audit.md` §2 item 6, §3). "Pending" names
the directory where another agent is measuring the link.

| link | quantity approximated | real-model measurement | error | effect on θ | status |
|---|---|---|---|---|---|
| L1 Fisher scale | own-side $\tau_j/\kappa_j$ over $r/N_{\rm tok}$, $\tau_j$ within 2× of θ₀ | `results/theta0_gate/`: polon recipe, ckpt s4500, layers 5 and 11 (28 sides) and layer 2 (14 sides) | ×1.05–1.27 | (P1): θ ×1.07–1.41 | measured |
| Fisher, whole network | $C=H/N_{\rm tok}$ including the cross-side blocks | `results/theta_coupling/` (cross-side share of $\xi^\top G\xi$ ≈ 0.89, $\chi_n$ 59–73, provisional) | cross blocks unmeasured against $C$ | sets the noise term (Proposition 1) | pending |
| Sep, side separability | $\operatorname{tr}f(M)$ replaced by $\sum_s\operatorname{tr}f(M_{ss})$ | toy `results/theta_derivation_audit/l9_toy.py` (24 sides, $C=H/N$) | pinched/exact noise loss 1.09–1.33 when drained | (P2)-like; sign bounded by Lemma 2 | toy only; real: joint $\operatorname{tr}f(M)$ on one layer's two sides, CPU at the theta_coupling ckpt |
| floor law | the η-proportional band signal is the floor's restoring gradient $H\Delta$ | `results/link_L2/bands.log` (8 states); `docs/notes/gap_model.md` Part B | slope $a$ consistent with Proposition 3 in order of magnitude | removes $a\eta$ from the signal | derived; per-direction check unmeasured |
| L2, consumption of $b$ | whether $b$ decays as $e^{-z}$ (Init) or persists (Pers) | `results/link_L2/zbins.py`, cand and ℓ=1 | high-$z$ bins keep 0.6–1.15 of $b$ (Init predicts $10^{-5}$–0.25); Pers fit rms 0.04–0.11 against Init's 0.28–0.58 | Init: θ from (9); Pers at fixed norm: θ = ∞; Pers at the edge: Section 2.7 | measured: Pers. Init contradicted |
| Edge | the learning rate sits at $arepsilon_{
m peak}\lambda_{\max}(M)=z_c$ | own-side spectra (`results/theta_derivation/edge.py`); `gap_model.md` Part A (whole-network top modes of $M$ near the edge) | own-side top relaxation 7e-4 of $z_c$ for the recipe-like metric; the binding mode is cross-side | sets ζ in Section 2.7 | unmeasured as a function of θ; needs checkpoints |
| L8, one SNR per side | $\mathrm{SNR}_j=b$ | `results/link_L2/bands.log` | $b$ grows with τ: about $1.8\times10^{-4}$ near θ₀, about $2\times10^{-2}$ above $9\theta_0$ | head-heavy $b$ favors less contrast (Section 4) | measured by band; not in the rule |
| L3 fixed shape | one θ for the run against the best $\theta(t)$ | `results/theta_realcheck/` tv, 42 sides; tag conv pending | model loss +11.5% (a3), +3.8% pooled / +8.0% median (pl), caps hit | (P8): not a perturbation | unresolved |
| L4 linear step | polar damping $\Gamma_j$ of the deployed gain | `msign_det_equiv.md`; `results/link_L4/` | Γ = 0.40–0.76 on noisy directions | (P2Γ) | contradicted in size; pending |
| L5 DC / momentum | continuum loss against the exact momentum recursion; per-step relaxation below the edge | `results/link_L4/`; toy (NM §5) | toy $10^{-6}$; real top modes near the edge (`gap_model.md` Part A) | closed-loop factor on the noise term (P2f) | pending |
| L13 constant statistics | κ, τ, $b$ fixed within one refresh | `results/early_stats/summary.log` | static after step 500; trace e-fold ≥ 15k steps after s2000 | (P3): under 1% per 200-step refresh | measured; step-200 refresh in the transient |
| Tail | $\sum_j\tau_j/(\tau_j+\theta)^2$ and $\sum_j1/\tau_j$ from $\hat T$ (sketch plus diagonal bulk) | `results/theta_realcheck/logs/validate_spec.log` checks trace and top-16 only | band and bottom of $\hat T$ unmeasured | (P3) per band | unmeasured; CPU: (9) on $\hat T$ against (9) on the full $T$ at one ckpt |
| State | cand and ℓ=1 spectra stand for polon's | none: polon's spectra are not cached | unmeasured | unknown | unmeasured; one scorer pass on a polon ckpt |
| p power law | spectral exponent in the closed form | `results/link_spectral/` | closed form at fitted p over (9): 1.26 [0.59–1.76] | none in (9) | removed from the rule; pending |
| integral for sum, z₀ matching, Λ = 1 | the three shortcuts of θ₀ | `results/link_spectral/` | $\theta_{\rm fam}/\theta_{\rm bnd}$ 0.84 [q90/q10 1.9]; $\theta_{\rm fam}/\theta_0$ 0.63 [4.5] at the earlier signal scale | none in (9) | removed; pending |
| token count | $N_{\rm tok}$ in $c_T$ | `results/polon_ablate/run0.out`; `c_reconcile.log` | 23,456 loss-bearing per step; $c_{\rm net}$ = 1.22× Fisher | (P1): θ ×1.33 if the trace value holds | measured |
| $b$ (Z) | consumed signal scale | `results/link_L2/` fit $a\eta+b$ in the band | $b=1.8\times10^{-4}$, two-state fit | (P4) | measured |
| L7 noise-dominated norm | $n_j=\tau_j$ in (N) | `optimal_metric.md` (N) | signal share 5% | (P5): about −2% | measured |

### 0.1 Propagation from a link's error to θ

$\theta_{\rm fam}$ is the root of $\Phi(\theta)=0$, the left side of (S) in Section 2.3. Implicit differentiation
gives

$$e_K=-\frac{\partial\Phi/\partial\ln K}{\theta\,\partial\Phi/\partial\theta},\qquad e_Z=-\frac{\partial\Phi/\partial\ln Z}{\theta\,\partial\Phi/\partial\theta},$$

and each link's error enters through one of the following.
- **(P1) A uniform factor on $K=2S/(c_T\sqrt\nu)$**: L1, token count. $\delta\ln\theta=e_K\,\delta\ln K$, so an
  error factor $f$ in $c_T$ moves θ by $f^{-e_K}$.
- **(P2f) A closed-loop factor $f_j$ on the noise variance** (L5): it multiplies the noise term of $g$, so it enters
  (S) as $g'_j(z)=-e^{-z}+f_jz\psi(z)/Z$. A uniform $f$ is a shift $Z\to Z/f$, so $\delta\ln\theta=-e_Z\,\delta\ln f$.
- **(P2Γ) A deployed polar damping $\Gamma_j$** (L4). The loss in $z$ carries no $1/\Gamma_j$, and (N) is taken on
  the deployed step, so (S) becomes
  $$\sum_j\Gamma_jw_j\,(w_j-\bar w_\Gamma)\,g'(\Gamma_j\zeta_\Gamma w_j)=0,\qquad\bar w_\Gamma=\frac{\sum\Gamma^2w^2(1-w)}{\sum\Gamma^2w(1-w)},\quad\zeta_\Gamma=\frac{K}{(\sum\Gamma^2\tau/(\tau+\theta)^2)^{1/2}}$$
  (`theta_derivation_audit.md` §2 item 2). A uniform Γ cancels.
- **(P3) A spectral scale $\hat T=\lambda T$**: L11, L13, Tail. The deployed metric $(\lambda T+\hat\theta)^{-1}$
  has the effective damping $\hat\theta/\lambda=\theta(\tau,K\sqrt\lambda)$ on $T$, so
  $\delta\ln\theta_{\rm eff}=(e_K/2)\,\delta\ln\lambda\approx-0.72\,\delta\ln\lambda$ (measured −0.72 [−0.89,
  −0.64], `results/theta_derivation_audit/ek.py`). A band-resolved mismatch applies this to the band near θ.
- **(P4) The signal scale**: $\delta\ln\theta=e_Z\,\delta\ln Z$, with $Z\propto b$.
- **(P5) The norm's noise share**: $n_j=(1-s)\tau_j$ rescales $K$ by $(1-s)^{-1/2}$ and the noise term by
  $1-s$, so $\delta\ln\theta=(e_K/2+e_Z)\,s$.
- **(P7) The consumed fraction of $b$** (L2): with a persistent fraction π,
  $g'(z)=-(1-\pi)e^{-z}-\pi+z\psi(z)/Z$, and $\delta\theta=-(\partial\Phi/\partial\pi)/(\partial\Phi/\partial\theta)\,\delta\pi$.
  For π ≳ 0.05 at $Z=5.4$, $g'<0$ everywhere and θ = ∞ is the family's optimum (Section 2.3).
- **(P8) Fixed shape** (L3): not a perturbation (Section 2.6).

## 1. Definitions

Fix one LoRA side of width $d$ and rank $r$ unless a quantity is whole-network.

| symbol | shape | meaning |
|---|---|---|
| $T$, $\tau_j$ | $d\times d$, scalar | gradient second moment of the side, summed over its $r$ rows, and its eigenvalues in decreasing order |
| $\hat T$ | $d\times d$ | polon's online estimate of $T$ (sketch plus diagonal bulk) |
| $H$, $C$ | whole network | Gauss–Newton matrix and per-step gradient-noise covariance; $H_{ss}$, $C_{ss}$ their own-side blocks |
| $Y$ | whole network | block-diagonal metric, $Y=\operatorname{blockdiag}(Y_s)$, normalized per side by (N) |
| $M$ | whole network | $Y^{1/2}HY^{1/2}$, eigenvalues $\mu_i$; $M_{ss}=Y_s^{1/2}H_{ss}Y_s^{1/2}$ its own-side blocks |
| $s_p(t)$, $S$, $c_1$ | scalars | the side's update norm at step $t$, $S=\sum_ts_p(t)$, $c_1=\sum_ts_p(t)^2$ |
| $\nu$ | scalar | square-sum of the EMA-Nesterov filter taps, 0.0706 at β = 0.9 |
| $N_{\rm tok}$, $c_T$ | scalars | loss-bearing tokens per optimizer step, and $c_T:=r/N_{\rm tok}$ |
| $\kappa_j$ | scalar | own-side per-row curvature along $e_j$, $\tau_j/c_T$ under L1 |
| η(t) | scalar | schedule shape, $1-t/T_{\rm run}$ |
| $a$, $b$ | scalars per band | the band signal-to-noise ratio of the window-mean gradient fits $a\eta+b$ (`results/link_L2/`) |
| $Z$ | scalar | $2bS^2/c_1$; on the linear decay, $\tfrac32T_{\rm run}b$ |
| $z_j$ | scalar | relaxation number: $e^{-z_j}$ is the share of direction $j$'s initial signal loss left at $T_{\rm run}$ |
| $w_j$ | scalar | $\tau_j/(\tau_j+\theta)$ |
| $\varphi$, $\psi$ | functions | $\varphi(z)=3\int_0^1x^2e^{-zx^2}dx$, $\psi(z)=\tfrac14\varphi(z)+\tfrac34e^{-z}$ (NM (1), (2)) |
| $f$ | function | $f(\mu):=\mu^2\varphi(2\mu S)$ |

## 2. Derivation

### 2.1 Noise term from the whole-network Fisher identity

The coupling enters the final loss across sides within a step, through $C$ and $H$, and across steps, through the
filter's $\nu$. Proposition 1 places both.

**Proposition 1 (noise term).** Take the joint step $\Delta'=\Delta-\varepsilon_tY(H\Delta+\xi_t)$ with
$\operatorname{Cov}\xi_t=C=H/N_{\rm tok}$, momentum entering through its unit zero-frequency gain (L5). The noise part
of the final loss at $T_{\rm run}$ is

$$L_{\rm noise}=\frac{c_1}{2N_{\rm tok}}\operatorname{tr}f(M)=\frac{c_1}{2N_{\rm tok}}\sum_i\mu_i^2\varphi(2\mu_iS).\tag{1}$$

*Proof.*

$$\begin{aligned}
u&:=Y^{-1/2}\Delta,\qquad u'=(I-\varepsilon_tM)u-\varepsilon_tY^{1/2}\xi_t
&&\text{substitute }\Delta=Y^{1/2}u\\
\operatorname{Cov}(Y^{1/2}\xi_t)&=Y^{1/2}CY^{1/2}=M/N_{\rm tok}
&&C=H/N_{\rm tok}\\
\tfrac12\Delta^\top H\Delta&=\tfrac12u^\top Mu
&&\text{same substitution}\\
V_i(T_{\rm run})&=\frac{\mu_i}{N_{\rm tok}}\sum_t\varepsilon_t^2e^{-2\mu_i\sum_{t'>t}\varepsilon_{t'}}=\frac{\mu_i}{N_{\rm tok}}c_1\varphi(2\mu_iS)
&&\text{modes of }M\text{ decouple; NM Lemma 2}
\end{aligned}$$

and $\tfrac12\sum_i\mu_iV_i$ is (1). The filter's taps sum to one in the displacement and square-sum to ν in the step
norm (N), which is the cross-step correlation of the noise. ∎

Injection, drain and price all come from the same μ, so no per-direction coupling factor remains. The marginal
factor $\chi_n\approx56$ measured near θ₀ is the one-step price $\operatorname{tr}M^2/N_{\rm tok}$, the
$z\to0$ limit of (1), not a separate input.

**Lemma 2 (pinching bounds).** With $f$ convex on $2\mu S<1.21$ and concave above (inflection found numerically),

$$\operatorname{tr}f(M)\ \gtrless\ \sum_s\operatorname{tr}f(M_{ss}),$$

where "$\ge$" holds when every eigenvalue lies in the convex range, "$\le$" when every eigenvalue lies in the concave
range, and equality holds when the cross-side blocks of $M$ vanish.

*Proof.* Pinching $M\mapsto\operatorname{blockdiag}(M_{ss})$ is a unital doubly stochastic map, so the eigenvalues
of the pinched matrix are majorized by those of $M$. A sum of a convex function is Schur-convex, and of a concave
function Schur-concave. ∎

Coupling therefore raises the noise loss of slow modes and lowers that of drained modes. In the constant-step limit,
$\Sigma=\varepsilon Y/(2N_{\rm tok})$ solves the Lyapunov equation exactly, and the loss
$(\varepsilon/4N_{\rm tok})\sum_s\operatorname{tr}(H_{ss}Y_s)$ depends only on own blocks.

**Per-side surrogate (Sep).** Since $C_{ss}=H_{ss}/N_{\rm tok}$ is L1, $\sum_s\operatorname{tr}f(M_{ss})$ is exactly
the per-side noise term with own-side Fisher curvature, NM (1) with $\kappa_j=\tau_j/c_T$. The exact problem is
joint: $\partial_{\theta_s}\operatorname{tr}f(M)=\operatorname{tr}\bigl(f'(M)\,\partial_{\theta_s}M\bigr)$ depends on
every side's metric. The rule keeps θ per side with this surrogate and carries (Sep) as a link. Its loss error is
1.09–1.33 on the audit's drained toy, and its sign is bounded by Lemma 2. The band that sets θ sits near
$z\approx0.9$, next to the inflection at 1.21, where the second-order coupling weight $f''$ changes sign. This is why
the coupling's first-order effect on $\theta_s$ is expected to be small there. That expectation is a heuristic, not a
bound, and the joint computation in the ledger tests it.

### 2.2 Signal law from the band measurement

**Working model: a time-varying noisy quadratic.** The curvature is $H(t)=s(t)H_0$, and the edge and
implicit-regularization effects are ignored. The signal is the restoring gradient $\bar g=H(t)\,x(t)$ of the
displacement $x$ from the minimum, and there is no persistent drift. The measured constant $b$ is being tested in
`results/theta_pers_attrib/` as the noise floor's restoring gradient lagging the decaying learning rate under
whole-network curvature. θ is re-solved once that test reports. The derivation below is the earlier reading of the
same measurement.

`results/link_L2/` measures the signal-to-noise ratio of the window-mean gradient in bands of $\tau/\theta_0$ at
eight states. In the band $[\theta_0/3,3\theta_0]$ it falls 6.3× from s2000 to s8500 and fits $a\eta+b$.

**Proposition 3 (floor term).** Under L5, L13 and own-side Fisher noise, the noise floor contributes to the
window-mean gradient power along $e_j$, relative to the noise $n_j$, the amount

$$\frac{\mathbb E\bigl[(H\Delta)_j^2\bigr]}{n_j}=\frac{\varepsilon_t\,(HYH)_{jj}}{2\,H_{jj}}\,G_j,\tag{2}$$

with $G_j\le1$ the window-averaging factor of a mode relaxing over the 40-step window. This is proportional to
$\varepsilon_t\propto\eta$.

*Proof.* At quasi-stationarity $\Sigma=\varepsilon_tY/(2N_{\rm tok})$ (Section 2.1). The restoring gradient $H\Delta$
then has covariance $H\Sigma H=\varepsilon_tHYH/(2N_{\rm tok})$, and $n_j=C_{jj}=H_{jj}/N_{\rm tok}$. Averaging over the
window multiplies the variance of each mode by $G_j$. ∎

The η-proportional part $a\eta$ of the band signal is therefore the floor's restoring gradient, the decomposition
$\bar g=\bar g^*+H\Delta$ of `gap_model.md` Part B, where the pooled floor accounts for the measured $\|\bar g\|^2$
within 0.96–1.50×. That part is no signal and is dropped from the signal law. The cross-side terms of $(HYH)_{jj}$ make
$a$ larger than the own-side value $\varepsilon yκ/2$, by a factor of the order of the marginal $\chi_n$. This matches
the measured $a$ in order of magnitude only; a per-direction check of (2) is unmeasured.

The constant $b$ is what remains, $b=1.8\times10^{-4}$ in the band (two-state fit, `fam_pers_s4500_cand.log`). Its
fate over the run is not resolved:
- **(Init on $b$)**: consumed as the direction relaxes, $b\,e^{-z}$. At the boundary band (Init) predicts at most a
  0.55× decay over the run, which the fit cannot separate from a constant.
- **(Pers on $b$)**: never consumed, progress linear in the gain (NM Remark 5).

Both limits use only measured inputs. With a persistent fraction π, the per-direction signal function is
$(1-\pi)e^{-z}-\pi z$.

### 2.3 The final loss on the damped-inverse family

**Proposition 4 (reduction to one variable).** Take the per-side surrogate of Section 2.1, L1, one $b$ per side
(L8) and the family $y_j=a_Y/(\tau_j+\theta)$ normalized by (N). Then $z_j=\zeta w_j$ with

$$\zeta(\theta)=\frac{K}{\bigl(\sum_k\tau_k/(\tau_k+\theta)^2\bigr)^{1/2}},\qquad K:=\frac{2S}{c_T\sqrt\nu},\tag{3}$$

and the final loss of the side is

$$\mathcal L(\theta)=\frac{c_Tb}{2}\sum_jg\bigl(\zeta w_j\bigr),\qquad g(z):=(1-\pi)e^{-z}-\pi z+\frac{z^2\varphi(z)}{2Z}.\tag{4}$$

*Proof.* As in the earlier Proposition 2 with χ = 1: the family's normalization gives $z_j=\zeta w_j$, the signal term
of direction $j$ is $(c_Tb/2)$ times its signal function, and the noise term $\tfrac12\kappa_jy_j^2\tau_jc_1\varphi(z_j)$
becomes $(c_Tb/2)\,z_j^2\varphi(z_j)/(2Z)$ with $y_j=z_jc_T/(2\tau_jS)$ and $Z=2bS^2/c_1$. ∎

**Proposition 5 (stationarity).** A stationary point $\theta>0$ of (4) satisfies

$$\Phi(\theta):=\sum_jw_j\,(w_j-\bar w)\,g'(\zeta w_j)=0,\qquad\bar w:=\frac{\sum_kw_k^2(1-w_k)}{\sum_kw_k(1-w_k)},\qquad g'(z)=-(1-\pi)e^{-z}-\pi+\frac{z\psi(z)}{Z}.\tag{S}$$

*Proof.* $d\ln\zeta/d\theta=(1-\bar w)/\theta$ from (3), and $d\ln w_j/d\theta=-(1-w_j)/\theta$, so
$dz_j/d\theta=z_j(w_j-\bar w)/\theta$ and $d\mathcal L/d\theta=(c_Tb/2)(\zeta/\theta)\Phi$. The noise derivative is
$z\psi(z)/Z$ (NM Proposition 1). ∎

**The two signal limits.**
- **π = 0 (Init on $b$).** $g'$ changes sign once, at $z_h(Z)$. A positive root of (S) exists when
  $\zeta_0:=K/(\sum_k1/\tau_k)^{1/2}<z_h$, since $d\mathcal L/d\theta|_{0^+}$ has the sign of $g'(\zeta_0)$ times a
  Cauchy–Schwarz-nonnegative bracket. With χ removed, $K$ is the Fisher value, and the root is interior on 93% of
  sides (Section 5).
- **π ≳ 0.05 (Pers on $b$).** At $Z=5.4$, $\max_zz\psi(z)/Z=0.079$, so $\pi>0.079$ is sufficient for $g'<0$ at
  every $z$; the audit's scan finds the sign change gone from π ≈ 0.05 (`theta_derivation_audit.md` §1b). Then (S)
  has no root. The loss falls monotonically in θ and the
  family's optimum is θ = ∞, the identity metric (`results/link_L2/fam_pers_s4500_cand.log`: 112 of 112 sides).

### 2.4 Closed form on a power-law spectrum (π = 0)

For a check of (9), take $\tau_j=\tau_1j^{-p}$, $\tau_1=\operatorname{tr}T/H_d(p)$, $\theta=\tau_1k_\star^{-p}$,
$X=d/k_\star$, and sums replaced by integrals. The root of (S) satisfies

$$\begin{aligned}
&\operatorname{Cov}_{\varrho}\Bigl(\frac{g'(\zeta w)}{1-w},\,w\Bigr)=0\ \text{ on }w\in\bigl[(1+X^p)^{-1},1\bigr],\quad\varrho(w)\propto\Bigl(\frac{1-w}{w}\Bigr)^{1/p}
&&\text{(S) in the continuum}\\
&\theta=\tau_1^{1/(p+1)}\Bigl(\frac{\nu\,I(p,X)\,\zeta^2c_T^2}{4S^2}\Bigr)^{p/(p+1)},\quad I(p,X):=\int_0^X\frac{x^p\,dx}{(1+x^p)^2}
&&\text{(3) in the continuum}
\end{aligned}\tag{5}$$

The first line defines $\zeta_\star(p,Z,X)$ (Table 1). At $p=1$, $I=\Lambda(X)=\ln(1+X)-X/(1+X)$, and

$$\theta_{\rm fam}=\frac{\zeta_\star}{2}\cdot\frac{c_T}{S}\sqrt{\frac{\nu\,\Lambda(X)\operatorname{tr}T}{H_d(1)}},\qquad\frac{\theta_{\rm fam}}{\theta_0}=\frac{\zeta_\star}{2}\sqrt{\Lambda(X)},\tag{6}$$

which is NM (14) with $z_0$ replaced by $\zeta_\star/2$ and Λ kept. At $p=1$ and large $X$, $\varrho\,w/(1-w)$ is the
uniform measure, and to relative order $1/\ln X$ the condition becomes $\int_0^1[g'(\zeta w)+1-w]\,dw=0$, that is

$$g(\zeta_\star)=1-\tfrac12\zeta_\star,\tag{7}$$

whose root tends to 1.594, the root of $e^{-\zeta}=1-\zeta/2$, as $Z\to\infty$.

**Table 1.** $\zeta_\star(p,Z,X)$ from (5) at π = 0 (`zeta_tab.log`). $Z=2.43$ corresponds to $b=1.8\times10^{-4}$ at
$T_{\rm run}=9000$, which lies between the rows $Z=1.35$ and 4.05.

| $p$ | $Z$ | $X=1$ | $X=2$ | $X=4$ | $X=10$ | $X=10^4$ |
|---|---|---|---|---|---|---|
| 0.7 | 4.05 | 2.09 | 1.86 | 1.65 | 1.45 | 1.10 |
| 1.0 | 1.35 | 1.09 | 1.03 | 0.97 | 0.91 | 0.82 |
| 1.0 | 4.05 | 2.20 | 1.92 | 1.69 | 1.50 | 1.26 |
| 1.0 | 135 | 3.97 | 2.93 | 2.38 | 2.01 | 1.63 |
| 1.5 | 4.05 | 2.30 | 1.98 | 1.74 | 1.60 | 1.49 |

What Table 1 shows:
- At fixed $X$ the exponent moves $\zeta_\star$ by under 10%, so $p$ acts mainly through $\tau_1$ and $I$ in (5).
- A hundredfold larger signal raises $\zeta_\star$ by under 1.5× at $X=4$.

### 2.5 The unrestricted multiplier θ* and the boundary value θ_bnd

$\theta^\star$, the multiplier of NM's unrestricted fixed-shape optimum, is the price of step norm. The unrestricted
gain $y_j\propto z(\tau_j/\theta^\star;Z)/\tau_j$ is not a damped inverse, so no identity relates $\theta^\star$ to
$\theta_{\rm fam}$. The boundary rule $\theta_{\rm bnd}$ (NM (13)) imposes the optimum's relaxation at
$\tau=\theta^\star$ on the direction $\tau=\theta_{\rm bnd}$. (S) instead scores each family member by the final loss
it attains, so no matching remains. On NM's toy, $\theta^\star/\theta_{\rm fam}$ is 2.3 and 5.8 (Section 5.1).

### 2.6 Fixed shape against a time-varying damping (L3)

Propositions 4 and 5 hold one shape over the run. Re-solving (S) at each refresh over the remaining horizon,

$$K_t=\frac{2S_t}{c_T\sqrt\nu},\qquad Z_t=\frac{2b_tS_t^2}{c_{1,t}},\qquad S_t=\sum_{t'\ge t}s_p(t'),\quad c_{1,t}=\sum_{t'\ge t}s_p(t')^2,\tag{8}$$

is the re-optimized remaining-horizon fixed shape of NM Remark 4. It is not the full time-varying optimum, which also
needs the look-ahead survival factor of `nonmyopic_timevarying.md` Proposition 1. The measured costs of L3:
- On NM's toy, the best fixed shape loses 0.16–0.23% to the per-step optimum under budget and 7.8% over budget
  (`nonmyopic_timevarying.md` Tables 2 and 3).
- On 42 real sides, the model loss of the fixed shape exceeds the best θ(t) by 3.8–11.5% (`results/theta_realcheck/`
  tv, iteration caps hit, conv pending).

The deployed rule recomputes θ at each refresh with the whole run's $S$, which is neither the fixed-shape optimum nor
(8). (8) can be scored beside the best θ(t) on CPU.

### 2.7 Persistent signal with the learning rate at the stability edge

**Superseded** by the time-varying NQM of Section 2.2 (working model: $H(t)=s(t)H_0$, edge and implicit-regularization effects ignored). Kept until `results/theta_pers_attrib/` reports.

Under (Pers) and a fixed step norm, (S) has no root and the family's optimum is the identity (Section 2.3). In the
runs the learning rate is re-tuned for each metric, so the step norm is not fixed. This section adds that freedom.

**Loss with a free relaxation scale.** Let ζ scale with the peak learning rate, $z_j=\zeta w_j$. With the per-side
noise term of Section 2.1 and the persistent signal $b_j$ of direction $j$,

$$\mathcal L(\theta,\zeta)=\sum_j\Bigl[-\frac{c_Tb_j}{2}\,\zeta w_j+\frac{c_T}{6T_{\rm run}}(\zeta w_j)^2\varphi(\zeta w_j)\Bigr].\tag{10}$$

The noise term does not depend on $b_j$, because both the price and $Z$ carry it.

**Lemma 6 (the learning rate sits at a limit under Pers).** For fixed θ, $\mathcal L(\theta,\zeta)\to-\infty$ as
$\zeta\to\infty$. *Proof:* the signal term is linear in ζ, and the noise term of direction $j$ grows as
$(\zeta w_j)^{1/2}$ once drained, since $z^2\varphi(z)\to\tfrac{3\sqrt\pi}{4}z^{1/2}$. ∎

The learning-rate optimum is therefore set by a constraint the model omits. The candidate is the momentum stability
edge of the EMA-Nesterov step, $\varepsilon_{\rm peak}\,\lambda_{\max}(M)\le z_c=13.57$ (NM Lemma 3), with $M$ the
whole-network operator of Section 2.1. Retuning the learning rate per θ puts it at the edge:

$$\zeta_e(\theta)=\frac{z_c\,T_{\rm run}}{\rho(\theta)},\qquad\rho(\theta):=\frac{\lambda_{\max}\bigl(M(\theta)\bigr)}{\text{the side's relaxation per unit }\zeta},\tag{11}$$

so that $\rho$ is the top per-step relaxation of the whole network in the side's units.

**The reduced loss.** In the drained limit, (10) at $\zeta_e$ is

$$\mathcal L(\theta)=-\frac{c_T}{2}\,\zeta_e(\theta)\sum_jb_jw_j+\frac{\sqrt\pi\,c_T}{8T_{\rm run}}\,\zeta_e(\theta)^{1/2}\sum_jw_j^{1/2}.\tag{12}$$

The two terms pull θ in opposite directions:
- **Progress per unit of top curvature.** If the top mode of $M$ were the side's own top direction, then
  $\rho\propto w_1$ and the first term is $\propto\sum_jb_jw_j/w_1$, which decreases in θ. The edge alone therefore
  favors θ → 0, the inverse, which equalizes every direction's relaxation and admits the largest learning rate.
- **Noise of the active directions.** $\sum_jw_j^{1/2}$ is largest at θ = 0, where every tail direction is driven at
  the edge rate. It favors larger θ.

The optimum is interior. The measured $b$ is head-heavy (Section 4), so the progress term barely changes while θ
stays below the head, and θ settles where the tail's noise stops paying for the progress it adds.

**Predictions.**
- Removing the floor (θ → 0) leaves progress nearly unchanged and raises the tail noise, so it hurts. This matches
  the measured sign.
- The d-side identity (θ → ∞) scales progress by $w_j/w_1\approx\tau_j/\tau_1$, discarding the non-top signal, so it
  loses. This matches ordering 1 of `polar_step_flow.md` §1.
- The size of both effects scales with $\zeta_e(\theta)$, that is with $1/\lambda_{\max}(M(\theta))$.

**What the stored spectra can and cannot decide** (`results/theta_derivation/edge.py`, cand s2000 and s4500,
own-side Fisher curvature, step norm at the run's peak learning rate).
- The largest own-side top relaxation per step is about $9\times10^{-3}$ for the recipe-like metric
  ($7\times10^{-4}$ of $z_c$) and 5.8 for the d-side identity ($0.43\,z_c$).
- The whole-network top modes of $M$ for the same candidate run sit near the edge (`gap_model.md` Part A). The
  binding mode under the recipe-like metric is therefore a cross-side mode, about three decades above the own-side
  top.
- Hence $\rho(\theta)$, and with it θ and the size of both ablations, cannot be computed from per-side spectra.
- If the coupled top mode scaled like the own-side top, the edge-limited learning-rate ratio recipe/identity would
  be 640–700. A measured tuned-lr ratio far below that would show it does not.

**The measurement (11) needs.** The B128 checkpoint directories `/mnt/ceph/users/nghosh/lora_ckpt/bsz_*_b128*` are
empty, so it needs new runs:
- a d-side identity arm and the recipe, each at its tuned learning rate, a few hundred steps, checkpoints kept;
- a top-$k$ Lanczos of $M=Y^{1/2}GY^{1/2}$ at each checkpoint with `lora_playground/precond_sharpness.py`
  (`_measure_mean`), as `gap_model.md` does;
- the read-out $\varepsilon_{\rm peak}\lambda_{\max}$ against $z_c$ for both arms, and $\lambda_{\max}$ along a θ
  ladder at one checkpoint for (11).

### 2.8 The edge from the noise statistics: prediction recorded before `results/theta_edge`

**Superseded** by the time-varying NQM of Section 2.2 (working model: $H(t)=s(t)H_0$, edge and implicit-regularization effects ignored). Kept until `results/theta_pers_attrib/` reports.

This section asks whether $\mu_{\max}(M(\theta))$, and with it the edge of Section 2.7, follows analytically from the
noise statistics. The answer is no: the Fisher-based value falls three decades below the measured top of $M$.

**Proposition 7 (the top of M under the Fisher identity).** Let $\tilde Y=\operatorname{blockdiag}(s_{p,s}Y_s)$ be the
per-step gain at the peak learning rate. If $C=H/N_{\rm tok}$ holds for the whole network, then

$$\varepsilon_{\rm peak}\mu_{\max}=N_{\rm tok}\,\lambda_{\max}\bigl(\operatorname{Cov}(\tilde Y^{1/2}\xi)\bigr),\qquad\max_s\alpha_s\le\varepsilon_{\rm peak}\mu_{\max}\le\sum_s\alpha_s,\tag{13}$$

where $\alpha_s=N_{\rm tok}\lambda_{\max}(\tilde Y_s^{1/2}C_{ss}\tilde Y_s^{1/2})$ is side $s$'s own top relaxation. Per row,
under L1, $\alpha_s=s_{p,s}\,a_s(\theta)\,w_{s,1}(\theta)/c_T$.

*Proof.* The identity is $\tilde Y^{1/2}H\tilde Y^{1/2}=N_{\rm tok}\tilde Y^{1/2}C\tilde Y^{1/2}$. The lower bound is
interlacing for a principal block. For the upper bound, write $v^\top\Sigma v=\operatorname{Var}(\sum_sX_s)$ with
$X_s=u_s^\top v_s$. Then $\operatorname{sd}(\sum_sX_s)\le\sum_s\|v_s\|\sqrt{\lambda_s}$, and the Cauchy–Schwarz inequality
gives at most $(\sum_s\lambda_s)^{1/2}\|v\|$. ∎

At θ = 0 the own whitened spectrum is flat, $\tilde Y_s^{1/2}T_s\tilde Y_s^{1/2}$ having every eigenvalue equal to
$s_{p,s}a_s$. As θ grows, $w_j$ shrinks the tail and the per-side normalization moves gain to the head, so $\alpha_s$
rises toward the identity's value.

**Coherence model.** Take one coherent direction per side, with whitened correlation ρ across sides. The block
matrix is $(1-\rho)\operatorname{diag}(\alpha)+\rho\sqrt\alpha\sqrt\alpha^\top$, so by Weyl's inequality

$$\varepsilon_{\rm peak}\mu_{\max}\le\rho\sum_s\alpha_s+(1-\rho)\max_s\alpha_s,\qquad\chi_{n,s}=1+\rho^2\,\frac{\sum_{s'\ne s}\alpha_{s'}}{\alpha_s}.\tag{14}$$

The second relation is the row norm of the block matrix over its diagonal entry. It calibrates ρ from the measured
$\chi_n$ at the median side.

**Table 4.** Prediction from (13) and (14), at the run's peak step norm, using cand s4500 spectra as a stand-in for
polon s4500 (`results/theta_derivation/edge_pred.log`). ρ = 0.31–0.35 from $\chi_n$ = 58–71. Columns: the prediction
of (14), the bounds of (13), and the edge-limited peak learning rate relative to polon's.

| metric | $\varepsilon\mu_{\max}$ | bounds | polon lr / this lr |
|---|---|---|---|
| polon (δ = 1e-4) | 0.017 | [0.009, 0.033] | 1 |
| $\theta_{\rm fam}$ | 0.014–0.015 | [0.001, 0.042] | 0.82–0.86 |
| $10\,\theta_{\rm fam}$ | 0.047–0.052 | [0.001, 0.15] | 2.8–3.0 |
| d-side identity | 13–14 | [5.8, 29] | 780–790 |
| δ = 1e-8 | 0.006–0.007 | [0.001, 0.018] | 0.38–0.40 |

What Table 4 shows:
- **The prediction already fails on data on disk.** For cand, `gap_model.md` measures the top of the whole-network $M$
  at $z=\eta\lambda$ = 33.7, 22.1 and 11.2 at steps 500, 2000 and 4500. At s4500 that is $\lambda\approx22$ at peak
  scale, against the Fisher bound's 0.033 for a $T^{-1}$-type metric, a shortfall of about 700×.
- **The coherence model is internally short as well.** Its implied cross-side share of the top-direction cost is
  0.52–0.57, against the measured 0.89.
- **The binding mode is therefore not a noise mode.** `gap_model.md` Table A3 measures the noise on the top modes of
  $M$ at 8–15× below $c\lambda$, so on those modes $H\gg N_{\rm tok}C$, and the Fisher identity fails per mode.
  Coherence across the $r$ rows of a side could add up to a factor $r$. Neither is in (13).
- So $\mu_{\max}$ cannot be derived from noise statistics. The edge test measures it directly. Its five read-outs
  test Table 4: a polon value near 0.017 would confirm the Fisher route, and a value near the measured 11 refutes it.

**The edge binds only early.** The measured top $z$ of cand falls through $z_c$ = 13.57 between steps 2000 and 4500,
as η decays. Three consequences follow:
- θ acts on the edge only through $\mu_{\max}(M(\theta))$ in the early phase, which caps the peak learning rate and,
  through it, the step-norm sum $S\propto\varepsilon_{\rm peak}$ of the whole run.
- Late in the run $\varepsilon_t\mu_{\max}<z_c$, the edge does not bind, and θ is set by the (Pers) trade-off at a fixed
  decayed step norm, which favors the identity (Section 2.3).
- The optimal θ is therefore time-varying: contrast early, where it lowers $\mu_{\max}$ and admits a larger peak
  learning rate, and less contrast late. This is the same direction as the rising $\theta(t)\approx\varepsilon_*/\varepsilon$
  of `nonmyopic_timevarying.md` and is consistent with the 4–12% model cost of L3. It is a derived direction, not a
  computed schedule.

The loss of (10) with an early edge becomes

$$\mathcal L(\theta_{\rm early},\theta_{\rm late})=\sum_{s,j}\Bigl[-\frac{c_Tb_j}{2}\,\lambda\,\zeta_{s}w_{j}+\frac{c_T}{6T_{\rm run}}(\lambda\zeta_sw_j)^2\varphi(\lambda\zeta_sw_j)\Bigr]_{\theta_{\rm late}},\qquad\lambda=\frac{z_c}{\varepsilon_{\rm run}\,\mu_{\max}\bigl(M(\theta_{\rm early})\bigr)},\tag{15}$$

with $\zeta_s$ from (3) at the run's step norm and the shape weights at the late θ. Its optimum in $\theta_{\rm early}$
minimizes $\mu_{\max}$ subject to the early noise, and its optimum in $\theta_{\rm late}$ is the fixed-norm (Pers)
optimum. Evaluating it needs the measured early $\mu_{\max}(M(\theta))$.

**What the s4500 edge test can and cannot tell.**
- It can measure $\mu_{\max}(M(\theta))$ for the five metrics at one state, and so the ratio across θ, and it tests the
  Fisher route of Table 4.
- It cannot show whether the edge binds, because cand is already below $z_c$ at s4500. That needs checkpoints before
  about step 3000, for example s500 and s2000.
- Its ratios transfer to the early phase only if the top mode keeps its structure from s500 to s4500, which is an
  assumption.

**Online estimate.** Under the Fisher identity, $\mu_{\max}$ would be the top eigenvalue of the Gram of a few
whitened per-step gradients across sides, cheap from the optimizer's momentum buffers. Because the binding mode is
curvature-dominated (Table 4), that Gram underestimates it by the same factor of about 700. An online estimate has to
measure curvature: a few power iterations of a Hessian-vector product on whitened directions, or the secant
$\|\tilde Y^{1/2}(g_{t+1}-g_t)\|/\|\tilde Y^{-1/2}\Delta w_t\|$ along the step, with its noise subtracted.

### 2.9 Premise checks of the noisy-quadratic variants

Every model variant passes through `results/theta_derivation/model_checks.py` before it may set θ. Each check
compares one premise's direct prediction with a measurement on disk at cand s4500:
1. per-step noise injection against the measured T3/40 = 3.59e-5 (`gap_model.md` Table A0), within 2×;
2. run-integrated relaxation $z$ at τ ≈ θ₀ against 0.367 (`results/link_L4/`), within 2×;
3. band SNR in τ/θ₀ ∈ [1/9, 9) against the model's noise floor (`results/theta_pers_attrib/nqm_read.log`), within 2×;
4. own-side curvature against the Fisher gate, 1.05–1.27 (`results/theta0_gate/`), within 2×;
5. the floor ablation ΔL against +1.03e-3 (sign and 3×), and the d-side identity losing (sign).

**The head signal is bounded by the realized loss drop** (`head_bound.log`). The cand run's loss falls 0.32 nats,
from 0.667 (train, step 10) to 0.346 (eval, step 9000). Two premises exceed that budget:
- never-consumed linear progress in the head predicts 5.3 nats at the run's own metric, 16× the whole drop;
- a head reservoir priced at own-side curvature, $b\,c_T/2$ per direction, holds 2.8 nats.

At the marginal curvature (56×) the reservoir is 0.049 nats. The bound requires a head curvature at least
2.8/0.32 ≈ 8.6 times own-side. The variants below use the saturating head signal $P_j=R_j(1-e^{-z_j})$ with
$R_j=b\,c_T/(2\cdot56)$ and $b=2.5\times10^{-2}$ above $9\theta_0$, and no signal elsewhere (`nqm_sat.py`).

**Table 5.** Model over measurement for checks 1–3, and the model's ΔL for check 5 (cand s4500, 75 sides scaled to 224;
`model_checks.log`).

| variant | 1 injection | 2 $z$ | 3 band floor | 5 floor ablation ΔL | 5 identity ΔL |
|---|---|---|---|---|---|
| own Fisher m = 1, uniform $b$, consumed | 0.016 FAIL | 1.35 | 0.02–0.10 FAIL | +3.4e-2 (33×) FAIL | +4.6e-2 |
| same, persistent | 0.016 FAIL | 1.35 | FAIL | +6.1e-2 FAIL | −0.67 FAIL |
| m = 56 for price and drain, persistent head | 1.25 | 104 FAIL | 0.52–1.63 | +0.29 FAIL | −30 FAIL |
| price 56, drain 1, saturating head | 1.25 | 1.87 | not evaluated | −0.45 FAIL | +1.36 |
| same with drain factor ω = 0.79 (`results/repair_z/`) | 1.25 | 1.47 | not evaluated | −0.53 FAIL | +2.01 |

Check 4 passes for every variant, since all use own-side Fisher curvature for their own blocks.

What Table 5 shows:
- The last two variants pass checks 1, 2 and 4, and the identity loses. They fail the floor ablation's sign: removing the
  floor helps by about 0.5 nats, and on 99–100% of sides the θ grid's minimum sits at its lower edge, the undamped
  inverse.
- The mechanism is in the noise term. With own-side drain, $z\lesssim1$ everywhere, so the injected noise is mostly
  undrained. Priced at 56× own curvature, its final loss is close to $\sum_j\kappa_j\tau_jy_j^2$, which at a fixed step
  norm is smallest for the most tail-heavy metric. Hence more contrast always helps.
- The model's ΔL between metrics, 0.5–2 nats, exceeds the run's whole loss drop of 0.32 nats. The per-direction
  price/drain split therefore overstates the final noise loss.
- The premise this implicates: noise injected along the cross-side coherent pattern drains at that pattern's
  whole-network curvature, the eigenvalues of $M$ in Proposition 1, not at the own-side per-direction rate that check 2
  measures. A per-direction split cannot represent both. Proposition 1's $\operatorname{tr}f(M)$ can, and evaluating it
  needs the whole-network $M$ beyond the top 20 modes that `gap_model.md` measured.

No θ is set until a variant passes checks 1, 2 and 5.

## 3. Rule

No rule is usable yet.
- The consumed-signal rule (9) is the π = 0 limit of (4), which `results/link_L2/zbins.py` contradicts. It is kept
  as the reference that the Section 5 evaluations use.
- The persistent-signal rule is the minimizer of (12) with $\zeta_e$ from (11), and it needs
  $\lambda_{\max}(M(\theta))$.

$$\theta_{\rm fam}=\arg\min_{\theta\ge0}\ \sum_jg\Bigl(\frac{K\,\tau_j/(\tau_j+\theta)}{\bigl(\sum_k\tau_k/(\tau_k+\theta)^2\bigr)^{1/2}}\Bigr),\qquad K=\frac{2S}{c_T\sqrt\nu},\quad g(z)=e^{-z}+\frac{z^2\varphi(z)}{2Z},\tag{9}$$

with $\tau_j$ the eigenvalues of $\hat T$, $S=s_p(t)\sum_{t'}\eta(t')/\eta(t)$ and $Z=\tfrac32T_{\rm run}b$.

## 4. Component check against the floor ablation

The check tests the model's absolute final-loss change against the measured floor ablation. It is not a run-ordering
gate. The model values sum (4) over the 224 sides of cand s4500 with $\theta=\delta\max_jT_{jj}$, at the run's step
norm (`results/theta_derivation/component_checks.log`).

| model | δ 1e-4 → 1e-8: ΔL | share of sides worse |
|---|---|---|
| measured (`polon_lever_ablations.md`) | +1.03e-3 | |
| Pers on $b$, $b=1.8\times10^{-4}$ | +6.1e-2 | 1.00 |
| Init on $b$, $b=1.8\times10^{-4}$ | +3.4e-2 | 0.93 |

- Both signal laws give the measured sign. The size overshoots 60× under Pers and 33× under Init.
- The same script scores the identity against δ = 1e-4. Under Pers at fixed step norm it prefers the identity
  (ΔL = −0.67); under Init it does not. No measured d-side identity number at a matched cell exists to compare. The
  B128 value 0.34969 cited earlier belongs to an r-side comparison (`preconditioner_batch_mystery.md`, r-side table).
- Under (12), both checks change, because ζ moves to the edge for each metric, and their sizes need
  $\lambda_{\max}(M)$.

**The size overshoot.** Two measured facts bear on it:
- the linear form's noise injection is 2.1–2.3× the polar step's, and the model's injection on the top modes is
  9–100× what the run realizes (`gap_model.md`, Result); L4 and L5 act on this;
- the polar damping Γ = 0.40–0.76 already damps the tail as a θ > 0 would, so the deployed δ = 1e-8 is not the
  undamped inverse the model scores (`theta_derivation_audit.md` §1b item 3).

Neither is propagated here. (P2Γ) with the per-direction Γ of `results/link_L4/` is the next computation.

**Mechanisms checked for an interior optimum under Pers at fixed step norm.**
- Head- or tail-heavy signal (L8): progress rewards $y_j\propto b_j$, and the measured $b$ grows with τ, from about
  $1.8\times10^{-4}$ near θ₀ to about $2\times10^{-2}$ above $9\theta_0$ (`bands.log`). It rewards less contrast, so
  it is ruled out.
- Per-step progress gain of contrast: ruled out by the same measurement.
- The stability edge (Section 2.7): the one candidate that rewards contrast under Pers.

## 5. Evaluation on cached spectra

Evaluations of (9), not link measurements. They use the full offline spectra of NM §6 (`rot_cache.npz`,
`diagmax_cache.npz`, 224 sides per state), $N_{\rm tok}=23{,}456$, $T_{\rm run}=9000$ and $b=1.8\times10^{-4}$
($Z=2.43$).

**Table 2.** Median over sides with [q10, q90].

| state | $\theta_{\rm fam}/\theta_0$ | $\theta_{\rm fam}$/floor | share with θ = 0 |
|---|---|---|---|
| cand s2000 | 0.35 [0.06, 0.59] | 28 [0.3, 199] | 0.08 |
| cand s4500 | 0.38 [0.07, 0.61] | 35 [0.4, 229] | 0.07 |
| cand s8500 | 0.40 [0.08, 0.62] | 34 [0.4, 245] | 0.07 |

The per-side spread spans three decades in floor units, so a scalar floor at the median level would not reproduce the
rule on most sides.

### 5.1 Toy

On NM's toy ($p=1.2$, $d=200$, $Z=10.6$, curvature known, Init), (9) against a scan of the exact momentum loss over the
family (`toycheck.log`):

| quantity | $c=30$ | $c=300$ |
|---|---|---|
| $\theta_{\rm fam}/\theta_{\rm bnd}$ from (9) | 1.63 | 0.80 |
| best family member over $\theta_{\rm bnd}$, exact momentum loss | 1.68 | 0.79 |
| $\theta^\star/\theta_{\rm fam}$ | 2.3 | 5.8 |

(9) finds the exact loss's best family member within the scan's resolution, and the boundary rule misplaces θ in
opposite directions in the two configurations.

### 5.2 Exponent

On 20 sides of cand s4500 at the earlier signal scale (`psens.log`), the closed form (5) moves θ by 1.27× from $p=1$
to 0.7 and by 0.48× from $p=1$ to 1.5. That span of 2.6× exceeds 2×, so (9) reads the spectrum instead of a fitted
exponent.

## Appendix: computation

Scripts and logs in `results/theta_derivation/`, conda env `ffcv-pl`, CPU only, each under 15 minutes, each run as
`python <script>.py [args] > <script>.log`. Which script backs what:
- `component_checks.py`: Section 4;
- `edge.py <state>`: Section 2.7 (`edge_<state>.log`);
- `edge_pred.py`: Table 4 (`edge_pred.log`);
- `model_checks.py`: Table 5 (`model_checks.log`), reading `nqm_theta.py`, `nqm_sat.py` and `component_checks.py` logs;
- `head_bound.py`: the realized-drop bound of Section 2.9 (`head_bound.log`);
- `revised_theta.py <state>`: Table 2 (`revised_theta_<state>.log`);
- `zeta_tab.py`: Table 1 and (7);
- `toycheck.py`: Section 5.1;
- `psens.py`: Section 5.2.

The inflection of $f$ at $z=1.21$ is a numerical second difference of $z^2\varphi(z)$ on a log grid. The scripts
import `nm.phi`, `nm.psi`, `nm.NU` and `toy.config` from `results/nonmyopic/`. The core of (9):

```python
def g(z, Z):  return np.exp(-z) + z**2 * nm.phi(z) / (2 * Z)
def F(th, tau, K, Z):                     # (4) at pi = 0 without the factor c_T b/2
    w = tau / (tau + th); zeta = K / np.sqrt((tau / (tau + th) ** 2).sum())
    return g(zeta * w, Z).sum()
# θ_fam: 400-point scan of F over log θ, Brent refinement, 0 if the minimum is at the lower end.
# Per side: K = 2 S/(c_T √ν), S = s_p T_run/(2η), c_T = r/23456, Z = 1.5 T_run b.
```
