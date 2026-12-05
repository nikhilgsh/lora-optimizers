# Blockwise maximizers of $J_{\cos}$ and of the long-run noisy-quadratic loss over the d-side family

Family (3) of `docs/notes/dside_metric_coherent.md`: $P=D^{-1/2}RD^{-1/2}$, $R=w(I-\Pi)+\sum_i\eta_iu_iu_i^\top$,
$w=1/\ell$, $\eta_i=1/K_i$, $K_i\ge\ell$. $H=\tilde T$ is the damped metric and the Hessian (A5). $C_w:=D^{-1/2}HD^{-1/2}$
has eigenpairs $(\lambda_j,v_j)$. "Aligned" means $U$ = top-$k$ eigenvectors of $C_w$, $P_c:=I-\Pi$,
$S_1,S_2$ = sum and sum of squares of the $d-k$ complement eigenvalues, $\kappa_i:=K_i/\ell$.
Candidate = $D=\operatorname{diag}T$, then $(U,K,\ell)$ from Theorem 6(f) at that $D$, so
$\log(D_{\rm cand}/D_\Phi)=\log N_{jj}$ (checked exactly).
Labels: **derived** (algebra from stated premises), **approximation** (no error bound), **numerical** (float64 check only).
All numbers: `python results/q_criterion/check.py` → `check_output.txt` (one synthetic instance: $d=64$, $k=4$, $r=8$,
spiked $T$ with 4 spikes on 8-coordinate supports over a power-law bulk, log-normal diagonal; one $\bar g$ draw per cell).

## 1. $J_{\cos}$ (T-weighted cosine to the dense step)

**Premise (approximation, small $\rho=r/d$).** msign acts as a scalar and $\cos$ is replaced by a ratio of expectations
(`lora_playground/momentum_model.py:94`, `surrogate_jt_signal`), with $C:=\mathbb E[\hat M^\top\hat M]$:

$$\cos(P)=\frac{\operatorname{tr}(PC)}{\sqrt{\operatorname{tr}(PHPC)\,\operatorname{tr}(H^{-1}C)}}.$$

**(J-a) weights and level at fixed $U,D$ — derived.** $P=\sum_a\theta_aB_a$ is linear in $\theta=(w,\eta_1..\eta_k)$, so
$\cos^2\propto(\theta^\top b)^2/\theta^\top A\theta$ with $b_a=\operatorname{tr}(B_aC)$,
$A_{ab}=\tfrac12\operatorname{tr}(B_aHB_bC)+\tfrac12\operatorname{tr}(B_bHB_aC)$. The maximizer is $\theta^\star\propto A^{-1}b$
(constrained: enumerate the faces $\eta_i=w$; at the aligned $U$ below the constraint is inactive). At aligned $U$, $A$ is
diagonal and, with $\tilde C:=D^{-1/2}CD^{-1/2}$,

$$K_i=\lambda_i\ (\text{any }C),\qquad \ell=\frac{\operatorname{tr}(P_cC_wP_c\tilde C)}{\operatorname{tr}(P_c\tilde C)}
\ \xrightarrow{\ C\propto H\ }\ \frac{S_2}{S_1}.$$

$C\propto H$ holds exactly for raw gradients in the NQM model ($C=\bar g^\top\bar g+r\Sigma=rT$). $S_2/S_1$ is result 14's
$z^\star$ (`docs/notes/dside_metric_oracle.md:119`). Φ's level is the arithmetic mean $S_1/(d-k)\le S_2/S_1$, so
$\kappa^{J}_i=\lambda_iS_1/S_2\le\kappa^\Phi_i$: **$J_{\cos}$ shrinks the retained directions less than Φ, not more.**
Check J1: closed form = $A^{-1}b$ to 2e-15, no perturbation gains; $\ell_J=0.682$ vs Φ 0.533; with an EMA-momentum $C$
and signal off the spikes $\ell_J=0.677$.

**(J-b) diagonal at fixed $R$ — derived (stationarity, no closed form).**

$$\frac{(PC)_{jj}}{\operatorname{tr}(PC)}=\frac{\tfrac12\bigl[(PHPC)_{jj}+(PCPH)_{jj}\bigr]}{\operatorname{tr}(PHPC)}\quad\forall j .$$

At $C\propto H$ and aligned (J-a) it is exactly result 14's $q_j=z^\star h_j$ (J2: gradient ∝ $(q_j-z^\star h_j)$, ratio
spread 1e-13), whose MM multiplier is the existing D rule. Φ's condition is $(PH)_{jj}=1$ instead.

**(J-c) directions — numerical.** The joint autograd optimum over $(D,U,K,\ell)$ has $U$ = top-$k$ eigenvectors of its
own $C_w$ (principal-angle cosines 1.000000), $K=\lambda$, $\ell=S_2/S_1$ (common factor 0.8925 = gauge). Selection
maximizes $S_1^2/S_2$ (result 14). Joint optimum vs Φ: log-D shift correlates +0.40 with $\log\kappa^\Phi$ and +0.45 with
the candidate's shift (std 0.52 vs 0.62); $\kappa_{\rm top}$ Φ 28.7, $J$ 19.8, candidate 6.7; cos Φ 0.890, cand 0.859,
$J$-joint 0.903.

**Finite ρ (deteq `polar_deteq_T`) — numerical.** Optimal level at Φ's $(D,U)$: 0.670, 0.640, 0.566, 0.549 at
$\rho=1/32,1/8,1/2,1$, moving from $S_2/S_1=0.682$ toward Φ's 0.533; equal retained $a_i$ stays stationary. Worth
≤ 0.0006 in $J$ (consistent with `docs/notes/polar_deteq.md` gain table).

## 2. Long-run NQM (`docs/notes/longrun_quadratic.md`) in the linear-step limit

**Premises (approximation).** Step $\Delta=\hat mP$ (msign as scalar); the unit-Frobenius normalization is a constant
absorbed into a tuned $\eta$; EMA momentum dropped ($\eta\ll1-\beta$: same drift and accumulated noise to leading order).
Check N2: tuned excess / $L_0$ from the formula vs the note's simulator (`longrun_quadratic.simulate`, β = 0.9 Nesterov,
normalized steps, linear step_fn): Φ 0.571/0.568 (T=200), 0.233/0.237 (T=1000); cand 0.590/0.587, 0.273/0.278; dense
0.516/0.521, 0.196/0.198.

**(N1) exact excess — derived.** $Y_{s+1}=Y_s-\eta(Y_sH+\varepsilon_s)P$, rows of $\varepsilon$ iid $N(0,\Sigma)$,
$Y_0=\bar gH^{-1}$. With $A=H^{1/2}PH^{1/2}$ (eigenpairs $a_j,o_j$), $\hat G=H^{-1/2}\bar g^\top\bar gH^{-1/2}$,
$\hat\Sigma=H^{-1/2}\Sigma H^{-1/2}$, $G_j=o_j^\top\hat Go_j$, $S_j=o_j^\top\hat\Sigma o_j$:

$$\mathbb E\,L_t=\sum_j e(\eta a_j;G_j,S_j),\qquad e(x;G,S)=\tfrac12G(1-x)^{2t}+\tfrac12rS\,x\,\frac{1-(1-x)^{2t}}{2-x}.$$

(N1 check: MC 13.7185 ± 0.0069 vs 13.7213 at t=200.)

**(N-a) weights and level at aligned $U$ — derived, separable.** $A$'s eigenvalues are $\eta\eta_i\lambda_i$ (span) and
$\eta w\lambda_j$ (complement), with $G_j=v_j^\top D^{-1/2}\bar g^\top\bar gD^{-1/2}v_j/\lambda_j$ and
$S_j=v_j^\top D^{-1/2}\Sigma D^{-1/2}v_j/\lambda_j$. Hence

$$\mathbb EL_t=\sum_{i\in I}e(x_i)+\sum_{j\notin I}e(s\lambda_j),\qquad x_i=\eta\eta_i\lambda_i,\ s=\eta w,$$

each retained $x_i$ at its own minimizer $x_i^\star$, the complement at one scalar $s$ (1-D minimization), and

$$\kappa_i=\frac{s\,\lambda_i}{x_i^\star}.$$

(N3: separable sum = exact formula to 1e-8.)

**(N-a') per-direction rate — approximation** ($x\ll1$, $t\gg1$, $u=2xt$): $e^{u}+u-1=4t\rho$, with
$\rho=G/(rS)$ the direction's whitened SNR; $u\approx\ln(4t\rho)$ for $4t\rho\gg1$, $u\approx2t\rho$ for $4t\rho\ll1$.
Matches the numerical $x^\star$ to 3 digits. The ideal rate depends on SNR only logarithmically at long horizon, which is
why equal rates (dense, and $J_{\cos}$'s whitening) are near-optimal.

**(N-b), (N-c) diagonal and directions — numerical only, oracle.** The joint autograd optimum uses the true $\bar g$:
it freezes some retained directions ($K_i\to\infty$), shifts $\log D$ by std 0.2–4, uncorrelated or anti-correlated with
the candidate's shift (−0.51…+0.39). Not a practical rule.

**Comparison (N4, excess / $L_0$ at tuned η; 3 signal models × SNR $\|\bar g\|^2/(r\operatorname{tr}\Sigma)$ ∈
{0.0005, 0.005, 0.02} × T ∈ {200, 1000}).**
- NQM-aligned $\kappa$ is **larger** than Φ's (more shrinkage of the retained directions): $\kappa_{\rm top}$ 32–38 vs 28.7
  (signal ∝ T), 63–141 (signal ∝ diag T), 116–587 (signal off the spikes). It enters through $K$, not $D$, and scales
  with the retained directions' SNR deficit relative to the complement.
- Its gain over Φ is 0.0004–0.009 $L_0$. Dense is 0.014–0.06 $L_0$ below Φ.
- The candidate is worse than Φ in 17 of 18 cells (one tie), by up to 0.12 $L_0$ (signal ∝ diag T, SNR 0.005, T=1000:
  0.270 vs 0.153).
- The $J_{\cos}$-joint member is worse than Φ in 14 of 18 cells. It is better only at the lowest SNR (4 cells, by up to
  0.007). It over-raises the level for this loss.

## 3. Answers

- $J_{\cos}$ has a closed form at aligned $U$: $K=\lambda$, $\ell=S_2/S_1$ (or the $\tilde C$-weighted complement mean),
  and $D$ is set by $q_j=z^\star h_j$. This is result 14, re-derived with the general-$C$ (signal + noise) version added.
  Compared with Φ it raises the level (κ ↓); compared with the candidate it agrees on the sign of the $D$ shift
  (corr +0.45) and is opposite on κ.
- In the linear limit, the NQM is exactly separable at aligned $U$. Its semi-closed rule is $\kappa_i=s\lambda_i/x_i^\star$,
  with $x_i^\star$ from $e^u+u-1=4t\rho_i$ and $s$ from a 1-D minimization. It needs the per-direction SNR $\rho_i$ and the
  horizon. It shrinks low-SNR retained directions more than Φ does, through $K$. It does not move $D$ the way the candidate does.

## Caveats

- One synthetic $T$, one $\bar g$ draw per cell, $d=64$, $r=8$, $k=4$; small-ρ and linear-step premises. The finite-ρ
  msign NQM was not optimized.
- The real-side finding (J_cos ranks *candidates* well at T=1000) is not contradicted: here $J_{\cos}$'s own optimum is
  scored in the linear NQM, which is a different question.
- $\rho_i\approx0.005$ (measured SNR scale) must be estimated per eigendirection (cross-fitted $\langle G_1,G_2\rangle$,
  `momentum_model.md`), which is noisy at that size. Not tested.
