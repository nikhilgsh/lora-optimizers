# Prior work: principled ridge θ for an inverse of a noisy second-moment estimate

## Setting and symbols

- $\hat T$ ($d\times d$): EMA estimate of a second moment $T$ from $n$ effective samples ($n = n_\text{eff} \approx 24\,000$).
- $\hat P = (\hat T + \theta I)^{-1}$: the preconditioner. $\gamma = d/n$. $\bar\tau = \operatorname{tr}T/d$.
- $\mathrm{PR} = (\operatorname{tr}T)^2/\operatorname{tr}T^2$: participation ratio of $T$.
- $\mathrm{df}_1(\kappa) = \operatorname{tr}T(T+\kappa I)^{-1}$.
- Target rule: $\theta = \gamma\bar\tau = \operatorname{tr}T/n$. Its best measured $\theta/\bar\tau$ is about 0.03–0.11.

## Verdict

1. **No paper derives $\theta = \gamma\bar\tau$ as the optimum for a preconditioned step.** Three results come close:
   - The Bayes ridge $\lambda^* = \gamma\sigma^2/\alpha^2$ (Dobriban–Wager, Dicker, Hastie et al.). It is proportional to $\gamma$, but its scale is the noise-to-signal ratio of a regression, not $\bar\tau$.
   - The noise-variance damping $\delta = d^{-1}\operatorname{tr}X^2$ (Granziol–Baskerville). With the target scale restored, it gives $\theta = \gamma\bar\tau(1 + 1/\mathrm{PR})$ for Gaussian samples. This is the closest to our rule.
   - A matrix-Chernoff sufficiency bound (Bhattacharjee et al.). It gives $\theta \propto \operatorname{tr}T/n$ with a loose constant.
2. **The exact optimum for one preconditioned step exists, but it is not proportional to $\bar\tau$.** Wang–Pan–Tong–Zhu (2015) minimize $d^{-1}\operatorname{tr}(\alpha\hat P T - I)^2$ over $(\alpha,\theta)$.
   - After optimizing $\alpha$, the objective becomes the expected one-step progress at the optimal lr when $\mathbb E gg^\top \propto H \propto T$ and $g$ is independent of $\hat T$. This mapping is derived here, not stated in the paper.
   - The optimum depends on the bottom of $T$'s spectrum. It ranges over $\theta/\bar\tau \in [5\times10^{-5}, 6]$ across two model spectra with the same $\lambda_\max/\bar\tau = 330$. Applying it requires the measured spectrum.
3. **Linear shrinkage of $T$ itself (Ledoit–Wolf 2004) predicts $\theta/\bar\tau \sim 10^{-4}$ to $10^{-2}$.** This is 10–200× too small for a spiked $T$. Its Frobenius loss is dominated by the spikes.

## Rule table

| # | source | result (eq.) | hypotheses | isotropic / Wishart? | maps to θ | ∝ γτ̄? |
|---|---|---|---|---|---|---|
| R1 | Dobriban & Wager 2018, arXiv 1507.03003 | Thm 2.1 (6): $\lambda^*_p = \gamma_p\alpha^{-2}$ ($\sigma^2=1$), ridge on $X^\top X/n$ | $x = \Sigma^{1/2}z$, iid $z$ entries, 12th moments; random $w$ with $\operatorname{Var}w = \alpha^2 I/p$; any bounded $\Sigma$ | isotropic **prior**, Wishart-type design | $\theta/\bar\tau = \gamma/\mathrm{SNR}$, $\mathrm{SNR} = \alpha^2\bar\tau/\sigma^2$ | ∝ γ; equals γτ̄ only if SNR = 1 |
| R1′ | Dicker 2016, arXiv 1601.03900 | Prop. 1 (6): oracle ridge $d/\tau^2$ on $X^\top X$, i.e. $\gamma\sigma^2/\tau^2$ on $X^\top X/n$; exact finite-$n$ | $x\sim N(0,I_d)$, $\beta$ on a sphere of radius τ | isotropic design | same as R1 | same |
| R1″ | Hastie, Montanari, Rosset, Tibshirani, arXiv 1903.08560 | Cor. 5, (43): $\lambda^* = \sigma^2\gamma/r^2$ | isotropic features, well-specified | isotropic | same as R1 | same |
| R2 | Ledoit & Wolf 2004, JMVA 88:365 | Thm 2.1 (5): $\Sigma^* = (\beta^2/\delta^2)\mu I + (\alpha^2/\delta^2)S$; Thm 3.1: $\beta^2 \approx (p/n)(\mu^2+\vartheta^2)$ | iid samples, 4th moments; Frobenius loss on Σ | none on Σ | ridge form: $\theta = \mu\beta^2/\alpha^2$, $\alpha^2 = d^{-1}\lVert T-\bar\tau I\rVert_F^2$ | ∝ γ, but scale $\bar\tau/\mathrm{CV}^2$ (CV² = spectrum dispersion / $\bar\tau^2$ ≈ 200 here): far too small |
| R3 | Granziol & Baskerville, arXiv 2011.08181 (J. Phys. Complexity 2022) | (13) damping δ ⇔ linear shrinkage $\beta=(1+\delta)^{-1}$ plus lr $\alpha\beta$; (15) $\delta = P^{-1}\operatorname{Tr}X^2$, $X = H_\text{batch}-H_\text{true}$ | $H_\text{true}$ low-rank; Frobenius MSE of $\beta H_\text{batch}+(1-\beta)I$; noise is Wigner (Sec. 4) | target $I$ is fixed in units of $H$, so (15) is not scale-covariant | with target $cI$: $\theta = v/c$, $v = d^{-1}\mathbb E\lVert\hat T-T\rVert_F^2$ (derived here) | **yes**: $c=\bar\tau$ gives $\theta = \gamma\bar\tau\,[1 + (\operatorname{Var}\lVert g\rVert^2 - \operatorname{tr}T^2)/(\operatorname{tr}T)^2]$; Gaussian: $\gamma\bar\tau(1+1/\mathrm{PR})$ |
| R4 | Bodnar, Gupta, Parolya 2016, arXiv 1308.0931 | (3.13), (3.15): $\hat\Pi = \alpha^* S^{-1} + \beta^*\Pi_0$, $\alpha^* \in (0, 1-c)$ | $Y = \Sigma^{1/2}X$, iid entries, $c = p/n<1$; Frobenius loss on $\Sigma^{-1}$ | Wishart-type | not a ridge: a mixture in the inverse domain, which leaves $1/\hat\lambda$ unbounded | no |
| R5 | Wang, Pan, Tong, Zhu 2015, Stat. Sinica 25:993 (DOI 10.5705/ss.2012.328; arXiv 1211.2400 is an earlier version with different authors and was not read) | (3.1) $\hat\Omega = \alpha(S+\beta I)^{-1}$; loss (1.5) $p^{-1}\operatorname{tr}(\hat\Omega\Sigma-I)^2$; Thm 3, (3.4): $\kappa^*$ solves $\frac{f_1f_3-f_2^2}{f_2^2(f_1-f_2)} = y$, $f_k(x) = \int (t/(t+x))^k dH(t)$; $\beta_\text{opt} = \kappa^*\bigl(1-y(1-\beta m_0(-\beta))\bigr)$; Thm 4: data-driven $L_n(\lambda)$ from sample eigenvalues only | $X = \Sigma^{1/2}Y$, iid entries, 4th moment; $c_1\le\lambda(\Sigma)\le c_2$; any $H$ (spikes allowed) | Wishart-type (deformed MP), not isotropic | **exact step optimum** under $\mathbb E gg^\top\propto H\propto T$ (mapping derived here): $\theta = \kappa^*\bigl(1-\mathrm{df}_1(\kappa^*)/n\bigr)$ | ∝ γ at small γ (expansion derived here: $\kappa^*\approx\gamma\,\mathbb E[t^{-1}]/\operatorname{Var}[t^{-1}]$ when $\kappa^*\ll t_\min$), with scale set by the low end of the spectrum, not $\bar\tau$ |
| R6 | Atanasov, Zavatone-Veth, Pehlevan, arXiv 2405.00592 | (17)–(19): $(\hat\Sigma+\lambda)^{-1} \simeq \tfrac{\kappa}{\lambda}(\Sigma+\kappa)^{-1}$, $\kappa = \lambda/(1 - \mathrm{df}_1/n)$; holds for any rotation-invariant multiplicative noise via $\kappa = \lambda S_M(-\mathrm{df}_1)$ | $\hat\Sigma = \Sigma^{1/2}M\Sigma^{1/2}$ with $M$ rotation-invariant | no isotropy needed; non-MP noise allowed if multiplicative and rotation-invariant | translates sample ridge θ to population ridge κ ≥ θ; at γ < 1, θ → 0 gives κ → 0 (no implicit damping) | interpretation only: for $t_i \ll \kappa$, $\kappa \approx \theta + \sum_{t_i\ll\kappa}t_i/n$, so tr T_small/n is the bulk's ridge renormalization |
| R7 | Ledoit & Wolf 2020, AoS 48:3043 (DOI 10.1214/19-AOS1921) | (2.1) minimum-variance loss $\frac{\operatorname{tr}(\hat\Sigma^{-1}\Sigma\hat\Sigma^{-1})/p}{[\operatorname{tr}\hat\Sigma^{-1}/p]^2}$; Thm 3.1, (3.3) oracle $d^o(x) = x/\bigl([\pi c x f(x)]^2 + [1-c-\pi c x\mathcal H_f(x)]^2\bigr)$ (Ledoit–Péché 2011, Thm 3) | iid, rotation-equivariant estimators | Wishart-type | MV loss = one-step progress with $\mathbb E gg^\top \propto I$, $H = T$ (derived here); optimum is nonlinear, ridge is its linear restriction | no closed ridge |
| R8 | Bodnar, Parolya, Thorsén, arXiv 2202.06666 (JMLR 25:173) | (1.6)–(1.8) $w\propto(S_n+\eta I)^{-1}\mathbf 1$ plus shrink ψ; Thm 2.1, (2.8), (2.12): $v = 1 - c\bigl(1-\eta\,p^{-1}\operatorname{tr}(v\Sigma+\eta I)^{-1}\bigr)$, so $\kappa = \eta/v$ as in R6; Thm 3.1: bona fide estimators | $Y = \mu\mathbf 1^\top + \Sigma^{1/2}X$, iid entries, $4+\epsilon$ moments | Wishart-type | **optimal ridge for one preconditioned direction $(\hat T+\theta)^{-1}b$** with fixed $b$, loss $w^\top\Sigma w$; numeric argmax, no closed form | no |
| R9 | Amari, Ba, Grosse, Li, Nitanda, Suzuki, Wu, Xu, arXiv 2006.10732 | Thm 1 (3.1): population Fisher minimizes variance; Prop. 5: additive damping $(\alpha\Sigma_X+(1-\alpha)I)^{-1}$ trades bias against variance; App. A.3, Prop. 9: sample Fisher from $N=\psi d$ draws, error $O(\psi^{-1/2})$ | linear regression, label noise; Fisher from unlabeled data | Wishart-type | damping is set by label-noise SNR and alignment of θ* with Σ, not by Fisher estimation noise | no |
| R10 | Bhattacharjee, Campbell, Shome, arXiv 2609.33499 | Prop. 3.6 / Prop. E.1, (A60): $m \ge 3\rho^{-2}(1 + R^2/\lambda)\log(2d/\delta)$ gives $(1\pm\rho)$ spectral accuracy of $\hat F+\lambda I$ (uncentered: $R^2 = \sup\lVert h\rVert^2$); Prop. 3.6 lower bound $m = \Omega(d/(\lambda\varepsilon^2))$ | bounded statistic $h$; iid draws; matrix Chernoff | none | inverting: $\theta \ge 3\log(2d/\delta)\,R^2/(n\rho^2)$ | **form ∝ tr T/n** if $R^2\approx\operatorname{tr}T$ ($\lVert g\rVert^2$ concentrated); the constant is ~10²: sufficiency, not optimality |

## Top candidates and predicted θ/τ̄

No measured spectrum of $T$ is on disk in a usable form. The predictions use two model spectra, each with $\lambda_\max/\bar\tau = 330$ imposed at every d. Holding 330 fixed across d is an assumption.
- **pl**: power law $t_i \propto i^{-a}$, with a = 2.11, 1.08 and 0.81 at d = 512, 2048 and 8192.
- **sf**: one spike at $330\bar\tau$ on a flat bulk.

Script: `/tmp/thetalit/rules.py` (scratch; not committed).

| rule | d=512 pl | d=512 sf | d=2048 pl | d=2048 sf | d=8192 pl | d=8192 sf |
|---|---|---|---|---|---|---|
| γ | 0.021 | 0.021 | 0.085 | 0.085 | 0.34 | 0.34 |
| A. Granziol (15), scale-restored, Gaussian: $\gamma(1+1/\mathrm{PR})$ | 0.031 | 0.030 | 0.089 | 0.088 | 0.343 | 0.342 |
| B. WPTZ Thm 3 step optimum, $\mathbb E gg^\top\propto H\propto T$ | 5e-5 | 0.40 | 0.034 | 2.4 | 0.31 | 6.1 |
| B′. MV loss ($\mathbb E gg^\top\propto I$), Monte Carlo argmax | ≤1e-4 | 3.2 | 0.056 | 13 | — | — |
| C. LW 2004 linear shrinkage of T, as a ridge | 1.4e-4 | 1.4e-4 | 1.1e-3 | 1.7e-3 | 1.2e-2 | 2.6e-2 |
| D. Chernoff (A60), ρ = 0.5, δ = 0.1: $3\log(20d)\,\gamma/\rho^2$ | 2.3 | 2.3 | 10 | 10 | 46 | 46 |

Notes on the table:
- PR is 2.3, 25 and 275 (pl) and 2.4, 38 and 576 (sf).
- B′ is a Gaussian Monte Carlo at n = 24 000 (`/tmp/thetalit/mc_mv.py`).

The WPTZ formula was checked against a known answer. A Gaussian Monte Carlo at n = 24 000 maximized $(\operatorname{tr}\hat PT)^2/(d\operatorname{tr}(\hat PT\hat PT))$ over a θ grid (`/tmp/thetalit/mc.py`):

| case | MC argmax θ/τ̄ | Thm 3 θ/τ̄ |
|---|---|---|
| 512 sf | 0.42 | 0.40 |
| 2048 pl | 0.032 | 0.034 |
| 2048 sf | 2.37 | 2.42 |

The grid spacing is 0.125 decades.

### 1. Noise-variance damping (R3 with target $\bar\tau I$): closest to γτ̄
- Rule: $\theta = v/\bar\tau$, where $v = d^{-1}\mathbb E\lVert\hat T-T\rVert_F^2 = \bigl[(\operatorname{tr}T)^2 + \operatorname{Var}\lVert g\rVert^2 - \operatorname{tr}T^2\bigr]/(n d)$.
  - The variance identity holds for iid samples of any distribution.
  - For an EMA, n is $n_\text{eff} = 1/\sum w_s^2$ if the samples are independent.
  - Gaussian case: $\theta = \gamma\bar\tau(1 + 1/\mathrm{PR})$.
- Origin: minimize the Frobenius MSE of $\beta\hat T + (1-\beta)\bar\tau I$ against $T$ restricted to the noise subspace. In that subspace the true $T$ is small next to the target; this is Granziol's low-rank assumption.
- Data-estimable: per-sample $\lVert g\rVert^2$ mean and variance give $v$ directly. Heavy-tailed $\lVert g\rVert^2$ raises θ above γτ̄.
- Weak point: it is estimator-MSE, not step progress. Dropping the signal term $\alpha^2$ is what separates it from R2, which is 100× smaller. Granziol's own (15) omits the target scale, so the $1/\bar\tau$ is a correction made here.

### 2. WPTZ step optimum (R5 plus the renormalization map R6): exact, but spectrum-dependent
- Rule: solve (3.4) for $\kappa^*$ with $H$ = spectrum of $T$, then set $\theta = \kappa^*(1-\mathrm{df}_1(\kappa^*)/n)$.
- Better in practice: minimize WPTZ's data-driven $L_n(\lambda) = 1-\hat R_1^2/\hat R_2$ (Thm 4). It needs only the eigenvalues of $\hat T$ and $\hat y = d/n$.
- Meaning (derived here): this θ maximizes expected one-step loss decrease at the optimal lr when the step direction's covariance and the curvature are both ∝ T and independent of $\hat T$.
- It is ∝ γ at small γ, but its scale is $\mathbb E[t^{-1}]/\operatorname{Var}[t^{-1}]$, set by the smallest eigenvalues. A flat bulk pushes θ up (sf: 0.4–6τ̄); a decaying tail pushes it down (pl at 512: 5e-5τ̄).
- Our measured 0.03–0.11 sits inside the pl column at d = 2048 and 8192. The pl prediction at d = 512 is far below it.
- Hypotheses to check before use:
  - Does $\mathbb E gg^\top \propto H$ hold?
  - Is the step direction independent of $\hat T$? Momentum shares samples with the EMA.
  - Is the EMA a Wishart-type sum? R6 says a rotation-invariant multiplicative EMA noise only changes $S_M$; that is unverified for the EMA weights.

### 3. Effective-dimension / Chernoff sufficiency (R10): explains the *form* tr T/n
- $\theta = \operatorname{tr}T/n$ is equivalent to $\operatorname{tr}T/\theta = n$. The crude effective dimension at damping θ equals the sample count.
- R10's (A60) makes this a sufficient condition for $(1\pm\rho)$ spectral accuracy of $\hat T+\theta I$, up to $3\log(2d/\delta)/\rho^2$.
- It is a worst-case bound over all directions, so its constant overshoots by ~10². It supports the γτ̄ scaling with d but not the prefactor.

## Noise-model flags

- Wishart-type ($\Sigma^{1/2}Z$, iid entries): R1, R2, R4, R5, R7, R8, R9.
  - R5, R7 and R8 allow any spectrum $H$, spikes included. The noise is then the deformed MP law of that $H$, not an isotropic MP bulk.
  - Our $\hat T$ is an EMA of possibly non-iid, heavy-tailed outer products. It violates iid entries in the $T^{-1/2}$-whitened basis.
- Isotropic design: R1′, R1″. Isotropic prior: R1.
- Wigner additive noise, low-rank truth: R3.
- Rotation-invariant multiplicative noise (most general, covers non-MP): R6.
- Distribution-free, bounded: R10.

## Not read (located, not opened)

- Ledoit & Péché 2011 (PTRF): source of R7 (3.3).
- Ledoit & Wolf 2012, arXiv 1207.5322: fetched to `docs/papers/nonlinear_shrinkage_1207.5322.txt`, not read.
- Hsu, Kakade, Zhang 2014: R10 cites it for regularized inversion.
- Martens & Grosse 2015 (K-FAC Levenberg–Marquardt damping).
- Koltchinskii & Lounici 2017.
- Wu & Xu 2020 (optimal weighted ℓ2).
- Kubokawa & Srivastava 2008.

## Paper text files

All under `docs/papers/`:
- `ridge_asymptotics_1507.03003.txt`
- `dicker_ridge_1601.03900.txt`
- `ridgeless_surprises_1903.08560.txt`
- `ledoitwolf_2004.txt`
- `ledoitwolf_2020.txt`
- `rmt_damping_2011.08181.txt`
- `precision_linshrink_1308.0931.txt`
- `precision_ridge_rmt_sinica2015.txt`
- `ridge_renormalization_2405.00592.txt`
- `two_better_one_2202.06666.txt`
- `precond_generalization_2006.10732.txt`
- `ngd_cost_2609.33499.txt`
