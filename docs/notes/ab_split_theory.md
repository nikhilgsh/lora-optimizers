# The A/B step split in a two-block sign model

Problem statement: `docs/plans/ab_split_theory.md`. Code: `scripts/analysis/ab_split_nqm.py` (writes `results/ab_split/nqm_sign_toy.json`, 12 MB, not committed; one run ≈ 2 min on the workstation GPU; each grid pass batches all (parameter point × schedule × seed) runs as one float32 tensor and takes 8–15 s). Every link below is tagged **[exact]** (follows from the model's equations), **[measured]** (read from a named file), **[toy]** (a numerical result of the model, not of the real network) or **[assumed]**.

## 1. Symbols

- LoRA pair $W=W_0+BA$; a factor step $(\mathrm dA,\mathrm dB)$ moves $W$ by $U=u_A+u_B$, $u_A=B\,\mathrm dA$, $u_B=\mathrm dB\,A$.
- Branch energies $E_A=\|u_A\|_F^2$, $E_B=\|u_B\|_F^2$; split $w=E_B/(E_A+E_B)$; step-size schedule $S(t)$, linear decay $S(t)=S_0(1-t/T)$, $T=4000$.
- Branch cosine $\rho=\langle u_A,u_B\rangle/\sqrt{E_AE_B}$, so $\|U\|^2=(E_A+E_B)\bigl(1+2\rho\sqrt{w(1-w)}\bigr)$. **[measured]** median $\rho=0.11$ (DiMuon split, $S_0=0.0764$) and $0.12$ (balanced), from `merged_step` events in `results/ab_split/{pf,bal}_hi.out` (re-derived here: steps ≥ 500, per-event median over pairs, range 0.11–0.14). **[assumed]** orthogonal branches ($\rho=0$) and no cross-branch curvature $u_A^\top Gu_B$ (a separate assumption from cross-matrix coupling, which is also ignored).
- Branch curvature $c(u)=u^\top Gu/\|u\|^2$, $G$ the Gauss–Newton matrix of the token cross-entropy; $c_A=c(u_A)$, $c_B=c(u_B)$.
- **Equal-cost split** $w_{\rm eq}=c_A/(c_A+c_B)$ (it sets $c_AE_A=c_BE_B$). $w^\star$ is reserved for a demonstrated optimum of the stated objective.

## 2. Model

Each branch is a block $k\in\{A,B\}$ of $n$ modes with curvatures $c_{k,i}$ and errors $x_{k,i}$ ($n=1$: the two-scalar model):

$$F(x)=\tfrac12\sum_{k,i}c_{k,i}x_{k,i}^2,\qquad g_{k,i}=c_{k,i}x_{k,i}+\sigma_{k,i}z_{k,i},\ z\sim\mathcal N(0,1)\ \text{iid over steps},$$
$$m\leftarrow\beta m+(1-\beta)g,\qquad x_{k,i}\leftarrow x_{k,i}-\frac{a_k(t)}{\sqrt n}\operatorname{sign}(m_{k,i}),\qquad a_A=S(t)\sqrt{1-w(t)},\ a_B=S(t)\sqrt{w(t)}.$$

Objective: $\mathbb E\,F(x_T)$ with $S_0$ tuned and $w$ (or a predetermined $w(t)$) chosen; a $w$ that reacts to the state is a different problem and is not treated. $\beta=0$ is the plain sign model; $\beta=0.9$ is DiMuon's momentum EMA (`third_party/dimuon.py`). The block step norm is exactly $a_k$, so $E_k=a_k^2$ **[exact]**; coordinatewise sign stands in for DiMuon's polar map **[assumed]** (the FSL paper, `docs/papers/schedloss_2611.16560.txt` §6.2, needs diagonal features for the same reduction).

Assumptions on the problem data: noise aligned with curvature, $\sigma_{k,i}^2=\gamma c_{k,i}$ **[assumed]** (weak support: the noise part of the step has the same branch-curvature ratio as the mean step, $c_A/c_B=2.65$ vs $2.55$, `results/ab_split/curvature.json` `summary.noise_ratio`, `summary.ratio` **[measured]**). Spectrum shape shared by the two blocks: $c_{k,i}=c_k\lambda_i$ with $\lambda_i\propto i^{-\alpha}$, mean 1, so a sign step's curvature $c(u_k)=c_k$ and $c_A/c_B=2.55$ **[measured]** (`curvature.json` `summary.ratio`, the whole step at a step-1000 checkpoint under DiMuon's split, constant $S=0.054$). Initial errors $x_{k,i}(0)=X_k\lambda_i^{-\nu}$ ($\nu>0$: error concentrated in slow modes).

**Signal fraction (operational).** At state $x$, the expected step over fresh noise (momentum off) is $\mathbb E\,\mathrm{sign}(g_{k,i})=\mathrm{erf}\bigl(c_{k,i}x_{k,i}/(\sqrt2\sigma_{k,i})\bigr)$ and $\mathbb E\,\mathrm{sign}^2=1$, so
$$\omega_k=\frac{\|\mathrm{erf}(c_kx_k/\sqrt2\sigma_k)\|_2}{\sqrt n},$$
the same quantity as `update_noise.py`'s `omega` with momentum off (bias-corrected $\|\mathbb E u_k\|/\sqrt{\mathbb E\|u_k\|^2}$ over draws at a fixed state). It is a function of the state, not a parameter.

## 3. Exact result: a scale symmetry fixes the split

**Scaling identity [exact].** Write $Y_k=\sqrt{c_k}\,X_k$ (for $n=1$, $Y_k^2/2$ is block $k$'s initial loss). Under aligned noise, a block with curvature scale $c$, error scale $X$ and step $a(t)$ has $g=\sqrt c\,(\tilde x+\sqrt\gamma z)$ with $\tilde x=\sqrt c\,x$, and $\mathrm{sign}$ ignores the positive factor $\sqrt c$. So the block evolves, seed by seed, as the reference block ($c=1$) with error scale $Y=\sqrt cX$ and step $\sqrt c\,a(t)$, with equal loss and equal $\omega$:
$$F_k\bigl(a(\cdot);X_k\bigr)=F_{\rm ref}\bigl(\sqrt{c_k}\,a(\cdot);Y_k\bigr).$$
This holds for any $T$, schedule shape, $\beta$, $\gamma$ and spectrum shape.

**Optimal constant split [exact].** The blocks do not interact, and $(S_0,w)\mapsto(a_{A,0},a_{B,0})$ is a bijection, so tuning $S_0$ and $w$ jointly is tuning each block's peak step separately. With $\Psi(Y)=\arg\min_aF_{\rm ref}(a;Y)$ (the reference block's best peak step),
$$a_{k,0}^\star=\frac{\Psi(Y_k)}{\sqrt{c_k}},\qquad c_kE_k^\star=\Psi(Y_k)^2,\qquad \frac{w^\star}{1-w^\star}=\frac{c_A}{c_B}\left(\frac{\Psi(Y_B)}{\Psi(Y_A)}\right)^2 .$$

Consequences:

1. **$w_{\rm eq}$ is optimal iff $Y_A=Y_B$** (equal initial loss, given equal spectrum shapes and aligned noise) **[exact]**. The mechanism is the symmetry, not cost equalization: at fixed $E_A+E_B$, equal costs minimize $\max(c_AE_A,c_BE_B)$, while the sum $c_AE_A+c_BE_B$ is minimized by putting all the step on the flatter block. Here each block is the same problem in units of length $\sigma_k/c_k$, so the best step scales as $c_k^{-1/2}$.
2. **The rule depends on the remaining errors.** $\Psi$ increases with $Y$: the block holding more loss gets more step. Fine scan at three shapes that reproduce the measured facts (§5), $(\alpha,\nu,\gamma)\in\{(1.5,0.5,31.6),(2,0.75,5.6),(2.5,0.5,1.5)\}$, step grid $2^{1/16}$ **[toy]**:

   | $Y_A/Y_B$ | 0.48 | 0.72 | 1.0 | 1.28 | 1.6 | 2.0 |
   |---|---|---|---|---|---|---|
   | $w^\star$ | 0.81–0.84 | 0.77–0.79 | 0.70–0.72 | 0.65–0.67 | 0.63 | 0.57–0.59 |

   At $Y_A=Y_B$, $w^\star=0.70$–$0.72$ against $w_{\rm eq}=0.718$ (agreement within the grid's resolution, as the identity requires). Locally $\Psi\propto Y^{0.45}$: the logit of $w^\star$ has slope $\approx-0.9$ in $\ln(Y_A/Y_B)$. Limits: when the run is long enough that only the end-of-run noise matters, $\Psi$ depends on $Y$ only through a logarithm and $w^\star\to w_{\rm eq}$; when the run is dominated by travel distance (the sign step moves $a$ per step regardless of curvature), $\Psi\propto Y$ and $w^\star/(1-w^\star)\to(X_B/X_A)^2$, independent of curvature.
3. **Equal signal fractions are the signature of the symmetric case.** In the symmetric case the two blocks are exact scaled copies, so $\omega_A(t)=\omega_B(t)$ at every $t$ **[exact]**. **[toy]** At the probe state (step 1000, constant $S=0.054$, DiMuon's split), $\omega_A/\omega_B$ is monotone in $X_A/X_B$: median 0.78, 1.02, 1.10, 1.30 at $X_A/X_B=0.45,0.58,0.626,0.75$ ($0.626=\sqrt{c_B/c_A}$ is equal initial loss).
4. **Time-varying $w(t)$.** If the shape of $S(t)$ is also free, the symmetric case's two optimal block schedules are scaled copies, so $w(t)\equiv w_{\rm eq}$ **[exact]**. With $S(t)$ fixed to linear decay this is not proven. **[toy]** A two-piece $w$ ($w_1$ for $t<T/2$, $w_2$ after, $w_1\in\{0.5,0.65,0.8,0.95\}$, $w_2\in\{0.5,\dots,0.8\}$) at $S_0=0.0764$ gains a median 0.000 of the balanced-vs-DiMuon gap over the best constant $w$ (53 reproducing points). The best $w_1$ is 0.65, not DiMuon's early $w\approx0.8$–$0.95$.

## 4. Where the NQM and LoRA+ sit

**NQM** (Zhang et al. 2019, arXiv 1907.04164, verified: `docs/papers/nqm_1907.04164.txt` §3.3). In the small-signal regime $\mathbb E\,\mathrm{sign}(g)\approx\sqrt{2/\pi}\,cx/\sigma$, so a sign block is SGD with effective rate $\eta_k=\sqrt{2/\pi}\,a_k/\sigma_k$ and unit-variance injected noise per step (FSL paper eq. 9–10) **[exact to first order]**. The NQM preconditioner $\eta_k\propto c_k^{-p}$ gives, under aligned noise, $a_k\propto c_k^{1/2-p}$ and
$$\frac{w}{1-w}=\left(\frac{c_A}{c_B}\right)^{2p-1}:\qquad p=1\Rightarrow w_{\rm eq},\quad p=\tfrac12\Rightarrow w=\tfrac12\ \text{(balanced)},\quad p=0\Rightarrow w=c_B/(c_A+c_B).$$
In the symmetric case the optimum is $p=1$ exactly. The NQM paper's finding that larger $p$ raises the steady-state risk is for one constant rate across all directions. Here each block's rate is tuned and the schedule decays to zero, so that tradeoff does not apply.

**LoRA+** (arXiv 2402.12354, `docs/papers/loraplus_2402.12354.pdf` §5): $\eta_B=\lambda\eta_A$ from an infinite-width argument ($\eta_B/\eta_A=\Theta(n)$). The recommended $\lambda$ is $\approx2^4$ for RoBERTa with their Init[2], $2^2$–$2^3$ with Init[1] (our init: $B=0$, random $A$), and $2^1$–$2^2$ for Llama. The exact map is $w/(1-w)=\lambda^2\|D_BA\|_F^2/\|B D_A\|_F^2$, with $D$ the update directions. It is not computable without the directions and factor norms of a LoRA+ run. For a rough value, use Adam-like directions with entries of size about 1, so $w/(1-w)\approx\lambda^2(d_{\rm out}/d_{\rm in})\|A\|^2/\|B\|^2$, take a square matrix, and borrow DiMuon's late $\|B\|^2/\|A\|^2\approx0.6$ **[assumed]**. Then $\lambda=2$–$4$ gives $w\approx0.87$–$0.96$, which is $p\approx1.5$–$2.3$ on the NQM line: more preconditioning than the symmetric optimum. **[toy]** At $S_0=0.0764$, $w=0.85/0.9/0.95$ lose $1.5$–$2.9\times$, $5.7$–$6.5\times$ and $16\times$ the balanced-vs-DiMuon gap relative to DiMuon's split (ranges cover the two $S_0$ mappings of §6). The model contains no width; LoRA+'s rule enters only as one choice of $w$.

## 5. Reproduction check

Targets **[measured]**, `results/ab_split/final.json`: paired (same seed and data order) DiMuon-split wins at $S_0=0.054$ (+0.0011) and $0.0764$ (+0.0031). The gap grows with $S_0$; its sign at 0.0382 (−0.0002) is not required. Balanced is best at 0.054 and DiMuon's split at 0.0764. Anchor: momentum-off $\omega\approx0.09$–$0.11$ at the step-1000 probe (`w_star.json` `off_k2/off_k4`), required as $\omega_A,\omega_B\in[0.06,0.18]$. The toy runs DiMuon's measured $w(t)$ (median `w_natural` from `step_schedule` events of `pf_*.out`) against $w=0.5$, with common random numbers, so its comparisons are paired too.

| model | points | $\omega$-anchored | anchored, both splits best at the smallest $S_0$ | anchored + paired wins + growing gap | + optima in the measured relation (DiMuon's one $\sqrt2$ step above balanced's) | all, at the measured $S_0$ values |
|---|---|---|---|---|---|---|
| scalar, $\beta=0$ | 4693 | 544 | 536 | 34 | — | 0 |
| scalar, $\beta=0.9$ | 4693 | 496 | 496 | 16 | — | 0 |
| spectral wide ($\alpha\le2$, $\nu\le1$) | 4620 | 501 | 471 | 49 | — | 0 |
| spectral fine ($\alpha\in\{1.5,2,2.5\}$, $\nu\in\{0.5,0.75,1\}$) | 4374 | 660 | 120 | 63 | **53** | 0 |

- **The two-scalar model fails [toy].** Once the anchor puts it in the noise-dominated regime at step 1000, a scalar block has almost no error left to remove, so a larger $S_0$ only raises the end-of-run noise. With momentum, all 496 anchored points put both splits' best $S_0$ at the smallest value. The measured runs keep improving with $S_0$ up to 0.054–0.0764.
- **A spectrum with error in slow modes reproduces the trend [toy].** With $\alpha\ge1.5$ and $\nu\ge0.5$, 53 anchored points give paired DiMuon-split wins at 0.054 and 0.0764, a gap that grows with $S_0$ (38 of 53 also have DiMuon's split slightly worse at 0.0382, as measured), and balanced's best $S_0$ one $\sqrt2$ step below DiMuon's. **The absolute location fails**: at every one of these points both optima sit one $\sqrt2$ step above the measured ones, and no point passes with the optima at the measured $S_0$. Small $\omega$ at step 1000 together with continued gains from larger $S_0$ requires slow, low-signal-to-noise modes that still hold error. That is the property the scalar model lacks.
- The reproducing points cluster at $X_A/X_B\in\{0.45,0.58,0.626\}$ (22, 18, 11 of 53), i.e. $Y_A/Y_B\in\{0.72,0.93,1.0\}$. Equal or more initial loss in $A$ ($X_A/X_B\ge0.75$, $Y_A/Y_B\ge1.2$) almost never reproduces (1 point).
- Magnitudes are not compared: the toy's $F$ is excess loss in arbitrary units, and the measured losses include an unknown floor.

## 6. Checks against the measured facts, and the $w=0.75$ prediction

- **Optimum vs equal-cost split.** Measured $\omega_A/\omega_B$ (momentum off, grad_accum 4, per-pair median 1.066, IQR 1.03–1.10, `probe_noise.json`) **[measured]**. Read through the toy's monotone map (§3 item 3) **[toy]**, this gives $X_A/X_B\approx0.60$, i.e. $Y_A/Y_B\approx0.96$: close to the symmetric case, so $w^\star\approx w_{\rm eq}$ for the whole step ($w_{\rm eq}=0.718$, `curvature.json` `summary.w_star_equal_noise`). This is consistent with fact 4 ($\omega_A\approx\omega_B$). It is not an independent test, because $\omega$ was used to locate the point.
- **Per matrix [toy map + measured inputs].** With $\mathrm{logit}\,w^\star_i=\mathrm{logit}\,w_{{\rm eq},i}-0.9\ln(0.91\,\omega_{A,i}/\omega_{B,i})$, the $\omega$ correction is small: correlation with $w_{{\rm eq},i}$ is 0.998, and the medians are 0.660 vs 0.658. The model therefore predicts $w^\star_i\approx w_{{\rm eq},i}$ per matrix. DiMuon's realized $w_i$ is a compressed version: module means range 0.63–0.76 against $w_{\rm eq}$'s 0.52–0.88, with correlation 0.94 over the 7 module means and 0.88 over the 112 pairs (`curvature.json` `per_pair`). The model says DiMuon's split is close to optimal on average and too flat across modules. This rests on per-matrix $c_{A,i},c_{B,i}$ measured with each pair perturbed alone (no cross-matrix coupling).
- **Why DiMuon's split beats balanced, and why the gap grows with $S_0$ [toy].** The best constant $w$ at fixed $S_0$ rises with $S_0$: about 0.55–0.6 well below the optimum, 0.65 at 0.0764, 0.7–0.8 above. Balanced ($p=\tfrac12$) is far from $w^\star$ once $S_0$ is near its optimum; at small $S_0$ the best $w$ falls toward DiMuon's and balanced values, giving the near-tie. DiMuon's late $w$ (0.70 at 0.0382 down to 0.59 at 0.108) sits near the best constant $w$: at 0.0764 it is a median 0.10 of the balanced gap above the best constant $w$.
- **Prediction for fixed $w=0.75$ at $S_0=0.0764$** (`results/ab_split/fw75_hi.out`). Let $r=(L_{w=0.75}-L_{\rm DiMuon})/(L_{\rm bal}-L_{\rm DiMuon})$ at that $S_0$, over the 53 reproducing points **[toy]**. Read at the measured $S_0$: median $r=0.33$ (IQR 0.07–0.45). Read one $\sqrt2$ step up, where the toy's optima match the measured ones: median $r=0.00$ (IQR −0.07–0.08). With the measured gap 0.00312, the prediction is $L_{w=0.75}\in[0.3765,\,0.3782]$ (point 0.3768–0.3778): within 0.0011 of DiMuon's split (0.37675; below the ≈0.0024 run-to-run spread of a difference) and lower than balanced (0.37987) by at least 0.0017. **Result [measured]:** $L_{w=0.75}=0.37765$ at step 4000, inside the predicted interval: $+0.0009$ above DiMuon's split and $0.0022$ below balanced.

## 7. Factor balance (outside the model)

The sign model holds the factors fixed, but in the network the split also sets how fast $B$ grows from $B=0$. Measure this with the factor imbalance
$$\delta=\frac{\|A\|_F^2-\|B\|_F^2}{\|A\|_F^2+\|B\|_F^2}\in[-1,1].$$
Under gradient flow $AA^\top-B^\top B$ is conserved; a normalized step is not, and DiMuon's update changes $\|A\|^2-\|B\|^2$ by $2(\langle A,\mathrm dA\rangle-\langle B,\mathrm dB\rangle)$ per step to first order **[exact]**. DiMuon's own split is $w\approx\|A\|^2/(\|A\|^2+\|B\|^2)=(1+\delta)/2$ (correlation 0.993 over 112 matrices at step 1000) **[measured]**.

**Balance rule.** `--dms_split balance_w` sets $w_i=\mathrm{clip}(\tfrac12+g\,\delta_i,\,0.02,\,0.98)$ per matrix ($g$ = `--dms_balance_gain`; DiMuon's split is approximately $g=\tfrac12$), so the factor that is behind receives more of the step. Code: `lora_playground/dimuon_split.py`, commit accc5850.

Median $\delta$ over the 112 matrices and final eval loss, all at $S_0=0.0764$, linear decay, $T=4000$, one seed, paired data order (`results/ab_split/{pf,bw1,fw75,bal}_hi.out`, `merged_spectrum` events) **[measured]**:

| split | $\delta$ at step 200 | step 1000 | step 4000 | final loss | vs DiMuon's split |
|---|---|---|---|---|---|
| DiMuon's own | 0.54 | 0.30 | 0.23 | 0.37675 | — |
| balance_w, $g=1$ | 0.41 | 0.12 | 0.08 | 0.37692 | +0.0002 |
| fixed $w=0.75$ | — | — | 0.89 | 0.37765 | +0.0009 |
| balanced, $w=0.5$ | — | — | 1.00 | 0.37987 | +0.0031 |

- The two splits that keep the factors near balance tie. Paired over the 14 evals from step 500 to 3750, balance_w minus DiMuon's split has mean $+0.0004$ and range $-0.0002$ to $+0.0018$.
- The fixed splits leave $\|B\|\ll\|A\|$ (final $\|B\|/\|A\|$: 0.24 at $w=0.75$, 0.02 at $w=0.5$, against 0.79 for DiMuon's split), and their loss deficit is ordered by their final imbalance.
- The deficit builds early. Measured as the number of steps a run trails DiMuon's split at equal eval loss, balanced trails by 129 steps at step 500, by about 250 at step 1500, and then stays at 210–300; $w=0.75$ trails by 35–50 steps from step 500 on.
- Balancing harder than DiMuon (final $\delta$ 0.08 vs 0.23) gains nothing at this setting. This is one seed at one $S_0$ and one rank.

## 8. Open

- The toy reproduces the trend but places both $S_0$ optima one $\sqrt2$ step too high. The anchor ($\omega$ at one step) and a 64-mode power law are the only calibration. The spectrum shape and $\nu$ are not measured; a branch-restricted curvature spectrum with the error spread over it (e.g. Lanczos on $G$ restricted to each branch's tangent space, with `nlalib.curvature`) would replace the assumed $\alpha,\nu$.
- $Y_A/Y_B$ is inferred from $\omega_A/\omega_B$ through the toy. A direct estimate of the remaining loss per branch (e.g. the decrease from a long run restricted to one branch) would test §3 item 2 on the network.
- Polar map vs coordinatewise sign, $\rho\ne0$, the cross-branch curvature term, cross-matrix coupling, and the effect of the split on the factor norms (§7) are all outside the model.
- Testable predictions: (i) a per-matrix $w=w_{{\rm eq},i}$ split (estimated with the sampled-label Fisher, which tracks exact GN per `curv_estimators.json`, not with KL-diag $P\otimes Q$) should match or beat DiMuon's split at its best $S_0$; (ii) a constant $w\approx0.65$–$0.72$ should match DiMuon's time-varying split. Constant $w=0.75$ trails by 0.0009 (§7), which leaves (ii) neither confirmed nor excluded.
