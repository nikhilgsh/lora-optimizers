# Preconditioner value under coupled and decoupled schedules

**Question.** A stronger long-side metric $M$ wins by a wide margin in the middle of a run and by much less after the learning-rate decay (`preconditioner_batch_mystery.md` §2 and §7). Schedule-Free averaging with a Polyak-set step separates the speed along flat directions from the jiggle in sharp ones (`docs/papers/schedulefree_polyak_central_flow_note.md`, below "the SF note"). Does that separation let the preconditioner's advantage survive to the end of the run, and by how much?

**Answer, in words.**
- At matched valley temperature, a better metric is a constant speed ratio $q$ along the river directions, and this ratio is the same under a decaying learning rate, under Schedule-Free with a fixed step and under Schedule-Free with a Polyak step (Section 2).
- Schedule-Free ships a valley noise floor that does not depend on the metric or the step (Lemma 1). The part of a mid-run lead that is a lower noise floor therefore cannot survive under Schedule-Free, just as it does not survive the decay.
- The final gap is $\ln q$ times the log-slope of the river loss in distance travelled (Proposition 1, Lemma 2). Decoupling changes the gap only by changing the distance travelled, by the factor $(\Phi_{\rm SF}/\Phi_{\rm coupled})^{b}$, where $b$ is the log-log slope of that log-slope.
- The intuition "decay truncates the advantage" holds when rivers are still far from converged ($b \approx 1$). It fails when the river loss curve has diminishing returns ($b \le 0$), where Schedule-Free, which travels farther, shrinks the gap.
- On the LLM the measured log-slope is roughly constant over the late run ($b \approx 0$), so the prediction is that a Schedule-Free + Polyak run keeps about the decayed final gap, not the hold-phase lead (Section 5).

## 1. Model and assumptions

Work in coordinates $i$ in which the curvature, the gradient-noise covariance and the preconditioner are diagonal.

- $h_i$: curvature of mode $i$. $c_i$: per-example gradient-noise variance. $B$: batch size. $p_i$: preconditioner entry, $P = \mathrm{diag}(p)$.
- Preconditioned SGD with a frozen metric uses $P = M^{-1}$. The normalized family of Section 3 uses $P = M^{-1/2}$.
- $L^\star$: irreducible loss. $T$: number of steps. $s_t \in [0,1]$: schedule shape, $f_s = T^{-1}\sum_t s_t$ its mean ($f_s = 1/2$ for linear decay, $3/4$ for WSD50).

The steps compared are
$$
\begin{aligned}
&\text{coupled:} && \theta_{t+1} = \theta_t - \eta\, s_t\, P\, g_B(\theta_t), \\
&\text{Schedule-Free:} && y_t = \beta x_t + (1-\beta) z_t, \quad z_{t+1} = z_t - \gamma_t P\, g_B(y_t), \quad x_{t+1} = (1-c_{t+1})x_t + c_{t+1} z_{t+1},
\end{aligned}
$$
with $g_B = \nabla L + \xi$, $\mathrm{Cov}\,\xi = C/B$, $c_t \approx 1/t$, and $k := 1/(1-\beta)$. The coupled run ships $\theta_T$ and Schedule-Free ships $x_T$.

**Assumption A1 (co-diagonal).** $H$, $C$ and $P$ share eigenvectors. *Untested on the LLM*; it makes every mode a scalar recursion.

**Assumption A2 (two mode classes).** Valley modes $v \in V$ equilibrate within the run, $\eta p_v h_v T \gg 1$. River modes $r \in R$ do not, $p_r h_r \Phi \lesssim 1$ with $\Phi$ the distance of (3) below. *Definitional.*

**Assumption A3 (temperature slows the river).** The valley stiffens as the river is descended, so the loss is
$$
L(\theta) = L^\star + \sum_{r} \tfrac12 h_r \theta_r^2 + \varphi(\theta_R) \sum_{v} \tfrac12 h_v \theta_v^2, \qquad \varphi = 1 + \kappa\,\frac{R_0 - R(\theta_R)}{R_0},
$$
with $R(\theta_R) = \sum_r \tfrac12 h_r\theta_r^2$ the river loss, $R_0$ its initial value and $\kappa \ge 0$ the sharpening rate. The river gradient is then $h_r\theta_r\,\psi$ with
$$
\psi := 1 - \kappa\,\tau / R_0, \qquad \tau := \tfrac12\sum_v h_v\,\mathbb E[\theta_v^2]
$$
the valley jiggle energy measured at base curvature, which we call the temperature. This is the central-flow curvature penalty of the SF note in its simplest form. *Untested on the LLM.* With $\kappa = 0$ (the plain noisy quadratic) the temperature costs nothing at the shipped point; Section 6 shows that tuned steps then sit at the stability edge, so matched-temperature comparisons need $\kappa > 0$.

**Assumption A4 (label-noise covariance).** $C = 2L^\star H$, used only for closed forms. *Holds exactly for linear regression with label noise.*

## 2. Frozen metric: temperature, river speed and the Polyak balance

**Temperature.** A valley mode at constant step $\eta$ relaxes to $\mathrm{Var}\,\theta_v = \eta p_v c_v / \big(B h_v (2-\eta p_v h_v)\big)$, so
$$
\tau = \sum_v \frac{\eta\, p_v c_v}{2B(2 - \eta p_v h_v)} \;\approx\; \frac{\eta\,\operatorname{tr}(P_V C_V)}{4B}. \tag{1}
$$

**River speed.** The river mean decays as $\mathbb E\theta_r(T) = \theta_r(0)\exp(-p_r h_r \Phi)$, so a river mode moves as far as the distance
$$
\Phi_{\rm coupled} = \sum_t \eta s_t\, \psi_t, \qquad \Phi_{\rm SF} = \sum_t \gamma_t \psi_t \Big(1 - \frac tT\Big) \tag{2}
$$
allows. The weight $1 - t/T$ is what uniform averaging gives a displacement made at step $t$, so the shipped point $x$ moves half as far as $z$ at constant $\gamma$.

**Value of a metric.** Eliminating $\eta$ between (1) and the river speed $\eta p_r \psi$ gives the speed at a fixed temperature:
$$
\eta\, p_r\, \psi(\tau) = 4B\,\tau\,\psi(\tau)\;\frac{p_r}{\operatorname{tr}(P_V C_V)}, \qquad q := \frac{p_r^{\rm s}/\operatorname{tr}(P^{\rm s}_V C_V)}{p_r^{\rm w}/\operatorname{tr}(P^{\rm w}_V C_V)}. \tag{3}
$$
The ratio $q$ between a strong metric (s) and a weak one (w) is invariant to rescaling either $P$, and it is the same for every schedule, because (1) and (3) hold step by step. For $P = M^{-1/2}$ with the valley fitted exactly and the river's second moment $T_r$ over-estimated by a factor $e_r = M_r/T_r$, (3) becomes $q = (e_r^{\rm w}/e_r^{\rm s})^{1/2}$, so the river entries of the divergence $\mathrm{KL}(T\,\|\,M)$ in `precond_structure.md` §2 are the ones that set $q$. *That link is untested.*

**Schedule-Free.** Eliminating $z$ shows that $y$ takes SGD steps of size $\eta_y = (1-\beta)\gamma$ (SF note), so (1) holds at $y$ with $\eta \to \eta_y$, while $z$ moves along the river at $\gamma$. At equal temperature of the query point, Schedule-Free therefore travels $1/(2f_s(1-\beta))$ times farther than a coupled schedule, a factor of 6.7 against WSD50 at $\beta = 0.9$.

**Lemma 1 (shipped valley floor).** For an equilibrated valley mode, Schedule-Free ships
$$
\mathbb E\big[\tfrac12 h_v\, \delta x_v^2\big] = \frac{c_v\,k^2}{2(2k-1)\,B\,h_v\,T} \;\overset{\rm A4}{=}\; \frac{L^\star k^2}{(2k-1)\,B\,T},
$$
independent of $p_v$ and $\gamma$.

*Proof.* The SF note gives $t\dot x = k(y - x)$, so $x_T = \int_0^T w(s)\,y(s)\,ds$ with $w(s) = k s^{k-1}/T^k$ and $\int w^2 = k^2/((2k-1)T)$. Fluctuations of $y$ are a discrete Ornstein–Uhlenbeck process with factor $a = 1-\eta_y p h$ and variance $v_y = \eta_y p c/(Bh(2-\eta_y p h))$. Their correlation sum is
$$
\sum_{\Delta} v_y\, a^{|\Delta|} = v_y\,\frac{1+a}{1-a} = \frac{\eta_y p c}{Bh(2-\eta_y p h)}\cdot\frac{2-\eta_y p h}{\eta_y p h} = \frac{c}{B h^2},
$$
in which $p$ and $\eta_y$ cancel exactly. For a correlation time much shorter than the averaging window, $\mathrm{Var}\,x_T = \tfrac{c}{Bh^2}\int w^2$. ∎

This is the Polyak–Ruppert bound $H^{-1}CH^{-1}/(BT)$ inflated by $k^2/(2k-1)$. A coupled schedule ships a residual that does depend on $p_v$ and $\eta$: a linear decay freezes mode $v$ when its relaxation time equals the time left, which leaves an energy that grows as $\sqrt{\eta\,p_v h_v/T}$.

**Polyak balance with a metric.** The SF+ step is $\gamma = \bar N/\bar D$ with $\bar D = \mathbb E[g^\top P g]$ (SF note, Caveats). Weighting the fluctuation–dissipation identity by $P^{-1}$ gives, for the valley,
$$
\mathbb E\|\delta y'\|^2_{P^{-1}} = \mathbb E\|\delta y\|^2_{P^{-1}} - 2\eta_y A_V + \eta_y^2\Big[\operatorname{tr}(HPH\Sigma_y) + \tfrac1B\operatorname{tr}(P_V C_V)\Big] \;\Rightarrow\; \frac{2A_V}{\eta_y} = \operatorname{tr}(HPH\Sigma_y) + \tfrac1B\operatorname{tr}(P_VC_V),
$$
with $A_V = \langle H_V, \Sigma_{y,V}\rangle$. River noise $\operatorname{tr}(P_R C_R)/B$ enters $\bar D$ with no restoring term. With $\bar N = N_0 + \kappa_\beta A_V$ and $\kappa_\beta = \tfrac12 + \beta/(1-\beta)$ (SF note), the balance (★) becomes
$$
\gamma\Big[\nabla L^\top P\, \nabla L + \tfrac1B \operatorname{tr}(P_R C_R)\Big] + \frac{3-\beta}{2(1-\beta)}\,A_V = N_0. \tag{★$_P$}
$$
In the noise-dominated regime it gives
$$
\gamma = \frac{4BN_0}{(3-\beta)\operatorname{tr}(P_VC_V) + 4\operatorname{tr}(P_RC_R)}, \qquad \tfrac12 A_V = \frac{1-\beta}{3-\beta}\Big(N_0 - \frac{\gamma}{B}\operatorname{tr}(P_RC_R)\Big).
$$
Polyak therefore runs every metric at the same valley temperature, a fixed fraction of the loss, and compares metrics at matched temperature by construction. Its river speed ratio is $q$ up to the river-noise term.

## 3. Normalized step

The merged rule and the polar family take a step of fixed length, $\Delta = \gamma\, D/\|D\|_F$ with $D = Pg$ and $P = M^{-1/2}$.

**Assumption A5 (self-averaging norm).** $\|D\|^2 = E_D\,(1 + O(n_{\rm eff}^{-1/2}))$ with
$$
E_D = \|P\nabla L\|^2 + \tfrac1B\operatorname{tr}(P^2C) + \operatorname{tr}(HP^2H\Sigma), \qquad n_{\rm eff} = \frac{\operatorname{tr}(P^2C)^2}{\operatorname{tr}\big((P^2C)^2\big)}.
$$
*Checked on the toy (C5, Section 6); untested on the LLM.*

**Consequence.** The step is preconditioned SGD at the scalar rate $\eta_{\rm eff} = \gamma/\sqrt{E_D}$, shared by every mode, so (1), (3) and Lemma 1 hold with $\eta \to \eta_{\rm eff}$ and the value $q$ of a metric is unchanged. The normalization only reparametrizes the learning rate. Because $E_D$ falls as the signal $\|P\nabla L\|^2$ falls, a constant $\gamma$ is an increasing schedule in $\eta_{\rm eff}$.

**Polyak step for a direction rule.** For any direction $d$ the linearized Polyak step is
$$
\Delta = \frac{\bar N}{\langle g, d\rangle}\, d, \qquad \gamma_{\rm P} = \|\Delta\| = \frac{\bar N\,\|d\|}{\langle g, d\rangle}.
$$
It is invariant to rescaling $d$, so for $d = Pg/\|Pg\|$ it equals the unnormalized Polyak step $\bar N\,Pg/(g^\top Pg)$, and (★$_P$) holds unchanged. The fixed length does not replace the denominator of (★), because the Polyak scalar cancels it. A global Polyak scalar cancels only a global normalization: for the merged rule, which normalizes each LoRA pair $j$, it acts as (★$_P$) with $P_{\rm eff} = \mathrm{blockdiag}_j\big(P_j/\|P_j g_j\|\big)$ and keeps the per-pair weights. The polar map changes the direction, not only its length, and is not covered here.

## 4. Coupled versus decoupled gap

Let $\Delta := L_{\rm final}^{\rm s} - L_{\rm final}^{\rm w}$, each arm at its tuned learning rate or at its Polyak step, and let the arms differ only through $q$.

**Proposition 1 (first-order gap).** For tuned arms,
$$
\Delta = -\ln q\;\varepsilon + O(\ln^2 q), \qquad \varepsilon := -\frac{\partial L_{\rm final}}{\partial \ln p_R}\Big|_{\text{schedule fixed}}.
$$
*Proof.* The final loss depends on the arm through $p_R$ and its tuned learning rate, and $\partial L/\partial \eta = 0$ at the tuned point (envelope theorem). ∎

With a Polyak step the step is not tuned, and the weaker arm's higher loss raises its $N_0$ and hence its step. This feedback adds $-(\partial L/\partial\ln\gamma)\,\ln(\gamma^{\rm s}/\gamma^{\rm w})$, which shrinks $|\Delta|$ by 3–10% in the toy.

**Lemma 2 (elasticity is the river-loss density at the convergence front).** Suppose river mode $r$ ends at loss $R_{r0} f(U_r)$ with $U_r = p_r h_r \Phi$ and $f$ decreasing from 1 to 0 ($f = e^{-2U}$ for coupled SGD). Then
$$
\varepsilon = \sum_r R_{r0}\, K(U_r) = -\frac{d L_R}{d\ln \Phi}, \qquad K(U) := -U f'(U), \qquad \int K\, d\ln U = f(0) - f(\infty) = 1.
$$
For a river spectrum with initial loss $\rho(\ln h)$ per e-fold of curvature that varies slowly over one e-fold,
$$
\varepsilon(\Phi) \approx \rho\big(\ln h^\star\big), \qquad h^\star \propto \frac{1}{p\,\Phi}.
$$
*Proof.* $L_R$ depends on $p_r$ and $\Phi$ only through $U_r$, so $\partial/\partial\ln p_R = \partial/\partial\ln\Phi$. The integral of $K$ is a total derivative. ∎

At fixed schedule shape $\Phi \propto T$, so $\varepsilon$ is the log-slope of the river loss in the number of steps, which horizon scans measure.

**Consequence (the gap ratio).** Define $b := d\ln\varepsilon/d\ln\Phi$. Then
$$
\frac{\Delta_{\rm SF}}{\Delta_{\rm coupled}} = \frac{\varepsilon(\Phi_{\rm SF})}{\varepsilon(\Phi_{\rm coupled})} \approx \Big(\frac{\Phi_{\rm SF}}{\Phi_{\rm coupled}}\Big)^{b}. \tag{4}
$$

| river spectrum | $b$ | effect of travelling farther on the gap |
|---|---|---|
| no river mode converges within the run ($U_r \ll 1$) | 1 | gap grows in proportion to distance |
| loss spread evenly over e-folds of curvature | 0 | gap does not depend on the schedule |
| loss concentrated in sharper river modes, $\rho \propto h^{\alpha}$ | $-\alpha$ | gap shrinks |

A power-law loss curve $L_R = A\,\Phi^{-a}$ has $b = -a$, so diminishing returns always mean $b < 0$.

**Distance ratios.** At constant $\gamma$ and equal temperature of the query point, (2) gives $\Phi_{\rm SF}/\Phi_{\rm coupled} = 1/(2f_s(1-\beta))$. Under Polyak the temperature is set by (★$_P$) instead of tuning, and
$$
\frac{\Phi_{\rm SF+P}}{\Phi_{\rm coupled}} = \frac{N_0\,\psi_{\rm P}}{2 f_s (3-\beta)\,\tau_{\rm c}\,\psi_{\rm c}},
$$
where $\tau_{\rm c}$ is the hold temperature of the tuned coupled run and $\psi_{\rm P}$, $\psi_{\rm c}$ are the two river factors of A3. The factor $1-\beta$ cancels because Polyak cools $y$ in proportion to $1-\beta$.

**Where the noisy-quadratic argument applies.** River modes also diffuse. With no restoring force, a coupled run leaves $\mathrm{Var}\,\theta_r \approx p_r^2 c_r \sum_t \eta_t^2/B$, which no decay anneals, and Schedule-Free's average of a random walk keeps about a third of the endpoint variance. Under A4 the loss cost is
$$
\tfrac12 h_r\,\mathrm{Var}\,\theta_r = \frac{L^\star\,(p_r h_r)^2 \sum_t \eta_t^2}{B} \;\sim\; \frac{L^\star U_r^2}{B\,T},
$$
against a bias gain of order $R_{r0}U_r\ln q$. For true rivers ($U_r \ll 1$) the variance cost is negligible, so the argument that a stronger metric pays in slow-direction variance applies only to modes near $U_r \approx 1$, where the bias gain is already saturating. It would matter more if gradient noise in flat directions were not proportional to curvature: Schedule-Free's longer distance then raises an unannealable variance by $(\Phi_{\rm SF}/\Phi_{\rm coupled})^2$. The toy does not include that case.

## 5. Prediction for the LLM

**Setting.** Llama-3.2-1B, OpenMath, LoRA $r = 256$ at batch 128 for 1125 steps, one seed per learning rate, final-loss seed spread $\sigma \approx 0.0004$. Strong arm: the recipe (Nyström metric, merged rule, identity rank side). Weak arm: PoLoRA with the same merged rule and rank side, which differs only in the long-side metric. Both use WSD50.

**Measured quantities.**

| quantity | value |
|---|---|
| lead at the end of the hold (step 500, both lr 0.20) | −0.0143 |
| final gap, each arm at its best lr | −0.0037 |
| log-slope $-dL/d\ln T$ of the recipe's final loss, horizons 800 → 1125 | 0.038 |
| log-slope at each horizon step (800→900, 900→1000, 1000→1125) | 0.042, 0.034, 0.039 |
| log-slope during the hold, weak arm, steps 250 → 500 | 0.037 |
| $\ln q$ implied by the final gap, $0.0037/0.038$ | 0.097 ($q = 1.10$) |
| $\ln q$ if the whole hold lead were river speed, $0.0143/0.037$ | 0.39 ($q = 1.47$) |

The implied $q = 1.10$ agrees with the horizon-matched step speedup of 1.09 against DiMuon (`preconditioner_batch_mystery.md` §6), which comes from the same recipe horizon runs.

**Two readings of the shrinking lead.**
- *H-floor (this note).* $q$ is schedule-invariant (Section 2), so about three quarters of the hold lead is a lower valley temperature at equal step length, which the decay anneals and Schedule-Free equalizes exactly (Lemma 1). This matches the cross-entropy toy, where a drain from a constant-lr checkpoint keeps less than half of the gap (`preconditioner_batch_mystery.md` §7, sweep J), and the LLM short-decay branch at batch 128, which keeps 10% of a mid-run lead for a different metric pair (§2 there).
- *H-truncation (the intuition).* The river ratio is about 1.47 throughout, and the decay truncates it. Schedule-Free would then keep it.

**Prediction.** Under H-floor, (4) with the measured $\varepsilon$ gives
$$
\Delta_{\rm SF+P} \approx -0.0037\,\Big(\frac{\Phi_{\rm SF+P}}{\Phi_{\rm WSD50}}\Big)^{b}.
$$
The three horizon slopes agree within their noise, and so does the hold-phase slope, so $b$ is near 0 with an uncertainty of roughly ±0.5. Over distance ratios from 1 to 7 this places $\Delta_{\rm SF+P}$ in the band below, centred near the decayed final gap.

| quantity | value |
|---|---|
| noise of one horizon log-slope | ±0.005 |
| $\Delta_{\rm SF+P}$ band ($b \in [-0.5, 0.3]$, distance ratio 1–7) | −0.0014 to −0.0066 |
| central value ($b = 0$) | −0.004 |

| measurement | H-floor predicts | H-truncation predicts |
|---|---|---|
| drain both arms from the hold-end checkpoint (step 562) at lr/10 for 0.1 T | gap ≈ −0.004 | gap ≈ −0.014 |
| SF + Polyak, both arms, 1125 steps, final gap | −0.0014 to −0.0066 | approaching −0.014 |
| SF + Polyak, steps for the weak arm to reach the strong arm's final loss | ratio ≈ 1.10 | ratio ≈ 1.47 |

- The drain is the cheapest discriminator, two short branches from existing checkpoints. A horizon scan over a wider range of $T$ on one arm would pin $b$.
- In the cross-entropy toy the drained gap shrinks between the 50% and the 90% checkpoints (sweep J), which, read through Lemma 2, is $b < 0$ there. The note therefore predicts that Schedule-Free does not exceed the WSD gap in that toy.

## 6. Toy checks

Script `scripts/theory/precond_schedule_decoupling.py`; outputs in `results/precond_schedule_decoupling/summary_*.txt`.

**Setting.** The model of Section 1 (parameters below). The arms share $p_v$ and differ on the rivers by $p_r^{\rm s} = q\,p_r^{\rm w}$. Ensembles are evaluated exactly by first- and second-moment recursions with a mean-field closure for $\varphi$ and $\psi$. Each coupled arm is tuned over a learning-rate grid with a parabolic refinement, and every optimum is interior. One pass takes about 20 s on CPU.

| parameter | value |
|---|---|
| valley modes | 96, $h_v$ log-uniform on $[10^{-2}, 1]$, $p_v = h_v^{-1/2}$ |
| river modes | 16, spectra below |
| $L^\star$, $R_0$, $\kappa$ | 1, 0.32, 0.5 |
| $\beta$, $T$, warmup | 0.9, 3000, 2% linear |

| river spectrum | curvatures $h_r$ | initial loss per mode |
|---|---|---|
| flat ($b = 0$) | log-uniform on $[10^{-6}, 10^{-2}]$ | equal |
| linear ($b = 1$) | log-uniform on $[3\cdot10^{-6}, 3\cdot10^{-5}]$ | equal |
| power ($b = -\tfrac12$) | log-uniform on $[10^{-6}, 10^{-2}]$ | $\propto h_r^{1/2}$ |

**Lemmas and approximations.** Predicted against measured, both arms, all spectra:

| check | predicted | measured |
|---|---|---|
| C1 shipped SF valley energy, batch 16 (Lemma 1), at $\gamma^\star/2$ and $\gamma^\star$ | 0.01053 | 0.01059–0.01068, equal across arms to 4 digits |
| C1 same, batch 128 | 0.00132 | 0.00133 |
| C2 Polyak valley gap over $N_0$, batch 128 | 0.0476 | 0.0489–0.0493 |
| C2 same, batch 16 | 0.0476 | 0.0567–0.0591 |
| C3 measured gap over $-\ln q\,\varepsilon$, tuned schemes | 1 | 0.996–1.006 |
| C3 same, Polyak | 1 | 0.90–0.97 |
| C5 normalized step against SGD at $\eta_{\rm eff} = \gamma/\sqrt{E_D}$, final excess loss | equal | within 0.4% |
| moment recursions against 2000 sampled runs of the full nonlinear model | equal | within 1 standard error |

- C2 converges with run length: at batch 16 the excess over (★$_P$) falls from 25% to 6% when $T$ goes from 3000 to 12000 in a valley-only run, the timescale-separation caveat of the SF note.
- C3 for Polyak is below 1 by the feedback term of Proposition 1.

**Gap ratios (4).** Schedule-Free over WSD50, both tuned or Polyak:

| spectrum, $q$, batch | scheme | distance ratio | $(\text{ratio})^{b}$ | $\varepsilon$ ratio | measured gap ratio |
|---|---|---|---|---|---|
| flat, 1.5, 16 | SF tuned | 4.71 | 1 | 1.005 | 1.004 |
| flat, 1.5, 16 | SF + Polyak | 1.73 | 1 | 1.018 | 0.960 |
| flat, 1.1, 128 | SF tuned | 5.57 | 1 | 0.992 | 0.992 |
| flat, 1.1, 128 | SF + Polyak | 2.37 | 1 | 1.017 | 0.959 |
| linear, 1.5, 16 | SF tuned | 78.3 | 78.3 | 76.9 | 77.1 |
| linear, 1.5, 16 | SF + Polyak | 33.0 | 33.0 | 33.1 | 33.1 |
| linear, 1.1, 128 | SF tuned | 5.68 | 5.68 | 4.61 | 4.60 |
| linear, 1.1, 128 | SF + Polyak | 2.85 | 2.85 | 2.68 | 2.60 |
| power, 1.5, 16 | SF tuned | 4.63 | 0.465 | 0.448 | 0.446 |
| power, 1.5, 16 | SF + Polyak | 1.38 | 0.851 | 0.805 | 0.722 |
| power, 1.1, 128 | SF tuned | 5.64 | 0.421 | 0.401 | 0.401 |
| power, 1.1, 128 | SF + Polyak | 2.02 | 0.704 | 0.679 | 0.646 |

- The $\varepsilon$ ratio predicts the measured gap ratio to within 1% for tuned schemes, and to within 10% for Polyak because of the feedback term.
- The power law $(\text{ratio})^{b}$ is accurate to within 5% where its premise holds. On the linear spectrum at batch 128 it overshoots by 23%, because the river modes reach $U_r \approx 0.3$ and the local $b$ falls below 1.
- On the linear spectrum at batch 16, the coupled schedules settle at a learning rate about 25 times below the flat-spectrum optimum. The valley freeze-out cost of a high peak learning rate outweighs the small river gain, while Schedule-Free's floor does not depend on $\gamma$ (Lemma 1). This is the regime the intuition describes: the coupled run barely moves along the river, and decoupling multiplies the gap by the distance ratio.

**Without the temperature cost** ($\kappa = 0$, `summary_kappa0_q1.5_B16.txt`). On the flat spectrum the tuned coupled learning rate sits at the last stable grid point below the edge $\eta p_v h_v = 2$, and the tuned Schedule-Free step sits near its edge $(1-\beta)\gamma = 2$. The value of a metric then reduces to the speed it allows at the stability edge, $p_r/\max_v p_v h_v$, a condition-number statement in which temperature plays no part.

## 7. Where the intuition fails

- **The shipped point is also truncated.** Uniform averaging halves the distance of $x$ against $z$ (2). The decoupling gain is the factor $1/(1-\beta)$ in speed at equal temperature of the query point, together with a shipped floor that does not grow with the step (Lemma 1).
- **Distance is not loss.** The speed ratio $q$ is never truncated, under either schedule. The loss gap is $\ln q\,\varepsilon(\Phi)$, which grows with distance only if $b > 0$.
- **A lower noise floor is not speed.** At matched temperature the floor difference is zero, and under Schedule-Free it is zero at any step (Lemma 1). The floor part of a mid-run lead cannot be kept.
- **Polyak does not pick the fastest temperature.** It holds the valley gap at the fraction $(1-\beta)/(3-\beta)$ of the loss whatever the sharpening rate $\kappa$, and its feedback gives the weaker metric a larger step.
- **The intuition holds when $b \approx 1$.** Rivers far from converged and a coupled learning rate held down by the valley's freeze-out cost give a gap that scales with the distance ratio, as in the linear-spectrum rows.

## 8. Measured b

**Setting.** These are the constant-$S$ Llama-3.2-1B PoLoRA runs at batch 16 from `sstar_rank_invariance.md` §9: 20000 steps at $r \in \{16, 64, 256\}$ and $S \in \{0.0255, 0.036, 0.051\}$, one seed each. $\bar L$ is the EMA-0.99 eval loss at $T - 99$, which removes the averaging lag. $\varepsilon_T := -d\bar L/d\ln T$ is taken over octaves, with each endpoint averaged over three 500-step evals, and $b$ is the slope of $\ln\varepsilon_T$ against $\ln T$.

**Two predictions.**
- (P1) If $\bar L$ depends on $S, T$ only through $\Phi \propto ST$ and §7's power law $\bar L - L_0 \propto S^{-\kappa}$ holds, then $b = -\kappa \approx -2$.
- (P2) The decayed horizon pairs give a roughly constant $\varepsilon \approx 0.038$, which implies $b \approx 0$.

| $T$ interval | $\varepsilon_T$, r16 | $\varepsilon_T$, r256 | $b$, r16 | $b$, r256 |
|---|---|---|---|---|
| 1k–2k | 0.028 | 0.035 | | |
| 2k–4k | 0.029 | 0.035 | +0.02 | +0.03 |
| 4k–8k | 0.025 | 0.033 | −0.21 | −0.08 |
| 8k–16k | 0.022 | 0.030 | −0.19 | −0.16 |
| fit, 1k–20k | | | −0.15 [−0.21, −0.13] | −0.09 [−0.14, −0.08] |

- The table shows $S = 0.036$. A $b$ entry in an interval row is the octave-to-octave change $\ln(\varepsilon_{k}/\varepsilon_{k-1})/\ln 2$. Brackets give the leave-one-interval-out range.
- Over all 7 runs, $b = -0.12$, ranging from −0.17 to −0.08. $b$ is about −0.15 at r16 and −0.09 at r256, and is the same at every $S$ to within 0.03.
- The raw iterate loss gives $b = -0.11$, because the floor changes little with $T$ at fixed $S$.
- An offset power law $\bar L = L_\infty + A T^{-a}$ gives $a$ = 0.14–0.17 at r16 and 0.08–0.09 at r256.
- The local $b$ steepens with $T$: at r16 it goes from −0.07 at 1.5k to −0.3 at 18k.

**Collapse check.** $\varepsilon_S := -\partial\bar L/\partial\ln S$ at fixed $T$ is a regression over the three values of $S$. The EMA's residual floor, $(1 - 0.74)\,\nu F$, is added back.

| $T$ | 1k | 2k | 4k | 8k | 16k |
|---|---|---|---|---|---|
| $\varepsilon_S/\varepsilon_T$, r16 | 0.42 | 0.34 | 0.27 | 0.18 | 0.08 |
| $\varepsilon_S/\varepsilon_T$, r256 | 0.48 | 0.37 | 0.26 | 0.18 | 0.10 |

- At $T = 2000$, $\varepsilon_S$ is 0.0097 at r16 and 0.0130 at r256. §7 gives 0.0084 and 0.0107, so the two estimates of $\varepsilon_S$ agree, but $\varepsilon_T$ is about 3 times larger.
- The distance does not scale as $ST$: its elasticity in $S$ is 0.3–0.5 and falls toward 0 with $T$. This is consistent with A3, under which a hotter run moves down the river more slowly. At fixed schedule shape $\Phi \propto T$ (Lemma 2), so $b$ is read on the $T$ axis.
- $\kappa \approx 2$ in §7 is an $S$-axis exponent of a non-collapsing surface, so P1 does not apply.

**P2 recomputed.** For the decayed recipe at batch 16 (r256, lr bracketed at both horizons), the best final loss over lr falls from 0.4247 at 1125 steps to 0.3443 at 9000 steps under WSD50, and from 0.4244 to 0.3441 under lin0. Both give $\varepsilon = 0.0387$ over 1125→9000. This is a single interval, so it fixes $\varepsilon$ but not $b$. It is also schedule-confounded: the decayed and constant-$S$ runs differ in schedule. It agrees with the constant-$S$ r256 value $\varepsilon_T \approx 0.034$ over 1k–8k.

**Verdict.** The data support neither P1 nor an exact P2. $b$ is small and negative, about −0.1 to −0.15. With $b \in [-0.17, -0.08]$, (4) gives a Schedule-Free/WSD50 gap ratio of $6.7^{b} = 0.79$, with a range of 0.73–0.85; P1 would give 0.02. Two caveats apply: $b$ is measured at constant $S$ on PoLoRA at batch 16, not on the batch-128 recipe pair, and the local $b$ steepens late in training.

## Provenance

| item | source |
|---|---|
| toy script and summaries | `scripts/theory/precond_schedule_decoupling.py`, `results/precond_schedule_decoupling/` (`python scripts/theory/precond_schedule_decoupling.py --q 1.5 --B 16 --mc`, `--q 1.1 --B 128`, `--kappa 0`) |
| LLM hold-phase and final losses | `logs/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128`, `logs/mfro_kldiag_wsd50_onesided_llama32_openmath_r256_b128` (lr 0.14 / 0.20 / 0.28) |
| LLM horizon slopes | `logs/mfro_lowrank_wsd50_onesided_hzn_k256_llama32_openmath_r256_b128` (lr 0.20, $T$ = 800 / 900 / 1000) and the $T = 1125$ run above |
| cross-entropy toy drains | `results/lora_teacher_ce/radius_J_summary.txt` |
| measured $b$, collapse check (§8) | `results/b_measurement/summary.txt` (`python scripts/analysis/measure_b.py`), from `results/assumption_tests/long_run/train_r*_S*.log` and the `mfro_lowrank_{wsd50,lin0}_onesided[_ms1125][_lo]_k256_llama32_openmath_r256_b16` logs |
