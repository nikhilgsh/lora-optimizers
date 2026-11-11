# Shared step size $\bar S^*$: measurements

Data record for `sstar_rank_invariance.md`: measurements, scripts and result files. Section numbers are kept from an earlier version, so they are not consecutive. Models: Llama-3.2-1B and Qwen2.5-0.5B on OpenMathInstruct-2, PoLoRA unless stated, one seed. `docs/notes/shared_step_size.md` is cited as "the measurement note".

Symbols used in the tables:
- $S$: Frobenius norm of the merged update $B\,dA + dB\,A$ of one step, median over adapted matrices; $\bar S^*$ its value (mean over the last half of a run) at the lowest final eval loss; $T$ the number of steps.
- $F$: noise floor, the eval loss released when a run is drained (continued at one tenth of its learning rate); $\nu = \partial\ln F/\partial\ln S$; $\varphi = F/S$.
- $\beta = -\partial L_{\rm drained}/\partial\ln S$: loss gained on the drained (mean) path per unit $\ln S$.
- $s_m = (1-\beta_1)/(1+\beta_1)$ with $\beta_1$ the momentum coefficient; $\ell = S/\sqrt{s_m\sigma^2 + \|g\|^2}$, an effective learning rate formed from the step size, the gradient-noise variance $\sigma^2$ and the mean-gradient energy $\|g\|^2$.

## 6. Llama-3.2-1B at r16 and r256, fixed learning rate, 9000 steps [data]

From the measurement note.

| quantity | r16 | r256 | reading |
|---|---|---|---|
| $\beta$ from changing $S$ vs $\beta$ from the slope of the drained loss in $\ln t$ | 0.0114 vs 0.0104 | 0.0130 vs 0.0159 | ratio 1.10 and 0.82 |
| $\nu$ from floors at two $S$, read 250 steps into the drain | 1.1–1.4 | 2.0 | |
| $\nu$ from the fitted $\mathrm d^2L/\mathrm d(\ln S)^2$ divided by $\beta$ | 1.49 | 2.08 | agrees with the row above |
| floor at $\bar S^*$, 250 steps into the drain | 0.0053–0.0062 | 0.0062–0.0072 | lower bounds: both drain curves are still rising |
| shift of $\bar S^*$ at a quarter of the batch size | 0.59 | 0.59 | |

- **Floor value.** A single-timescale fit to the averaged-weights floor curve gives asymptotes 0.0100–0.0111 and 0.0125–0.0136, close to $\beta$ (0.0114 and 0.0130). The data cannot separate "$\nu = 2$ with the floor at 250 steps" from "$\nu = 1$ with the asymptotic floor" at r256.
- **Noise share of the step.** With the checkpointed momentum, the step's noise over signal is 1.03 (r16) and 1.01 (r256) (`results/update_noise/polora_full_r{16,256}.json`).
- **Fresh gradient.** With the momentum off, noise over signal of the gradient step is 9.3 (r16) and 16.5 (r256) at full batch, a squared signal-to-noise ratio of $1.2\times10^{-2}$ and $3.7\times10^{-3}$.
### 6.1 Five ranks on Qwen2.5-0.5B [data]

All runs are PoLoRA on Qwen2.5-0.5B / OpenMathInstruct-2, 2000 steps followed by a 500-step drain at one tenth of the learning rate, two learning rates per rank a factor 2 apart (`logs/e9*_drained_adapters_qwen05*`). Single seed.

**Floor and progress from the training logs** (`scripts/analysis/tangent_noise_table.py`). $F$ is the eval-loss drop over the drain, $\nu$ its exponent in $S$ between the two learning rates, $\varphi = F/S$ averaged over the two, and $\beta$ the difference of the two drained losses divided by $\ln(S_{\rm hi}/S_{\rm lo})$.

| rank | $\nu$ | $\varphi$ | $\beta$ | $\beta/\varphi$ |
|---|---|---|---|---|
| r16 | 0.92 | 0.325 | 0.0053 | 0.0163 |
| r32 | 1.02 | 0.345 | 0.0058 | 0.0168 |
| r64 | 0.92 | 0.413 | 0.0060 | 0.0144 |
| r128 | 0.85 | 0.480 | 0.0067 | 0.0138 |
| r256 | 1.05 | 0.585 | 0.0075 | 0.0129 |

- The floor is close to linear in $S$ at all five ranks.
- $\beta/\varphi$ falls by a factor 0.79 from r16 to r256, and so does the measured $\bar S^*$ (0.0080 against 0.0101). The level differs: $\beta/\varphi$ is about 1.6 times $\bar S^*$ at both ranks.

**$\beta$ from the loss landscape** (`scripts/analysis/real_river_valley.py --spec`, `results/real_river/river_valley_5rank.json`). $P$ is the displacement in merged weights from the drained adapter at the lower learning rate to the drained adapter at the upper one. The eval loss on 24 batches is read along $P$, giving the first-order change $\langle\nabla L, P\rangle$, the second-order change $\tfrac12 k_P\|P\|_F^2$, and the total change $\Delta L(P)$.

| rank | $\|P\|_F$ | $\langle\nabla L,P\rangle$ | $\tfrac12 k_P\|P\|_F^2$ | $\Delta L(P)$ | $-\Delta L(P)/\ln(S_{\rm hi}/S_{\rm lo})$ | $\beta$ from logs |
|---|---|---|---|---|---|---|
| r16 | 9.97 | $-0.00430$ | $+0.00178$ | $-0.00255$ | 0.0045 | 0.0053 |
| r32 | 8.87 | $-0.00418$ | $+0.00162$ | $-0.00260$ | 0.0049 | 0.0058 |
| r64 | 8.33 | $-0.00437$ | $+0.00172$ | $-0.00276$ | 0.0053 | 0.0060 |
| r128 | 7.72 | $-0.00503$ | $+0.00207$ | $-0.00334$ | 0.0062 | 0.0067 |
| r256 | 5.66 | $-0.00628$ | $+0.00192$ | $-0.00438$ | 0.0072 | 0.0075 |

- The landscape value is 0.84–0.95 of the value from the logs at every rank and has the same trend.
- $\|P\|_F/S_{\rm lo}$ is 1650–2080 with no trend in rank, so the distance moved per unit $\ln S$ is rank-free at matched $S$. The rank dependence of $\beta$ is the slope of the noise-free loss per unit distance along $P$, which grows $1.5\times$ from r16 to r128. Over the same range $\varphi$ grows $1.48\times$.
- The second-order term cancels about 40% of the first-order gain, so the loss on the drained path is not linear over one doubling of $S$.

**Gradient noise and curvature in the adapter's tangent space** (`scripts/analysis/tangent_noise_spectrum.py`, `results/tangent_noise/r*_{hi,lo}.json`). At the step-2000 adapter $W = W_0 + BA$ of each run, the gradient and the Hessian are projected on the tangent space of rank-$r$ matrices at $BA$. $\sigma^2$ is the trace of the covariance of the step gradient over 16 steps, $\lambda_{\max}$ the largest Ritz value of a 10-step Lanczos run, $\bar\lambda_C = \xi^\top H\xi/\|\xi\|^2$ for a noise sample $\xi$, and $\ell = S/\sqrt{s_m\sigma^2 + \|g\|^2}$ the effective learning rate of (8). Values are averaged over the two learning rates.

| rank | $\sigma^2$ | $\lambda_{\max}$ | $\bar\lambda_C$ | $\|g\|^2/\sigma^2$ | $\tfrac14\ell\sigma^2 / F$ |
|---|---|---|---|---|---|
| r16 | 0.085 | 29 | 1.8 | 0.034 | 0.76 |
| r32 | 0.165 | 55 | 3.4 | 0.038 | 0.98 |
| r64 | 0.31 | 96 | 4.5 | 0.033 | 1.15 |
| r128 | 0.67 | 158 | 9.3 | 0.027 | 1.50 |
| r256 | 0.91 | 192 | 10.4 | 0.029 | 1.44 |

- $\sigma^2$ grows in proportion to rank up to r128, and $\bar\lambda_C/\lambda_{\max}$ is 0.05–0.06 at every rank.
- $\tfrac14\ell\sigma^2$ is within $1.5\times$ of the measured floor at every rank. Its rank trend is too steep: it grows as $r^{0.5}$ against $r^{0.2}$ measured.
- $\ell\lambda_{\max}$ is 1.7–5.4.
- $T\ell\|g\|^2$ is 60–180 times the measured $\beta$.
- A 10-step Lanczos run leaves about 60% of the noise weight on one Ritz value near zero, so the share of noise in directions with $\lambda > 1/(2\ell T)$ is not resolved by these runs.

**Noise variance against curvature** (`--ch_k`, `results/tangent_noise/ch_r*_hi.json`). A Lanczos run with full reorthogonalization from a random vector gives $k$ Ritz vectors $y_j$ with Ritz values $\theta_j$. For each, the noise variance $y_j^\top C y_j$ is estimated from $n$ step gradients. The fit is $\log(y_j^\top C y_j)$ against $\log\theta_j$ over $\theta_j > 0.5$.

| rank | $k$ | $n$ | slope | correlation | $y^\top C y/\theta$ at $\theta = 5$ | share of $\sigma^2$ on the $k$ vectors |
|---|---|---|---|---|---|---|
| r16 | 64 | 32 | 1.35 | 0.97 | $2.5\times10^{-5}$ | 0.147 |
| r32 | 64 | 32 | 1.34 | 0.97 | $2.2\times10^{-5}$ | 0.124 |
| r64 | 64 | 32 | 1.46 | 0.98 | $1.3\times10^{-5}$ | 0.097 |
| r128 | 48 | 16 | 1.28 | 0.94 | $1.1\times10^{-5}$ | 0.069 |
| r256 | 24 | 8 | 1.21 | 0.92 | $1.6\times10^{-5}$ | 0.042 |

- The noise variance along a direction follows its curvature at every rank, with exponent 1.2–1.5 where $C \propto H$ would give 1.
- The coefficient $y^\top C y/\theta$ at fixed $\theta$ falls about $2\times$ from r16 to r128.
- The $k$ Ritz vectors, out of a tangent space of dimension $9\times10^6$ to $1.4\times10^8$, carry 4–15% of $\sigma^2$.
- **Curvature distribution seen by the noise.** The Lanczos run started from a noise sample $\xi$ gives the Gauss-quadrature weights of $\xi$ over the Ritz values, that is, the share of $\|\xi\|^2$ at each curvature. In units of $\lambda_{\max}$ the shares agree across rank:

  | rank | $\theta > 0.01\lambda_{\max}$ | $> 0.03\lambda_{\max}$ | $> 0.1\lambda_{\max}$ | $> 0.3\lambda_{\max}$ | $\lvert\theta\rvert < 0.01\lambda_{\max}$ | $\theta < -0.01\lambda_{\max}$ |
  |---|---|---|---|---|---|---|
  | r16 | 0.37 | 0.31 | 0.20 | 0.09 | 0.52 | 0.11 |
  | r32 | 0.38 | 0.31 | 0.17 | 0.06 | 0.50 | 0.11 |
  | r64 | 0.36 | 0.30 | 0.18 | 0.06 | 0.52 | 0.12 |
  | r128 | 0.37 | 0.30 | 0.18 | 0.06 | 0.46 | 0.17 |
  | r256 | 0.41 | 0.24 | 0.17 | 0.07 | 0.50 | 0.09 |

  About half of the noise energy sits at curvature below $0.01\lambda_{\max}$ at every rank, also with 64 Lanczos steps. One noise sample per rank.
- A second run started from a noise sample gives slopes 1.1–1.4 once that sample is left out and the others are recentred on their own mean. The saved `noise0` entries of these files predate that correction, which `ritz_projections` now applies.

## 9. Step response and energies through the factors

Sections 9.1–9.4 use Qwen2.5-0.5B, the upper learning rate of each rank, at step 2000. Symbols: $\theta = (A, B)$ is the stack of all factors, $g_b$ its gradient on minibatch $b$, $C = \operatorname{Cov}_b(g_b)$, $\sigma_f = \sqrt{\operatorname{tr} C}$, and $J = -\partial u/\partial g$ is the Jacobian of the optimizer step $u$ with respect to the gradient it is given.

### 9.1 Floor from the step response [derived, checked, data]

**Identity.** Near the mean iterate the gradient is $H\delta + \xi$ with $\operatorname{Cov}\xi = C$, and the step is $u = -J(H\delta + \xi)$. The stationary covariance $\Sigma$ of $\delta$ solves $JH\Sigma + \Sigma HJ = JCJ$. Multiplying by $J^{-1}$ and taking the trace gives $\operatorname{tr}(H\Sigma) = \tfrac12\operatorname{tr}(JC)$, so the floor of the directions that have reached stationarity is

$$F = \tfrac12\operatorname{tr}(H\Sigma) = \tfrac14\operatorname{tr}(JC). \tag{15}$$

For $J = \ell I$ this is $\tfrac14\ell\sigma^2$.

**Estimator.** With Nesterov momentum the fresh gradient enters the step with weight $\kappa = (1-\beta_1)(1+\beta_1)$, and the weights over all later steps sum to 1. Over minibatch redraws $b$ at one checkpoint,

$$\operatorname{tr}(JC) = -\frac{1}{\kappa}\operatorname{Cov}_b\bigl(\langle g_b, u_b\rangle\bigr), \qquad \langle g_b, u_b\rangle = \langle G_A, dA\rangle + \langle G_B, dB\rangle,$$

which `lora_playground/update_noise.py` records as `cross_cov` (32 redraws, `results/step_response/resp_r*.json`).

**Toy [checked].** `scripts/toy/step_response_floor.py` (256 modes, ensemble of 512): the true floor divided by $\tfrac14\operatorname{tr}(JC)$ from this estimator is 0.98–1.00 at $\ell\lambda_{\max} = 0.05$ for linear momentum, globally normalized, block-normalized and polar steps, and falls to 0.71–0.82 at $\ell\lambda_{\max} = 1.5$ for all four alike.

**Real model [data].** share is the fraction of one noise sample's energy at curvatures that the 500-step drain releases, from the deep Lanczos runs of §6.1.

| rank | $\operatorname{tr}(JC)$ | share | $\tfrac14\operatorname{tr}(JC)\cdot$share | drain floor $F$ | ratio | averaged-weights floor |
|---|---|---|---|---|---|---|
| r16 | 0.043 | 0.45 | 0.0049 | 0.0027 | 1.81 | 0.0022 |
| r32 | 0.050 | 0.40 | 0.0051 | 0.0028 | 1.77 | 0.0024 |
| r64 | 0.058 | 0.42 | 0.0061 | 0.0034 | 1.77 | 0.0028 |
| r128 | 0.065 | 0.48 | 0.0077 | 0.0037 | 2.08 | 0.0025 |
| r256 | 0.058 | 0.37 | 0.0054 | 0.0032 | 1.70 | 0.0024 |

- The prediction has the rank dependence of the measured $\varphi = F/S$ (1.75× against 1.87× from r16 to r256) and is 1.7–2.1 times too large.
- The averaged-weights floor is $L(w) - L(\bar w)$ with $\bar w$ an exponential average of the iterates (coefficient 0.995, 500 steps past the checkpoint). It lies below the drain floor, so the drain does not underestimate the floor.
- `scripts/analysis/ema_floor_cf_fit.py` fits, per rank, a multiplier on the effective learning rate used in the share and an overall constant to the averaged-weights floor at four averaging coefficients. The fitted multiplier is 0.05–0.13, the fit error 4% (11% at r256), and the drain floor is then reproduced within 12% without being fitted; the remaining constant is 0.73–0.92. The effective learning rate of §6.1 is therefore 8–20 times too large as a relaxation rate, and most of the factor 1.8 is the curvature cutoff inside share.
- $\operatorname{tr}(JC)/S_{\rm all}$, with $S_{\rm all}$ the step length summed over layers, follows $\sigma_f$ within 12% at the five ranks.

### 9.3 Mean-gradient and noise energy through the factors [data]

For a layer with weight gradient $G_s$ on step minibatch $s$, mean $\bar G$ and covariance $C_W$, the factor gradient is the linear image $\Pi_r G_s = (B_r^\top G_s,\ G_s A_r^\top)$. `scripts/analysis/projected_snr.py` computes $\|\Pi_r\bar G\|^2$ (bias-corrected) and $\operatorname{tr}(\Pi_r C_W\Pi_r^\top)$ for the step-2000 factors of every rank from the same 32 gradients at a common weight point.

| weight point | exponent of $\|\Pi_r\bar G\|^2$ | exponent of $\operatorname{tr}(\Pi_r C_W \Pi_r^\top)$ | difference |
|---|---|---|---|
| base model | 0.50 | 0.63 | $-0.13$ |
| r16, r64, r256 adapters | 0.56–0.58 | 0.62–0.63 | $-0.05$ to $-0.06$ |

At the adapter points $\bar G$ is the gradient at the iterate, which includes the pull back towards the mean path.

### 9.4 Selectivity of the trained factors [data]

**Definition.** For one layer let $P = BB^\top$, $\mathcal S = \bar G\bar G^\top$ and $\mathcal N = \mathbb E[\xi\xi^\top]$ with $\xi = G_s - \bar G$, all $d\times d$, and define the overlap $o(P, X) = d\operatorname{tr}(PX)/(\operatorname{tr}P\,\operatorname{tr}X)$. The input side uses $A^\top A$, $\bar G^\top\bar G$ and $\mathbb E[\xi^\top\xi]$. The selectivity is

$$s(r) = \frac{o(P_r, \mathcal S)}{o(P_r, \mathcal N)}, \qquad \frac{\|\Pi_r\bar G\|^2}{\operatorname{tr}(\Pi_r C_W\Pi_r^\top)} = \frac{\|\bar G\|^2}{\operatorname{tr}C_W}\,s(r).$$

Factors with independent Gaussian entries have $\mathbb E[P] \propto I$, so $o = 1$ for every $X$ and $s = 1$ at every rank. All rank dependence of the ratio is in $s(r)$.

**Trained against random factors** (`--random_twins`, `results/projected_snr/five_rank_rand.json`; random factors have the shapes and per-layer Frobenius norms of the trained ones).

| weight point | factors | ratio at r16, r32, r64, r128, r256 |
|---|---|---|
| base model | random | 1.13, 1.19, 1.18, 1.14, 1.11 |
| base model | trained | 1.76, 1.68, 1.47, 1.34, 1.21 |
| r64 adapter | random | 0.0256, 0.0258, 0.0264, 0.0265, 0.0261 |
| r64 adapter | trained | 0.0295, 0.0273, 0.0258, 0.0251, 0.0254 |

At the base model $s$ falls from 1.56 at r16 to 1.09 at r256.

**Profile along singular directions** (`--profile r256`, 64 gradients, `results/projected_snr/profile_r256.json`). $q_k$ is the mean-gradient energy divided by the noise energy along the $k$-th singular direction of the r256 factors, summed over layers, relative to the same quotient for a random direction.

| $k$ | output side ($B$), base model | input side ($A$), base model |
|---|---|---|
| 1 | 1.52 | 1.27 |
| 2 | 2.06 | 1.15 |
| 3–4 | 1.56 | 1.12 |
| 5–8 | 1.21 | 1.10 |
| 9–64 | 1.14–1.19 | 1.07–1.12 |
| 65–128 | 0.98 | 1.04 |
| 129–256 | 1.18 | 0.87 |

- On the output side the first four directions have $q_k$ of 1.5–2 and the rest 1.0–1.2. On the input side $q_k$ is 1.27 for the first direction and 1.0–1.15 after.
- At the r256 adapter's own weights $q_k$ is 0.9–1.3 for all $k$ except the first input direction (1.6).
- The share of a rank-$r$ adapter's output subspace inside the leading $r$ directions of the r256 adapter is 0.11, 0.18, 0.28, 0.44 for $r$ = 16, 32, 64, 128, and 0.55–0.62 inside all 256. On the input side the two numbers are 0.02–0.13 and 0.26. Adapters of different rank are not nested, and the running average of $q_k$ over the first $r$ directions (1.33 at r16) is below the selectivity of the rank-$r$ adapter itself (about 1.6).

**Each rank's own factors** (`--profile r<rank> --random_twins`, 64 gradients, `results/projected_snr/profile_own_r*.json`).

| rank | $s$ at the base model | $s$ at the rank's own step-2000 weights |
|---|---|---|
| r16 | 1.50 ± 0.03 | 1.07 ± 0.08 |
| r32 | 1.48 ± 0.03 | 1.01 ± 0.12 |
| r64 | 1.27 ± 0.03 | 0.99 ± 0.08 |
| r128 | 1.17 ± 0.02 | 0.97 ± 0.08 |
| r256 | 1.08 ± 0.02 | 0.98 ± 0.08 |

- At the base model $s$ falls with exponent about $-0.13$ in rank.
- The per-rank profiles $q_k$ do not show a common knee: on the output side $q_k$ is 1–2 for most $k$ at both weight points, and on the input side it falls below 1 (0.5–0.9) at the trained weights. The profile of the r256 factors alone suggested "a few aligned directions, then generic ones"; the other ranks do not support that reading.

## 10. Units of the factors and the choice of weight point

### 10.2 Units [data]

A unit is one normalised column of $B$ or row of $A$. `scripts/analysis/projected_snr.py --profile_units` gives, for every unit of every layer of each rank's step-2000 adapter, its noise energy and mean-gradient energy at the base model (64 step gradients), each divided by the value for a random direction of the same layer.

| rank | units per side | noise energy, quartiles (output) | median $q$ (output) | median $q$ (input) |
|---|---|---|---|---|
| r16 | 2,688 | 0.44 / 0.91 / 1.23 | 1.48 | 1.10 |
| r32 | 5,376 | 0.43 / 0.91 / 1.24 | 1.24 | 1.02 |
| r64 | 10,752 | 0.41 / 0.91 / 1.23 | 1.13 | 0.93 |
| r128 | 21,504 | 0.38 / 0.88 / 1.22 | 1.03 | 0.89 |
| r256 | 43,008 | 0.36 / 0.85 / 1.20 | 1.00 | 0.87 |

- The distribution of noise energy over units does not depend on rank.
- The median quotient is $0.98 + 8.1/r$ on the output side and $0.87 + 4.0/r$ on the input side (straight-line fits in $1/r$; notebook Figure 11c). It converges to a rank-free value with a correction proportional to $1/r$.

### 10.6 Where the gradients must be taken [data]

The quantity that sets $\bar S^*$ is the mean gradient on the averaged path during the part of training that $\bar S$ averages over (the last half). Measurements at the base model describe the start of training and do not predict the rank dependence of $\bar S^*$:

- Llama-3.2-1B (PoLoRA, $\eta = 10^{-2}$, 2000 steps; `results/llama_units/units_polora_r*.json`): the selectivity of the step-2000 factors with base-model gradients is 1.55, 1.72, 2.17, 1.77, 1.32 for r16…r256, neither small nor monotone, on the model whose $\bar S^*$ is rank-free. AdamW at $\eta = 2\times10^{-4}$ gives 2.86, 2.43, 2.07, 1.38, 1.09.
- Qwen2.5-0.5B: with gradients at the drained weights (500 steps at one tenth of the learning rate after step 2000; `results/projected_snr/drained_center_r*.json`) the ratio of mean-gradient to noise energy through the step-2000 factors is 0.0051, 0.0050, 0.0052 at r16, r64, r256, against 0.028, 0.023, 0.020 at the step-2000 weights, and the selectivity is 0.89, 0.91, 0.99 (relative error about 0.2).

The base-model results of §9.3, §9.4 and §10.2 are therefore statements about where training starts. The weight point for all later measurements is an average of the iterates: `train.py --weight_ema_betas ... --save_ema_adapter` saves the exponential average of $A$ and $B$ (coefficients 0.99 and 0.998, bias-corrected for the zero start), and `projected_snr.py --center_only` takes it as the weight point while projecting through the final factors. Two properties of this average: it lags the iterate along the path by about $1/(1-\beta)$ steps (Block and Zhang, arXiv 2508.00180, give a correction $\alpha_t(\theta_t - \theta_0)$ that removes the lag), and $\bar B\bar A$ differs from the average of $BA$ by the covariance of the factor fluctuations, which is second order in the jitter.

**At the averaged weights, Llama-3.2-1B** (`results/llama_units/ema_center_{polora,adamw}_r*.json`; 2000 steps, PoLoRA at $\eta = 10^{-2}$ and AdamW at $\eta = 2\times10^{-4}$, 64 gradient steps per measurement, final factors, average coefficient 0.99). Ratio $=$ mean-gradient energy over noise energy through the factors; $s$ is the ratio through the trained factors over the ratio through Gaussian factors of the same shapes and norms.

| rank | PoLoRA ratio, last iterate | PoLoRA ratio, averaged | PoLoRA $s$ | AdamW ratio, averaged | AdamW $s$ |
|---|---|---|---|---|---|
| r16 | 0.044 | 0.0076 | 1.05 | 0.0052 | 0.53 |
| r32 | 0.032 | 0.0064 | 1.05 | 0.0043 | 0.53 |
| r64 | 0.061 | 0.0065 | 0.82 | 0.0054 | 0.52 |
| r128 | 0.037 | 0.0091 | 1.06 | 0.0066 | 0.54 |
| r256 | 0.045 | 0.0126 | 0.99 | 0.0104 | 0.52 |

- The selectivity at the averaged weights does not depend on rank for either optimizer. The relative standard error of each PoLoRA mean-gradient energy is 0.2–0.4, and of each AdamW one 0.07–0.21.
- The ratio at the averaged weights is 4 to 9 times smaller than at the last iterate, as on Qwen2.5-0.5B.
- The runs share a learning rate, not a step size: $\bar S$ over the last half is 0.017, 0.021, 0.024, 0.027, 0.030 for PoLoRA at r16…r256. The rise of the averaged ratio with rank is therefore not a measurement at matched $\bar S$.
- With coefficient 0.998 the average lags by about 500 of the 2000 steps, and its loss is higher than with 0.99 at every rank; those values are not used.

Qwen2.5-0.5B at the averaged weights (coefficient 0.99; `results/projected_snr/ema_center_r*.json`), each rank at its best learning rate: ratio 0.0024, 0.0030, 0.0023, 0.0032, 0.0028 for r16…r256, $s$ within 0.3 of 1.

## 12. Direct tests

### 12.1 The merged step held constant [data]

PoLoRA on Llama-3.2-1B / OpenMathInstruct-2, 2000 steps, with one global multiplier per step that sets the median over layers of $\|B\,dA + dB\,A\|_F$ to a target $S$ (`--cw_step_schedule`, `{"stat": "median"}`; `results/frob_step/r{rank}_S{S}.log`). Five ranks, $S \in \{0.018, 0.0255, 0.036, 0.051, 0.072\}$, one seed. $S^*$ is the vertex of a quadratic fit of the final eval loss in $\log S$.

| rank | eval loss at the five $S$ | $S^*$ | loss at $S^*$ |
|---|---|---|---|
| r16 | 0.4616, 0.4583, 0.4569, 0.4576, 0.4605 | 0.0379 | 0.4569 |
| r32 | 0.4515, 0.4478, 0.4462, 0.4476, 0.4519 | 0.0358 | 0.4463 |
| r64 | 0.4424, 0.4381, 0.4367, 0.4380, 0.4433 | 0.0353 | 0.4366 |
| r128 | 0.4358, 0.4320, 0.4310, 0.4333, 0.4384 | 0.0334 | 0.4310 |
| r256 | 0.4293, 0.4253, 0.4240, 0.4268, 0.4333 | 0.0328 | 0.4240 |

- The lowest measured loss is at $S = 0.036$ at every rank; the fitted $S^*$ falls by 14% from r16 to r256 (exponent $-0.05$).
- Against the runs at a fixed learning rate $\eta = 10^{-2}$ with otherwise identical configuration (`results/llama_units/train_ema_polora_r*.log`), the loss at $S = 0.036$ minus the fixed-$\eta$ loss is $-0.0049, -0.0015, +0.0016, +0.0036, +0.0050$ at step 1000 and $-0.0044, -0.0020, +0.0010, +0.0036, +0.0050$ at step 2000 for r16…r256. The difference is made before step 1000 and does not change afterwards: from step 1000 to 2000 the two arms improve by the same amount (0.0269 and 0.0269 at r256).
- The multiplier that the constant-$S$ runs apply at step 100 is 1.91, 1.46, 1.09, 0.84, 0.70 for r16…r256. Under a fixed $\eta$ the early steps are larger at high rank (§12.2); holding $S$ constant removes that.

### 12.2 The step size along a fixed-$\eta$ run [data]

In the 9000-step runs at $\eta = 10^{-2}$ with per-layer logs (`sstar_collapse.load_perlayer()`), $S$ at step 500 over $S$ at step 9000 is 1.05, 1.13, 1.26, 1.43, 1.59 for r16…r256 (median over layers; the root-mean-square over layers gives 1.07, 1.13, 1.24, 1.39, 1.61, and each of the seven module types shows the same excess). The factor step's spectral norm `cw_rho` halves over the same interval at every rank, and the product $\rho\,(\sigma_{\max}(A) + \sigma_{\max}(B))$, which the magnitude rule holds at $\eta$, is constant. With $q = S / \bigl(\rho\,(\sigma_{\max}(A)+\sigma_{\max}(B))\bigr)$ (median over layers, in the units of the log):

| rank | $q$ at step 500 | $q$ at step 9000 | $\eta^*_r \times q(9000)$ |
|---|---|---|---|
| r16 | 177 | 168 | 2.99 |
| r32 | 224 | 198 | 2.75 |
| r64 | 271 | 216 | 2.72 |
| r128 | 321 | 224 | 2.73 |
| r256 | 362 | 228 | 2.85 |

$\eta^*_r$ is the fitted best learning rate of `docs/notes/lr_transfer_policy.md`. The decline of $S$ along a run is a decline of $q$ (the merged step spreads over fewer directions), and $\eta^*_r$ differs between ranks by the late value of $q$. Whether the merged step's spectral norm sits at its bound is not logged.

### 12.5 Selectivity by factor [data]

`results/llama_units/split_*.json`, averaged weights. Selectivity of the gradient with respect to $A$ (through $B$) and with respect to $B$ (through $A$), and the fraction of the noise energy in the second:

| rank | PoLoRA w.r.t. $A$ | PoLoRA w.r.t. $B$ | noise fraction | AdamW w.r.t. $A$ | AdamW w.r.t. $B$ | noise fraction |
|---|---|---|---|---|---|---|
| r16 | 2.32 | 0.77 | 0.72 | 0.94 | 0.43 | 0.81 |
| r32 | 1.85 | 0.54 | 0.54 | 1.57 | 0.34 | 0.76 |
| r64 | 1.10 | 0.54 | 0.38 | 1.06 | 0.33 | 0.71 |
| r128 | 1.16 | 0.55 | 0.26 | 1.33 | 0.32 | 0.69 |
| r256 | 1.05 | 0.66 | 0.21 | 1.20 | 0.27 | 0.68 |

For both optimizers the mean gradient with respect to $B$ is below the random-factor value, and the mean gradient with respect to $A$ is at or above it. AdamW's total of about 0.5 follows from the weight of the term with respect to $B$ in its noise energy. The relative standard error is 0.1–0.5 for the entries with respect to $A$ and 0.05–0.18 for those with respect to $B$.

### 12.6 Subsets of layers [data]

Llama-3.2-1B, 2000 steps, five learning rates per setting (`results/layer_subsets/`, `--lora_layers`). $L$ is the number of adapted weight matrices. The row for all 16 layers is from §12.1.

| layers | $\bar S^*$ r16 | $\bar S^*$ r64 | $\bar S^*\sqrt L$ |
|---|---|---|---|
| all 16 | 0.038 | 0.035 | 0.37–0.40 |
| top 8 | 0.048 | 0.051 | 0.36–0.38 |
| alternate 8 | 0.046 | 0.050 | 0.35–0.37 |
| bottom 8 | 0.043 | 0.046 | 0.32–0.34 |
| top 4 | 0.099 | 0.093 | 0.49–0.52 |

$\bar S^*$ at r16 and r64 agree within 8% in every subset. $\bar S^*\sqrt L$ is constant within about 15% between 16 and 8 layers and not between 8 and 4.
