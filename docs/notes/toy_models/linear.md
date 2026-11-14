# Linear teacher–student LoRA toys and theory checks

Scope: `results/toy/` top level and `results/toy/{cal,drain,mech,normstep_cf,p1,rank_landscape,step_response_floor,theory,valid}/`. Not covered here: `fan/`, `kdsplit/`, `valid_h2/`, `valid_h3/` (see `nonlinear.md`) and `rank_lr/` (being written).

**How the numbers were obtained.** Unless a readout file is named, $S^*$ and $\eta^*$ were recomputed this session from each JSON's `res[r][T]` ladders. The rule is `lora_playground.toy.analysis.ladder_optimum`: the vertex of a quadratic in $\log\bar S$ through the 3 grid points around the lowest final loss. Where the run stored its own `S_star`, that value is used. The rank exponent of $S^*$ is the least-squares slope of $\log S^*$ against $\log r$, using non-edge points only. It is quoted over $r \ge 16$ unless stated otherwise, to match the real-model convention (r16–r256). Every result is a single seed unless seeds are listed.

**Labels.** **[measured]** means read from a file named in the entry. **[inferred]** means my reading of measured numbers, not tested directly.

**Real-model targets** (from `docs/notes/sstar_rank_invariance.md` §1, `shared_step_size.md` §3.1, `results/toy/theory/derivation.md` §3 and §6):

| quantity | target |
|---|---|
| rank exponent of $S^*$ | $-0.051$ (Llama), $-0.085$ (Qwen) |
| $t^*(\eta^*)$ | 0.5–0.8; $t^*-\tfrac12 \approx 0.09$ (Qwen r16 / r256) |
| $p$, with $b \propto \bar S^p$ | 1.23 (Qwen r16), 1.35 (Qwen r256) |
| $\nu = \mathrm d\ln F/\mathrm d\ln S$ | 0.86 (Llama), 0.98 (Qwen); per rank 0.76–0.95 / 0.89–1.09 (`sstar_rank_invariance.md` §7) |
| quarter-batch shift of $S^*$ | 0.59 |
| $\mathrm d\ln S^*/\mathrm d\ln T$ | $-0.1$ (Qwen) to $-0.14$ (Llama) |

**Symbols.**
- $S$ is the merged first-order step $\|B\,\mathrm dA+\mathrm dB\,A\|_F$, $\bar S$ its run mean, and $S^*$ its loss-optimal value at horizon $T$.
- $t^* = -a/(2b)$ is the line-search minimum of the probe $f(t)=at+bt^2$ along the step.
- $\kappa_u = 2b/S^2$ is the curvature along the step. It is written $\kappa_u$ so it does not collide with the progress exponent $\kappa$ of the note.
- $F$ is the floor, $\nu$ its exponent in $S$, $\beta_{\rm p}$ the progress per e-fold of $S$, and $s_m=(1-\beta_1)/(1+\beta_1)$.
- "ratio" means $S^*_{256}/S^*_{16}$.

## Toy definitions

Four linear toys produced the results here. Each has a population loss in closed form. Three of them share the population $x\sim\mathcal N(0,\Sigma_x)$ with $\Sigma_x$ eigenvalues $\propto i^{-x_\alpha}$, teacher $D^*$ with singular values $\propto i^{-\alpha}$, label noise $\sigma_n$, and student $W_0+BA$ with $B_0=0$.

1. **`lora_playground/toy/linear.py`** (formerly `scripts/toy/mse_lora_toy.py`, deleted; same seed gives the same trajectory). The default `--beta1 0` means no momentum. Step maps:
   - `polar`: $\mathrm dB=-\eta\,\mathrm{polar}(G_B)$;
   - `polora`: polar with $\rho=\eta/(\sigma_{\max}A+\sigma_{\max}B)$;
   - `signsgd`;
   - `sgd`: plain SGD, no momentum;
   - `frob`.

   Options: `--train_A`; `--teacher_k` (k equal top singular values plus a tail); `--uninformative_top k` (teacher has no component on $\Sigma_x$'s top-k directions); `--noise_free`. The defaults are $d=1024$, batch 64, $\alpha=0.5$, $x_\alpha=1$, $\sigma_n=4$.
2. **`scripts/toy/shared_sstar_toy.py`**. Same population, with momentum 0.9 on every optimizer (`sgd`/`polar`/`polora`/`polora_w`/`adam`), label noise 0.1 and batch 32.
3. **`scripts/toy/mse_frozenA_signsgd.py`**. $A$ is frozen at $\mathcal N(0,1/d)$, signSGD without momentum steps $B$, and the loss is exactly quadratic.
4. **`scripts/toy/rank_landscape_toy.py`**. A different population:
   - one $d\times d$ weight with Kronecker curvature $H=\Sigma_x\otimes\Sigma_o$ (both $i^{-\alpha}$) and noise covariance $\sigma^2H$;
   - a rank-$m$ teacher ($m=8$), with a full-rank teacher of spectrum `wstar_alpha` in the `d1024_fullrank_*` files;
   - momentum 0.9 and a polar step on each factor, with the merged step then rescaled to $\|U\|_F=S$. The ladder variable is therefore $S$ itself.

Three per-mode models with no LoRA factors check theory: `scripts/toy/normalized_step_cf.py`, `scripts/toy/step_response_floor.py` and `results/toy/theory/{permode_cf,search_regime,factor_state_sim}.py`.

**Duplicate runs.** Several runs repeat an earlier one with diagnostics added at the same seed, and the recomputed $S^*$ agree to all printed digits **[measured]**:
- `y0` = `x0` = `q0`;
- `y1` = `x1` = `u1` ≈ `u6`;
- `y2` = `x2`;
- `y3` = `x3` = `u3`;
- `cal/q1` ≈ `cal/F0` at $T\le2000$;
- `mech/pq*` and `mech/drop*` = `cal/F1`, `cal/F4`, `cal/v0`.

Each is counted once below.

---

## 1. Polar and signSGD steps without momentum, trained or frozen $A$ (`linear.py`, top level)

**Model.** $d=1024$, batch 64, $\sigma_n=4$, $\alpha=0.5$, $x_\alpha=1$, $r\in\{4,16,64,256\}$, $T=3000$, $\beta_1=0$.
- Files: `p1_mse_polar_trainA`, `p2_mse_polar_frozenA`, `p3_mse_signsgd_trainA`, `q0/q1/q3_*_diag`, `u1/u3/u5/u6_*`, `w1–w8_*`, `y0–y3_*`, `v0/v1_*_clean`.
- `u*`, `w*`, `y*` have `uninformative_top=1`.

**Question.** Is $S^*$ rank-free with a normalized step on a linear landscape, and what is needed for that?

**Knobs varied.** Optimizer, train_A, seed, $T$, batch, the spike $\lambda_1/\bar\lambda$, and noise-free stepping.

**Outcome [measured]**, exponent over $r=16$–256 at $T=3000$:

| run | step | $A$ | exponent | ratio | file |
|---|---|---|---|---|---|
| p1 | polar | trained | +0.000 | 1.00 | `p1_mse_polar_trainA.json` |
| p2 | polar | frozen | +0.022 | 1.06 | `p2_mse_polar_frozenA.json` |
| p3 | signSGD | trained | −0.004 | 0.99 | `p3_mse_signsgd_trainA.json` |
| y0 | signSGD | frozen, uninf. top | −0.035 | 0.91 | `y0_signsgd_frozenA.json` |
| y1 | polar | trained, uninf. top | +0.005 | 1.01 | `y1_polar_trainA_uninf.json` |
| y2 | polar | frozen, uninf. top | +0.106 | 1.34 | `y2_polar_frozenA_uninf.json` |
| y3 | signSGD | trained, uninf. top | +0.017 | 1.05 | `y3_signsgd_trainA_uninf.json` |
| w1 / w2 | as y1, seeds 1 / 2 | | −0.043 / +0.014 | | `w1_*`, `w2_*` |
| w3 | as y1, $T=6000$ | | +0.018 at $T=6000$ | | `w3_polar_uninf_T6000.json` |
| w4 | as y1, batch 16 | | +0.058 | | `w4_polar_uninf_b16.json` |
| w5 | as y1, r1 and r512 | | $S^*$ 0.00127 / 0.0023 | | `w5_polar_uninf_r1r512.json` |
| u5 | as y1, spike 500 | | −0.027 | | `u5_polar_trainA_uninf1_spike500.json` |
| v1 | as y1, **noise-free** | | **+0.341** | **2.58** | `v1_polar_trainA_uninf1_clean.json` |
| v0 | as y0, noise-free | | +0.040 | 1.12 | `v0_signsgd_frozenA_clean.json` |
| w6 | as y3, noise-free | | +0.010 (r64 outlier 0.0066) | 1.03 | `w6_signsgd_trainA_uninf_clean.json` |
| w8 | as y2, noise-free | | ladders at the lower lr edge | | `w8_polar_frozenA_uninf_clean.json` |

- $\eta^*$ falls with rank in every run in the table: its exponent is −0.15 to −0.50.
- r4 sits below the r16–r256 plateau in every run.
- Momentum-free polar steps give $t^*(\eta^*)$ = 0.77 / 1.14 / 1.02 at r16 / 64 / 256 (`mech/readout_pq.txt`, the `pqv0` block, which is this toy with $\beta_1=0$ at $T=2000$).

**Supports / kills.**
- **[measured]** With gradient noise and $A$ trained, $S^*$ is flat over r16–r256 (|exponent| ≤ 0.04 across 3 seeds), so the toy reaches the real-model regime for this one statistic.
- **[measured]** Without noise, the polar/trained-$A$ toy has $S^*\propto r^{+0.34}$. Sharing in this toy therefore needs the noise floor, which fits the progress-versus-floor ansatz (1) of `sstar_rank_invariance.md`. It is not a property of the progress term alone.
- **[measured]** Freezing $A$ makes the exponent more positive: +0.02 to +0.11, against 0.00 to +0.005 with $A$ trained.

## 2. Long horizon and batch shift (`z_polar_long_*`)

**Model.** As y1 (polar, trained $A$, uninformative top, $\beta_1=0$), $T=20000$, batch 16 or 64, $r\in\{4,16,64,256\}$, one rank per file.

**Outcome [measured]**, from `z_polar_long_r{4,16,64,256}_b{16,64}.json`:
- **Rank exponent** over r16–256 at $T=20000$: +0.028 (b64), +0.038 (b16).
- **Batch shift** $S^*_{b16}/S^*_{b64}$ at $T=20000$: 0.59 / 0.54 / 0.59 / 0.55 at r4 / 16 / 64 / 256. At $T=3000$ it is only 0.37–0.44. The real quarter-batch shift is 0.59.
- **Horizon.** $\mathrm d\ln S^*/\mathrm d\ln T$ over $T=3000$–20000 at b64 is −0.095 (r16) and −0.117 (r256). The real value is −0.1 to −0.14.

**Supports.** **[inferred]** The batch and horizon dependences of $S^*$ match the real ones once the run is long ($T\gtrsim10^4$). They do not match at $T=3000$.

## 3. Width and rank near $d$ (`rs_*`, `rc_*`, `ba_norm_polar`)

**Model.** As y1, $d\in\{512,1024,2048\}$, $r$ up to $0.75d$.

**Outcome [measured]**, $S^*$ at $T=3000$:

| $d$ | $S^*$ by rank | file |
|---|---|---|
| 512 | 0.0046 (r16), 0.0046 (r64), 0.0046 (r128), 0.0042 (r256), 0.0039 (r384) | `rs_d512.json` |
| 1024 | 0.0026 (r16), 0.0028 (r64), 0.0028 (r256), 0.0024 (r512), 0.0023 (r768) | `rs_d1024.json` |
| 2048 | 0.00142 (r16), 0.00154 (r64), 0.00153 (r256), 0.00132 (r512), 0.00118 (r1024), 0.00104 (r1536) | `rc_d2048.json` |

- $S^*$ falls about as $d^{-0.8}$ at fixed rank.
- In `ba_norm_polar.json`, $\|BA\|_F$ at the grid optimum is 0.179 / 0.171 / 0.182 at r16 / 64 / 256, as flat as $S^*$ (0.0028 at each).

**Supports.** **[inferred]** $S^*$ is flat until $r \approx 0.25$–$0.4\,d$ and falls beyond it. I did not reproduce the commit's fitted $r_c/d$.

## 4. Calibration screen with the PoLoRA magnitude rule and momentum (`cal/`)

**Model.** `linear.py`:
- `polora` (momentum $\beta_1=0.9$), or `polar` with $\beta_1\in\{0,0.9\}$, or `sgd`;
- $r\in\{1,4,16,64,256\}$ (plus 512 in F0/F1), $T=2000$ (8000 in F0), $d=1024$, uninformative top 1.

**Question.** Which setting brings the toy to the real regime? This is the screen that chose "toy F": polora, $\beta_1=0.9$, batch 1024, $\sigma_n=4$, $\alpha=0.5$.

**Outcome [measured]**, ratio at $T=2000$ (recomputed):

| file | step | $\beta_1$ | batch | $\sigma_n$ | teacher | ratio |
|---|---|---|---|---|---|---|
| `v0_a0.5` | polar | 0 | 64 | 4 | $\alpha$ .5 | 1.02 |
| `v1_a1.0` / `v2_a1.5` | polar | 0 | 64 | 4 | $\alpha$ 1 / 1.5 | 0.78 / 0.47 |
| `v3_k4_t0.5` / `v4_k16_t0.3` | polar | 0 | 64 | 4 | k4 / k16 | 0.90 / 1.04 |
| `w0` / `w1` / `w2` | polar | 0.9 | 64 | 4 / 1 / 0.25 | $\alpha$ .5 | 1.39 / 1.25 / 0.38 |
| `w3` / `w4` | polar | 0.9 | 64 | 1 / 0.25 | $\alpha$ 1 | 0.33 / 0.79 |
| `w5` | polar | 0.9 | 64 | 1 | k4 | 0.82 |
| `p1` / `p2` / `p5` | polora | 0.9 | 64 | 1 / 2 / 4 | $\alpha$ .5 | 1.22 / 1.18 / 1.42 |
| `p3` / `p4` / `s4` | polora | 0.9 | 64 | 1 | k4 / $\alpha$ 1 / $\alpha$ .75 | 0.84 / 0.33 / 0.45 |
| `s1` / `s2` / `s3` | polora | 0.9 | 64 | 1 | k16 / k8 / k4 (tail .7) | 1.39 / 1.15 / 1.24 |
| `q1` / `q1q` | polora | 0.9 | 1024 / 256 | 4 | $\alpha$ .5 | 1.25 / 1.24 |
| `F0`–`F3` (5 seeds) | polora | 0.9 | 1024 | 4 | $\alpha$ .5 | 1.28–1.48 |
| `F4_sgd_nomom`, `q1s2_sgd` | sgd | 0 | 1024 | 4 | $\alpha$ .5 | 0.74 / 0.74 (exponent −0.106) |

- **Toy F seeds** (`cal/summary_ba_vs_s.json`): the ratio at $T=2000$ is 1.48 / 1.34 / 1.28 / 1.34 for seeds 1–4, and 1.30 for seed 0.
- **Toy F horizon**, seed 0 (`cal/F0_s0_T8000.json`): the ratio is 1.32 (T1000), 1.30 (T2000), 1.03 (T4000), 0.92 (T8000).
- **$c=\|BA\|^*/S^*$**: its ratio r256/r16 is 0.97–1.02 at every $T\le2000$ and seed, and 1.15 / 1.25 at T4000 / T8000. Its value is 180–190 at $T=2000$; the real value is 111–134 for PoLoRA.
- **Quarter batch** (`F2` against `q1`, seed 0, $T=2000$): $S^*$ shifts by 0.71 at r16 and 0.72 at r256, against the real 0.59.

**Supports / kills.**
- **[measured]** A steep teacher ($\alpha \ge 0.75$) puts r256's optimum below r16's (ratio 0.33–0.47) for every step map tried.
- **[measured]** Momentum raises the ratio (v0 1.02 → w0 1.39).
- **[measured]** Unnormalized SGD gives ratio 0.74, the most negative exponent in the screen.

## 5. Regime gate against the Qwen targets (`valid/`)

**Model.** Toy F (polora, $\beta_1=0.9$, batch 1024, $\alpha=0.5$, $x_\alpha=1$, $d=1024$, r16 and r256, $T=2000$, seed 1), with $\sigma_n$ varied from 4 down to 0.0625. Variants: teacher k8; $x_\alpha=0.5$; $\alpha=1$; uninformative top 64; $T=8000$; and SGD with momentum.

**Question.** Does any setting satisfy R1 and R2 together?
- R1: $0.5<t^*(\eta^*)\le0.75$ at both ranks, with $t^*$ monotone over $[\eta^*/4,8\eta^*]$.
- R2: $1\le p\le1.6$ at both ranks.

The gate is defined in `scripts/toy/valid_gate.py`.

**Outcome [measured]**, from `valid/readout_gate.txt`:

| run | $\sigma_n$ | ratio | $t^*(\eta^*)$ r16 / r256 | $p$ r16 / r256 | learned frac. r16 / r256 | R1 | R2 |
|---|---|---|---|---|---|---|---|
| s1_F | 4 | 1.47 | 8.48 / 9.22 | 1.89 / 1.85 | 0.19 / 0.25 | fail | fail |
| s1_F_T8k (T8000) | 4 | 0.59 | 1.59 / 6.91 | 2.58 / 1.74 | 0.32 / 0.44 | fail | fail |
| s2_n1 | 1 | 0.39 | 0.73 / 4.37 | 2.83 / 1.72 | 0.46 / 0.57 | fail | fail |
| s2_n0.5 | 0.5 | 0.69 | 0.66 / 1.55 | 2.78 / 1.62 | 0.53 / 0.67 | fail | fail |
| s2_n0.25 | 0.25 | 2.77 | 0.63 / 0.66 | 2.91 / 2.73 | 0.56 / 0.78 | PASS | fail |
| s3, s11 (seeds 1, 2, 3) | 0.125 | 2.99 / 2.79 / 2.92 | 0.58–0.60 | 2.93–2.97 / 2.74 | 0.57 / 0.86 | PASS | fail |
| s8 (T8000) | 0.125 | 3.65 | 0.56 / 0.55 | 2.75 / 2.70 | 0.59 / 0.90 | PASS | fail |
| s6 U64 | 0.0625 | 2.86 | 0.67 / 0.58 | 3.05 / 2.75 | 0.46 / 0.81 | PASS | fail |
| s4 k8 / s5 $x_\alpha$ .5 / s7 $\alpha$ 1 | 0.125 | 2.91 / 2.89 / 2.31 | 0.92 / 1.43 / 0.87 at r16 | 2.1–3.5 | 0.91–0.97 | fail | fail |
| s9b SGD with momentum | 0.125 | 3.63 | 0.52 / 0.53 | 12.0 / nan | | PASS | fail |

**Supports / kills.**
- **[measured]** R2 fails in all 13 runs: $p$ ranges over 1.62–12, and no run comes near the real 1.23–1.35.
- **[measured]** R1 passes only at very low noise, $\sigma_n\le0.25$ at batch 1024. There r16 has learned only 0.56–0.59 of the reducible loss against r256's 0.78–0.90, and the ratio is 2.3–3.7.
- **[inferred]** In this toy, $t^*\approx\tfrac12$ and $S^*$ sharing are mutually exclusive. Sharing needs strong noise, which makes $t^*$ about 8–9; $t^*\approx\tfrac12$ needs weak noise, where r16 sits at its rank-$r$ ceiling.

## 6. Theory checks of P1 and the mean-flow predictor (`valid/readout_p1.txt`, `valid/readout_mpl.txt`)

**Question 1.** Does $t^*-\tfrac12 = D/(2b) = \nu\tau_C/(2\omega_{\rm eff}s_mT)$ (P1 in `results/toy/theory/predictions.md`) hold at $\eta^*$?

**Outcome [measured].**
- The exact identity $D/(2b)$ reproduces the measured $t^*-\tfrac12$ to every printed digit in all 6 rows.
- The closed form $\nu\tau_C/(2\omega_{\rm eff}s_mT)$ misses by 2–10×:

| run, rank | measured $t^*-\tfrac12$ | closed form | $\nu$ | $\tau_C$ |
|---|---|---|---|---|
| low noise, r16 | 0.087 | 0.87 | 1.29 | 12 steps |
| low noise, r256 | 0.087 | 0.22 | 1.03 | 28 steps |
| F, r16 | 4.5 | 10.2 | 0.82 | 980 steps |
| F, r256 | 12.0 | 38.9 | 1.58 | 5293 steps |

- In toy F, $\tau_C$ is comparable to $T$, so the floor is not stationary. P1 itself predicts this.

**Question 2.** Does a mean-flow predictor built from spectra only (`--meanflow`, no loss data) predict the ladder?

**Outcome [measured].**
- $S^*$ is predicted to 0.84–1.09 of the measured value at every rank in the three polora settings:

| setting | predicted / measured ratio | measured ratio |
|---|---|---|
| s1_F | 1.28 | 1.47 |
| s2_n0.5 | 0.62 | 0.69 |
| s3_n0.125 | 3.53 | 2.99 |

- $L_{\min}$ is predicted to within 0.01. $\eta^*$ is under-predicted by up to 30% at r16 (low noise).

**Supports.** **[measured]** The linear toy's ladder is a deterministic function of the spectra, batch, noise and rank, to about 15% in $S^*$. A reader can therefore predict a new linear setting by running `--meanflow` instead of the full ladder.

## 7. Mechanism readouts: state-frozen test, per-step vertex, drop test (`mech/`)

**Model.** Three runs at $T=2000$, $r\in\{1,\dots,256\}$, all with `--pq_probe`, which gives exact factor-path $P$ and $Q$ on the population loss:
- F (polora, $\beta_1=0.9$, batch 1024, seed 1);
- v0 (polar, $\beta_1=0$, batch 64);
- sgd (no momentum, batch 1024).

**Outcome [measured].**
- **State-frozen test** (`mech/readout_frozen.txt`). In v0 the per-time-bin vertex $S^*_{\rm bin}/S^*$ is 0.86–1.15 in every tenth of the run at r64 and r256, and $P\propto S^{1.00}$, $Q\propto S^{2.00}$. In F it is 0.4–97 and erratic, with $P\propto S^{0.53\text{–}0.72}$.
- **Per-step vertex** $S_{\rm vert}=PS/(2Q)$ at the grid-best rate, as $S_{\rm vert}/S^*$ (`mech/readout_claimB.txt`, `mech/readout_pq.txt`):

  | run | $S_{\rm vert}/S^*$ at r16–256 | $t^*(\eta^*)$ r16 / r64 / r256 |
  |---|---|---|
  | v0 | 0.97–1.02 | 0.77 / 1.14 / 1.02 |
  | F | 7.8–9.8 | 8.3 / 9.2 / 11.0 |
  | sgd | 0.75–0.80 | 0.64 / 0.79 / 0.58 |

- **Exponent $p$ of $Q$ in $S$** over the 7 rates around $\eta^*$: 1.94–2.12 in F and v0 at r ≥ 4, and 1.77–1.79 in sgd (`mech/readout_pq.txt`).
- **Drop test against the noise probe** (`mech/readout_mpl_L0free.txt`). In F the floor curvature from the drop test, $\kappa_{\rm drop}$, is 3.2–3.8, while the stationary-noise estimate $\kappa_{\rm noise}$ is 0.07–0.13, 25–50× smaller. The MPL fit's $S^*_{\rm pred}/S^*$ is 1.4 / 0.97 / 0.79 at r16 / 64 / 256.

**Supports / kills.**
- **[measured]** Without momentum the toy is "state-frozen": $L(T)\approx L_0+T f_1(S)$, and $S^*$ is the vertex of the per-step loss change. This is why no-momentum toys give $t^*\approx 1$ at $\eta^*$.
- **[measured]** With $\beta_1=0.9$, $t^*-\tfrac12$ grows from about 0.5 to about 8–10. The ratio of about 16–20 is the $1/s_m=19$ of P1, as `derivation.md` §3 states.
- **[inferred]** The 25–50× gap between $\kappa_{\rm drop}$ and $\kappa_{\rm noise}$ means the stationary-floor model misprices the momentum toy. This matches the derivation's flag that the $s_m$ factor is its least secure link.

## 8. Factor-state channel for $p<2$ (`theory/fs_*`, `theory/search_regime.json`)

**Model.** `results/toy/theory/factor_state_sim.py` works in $H=\Omega\otimes\Sigma$ eigenbasis coordinates, with synthetic noise $\propto\Omega\otimes\Sigma$. It uses the polar step with momentum 0.9 at $d=1024$, with r16 or r256, $\Omega\propto k^{-1}$ ($k^0$, $k^{-2}$ in `om0`, `om2`), and freeze-A as an option.

**Question.** Can a fixed landscape give $p<2$?

**Outcome [measured]**, from the `.log` files:

| run | $\eta$ range | $\kappa_u$ | $\kappa_{\rm in}(A)$ | $\kappa_{\rm out}(P)$ | $\|A\|_F$ |
|---|---|---|---|---|---|
| fs_r16 | 3e-4 → 4e-3 | 24.6 → 12.9 | 1.40 → 0.63 | 16.0 | 4.02 → 2.94 |
| fs_r16_freezeA | same | 15.97 → 15.61 (flat) | | | |
| fs_r256 | 5e-5 → 1.6e-3 | 7.75 → 3.56 | 1.005 → 0.61 | 2.81–2.91 | |
| fs_r16_om2 | 3e-4 → 4e-3 | 82 → 55 | | | |
| fs_r16_om0 | 1e-4 → 8e-3 | 1.27 → 1.83 → 1.34 → 4.37 (non-monotone) | | | |

- `search_regime.json` holds 152 random fixed quadratics with per-mode steps and an interior optimum. The minimum $p$ among the 137 with $t^*<0.8$ is 2.001, and the minimum over all 152 is 2.000.

**Supports / kills.**
- **[measured]** With a per-mode step on a fixed quadratic, $p \ge 2$.
- **[measured]** A LoRA step on the same quadratic gets $p<2$ only through erosion of $A$'s stiff-direction rows, and freezing $A$ removes it ($\kappa_u$ flat).
- The values of $p$ (1.63 at r16, 1.84–1.88 at r256) come from `derivation.md` §4a, not recomputed here.
- **[inferred]** Since freezing $A$ removes the effect, a freeze-A ladder on the real model would separate this channel from landscape channels (P3).

## 9. Normalized-step central-flow formulas (`normstep_cf/`)

**Model.** `scripts/toy/normalized_step_cf.py`: 300 independent modes ($\lambda\in[10^{-4},1]$), an ensemble of 128–256, and a fixed-Frobenius-length step on the EMA momentum. Noise is isotropic, or Fisher-like with $c_i\propto\lambda_i$.

**Outcome [measured]**, from the JSON summaries and logs:

| file | $\beta_1$ | $T$ | tr C | $S^*$ | $\nu$ | $\beta_{\rm p}/(\nu F^*)$ | $S^*_{\rm pred}$ |
|---|---|---|---|---|---|---|---|
| `b09_iso` | 0.9 | 2000 | 1 | 0.0858 | 1.12 | 0.93 | |
| `b09_fisher` | 0.9 | 2000 | 1 | 0.0821 | 1.00 | 0.88 | 0.0835 |
| `b09_iso_T8000` | 0.9 | 8000 | 1 | 0.0617 | 1.08 | 1.30 | 0.0678 |
| `b09_iso_trC4` | 0.9 | 2000 | 4 | 0.0529 | 1.17 | 1.06 | 0.0473 |
| `b0_iso` | 0 | 2000 | 1 | 0.374 | 1.12 | 1.27 | 0.3735 |

- The floor obeys $F=\ell\operatorname{tr}C/4$ to 0–5% below $S\approx1$ in every file, where $\ell=S/\mathbb E\|m\|$ (log rows `F` against `F_ell`).
- Read off the table: $S^*_{\beta_1=0.9}/S^*_{\beta_1=0} = 0.0858/0.374 = 0.229 = \sqrt{s_m}$ to three digits. $S^*\propto T^{-0.24}$ between T2000 and T8000. A 4× larger tr C gives $S^*\times0.62$.

**Supports / kills.**
- **[measured]** The optimality condition $\beta_{\rm p}=\nu F^*$ holds to 0.88–1.30.
- **[measured]** In a per-mode model with a log-uniform spectrum, $\nu\approx1$, as on the real model (0.86–0.98).
- **[measured]** Momentum rescales $S^*$ by $\sqrt{s_m}$.

## 10. Step-response floor estimator (`step_response_floor/`)

**Model.** `scripts/toy/step_response_floor.py`: a 256-mode quadratic, Nesterov momentum 0.9, and four step maps:
- `sgdm`;
- one global normalization;
- 16 normalized blocks;
- polar on an $8\times32$ matrix.

The estimator is $\operatorname{tr}(JC)/4$ from fresh-batch redraws at a frozen state.

**Outcome [measured]**, $F_{\rm true}/(\operatorname{tr}JC/4)$ (`nonpolar.log`, `polar.log`, `rowconc.log`):

| setting | ratio |
|---|---|
| $\ell\lambda_{\max}=0.05$, iso and Fisher noise, all four maps | 0.979–1.000 |
| $\ell\lambda_{\max}=0.5$ | 0.85–0.93 |
| $\ell\lambda_{\max}=1.5$ | 0.70–0.82 |
| 50% of tr C in flat modes | 0.43 raw; 0.86 after dividing by the curved share |
| 11% of tr C in negative-curvature modes | 0.08–0.28 |
| 90% of tr C on one row (`rowconc`), block and polar | 0.89–0.98 |

In the `rowconc` case the naive $\ell\operatorname{tr}C/4$ over-predicts by 1.6× (0.0126 against $F_{\rm true}=0.0077$), while the estimator does not.

**Supports.** **[measured]**
- $F=\tfrac14\operatorname{tr}(JC)$, the step-response form of (3), $F=(S/4)N$, holds for normalized and polar steps when the step is small. It holds to ≤ 2% at $\ell\lambda_{\max}=0.05$.
- It under-predicts by up to 30% near the stability edge.
- It fails where there are unequilibrated or negative-curvature directions.

## 11. Rank landscape with the merged step held at $S$ (`rank_landscape/`)

**Model.** `rank_landscape_toy.py`. $H=\Sigma_x\otimes\Sigma_o$ with $i^{-\alpha}$ spectra, noise $\sigma^2H$ with $\sigma=0.3$, momentum 0.9, a rank-$m=8$ teacher (full-rank in `d1024_fullrank_*`), $T=2000$ (some 8000), and an ensemble of 4–8.
- "Noisy" means initial SNR $R_0=0.05$; the base runs use $R_0=1.5$.
- Logged quantities: the full-space ratio $R=\|\bar G\|^2/\operatorname{tr}C$ (the toy's $\mathrm{SNR}_W$); the through-factor ratio $q$; the same through random factors, $q_{\rm rand}$; and the selectivity $s=q/q_{\rm rand}$, the toy's analogue of $\mathrm{SNR}_f/\mathrm{SNR}_W\cdot$ selectivity.

**Outcome [measured]**, $S^*$ exponent over $r\ge8$ (recomputed from `S_star`):

| file | exponent |
|---|---|
| `d128` | +0.036 |
| `d128_fine` | +0.050 |
| `d128_noisy` | −0.054 |
| `d128_noisy_T8000` | +0.048 |
| `d128_noisy_alpha0.5` | +0.049 |
| `d128_noisy_alpha1.5` | −0.008 |
| `d128_noisy_budget` | +0.003 |
| `d512` / `d512_fine` | +0.10 / +0.14 |
| `d1024_fullrank` (w0.5, R0.3) | +0.01 / +0.03 (T2000), +0.15 (T8000) |
| `d1024_fullrank` (w0.2, R0.3) | +0.16 (T2000), +0.21 (T8000) |

- r4 is always below the plateau.
- $q_{\rm rand}=R$ to every digit in every file, so random factors pass $\mathrm{SNR}_W$ unchanged. This is (F1) of the note, holding by construction.
- The selectivity $s$ at the grid point nearest $S^*$, end of run, falls with rank everywhere:

  | file | $s$ by rank |
  |---|---|
  | `d128_noisy` | 3.16 / 2.25 / 1.75 / 1.42 / 1.13 / 1.07 at r4–128 |
  | `d512` | 3.87 → 1.22 over r4–128 |
  | `d1024_fullrank_T2000` | 4.33 / 2.02 / 1.13 at r8 / 32 / 128 |

**Supports / contradicts.**
- **[measured]** With a low-rank teacher and noise, $S^*$ is rank-free over r8–r128 within ±0.05.
- **[measured]** The selectivity $s$ falls roughly as $r^{-0.3}$ (`d128_noisy`, r8→r64), and $R$ is nearly flat there (0.048 → 0.038).
- **[inferred]** Note eq. (5) with $\kappa+\nu\approx3$ would turn that fall of $s$ into an $S^*$ exponent near −0.1. The measured −0.05 to +0.05 is smaller (see Open, item 4).
- **[measured]** A full-rank teacher with a flat spectrum (`wstar_alpha` 0.2) or a longer run moves the exponent positive, to +0.15–0.21.

## 12. Frozen-A signSGD with an exact quadratic and a parameter-free theory (`m1`–`m4`)

**Model.** `mse_frozenA_signsgd.py`: $d=1024$, batch 64 (1024 in m4), $\alpha=0.5$, $x_\alpha=1$, $\sigma_n\in\{1,4,16\}$, $r=4$–256, $T=3000$.

**Outcome [measured].**
- **$S^*$ exponent**, recomputed over all ranks: m1 ($\sigma_n=1$) +0.33, m2 ($\sigma_n=4$) +0.16, m3 ($\sigma_n=16$) +0.27, m4 ($\sigma_n=16$, batch 1024) +0.16.
- Over r16–256 the exponent is about −0.04 (m2) and about 0 (m3); the r4 point carries the positive slope.
- **m4 against m2.** Their $S^*$ agree to ≤ 3% at every rank: 0.0015 / 0.00328 / 0.00366 / 0.00296 against 0.0015 / 0.00338 / 0.00367 / 0.00303. Both have $\sigma_n/\sqrt{\text{batch}}=0.5$.
- **Theory against measurement**, from `scripts/toy/mse_signsgd_theory.py` (`m2_theory_corr.log`, `m3_theory_corr.log`):

  | run | $\eta^*$ (r4–64) | $S^*$ at r256 | $L_{\min}$ | exponent of $\eta^*$, pred / meas | exponent of $S^*$, pred / meas |
  |---|---|---|---|---|---|
  | m2 | within 4% | within 7% | within 0.001 | −0.365 / −0.358 | +0.134 / +0.158 |
  | m3 | | | | −0.29 / −0.24 | +0.21 / +0.27 |

  The theory is a linearized sign step plus correlated jitter, with nothing fitted. In m4 (`m4_theory.log`) it over-predicts $S^*$ at r64 by 35%.

**Supports.**
- **[measured]** When label noise dominates, the toy depends on noise and batch only through $\sigma_n/\sqrt{\text{batch}}$.
- **[measured]** For frozen-A signSGD the whole ladder is predictable from $(A,\Sigma_x,D^*,\sigma_n,\text{batch},T)$.

## 13. Linear toy with momentum on every step map (`shared_sstar_toy.py`: `wide_*`, `ladder_*`, `scan4_*`, `rd_*`)

**Model.** Momentum 0.9, label noise 0.1, batch 32 unless stated, $T=3000$ (1000 for `rd_*`).

**Outcome [measured]**, recomputed at $T=3000$:

| family | setting | exponent | detail | file |
|---|---|---|---|---|
| wide | Adam, $d=4096$, r4/16/64 | −0.05 (r4–64) | $S^*$ 0.0033 / 0.0042 / 0.0029: rises r4→16, falls 0.68× r16→64 | `wide_adam_d4096_a0.5.json` |
| wide | seed 1 | −0.02 (r4–64) | r16→64 falls 0.60× | `wide_adam_d4096_a0.5_s1fine.json` |
| wide | batch 8 | +0.05 (r4–64) | r16→64 falls 0.88× | `wide_adam_d4096_a0.5_b8.json` |
| wide | polora_w (low-lr grid) | −0.12 (r4–64) | r16→64 falls 0.38× | `wide_poloraw_d4096_a0.5_lowlr.json` |
| ladder | flat teacher $\alpha=0$, Adam / SGD | +0.71 / +0.40 | | `ladder_d1024_{adam,sgd}_a0.0.json` |
| ladder | $\alpha=1$, Adam / polar / SGD | +0.045 / +0.25 / +0.35 (r4–64) | | `ladder_d1024_*_a1.0.json` |
| scan4 | Adam, no label noise | +0.38 to +0.50 (r16–64) | $\eta^*$ exponent −0.05 to +0.07 | `scan4_adam_*_n0.0.json` |
| scan4 | noise 0.1, $x_\alpha=0$ | +0.31 / +0.42 | | `scan4_adam_a{0.5,0.25}_x0.0_n0.1.json` |
| scan4 | noise 0.1, $x_\alpha=1$ | +0.15 ($\alpha$ .5), −0.32 ($\alpha$ .25, r16 outlier) | | `scan4_adam_a*_x1.0_n0.1.json` |
| rd | polora_w, $d=1024$, batch 32 | ratio 0.51 / 0.57 / 0.55 (3 seeds, T1000) | | `rd_polora_d1024_*b32*.json` |
| rd | batch 256 / 1024 | ratio 2.74 / 1.94–2.13 (3 seeds), $\eta^*$ ratio 0.83–1.10 | | `rd_polora_d1024_b*.json` |
| rd | gradient noise/signal of $G_B$ at $\eta^*$ | 7.6 / 9.3 (batch 32, r16 / r256), 3.5 / 4.1 (batch 1024) | | `rd_gnoise_d1024_b{32,1024}.json` |

The probe readout of `probe_wide_adam.jsonl` at $T=3000$ (run this session with `scripts/toy/probe_readout.py`, grid $S^*$ from the table) gives:
- $N/\text{signal}=0.48$–0.49 at every rank and rate; the real AdamW value is 0.48;
- the one-sided ansatz $S^*_{\rm pred}/S^*_{\rm grid}$ = 0.49 / 0.57 / 0.73 at r4 / 16 / 64.

**Supports.**
- **[measured]** Without label noise, $S^*\propto r^{\approx0.5}$ while $\eta^*$ is rank-free. This is the same structure as the noise-free polar run of §1.
- **[measured]** Batch size alone flips the r256/r16 ratio from about 0.5 to about 2 in the polora_w toy, at fixed everything else.

## 14. Rank-r ceiling with frozen $A$ (`sstar_toy_m256_r{16,128}`)

**Model.** `scripts/toy/sstar_toy.py`: frozen $A$, polar on $B$, $d=256$, full-rank teacher $m=256$ ($\alpha_w=0.5$), $\Sigma_x$ exponent 1, noise 1.

**Outcome [measured]**, from `scripts/toy/sstar_toy_readout.py` run this session: the ratio $S^*_{128}/S^*_{16}$ is 3.00 / 3.27 / 3.59 / 3.99 / 4.65 at $T$ = 250 / 500 / 1000 / 2000 / 4000. r16's $L^*$ = 5.463–5.518 sits on its rank-16 optimum (5.457).

**Supports.** **[measured]** When the low rank is at its approximation ceiling, $S^*$ grows strongly with rank and the effect grows with $T$. This is the gate failure that `shared_step_size.md` §4.1 describes at $d\le1024$.

## 15. Nonlinear runs kept at the top level (brief; same population code, CE or tanh heads)

These are documented in `shared_step_size.md` §4.2. The recomputed numbers below are given so the table at the end covers them.

**CE toy** (`shared_sstar_cenorm2.py`, $d=K=1024$, batch 64, $T=3000$). $S^*$ exponent [measured]:

| step map | exponent | file |
|---|---|---|
| Adam + RMSNorm / no norm | −0.04 / −0.06 (r4–64) | `abl_A0`, `abl_A1` |
| Adam, isotropic $\Sigma_x$ | −0.55, a failed calibration | `abl_A3` |
| Adam, flat teacher | +0.14 | `abl_A4` |
| SGD with momentum | −0.24 (r16–256) | `c2s*`, `c6*` |
| SGD without momentum | −0.19 (r4–64) | `c5_sgd_nomom` |
| signSGD with / without momentum | −0.07 / −0.01 (r16–256) | `c4*`, `c5*`, `c8*`, `c9*` |
| signSGD, batch 1024 | −0.04 | `c11` |
| frozen-A signSGD | +0.01 (r16–256) | `c13` |

**Deep linear, two layers** (`deep_adam_d4096_a0.5.json`): −0.03 (r4–64). The tanh version is −0.20.

**Two-layer tanh** (`nl1_*`, `nl_wide_*`): +0.19 to +0.45. Low ranks are far from their optimum there; L at r4 is 2–4× that at r64.

**CE tanh with drain test** (`drain/V7_*`, polora, $\beta_1=0.9$, batch 1024, $\alpha=1.5$): ratio 1.29 / 1.22 ($x_\alpha=1$, seeds 1 / 2) and 2.24 / 2.03 ($x_\alpha=2$). The drained floor $L-L_{\rm drained}$ at the optimum is 0.015–0.028 at both ranks.

**Low-rank-teacher H3 variants** (`p1/`, `h3_noise_toy.py`, linear MSE, polora, $\beta_1=0.9$, batch 1024, $T=4000$, uninformative top 16 or 64, $x_\alpha=1.5$ or 1):
- ratio 1.4–2.2 in every ladder with an interior optimum; exponent +0.13 to +0.28 at $T=4000$;
- `U16x15`, `U64x1`, `U64x15` ($\sigma_n=4$) have their optimum at the lowest lr and cannot be read.

---

## Knob → behaviour

Rank exponents are of $S^*$ over r16–r256 unless stated. "Real regime" compares with the targets at the top.

| knob | effect on $S^*$ | effect on the rank exponent of $S^*$ | effect on the floor $F$ and on $t^*$ | reproduces the real regime? | source |
|---|---|---|---|---|---|
| **Gradient noise**: label noise / $\sqrt{\text{batch}}$; with label noise dominating, only this ratio matters | $S^*$ rises as noise falls (F: 0.0015 → n0.125: 0.0059 at r16) | high noise (≥0.125): exponent ≈ 0 to +0.14 (ratio 1.0–1.5); no noise: +0.34 to +0.5; very low (≤0.008 at batch 1024): ratio 2.3–3.7; intermediate (0.016–0.03): ratio 0.39–0.69 | high noise: $t^*(\eta^*)$ 8–9 with $\beta_1=0.9$, about 1 without; low noise: $t^*$ 0.55–0.60 | sharing needs high noise; $t^*\approx0.5$–0.6 needs low noise; never both | §1, §4, §5, §12, §13 |
| **Batch at fixed label noise** | 4× smaller batch: $S^*\times$0.71–0.72 (T2000), 0.54–0.59 (T20000) | can flip the ratio 0.5 ↔ 2 (polora_w, batch 32 ↔ 1024) | | the batch shift matches the real 0.59 only at $T\gtrsim10^4$ | §2, §4, §13 |
| **$\Sigma_x$ anisotropy $x_\alpha$** | | $x_\alpha=0$: positive (+0.3 to +0.4, Adam linear); CE has no usable optimum; $x_\alpha=1$: near 0 with noise; $x_\alpha$ 1.5–2: ratio 1.4–2.2 | | $x_\alpha=1$ is needed | §13, §15 |
| **Teacher spectrum $\alpha$** | | $\alpha=0$ (flat): +0.4 to +0.7; $\alpha=0.5$: ≈0; $\alpha \ge 0.75$: ratio 0.33–0.47 | | only $\alpha\approx0.5$ (or k8–k16 plus a tail) gives sharing | §4, §13 |
| **Teacher rank `teacher_k`** (equal top plus tail) | | k4: ratio 0.82–0.90; k8/k16: 1.04–1.39 | k8 raises $t^*(\eta^*)$ at r16 to 0.92 | | §4, §5 |
| **Uninformative top direction / spike** | barely changes $S^*$ | no change (y1 +0.005 against p1 0.000; spike 500: −0.03) | | neutral | §1 |
| **Step map** | | polar / signSGD / polora (normalized): ≈0 to +0.14; SGD (unnormalized): −0.11 (linear) to −0.24 (CE); Adam: r4–64 fits near 0, but r16→64 falls 0.6–0.9× | SGD: $t^*\approx0.5$–0.8 (pinned at the stability edge); $p$ 1.8 linear SGD, 12 SGD with momentum | the normalized maps match the sign and size best | §1, §4, §7, §13, §15 |
| **train_A** | small | frozen $A$: +0.02 to +0.11 more positive | frozen $A$: $\kappa_u$ flat, $p=2.00$; trained $A$: $p<2$ from $A$-row erosion | trained $A$ is needed for any $p<2$, but $p$ never reaches 1.2–1.4 | §1, §8 |
| **Momentum $\beta_1$** | $S^*\times\sqrt{s_m}$ (0.229 at 0.9, per-mode model) | raises the ratio (1.02 → 1.39, polar, batch 64) | $t^*-\tfrac12$ grows by about $1/s_m=19$; the floor is no longer stationary at $T=2000$ ($\tau_C\sim T$) | the real momentum run has $t^*-\tfrac12\approx0.09$, which this toy reaches only at low noise | §4, §7, §9 |
| **Horizon $T$** | $S^*\propto T^{-0.1}$ (polar, no momentum, T3k–20k); $T^{-0.24}$ (per-mode) | toy F: +0.09–0.12 (T2000) → −0.005 (T8000, seed 0), or −0.19 (seed 1); low noise: ratio 2.8 → 3.65 (T2000 → 8000); rank landscape: more positive at T8000 | | the $T$ exponent matches the real −0.1 to −0.14 | §2, §4, §5, §9, §11 |
| **Rank near width** | $S^*$ falls beyond $r\approx0.25$–$0.4\,d$; $S^*\propto d^{-0.8}$ | | | keep $r\ll d$ | §3 |
| **Rank-$r$ ceiling** (low rank cannot fit the teacher at the available noise) | | strongly positive (ratio 3–4.7, growing with $T$) | | gate failure | §5, §14 |
| **Merged step held at $S$** (rank landscape) | | low-rank teacher: −0.05 to +0.05; full-rank flat teacher: +0.15 to +0.21 | selectivity $s$ falls ≈ $r^{-0.3}$ | sharing matches; the $\omega$-to-$S^*$ link is weaker than eq. (5) predicts | §11 |

**Floor laws checked [measured].**
- $F=\ell\operatorname{tr}C/4$ and $F=\tfrac14\operatorname{tr}(JC)$ hold to ≤ 5% for small $\ell\lambda_{\max}$ with every step map tried (§9, §10).
- Per-mode $\nu=1.0$–1.17 (§9), and toy F's $\nu$ = 0.82–1.58 (§6), against the real 0.86 (Llama) and 0.98 (Qwen).

## Open or contradictory

1. **No linear setting meets all three targets at once**: $t^*\approx0.5$–0.6, $p\approx1.2$–1.4, and an $S^*$ exponent near −0.05. R2 fails in all 13 gate runs ($p\ge1.62$). R1 passes only where the ratio is 2.3–3.7 (§5). [measured]
2. **In toy F, $\kappa_{\rm drop}$ and $\kappa_{\rm noise}$ disagree by 25–50×** (§7). The closed form of P1 misses by 2–10× (§6). The $s_m$ factor of the stationary closure is not confirmed in a momentum toy. [measured]
3. **Selectivity and $S^*$** (§11). The selectivity $s$ falls ≈ $r^{-0.3}$ while $S^*$ stays within ±0.05. With $\kappa+\nu\approx3$, eq. (5) of `sstar_rank_invariance.md` would give about −0.1. The gap may be an $R$ trend or a $\kappa+\nu$ larger than 3; not tested. [inferred]
4. **The wide Adam and polora_w toys** are reported as rank-free in `shared_step_size.md` §4.1 (r4–64 exponents −0.01 to −0.12, which these files reproduce). Within those fits, $S^*$ falls from r16 to r64 by 0.68× (Adam) and 0.38× (polora_w, low-lr grid). The three-point fit hides a non-monotone shape (§13). [measured]
5. **Probe ansatz.** `probe_wide_adam.jsonl` with the one-sided $\beta$ gives $S^*_{\rm pred}/S^*_{\rm grid}$ = 0.49–0.73. `shared_step_size.md` §4.1 quotes 0.86–1.09 with a two-sided $\beta$; the source of that number was not traced here. [measured / not verified]
6. **Non-monotone noise dependence** in the toy-F series (batch 1024, seed 1): the ratio is 1.47 ($\sigma_n=4$), 0.39 (1), 0.69 (0.5), 2.77 (0.25) and 2.8–3.0 (0.125, 3 seeds). The dip near $\sigma_n=1$ is single-seed and unexplained (§5). [measured]
7. **Horizon drift of the exponent in toy F** goes from positive to zero or negative (+0.09–0.12 → −0.005 / −0.19 at T8000). The real exponent is negative and drifts toward zero (note §1). The toy's crossing has no counterpart there. [measured]
