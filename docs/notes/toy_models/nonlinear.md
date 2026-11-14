# Toy models: nonlinear, cross-entropy, normalized, deep and gradient-noise-model families

Scope: the toys whose loss is not a fixed quadratic in the adapted weight (cross-entropy, a frozen nonlinearity or
RMSNorm after the adapted layer, several adapted layers), and the linear toy with a choice of gradient-noise model
(H3). The linear MSE family is in the companion section.

## Symbols and conventions

- $S$: merged step size $\|B\,dA+dB\,A\|_F$ (deep toy: median over layers), $\bar S$ its run mean, $\bar S^*$ the
  vertex of the final eval loss in $\log\bar S$ around the grid-best rate. $\eta^*$ is the grid-best learning rate.
- **Ratio** means $\bar S^*_{256}/\bar S^*_{16}$ unless stated. The rank exponent of $\bar S^*$ over r16–r256 is
  $e_r=\ln(\text{ratio})/\ln 16$; ratio 0.78 is $e_r=-0.09$, ratio 1.25 is $e_r=+0.08$.
- One-step probe along the factor path of the step: $f(t)=at+bt^2$, $t^*=-a/(2b)$, $\kappa=2b/\bar S^2$.
- $p=\mathrm d\ln b/\mathrm d\ln\bar S$ near $\eta^*$ (so $\kappa\propto\bar S^{p-2}$; a fixed quadratic gives $p\ge2$,
  `results/toy/theory/predictions.md` P2).
- Floor $F=L(T)-L(\text{drained})$, the drained loss after 500 more steps at $\eta/10$; $q=F/\bar S^2$;
  $\beta=-\mathrm dL_{\rm drained}/\mathrm d\ln\bar S$; ansatz $\bar S^*=\sqrt{\beta/2q}$
  (`docs/notes/shared_step_size.md` §2.1). $\nu=\mathrm d\ln F/\mathrm d\ln\bar S$ near $\eta^*$.
- $k_D$: eval-loss curvature along the floor displacement $D=BA_T-BA_{\rm drained}$.
- $g=\bar S^*/\eta^*$.
- **[M]** measured this session from the cited file (directly, or by the cited readout script / a short read of the
  JSON). **[I]** inferred from measured numbers; the inference is stated.

**Real-model targets** used for comparison:
- $t^*\approx0.5$–$0.8$ at and around $\eta^*$ (`docs/notes/shared_step_size.md` §3.1).
- $p=1.23$ / $1.35$ (r16 / r256), $t^*=0.59$, ratio 0.78, $g$ ratio 1.8, $L_{\min}$ ratio 0.98, SGD ratio 1.57 (Qwen2.5-0.5B
  targets, header of `results/toy/valid_h3/gate_table.txt`). The fp32 ladders give $\kappa_u\propto\bar S^{-0.97\ldots-1.34}$,
  that is $p\approx0.7$–$1.0$ (`docs/notes/shared_step_size.md` §3.1); the two targets disagree (see Open).
- Ratio at $T=2000$: Llama-3.2-1B 1.02, Qwen2.5-0.5B pretrained 0.79 (`docs/notes/shared_step_size.md` §1.3–1.4).
  Real ladder over $T$ (Llama, `results/e8_sstar_mechanism.json` `free_T4000`): 0.59 / 0.66 / 0.78 / 0.95 at
  $T=500$ / 1000 / 2000 / 4000.
- Real $e_r=-0.051$ (Llama), $-0.085$ (Qwen); $\nu=0.86$ / 0.98, $\kappa=2.06$ / 1.17
  (`docs/notes/sstar_rank_invariance.md` §1, §7).

---

## 1. Single-matrix cross-entropy toys with Adam / SGD / signSGD (`shared_sstar_ce.py`, `shared_sstar_cenorm*.py`)

**Model.** Logits $z=V(W_0+BA)x$ (optionally RMSNorm after the adapted layer), labels sampled from a teacher of the
same form, eval $\mathrm{KL}(\text{teacher}\|\text{student})$. $\Sigma_x\propto i^{-1}$, teacher $\alpha=0.5$
(0 in the flat ablation), $d=1024$–2048, batch 64, $r\in\{4,16,64\}$ (some runs 1 and 256), Adam / SGD / signSGD,
$T$ up to 3000. Outputs sit at the top level of `results/toy/` (shared with the linear section); only the rank
exponents are restated here.

**Question.** Is $\bar S^*$ rank-free when the curvature depends on the softmax state, and through which route?

**Outcome** [M] (`python scripts/toy/toy_exponents.py <json>`):

| run | optimizer, norm | $e_r$ of $\bar S^*$ over $T=100\ldots3000$ | $\eta^*$ exponent | file |
|---|---|---|---|---|
| cenorm, $d=2048$ | Adam, RMSNorm | $+0.05,+0.10,+0.01,+0.03$; spread 1.15–1.43 | $-0.35$ to $-0.45$ | `results/toy/cenorm_adam_d2048.json` |
| no norm | Adam | $+0.15,+0.12,-0.01,-0.06$ | $-0.33$ to $-0.54$ | `results/toy/abl_A1_adam_none.json` |
| flat teacher $\alpha=0$ | Adam, RMSNorm | $+0.08,+0.16,+0.12,+0.14$; spread 1.24–1.54 | $-0.29$ to $-0.40$ | `results/toy/abl_A4_adam_rms_aflat.json` |
| SGD, no momentum split | SGD | $0.00$ at $T=100$, $-0.18$ to $-0.24$ for $T\ge1000$ | $-0.60$ to $-0.66$ | `results/toy/c2s_sgd_none_spec.json` |
| signSGD, no momentum | signSGD | $+0.04$ to $+0.13$ | $-0.37$ to $-0.46$ | `results/toy/c5_signsgd_nomom_g1e-6to1e-3.json` |

- Supports: rank-free $\bar S^*$ with $\eta^*\propto r^{-0.4\ldots-0.5}$ under Adam and signSGD, with or without the
  normalization. A flat teacher tilts it to $e_r\approx+0.13$.
- The mechanism readouts (curvature plateaus, $\eta^*\lambda_{\max}(A_T\Sigma_xA_T^\top)$ rank-free for SGD,
  $\|A_Tv_1\|^2$ coincidence) are in `docs/notes/shared_step_size.md` §4.2 and were not re-derived here.

## 2. Two-layer tanh MSE and deep linear/tanh toys with Adam / PoLoRA (`shared_sstar_nl.py`, `shared_sstar_deep.py`)

**Model.** `shared_sstar_nl.py`: $y=V\tanh((W_0+BA)x)$, label noise 0.1, $\alpha=0.5$, batch 32.
`shared_sstar_deep.py`: two adapted layers $(W_2+B_2A_2)(W_1+B_1A_1)x$ ("tanh" variant puts tanh between them),
$d=4096$, batch 32, Adam. $r\in\{4,16,64\}$.

**Outcome** [M] (`toy_exponents.py`):
- PoLoRA-whitened, $d=512$: $e_r=+0.27,+0.34,+0.33,+0.30$ at $T=100$/300/1000/3000, spread 2.1–2.6, and the
  slope-ratio gate fails (r4/r64 0.42–0.50 against real 0.7–0.9) (`results/toy/nl1_polora_w_d512_a0.5.json`).
- Adam, $d=2048$: $e_r=+0.07,+0.04,+0.18,+0.29$, gate fails (0.46–0.49) (`results/toy/nl_wide_adam_d2048_a0.5.json`).
- Deep tanh Adam, $d=4096$: $e_r=+0.03,+0.01,-0.07,-0.20$, gate 0.62–0.64 (`results/toy/deep_tanh_d4096_a0.5.json`).
- Reading [I]: at $d\le2048$ with $r\le64$ the low ranks are capacity-limited (gate fails), so these toys cannot be read for
  the exponent; the $d=4096$ deep toy drifts negative with $T$.

## 3. Frozen-$A$ ReLU cross-entropy toy (`sstar_toy_nn.py`)

**Model.** Logits $W_2\,\mathrm{relu}((W_1+BA)x)$, $d=h=256$, $K=32$, $A$ frozen random, $B$-only polar step
$\rho=\eta/(\sigma_{\max}A+\sigma_{\max}B)$, $T=4000$, teacher $\alpha=1$, nine rates $0.00625$–$1.6$.

**Outcome** [M] (`results/toy/nn2_r{16,128}_{a,b}.json`, 3-point vertex): $\bar S^*=0.056$ (r16), 0.108 (r128),
ratio 1.92 over $8\times$ in rank ($e_r=+0.31$). With $A$ frozen nothing shares.

## 4. Regime search for a nonlinear head (H2: `h2_nonlinear_toy.py`, `results/toy/valid_h2/`)

**Model.** $u=(W_0+BA)x$; head `lin` ($z=u$), `norm` ($z=V\,u/\mathrm{rms}(u)$) or `mlp` ($z=V\,\phi(u)$, $\phi$ =
gelu, tanh or id); loss CE on sampled teacher labels (eval KL) or MSE. $d=K=1024$, $\Sigma_x\propto i^{-x_\alpha}$
($x_\alpha=1$), teacher $D^*$ singular values $i^{-\alpha}$ with $\|D^*\|_F=$ dnorm, $W_0$ rows of scale $w_0$,
batch 1024 (64–2048 in ablations), $T=2000$, PoLoRA magnitude rule with $\beta_1=0.9$ EMA momentum, or SGD-m.
Gate (`scripts/toy/valid_gate.py`): R1 $=0.5<t^*(\eta^*)\le0.75$ at both ranks and $t^*$ non-increasing in $\eta$;
R2 $=1.0\le p\le1.6$ at both ranks; R3 ratio vs real 0.78; R5 SGD-m ratio vs real 1.57.

**Question.** Does state-dependent curvature put a LoRA toy at the real $t^*\approx0.5$–0.6 and $p\approx1.2$–1.4?

**Knob.** Head, base scale $w_0$, adapter size dnorm, teacher $\alpha$, batch, optimizer.

**Outcome** [M] (`results/toy/valid_h2/gate_table.txt`, `mech_table.txt`, `PREDICTIONS.txt`):

| variant | head, $w_0$, dnorm, $\alpha$ | $t^*(\eta^*)$ r16/r256 | $p$ r16/r256 | ratio | R1/R2 |
|---|---|---|---|---|---|
| V1 | lin CE, 4, 16, 0.5 | 1.13 / 2.60 | 1.77 / 1.58 | 1.16 | n/n |
| V2 | mlp gelu, 1, 6, 0.5 | 0.75 / 1.63 | 2.03 / 1.55 | 1.11 | n/n |
| V3 | norm CE, 1, 3, 0.5 | 0.86 / 3.14 | 2.00 / 1.64 | 0.67 | n/n |
| V4 | mlp tanh saturated, 3, 8, 0.5 | 1.24 / 3.52 | 2.14 / 1.68 | 1.16 | n/n |
| V5h | lin CE, 0, 64, 0.5 | 0.69 / 1.17 | 1.99 / 1.64 | 1.45 | n/n |
| V6 | mlp tanh, 1, 32, 0.5 | 0.65 / 0.96 | 1.79 / 1.47 | 1.60 | n/n |
| V7 s0/s1/s2 | mlp tanh, **0**, 32, 1.5 | 0.51–0.52 / 0.56–0.57 | 1.44–1.54 / 1.13–1.36 | 1.19–1.25 | Y/Y |
| V7 $w_0=0.25$ | | 0.52 / 0.57 | 1.58 / 1.32 | 1.14 | Y/Y |
| V7 $w_0=0.5$ | | 0.54 / 0.63 | 1.78 / 1.59 | 1.29 | Y/n |
| V7 batch 256 | | 0.53 / 0.66 | 1.39 / 1.17 | 1.24 | Y/Y |
| V7 $\alpha=1.0$ | | 0.52 / 0.58 | 1.48 / 1.29 | 1.24 | Y/Y |
| V7 SGD-m s0/s1 | | 0.50 / 0.51–0.52 | 0.04–0.30 / −0.11–0.45 | 1.04 / 1.34 | n/n |

- **Small adapters on a large base have state-independent curvature.** In V1–V4 the curvature along the run's own step
  equals the same direction's curvature at $BA=0$ to under 3%, and fixed random directions move under 2% across a
  $200\times$ ladder (`PREDICTIONS.txt`, round 1). $p<2$ there comes from the step's direction mix, not the state.
- **The regime appears when the adapter builds the layer** ($w_0=0$, dnorm 32, saturating tanh). In V7 the fall of
  the step curvature with $\eta$ splits into a base-direction part ($-0.10$ to $-0.65$ per e-fold of $\bar S$) and a
  state part ($-0.11$ to $-0.71$), and $\mathrm d\ln\lambda_{\max}/\mathrm d\ln\bar S=-0.15$ to $-0.64$ against
  $\mathrm d\ln\eta/\mathrm d\ln\bar S\approx+1.05$ (`mech_table.txt`). Edge pinning ($\lambda_{\max}\propto1/\eta$)
  would need $-1.05$, so it is refuted in this toy.
- $p$ rises with $w_0$ (r16: 1.43 at 0.1, 1.58 at 0.25, 1.78 at 0.5; `gate_table.txt`), so a pretrained-like base pushes
  the toy back toward $p=2$.
- R3 fails in every V7 run: the ratio is 1.14–1.29 against real 0.78; $g$ ratio 1.89–2.33 against real 1.8.
- R5 is unresolved: SGD-m on V7 gives ratio 1.04 and 1.34 at two seeds, both below real 1.57. SGD-m gives $p\approx0$
  (b nearly flat in $\bar S$).
- **Batch** (V7, seed 1, $d=1024$) [M]: ratio 1.30 / 1.24 / 1.23 / 1.11 at batch 64 / 256 / 1024 / 2048
  (`results/toy/valid_h2/V7_batch64_s1.json`, `V7_b256_s0.json`, `V7_s1.json`, `V7_batch2048_s1.json`). The quadratic
  ablation (act id, MSE) gives 1.25 / 0.94 at batch 64 / 2048 (`V7quad_batch{64,2048}_s1.json`).
- Supports P2's claim that $p<2$ needs state- or factor-dependent curvature; kills the hypothesis that a nonlinear head
  alone, on a dominant frozen base, moves $p$.

## 5. Single-layer polar-step fan-out (`results/toy/fan/{V7,Q}_*.json`, grids in `scripts/toy/fan/grid_*.txt`)

**Model.** Base flags (`scripts/toy/fan/run_grid.sh`): `mlp` head, tanh, CE, PoLoRA, $d=K=1024$, 19 rates $10^{-3}$–1,
$T=2000$, batch 1024, $w_0=0$, vscale 8, dnorm 32, $\alpha=1.5$, $x_\alpha=1$, seed 1, $r\in\{16,256\}$. "V7" rows use
these; "Q" rows set `--act id --loss mse` (a quadratic landscape with the same teacher, inputs and step).
`--sig_offset k` aligns the teacher's input directions to $\Sigma_x$ eigenvectors $k,k+1,\ldots$ ($k=0$: signal on the
stiffest inputs).

**Question.** Which settings make $\bar S^*$ rank-free, and which break it?

**Outcome** [M]. Ratio, $\eta^*$ ratio and the $b$ ratio at matched $\bar S$ from `python scripts/toy/fan/readout.py`;
$p$ (log-slope of $b$ on $\bar S$ over the 5 rates around the best) and $t^*$ at the best rate from a short read of the
same JSONs. One seed unless stated.

| grid | setting | ratio ($e_r$) | $\eta^*$ ratio | $b_{256}/b_{16}$ at matched $\bar S$ | $p$ r16/r256 | $t^*$ r16/r256 |
|---|---|---|---|---|---|---|
| xalpha | V7 $x_\alpha=0$ / 0.5 / 1 / 2 | 0.94 / 1.09 / 1.14 / 2.23 | 0.52 / 0.58 / 0.55 / 0.82 | 0.27 / 0.23 / 0.20 / 0.22 | 1.78/1.94, 1.73/1.87, 1.37/1.21, 1.13/0.88 | 0.53–0.56 / 0.54–0.67 |
| seeds | V7 $x_\alpha=1$, seeds 1/2/3 | 1.14 / 1.17 / 1.26 ($+0.05$ to $+0.08$) | 0.55–0.67 | 0.20–0.26 | 1.36–1.59 / 1.21–1.64 | 0.47–0.56 / 0.53–0.58 |
| alpha | V7 $\alpha=0$, $x_\alpha=0$ / 1 | 2.94 / 3.92 | 0.81 / 1.06 | 0.83 / 0.15 | | |
| alpha | V7 $\alpha=0.5$, $x_\alpha=0$ / 1 | 2.52 / 2.68 | 0.89 / 1.01 | 0.44 / 0.20 | | |
| alpha | V7 $\alpha=1.0$, $x_\alpha=0$ | 0.95 | 0.50 | 0.29 | | |
| match | V7 $\alpha=1.2$ / 1.35 | 1.13 / 1.21 | 0.57 / 0.61 | 0.26 / 0.22 | 1.39/1.35, 1.38/1.24 | 0.53–0.58 / 0.53–0.56 |
| w0 | V7 $w_0=0.5$ / 1 / 2 | 1.34 / 1.45 / 1.59 | 0.67–0.74 | 0.19–0.25 | 1.27/1.06, 1.64/1.12, 1.89/1.61 | 0.53–0.63 / 0.59–1.31 |
| flatsig | V7 $\alpha=1.2$, offset 0 / 64 / 256 / 512 | 1.69 / 0.99 / 1.18 / 1.02 | 0.52–0.73 | 0.16–0.21 | 0.65/0.45 at offset 0, 1.44–1.58/1.72–1.75 else | 0.49–0.52 / 0.52–0.61 |
| batch 64 | V7 $x_\alpha=0$ / 1 / 2 | 1.06 / 1.39 / 1.74 | 0.42 / 0.49 / 0.63 | 0.14 / 0.17 / 0.29 | | 0.54–0.78 / 0.61–2.33 |
| quad | Q $\alpha=1.5$, $x_\alpha=1$, seeds 1/2/3 | 1.16 / 1.03 / 1.13 | 0.80–0.94 | 0.84–0.85 | 2.06–2.20 / 2.24–2.57 | 0.50–0.54 / 0.51–0.53 |
| quad | Q $\alpha=3$, $x_\alpha=1$, seeds 1/2/3 | 0.77 / 1.22 / 1.25 | 0.52–0.99 | 0.81–0.83 | 1.97–2.29 / 2.07–2.56 | 0.50–0.54 / 0.53–0.56 |
| quad | Q $x_\alpha=0$ ($\alpha=1.5$ / 3) | 0.90 / 1.17 | 0.79 / 1.00 | 0.93 / 0.94 | 2.31–2.35 / 1.93–2.04 | 0.65–10.2 / 3.2–5.2 |
| flatsig | Q $\alpha=2$, offset 0 / 64 / 256 / 512 | 0.61 / 0.96 / 1.13 / 1.19 | 0.52–0.99 | 0.70–0.95 | 1.94–2.51 / 2.34–3.37 | 0.49–0.60 / 0.53–0.83 |
| w0 | Q $\alpha=3$, $w_0=0.5$ / 1 / 2 | 1.29 / 1.04 / 1.92 | 1.03 / 0.77 / 1.94 | 0.82–0.84 | 1.63–2.32 / 2.11–2.63 | 0.50–0.55 / 0.50–0.55 |
| batch 64 | Q $\alpha=1.5$ / 2.5 / 3, $x_\alpha$ 0 or 1 | 1.05 / 1.37 / 1.22, 1.41 | 0.82–0.99 | 0.50–0.89 | 1.60–2.28 / 2.13–2.56 | |

- **Shared where the teacher is steep and the input spectrum is mild.** Ratio within 0.77–1.4 for V7 at
  $\alpha\ge1$, $x_\alpha\le1$ and for most Q settings. The ratio sits above 1 (median about 1.15, $e_r\approx+0.05$) in
  nearly every shared V7 setting, never at the real 0.78.
- **Breaks through a flat teacher** ($\alpha\le0.5$: 2.5–3.9) **or a steep input** ($x_\alpha=2$: 2.2; 1.7 at batch 64).
- **$p$ is set by the head, not the setting.** The tanh-CE head gives $p=1.1$–1.9 near $\eta^*$ with r256 below r16 in
  most settings; the quadratic head gives $p=1.6$–2.6, mostly above 2 at r256. $x_\alpha=2$ gives the lowest V7 $p$
  (1.13 / 0.88).
- **The curvature at matched $\bar S$ is lower at r256 in every toy**: $b_{256}/b_{16}=0.14$–0.29 for V7 with
  $\alpha\ge1$, 0.81–0.95 for Q at batch 1024 (`readout.py`). The real runs' matched-$\bar S$ ratio is quoted as
  1.16–1.44 in the commit message of `fb378ccf`; no file holding that number was opened this session.
- $t^*(\eta^*)\approx0.5$–0.6 in every V7 setting at batch 1024 and every anisotropic Q setting; an isotropic Q input
  ($x_\alpha=0$) leaves the best rate progress-limited ($t^*=0.65$–10).
- Signal on the stiffest inputs (offset 0) moves the two heads in opposite directions: Q ratio 0.61, V7 1.69 (with
  V7 $p=0.65$/0.45).
- Supports: P2 (a nonlinear state-dependent loss is one route to $p<2$ in a single layer). Kills: "a CE head plus the
  PoLoRA step reproduce the real ratio" (R3 never passes at one layer).

## 6. Drain runs: ansatz check, floor geometry and progress dimension (`results/toy/fan/{dr,fl,fl2,rv}_*`)

**Model.** V7 base (section 5) with `--drain_steps 500 --drain_factor 0.1 --probe_every 1000`, $x_\alpha\in\{0,1,2\}$
(3 seeds), $\alpha=0.5$ at $x_\alpha=0$ (2 seeds), $\alpha=1.2$ at $x_\alpha=1$ (2 seeds). The `dr_`, `fl_` and `fl2_`
groups give identical numbers seed for seed in `ansatz_check.py` (the same runs relaunched with more logged fields);
`rv_` adds the river readout.

**Question.** Does $\bar S^*=\sqrt{\beta/2q}$ predict where sharing holds and breaks, and which term breaks it?

**Outcome** [M] (`python scripts/toy/fan/ansatz_check.py results/toy/fan/dr_*`, `floor_readout.py fl_*`):

| setting | ratio measured | ratio predicted | $\beta_{256}/\beta_{16}$ | $q_{256}/q_{16}$ | $k_D$ ratio | $(\|D\|/\bar S)^2$ ratio | $F/L$ at $\bar S^*$ r16/r256 |
|---|---|---|---|---|---|---|---|
| $x_\alpha=0$ (3 seeds) | 0.93–1.08 | 0.81–0.99 | 0.48–1.04 | 0.72–1.06 | 0.86–1.36 | 0.49–0.54 | 0.22–0.32 / 0.20–0.22 |
| $x_\alpha=1$ (3 seeds) | 1.21–1.25 | 1.36–1.40 | 0.91–1.16 | 0.49–0.59 | 0.68–0.83 | 0.52–0.55 | 0.27–0.30 / 0.23–0.26 |
| $x_\alpha=2$ (3 seeds) | 1.85–2.40 | 1.81–2.11 | 0.56–1.03 | 0.16–0.23 | 0.25–0.36 | 0.58–0.61 | 0.21–0.33 / 0.25–0.29 |
| $\alpha=0.5$, $x_\alpha=0$ (2) | 2.17–2.64 | 2.32–2.36 | 3.26–4.50 | 0.58–0.83 | 0.57–0.66 | 0.62–0.64 | 0.00–0.01 / 0.05 |
| $\alpha=1.2$, $x_\alpha=1$ (2) | 1.05–1.23 | 1.21–1.43 | 1.20–1.28 | 0.58–0.88 | | | 0.17–0.26 / 0.22–0.24 |

- The ansatz tracks the measured ratio across $0.9$–$2.6$ (13 settings).
- **Two separate breaking routes** [M]: the flat teacher raises $\beta$ at r256 (3.3–4.5×) with $q$ roughly fixed; the
  steep input lowers $q$ at r256 (0.16–0.23) with $\beta$ roughly fixed.
- **$q$ ratio is set by $k_D$**: $(\|D\|/\bar S)^2_{256}/(\cdot)_{16}=0.49$–0.64 in every setting, so the variation is in
  the curvature along $D$ (0.25–1.36), which falls as the input spectrum steepens.
- **Absolute $\bar S^*$ is predicted low** at both ranks (e.g. $x_\alpha=1$ s1: 0.036 vs 0.052 at r16, 0.050 vs 0.064 at
  r256). Measured $\nu$ near $\bar S^*$ is 0.9–1.3 (one layer, `fl_V7_*`), not the 2 the ansatz assumes [M, short
  read of `loss`−`drained`]. [I] With $F\propto\bar S^\nu$ the optimum is $\nu F=\beta$, while the ansatz with $q$ read at
  $\bar S^*$ sets $2F=\beta$, so it predicts $\bar S^*_{\rm pred}/\bar S^*=\sqrt{\nu/2}$. That is 0.69–0.80 for $\nu=0.93$–1.28,
  against the measured 0.69 (r16) and 0.78 (r256) for $x_\alpha=1$ s1. The bias nearly cancels in the ratio when $\nu$ is
  similar at both ranks; it does not when $\nu_{256}>\nu_{16}$ (V7 $x_\alpha=1$: 0.91–0.93 vs 1.12–1.28), which is why the
  predicted ratio is 10–15% high there.
- **Progress dimension** [M] (`rv_V7_*`, loss fraction kept by the rank-$k$ truncation of
  $P_j=BA_{\rm drained}(\eta_{j+1})-BA_{\rm drained}(\eta_j)$, median over the last 3 rate pairs below $\eta^*$):
  $k=4$ keeps 0.69–1.03 at both ranks for $x_\alpha\in\{0,1\}$; under the flat teacher r256 keeps 0.06–0.10 at $k=4$ and
  0.21–0.22 at $k=16$ (r16 0.64–0.93 at $k=4$); at $x_\alpha=2$, 0.01–0.50 ($k=4$) and 0.45–0.78 ($k=16$). The note
  (`shared_step_size.md` §4.3) quotes 0.28–0.33 at $k=16$; the difference is the choice of rate pairs.
- Supports: the progress/floor decomposition of `sstar_rank_invariance.md` (2) as a predictor of the ratio in this toy.
  Where sharing holds, toy progress is low-dimensional ($\le4$ directions), unlike the real model.

## 7. Deep residual toy (`deep_sstar_toy.py`, `results/toy/fan/{deep,fine,fineT4k,deepT4k,xp,dfl}_*`, `results/toy/kdsplit/`)

**Model.** $h_{l+1}=h_l+\tanh(W_lh_l)/\sqrt D$, logits $Vh_D$, one LoRA pair per layer, teacher $W_0+D^*_l$ per layer.
Defaults: $d=K=512$, $w_0=0$, vscale 8, dnorm 32, $\alpha=1.2$, $x_\alpha=1$, batch 1024, CE on sampled labels, PoLoRA
polar step per pair with heavy-ball momentum, $T=2000$ (4000 in T4k runs), $r\in\{16,256\}$. `fine_*`: 22 rates
$3\times10^{-3}$–0.15 ($1.2\times$ spacing), 5 seeds. Ratio uses a 5-point vertex in $\log\bar S$ with $\bar S$ taken at
that horizon; geometric mean over seeds, with the sd of the log.

**Question.** Does depth (several jointly trained pairs) bring the ratio to the real value and its $T$ trend?

**Outcome** [M] (short read of the JSONs; `deep_floor_readout.py dfl_*`; `xprobe_readout.py xp_*`):

| setting | ratio at $T=500$ / 1000 / 2000 / 3000 / 4000 | $\eta^*$ ratio | $p$ r16/r256 | $t^*$ r16/r256 |
|---|---|---|---|---|
| D1, 5 seeds | 1.50 / 1.43 / 1.33 (sd 0.03–0.06); r256 best at the grid's top rate at $T=500$ | 0.64–0.77 | 1.49–1.63 / 1.23–1.54 | 0.52–0.63 / 0.66–0.75 |
| D4 all pairs, 5 seeds | 0.63 / 0.69 / 0.81 / 0.67 / 0.63 (sd 0.25–0.35) | 0.15–0.57 | 0.80–1.16 / 0.97–1.41 | 0.50–0.54 / 0.53–0.59 |
| D4, one trained pair, 5 seeds | 1.23 / 1.11 / 1.04 (sd 0.02–0.05) | 0.46–0.54 | 1.61–1.68 / 1.37–1.44 | 0.64–0.70 / 0.89–1.02 |
| D4 round-robin, 5 seeds | 0.71 / 0.41 / 0.93 (sd 0.15 / 0.83 / 0.25); two seeds at a grid edge | 0.26–0.64 | 1.03–1.27 / 1.08–1.52 | 0.50–0.55 / 0.54–0.59 |
| D2 (1 seed) | 1.27 / 0.90 / 0.86, then 0.88 / 0.92 at 3000 / 4000 | 0.47–0.53 | 1.12–1.28 / 1.19–1.29 | 0.50–0.51 / 0.57–0.60 |
| D6, D8, D12 (1–2 seeds) | at $T=2000$: 0.27, 0.92 (D6); 0.31, 0.25 (D8); 0.45 (D12) | 0.06–0.14 except D6 s2 0.37 | 0.91–0.99 / 1.67–1.84 | 0.53–0.54 / 0.75–1.21 |
| D4 / D8 batch 64 | 0.87 / 0.95 / 0.93 (D4); 0.88 / 0.73 / 0.75 (D8) | 0.30 / 0.24 | 1.5 / 1.6 | 0.82–0.86 / 1.50–1.58 |
| D4 MSE (1 seed) | 0.81 / 0.94 / 0.69 | 0.44 | 1.25 / 2.25 | 0.51 / 0.70 |

Files: `results/toy/fan/fine_D1_s*.json`, `fine_D4_s*.json`, `fine_D4L1_s*.json`, `fine_D4rr_s*.json`,
`fineT4k_D4_s*.json` (identical to `fine_D4` through $T=2000$), `deep_D*.json`, `deepT4k_D*.json`.

- **Depth reverses the sign of the rank effect.** One layer: ratio $>1$ and falling with $T$. Four jointly trained
  pairs: ratio $<1$ and rising to $T=2000$ (0.63 → 0.81, against the real Llama 0.59 → 0.78). Training only one of the
  four pairs gives back the one-layer behaviour (1.23 → 1.04), so the cause is joint training of several pairs, not the
  depth of the frozen network.
- **Beyond $T=2000$ the toy departs from the real trend**: D4 falls back to 0.67 / 0.63 at $T=3000$ / 4000, while the
  real ratio keeps rising to 0.95 at 4000. Seed sd 0.25–0.35 in the log.
- **$D\ge6$ is a different regime**: the r256 optimum jumps to a low-rate minimum ($\eta^*$ ratio 0.06–0.14) in 4 of 5
  runs; batch 64 suppresses the jump at D8 (0.75).
- **$p$ and $t^*$ match the real targets at D2–D4**: $p=0.8$–1.4, $t^*=0.50$–0.59 at both ranks; r16 $p$ is below r256
  $p$ in the jointly trained D4 runs, the reverse of one layer.
- **Floor at depth** (`deep_floor_readout.py`, $x_\alpha=1$, 3 seeds each): one layer $q_{256}/q_{16}=0.52$–0.73,
  $k_D$ ratio 0.81–1.03; four layers $q$ ratio 1.10–1.45, $k_D$ ratio 1.27–1.61 ($x_\alpha=0$: $q$ 1.17–2.23, $k_D$
  1.29–2.06). Measured $\nu$ near $\bar S^*$: D4 r16 0.61–0.85, r256 0.79–1.00; D1 1.00–1.18 [M].
- **Cross-layer curvature carries it** [M] (`results/toy/kdsplit/D4_xa1_s{1,2,3}_r{16,256}.json`, median over $\pm2$ rates
  around the best): cross-layer share of $k_D$ is 0.65–0.66 at r256 against 0.30, 0.30, 0.47 at r16.
- **Cross-layer gradient coupling** [M] (`xp_D4_s{1,2,3}`, $T=4000$): cross/self at $\eta^*$ is 0.74–0.87 at r256 and
  0.60–0.82 at r16, higher at r256 in 12 of 12 (seed, step) cells.
- [I] Chain: joint training of several pairs couples them through cross-layer curvature, which is larger at r256; that
  raises $q_{256}/q_{16}$ above 1, and by $\bar S^*=\sqrt{\beta/2q}$ pulls the ratio below 1. The $q$ ratio change
  (0.5–0.7 → 1.1–1.5) alone is a factor 0.6–0.8 on the ratio, matching 1.33 → 0.81 to within the seed sd.
- Supports: depth/joint training as the ingredient that turns a ratio $>1$ into the real $<1$ ratio and its early rise.
  Leaves open: the late-$T$ approach to 1.

## 8. Gradient-noise-model toy (H3: `h3_noise_toy.py`, `results/toy/valid_h3/`)

**Model.** Linear teacher-student LoRA, $L=\tfrac12\mathbb E[(Wx-y)^\top\Omega(Wx-y)]$, $H=\Omega\otimes\Sigma$,
$\Sigma\propto i^{-1}$, $\Omega\propto k^{-\omega_\alpha}$ ($\omega_\alpha=0$: $\Omega=I$), teacher $\alpha=0.5$,
$\|D^*\|_F=1$, $d=1024$, batch 1024 (64 for `mult`), $T=2000$ (8000 in N4T8k), PoLoRA ($\beta_1=0.9$) or SGD-m, 25 rates
$10^{-5}$–$10^{-1}$. Noise models: label ($C\propto\Omega^{2-q}\otimes\Sigma$), mult (residual-scaled), heavy-tailed,
correlated tokens, synth ($C\propto\Omega^a\otimes\Sigma^c$ with no sampling).

**Question.** Which gradient-noise structure puts a fixed-quadratic toy at the real $t^*$ and $p$?

**Outcome** [M] (`results/toy/valid_h3/gate_table.txt`, `predictions.txt`):

| run | noise, $\omega_\alpha$, noise_std | $t^*$ r16/r256 | $p$ r16/r256 | ratio |
|---|---|---|---|---|
| N0 | label, 0, 4 | 8.07 / 9.94 | 2.02 / 1.86 | 1.37 |
| N1 | mult, batch 64 | 0.60 / 0.59 | 2.53 / 2.45 | 2.12 |
| N4 s1/s2 | label, 1, 4 ($C\propto H$) | 0.70–0.79 / 2.09–2.16 | 1.62–1.64 / 1.84–1.86 | 0.52–0.67 |
| N4i | label, 1, output-isotropic $C$ | 3.88 / 5.46 | 1.90 / 1.86 | 1.09 |
| N4T8k | label, 1, 4, $T=8000$ | 0.56 / 1.27 | 1.88 / 1.59 | 0.33 |
| N4n1 s1/s2/s3 | label, 1, 1 | 0.53 / 0.71–0.75 | 1.96–1.99 / 1.19–1.22 | 0.43–0.55 |
| N4n025 | label, 1, 0.25 | 0.51 / 0.54 | 1.95 / 2.06 | 2.56 |
| N4w2 s1/s2/s3 | label, 2, 4 | 0.52–0.54 / 0.57–0.69 | 1.88–1.96 / 1.12–1.61 | 0.29–0.44 |
| N4w2n2 | label, 2, 2 | 0.51 / 0.55 | 2.09 / 1.05 | 1.22 |
| Sw2c0n2 s1/s2/s3 | synth $a=1$, $c=0$, $\omega_\alpha=2$, 2 | 0.52 / 0.68–0.76 | 1.61–1.75 / 1.45–1.62 | 0.52–0.90 |
| Sw2c0n15 s1/s2 | as above, noise 1.5 | 0.51–0.52 / 0.65 | 1.78–1.79 / 1.42–1.43 | 0.85–0.88 |
| SGD-m arms (N4n1, N4w2, Sw2c0n2) | | 0.50–0.51 / 0.53–0.64 | nan / 1.55–2.04 | 0.03–0.14, edge |

- **$t^*$ is controlled by the alignment of $C$ with the output curvature.** Label noise with $\Omega=I$ leaves the best
  rate progress-limited ($t^*\approx8$–10). Making $C\propto\Omega\otimes\Sigma$ with a steep $\Omega$ brings r16 to
  0.53–0.79; the same $\Omega$ with output-isotropic noise leaves $t^*=3.9$ (N4i). Lower noise or steeper $\Omega$
  then brings r256 into the band.
- **R2 never passes at both ranks** (0 of 33 rows): r16 $p$ stays 1.54–2.09 whenever r256 is in the band, and r256 alone
  reaches 1.05–1.62. Input-curvature-blind synthetic noise ($c<1$) lowers r16 $p$ to 1.54–1.79 at the cost of r256 $t^*$.
- **$p<2$ here comes from the factor state, not the landscape**: in N4 s2 the output-side mix of the $B$ step's column
  space is flat in $\eta$ (r16 15.4–16.5, r256 2.7–2.9 across $10^4\times$), while $A$'s rows drift onto flat $\Sigma$
  directions as $\eta$ grows ($\Sigma$-weighted 1.25 → 0.6 at r16) (`predictions.txt`, mechanism readout). This is P2's
  channel 1 in `results/toy/theory/predictions.md`.
- **The ratio is not shared**: 0.29–2.56 across PoLoRA rows, $g$ ratio 2.7–4.0 against real 1.8.
- N2 (heavy-tailed, $\nu=3$) was killed by Slurm before writing a result (`N2_heavy_nu3_s1.log`).
- Supports: P1 (the floor must equilibrate within $T$ for $t^*\to\tfrac12$) and P2 channel 1. Kills: "label noise
  proportional to $H$ is enough" (N0), and noise structure alone as the source of real $p$ at both ranks.

---

## Knob → behaviour

Ratio is $\bar S^*_{256}/\bar S^*_{16}$ ($e_r=\ln\text{ratio}/\ln16$). "Regime" means $t^*(\eta^*)\in(0.5,0.75]$ and
$p\in[1,1.6]$ at both ranks. M = measured, I = inferred.

| knob | effect on $\bar S^*$ / ratio | effect on $p$ | effect on floor | reproduces real regime? | source |
|---|---|---|---|---|---|
| Nonlinear head with state-dependent curvature ($w_0=0$, saturating tanh, adapter builds the layer) | ratio 1.1–1.3 ($e_r\approx+0.05$) at one layer (M) | 1.1–1.6 (M); state part of $\mathrm d\ln\kappa/\mathrm d\ln\bar S$ $-0.1$ to $-0.7$ (M) | $\nu\approx0.9$–1.3 (M) | $t^*$, $p$ yes; ratio no (M) | §4, §5 |
| Same head on a dominant frozen base ($w_0\ge0.5$, small dnorm) | ratio 1.1–1.6 (M) | rises toward 2 (r16 1.78 at $w_0=0.5$) (M) | | no (M) | §4, §5 |
| Quadratic head (act id, MSE), same teacher and step | ratio 0.77–1.4 (M) | 1.6–2.6 (M) | | $p$ no (M) | §5 |
| RMSNorm after the adapted layer | Adam: rank-free, no difference from no-norm (M) | PoLoRA V3: 2.00 / 1.64 (M) | | no (M) | §1, §4 |
| Depth with all pairs trained (D2–D4) | ratio $<1$: 0.63 → 0.81 over $T=500$–2000 (M) | 0.8–1.4 (M) | $q_{256}/q_{16}$ 1.1–1.5 vs 0.5–0.7 at one layer (M), cross-layer share of $k_D$ 0.65 at r256 (M) | ratio, $t^*$, $p$ yes to $T=2000$; $T$ trend after 2000 no (M) | §7 |
| Depth with one trained pair | ratio 1.04–1.23, like one layer (M) | 1.4–1.7 (M) | | no (M) | §7 |
| Depth $\ge6$ | r256 optimum jumps to a low-rate minimum, ratio 0.25–0.45 (M) | r256 1.7–1.8 (M) | | no (M) | §7 |
| Teacher flatness $\alpha\le0.5$ | ratio 2.2–3.9, via $\beta_{256}/\beta_{16}=3.3$–4.5 (M) | | floor share at $\bar S^*$ $\le0.05$ (M) | no (M) | §5, §6 |
| Steep input $x_\alpha=2$ | ratio 1.7–2.4, via $q_{256}/q_{16}=0.16$–0.23 (M) | lowest at one layer (1.1 / 0.9) (M) | $k_D$ ratio 0.25–0.36 (M) | $t^*$, $p$ yes; ratio no (M) | §5, §6 |
| Isotropic input $x_\alpha=0$ | ratio 0.9–1.1 (M) | V7 1.8–1.9 (M) | | V7 $p$ too high; Q $t^*\gg1$ (M) | §5 |
| Signal on stiffest inputs (offset 0) | Q 0.61, V7 1.69 (M) | V7 0.65 / 0.45 (M) | | no (M) | §5 |
| Batch | V7: 1.30 / 1.24 / 1.23 / 1.11 at 64 / 256 / 1024 / 2048 (M); lowers $t^*$ toward the band only at large batch (M) | little change (M) | | | §4, §5 |
| Noise aligned with output curvature ($C\propto\Omega\otimes\Sigma$, steep $\Omega$) | ratio 0.3–0.9, not shared (M) | r256 down to 1.05–1.6, r16 stays $\approx2$ (M) | equilibrates within $T$: $t^*\to0.5$ (M) | $t^*$ yes, $p$ at one rank only (M) | §8 |
| Label noise $C\propto H$ with $\Omega=I$ | ratio 1.37 (M) | $\approx2$ (M) | not stationary at $T$ ($t^*\approx8$) (M) | no (M) | §8 |
| Step map: PoLoRA vs SGD-m | SGD-m ratio 1.04–1.34 (V7), edge-limited in H3 (M) | SGD-m $p\approx0$ (V7) (M) | | R5 unresolved (M) | §4, §8 |
| Step map: Adam / signSGD (single-matrix CE) | $e_r=-0.06$ to $+0.15$ (M) | | | | §1 |
| Frozen $A$ ($B$-only polar step) | ratio 1.92 over r16–r128 (M) | | | no (M) | §3 |
| Horizon $T$ | one layer: ratio falls with $T$ (1.50 → 1.33); D4: rises to $T=2000$ then falls (M) | | | partial (M) | §7 |
| Floor exponent | | | $\nu$ 0.6–1.3 in every nonlinear toy, close to real 0.86–0.98 (M); $\sqrt{\beta/2q}$ then under-predicts $\bar S^*$ by $\sqrt{\nu/2}$ (I) | yes (M) | §6, §7 |

**Most predictive rules** (each from the sections cited):
1. $p<2$ needs curvature that changes with the trained state or the factor state (P2): a nonlinear head only counts when
   the adapter moves the preactivations by $O(1)$; on a frozen base that dominates, $p$ stays near 2 (§4).
2. $t^*(\eta^*)\to\tfrac12$ needs the floor to equilibrate within $T$: anisotropic inputs with a nonlinear head (§5), or
   noise aligned with a steep output curvature (§8). Isotropic inputs or output-isotropic noise leave $t^*\gg1$.
3. One adapted layer gives ratio $>1$; several jointly trained pairs give ratio $<1$ through cross-layer curvature that
   is larger at r256 (§7). Predict the ratio from $\sqrt{\beta/2q}$: $\beta$ moves with the teacher spectrum, $q$ with
   the input spectrum and the depth.
4. The predicted absolute $\bar S^*$ is low by $\sqrt{\nu/2}$ because toy and real floors have $\nu\approx1$, not 2 (§6).

## Open / contradictory

- **No toy reaches all real targets at once.** One layer gets $t^*$ and $p$ with the wrong ratio (1.1–1.3); depth 4 gets
  the ratio to $T=2000$ but then departs (0.63 at $T=4000$ vs real 0.95); H3 gets $t^*$ but $p$ at only one rank.
- **Matched-$\bar S$ curvature.** $b_{256}/b_{16}$ at matched $\bar S$ is below 1 in every toy (0.14–0.95), while the real
  value is quoted as 1.16–1.44 (commit `fb378ccf`; not checked against a results file here). Depth raises $k_D$ at r256
  but the deep runs have no matched-$\bar S$ $b$ readout yet.
- **Which real $p$.** The gate targets $p=1.23$/1.35 (`valid_h3/gate_table.txt` header) and the fp32-ladder
  $\kappa_u\propto\bar S^{-0.97\ldots-1.34}$ ($p\approx0.7$–1.0, `shared_step_size.md` §3.1) disagree; the deep toy's
  r16 $p=0.8$–1.2 would pass the second and partly fail the first.
- **Opposite responses to aligned signal** (offset 0): quadratic head 0.61, tanh head 1.69. Unexplained.
- **Seed scatter in the deep toy** is large (log sd 0.25–0.35 at D4, single seeds at D2, D6–D12); D2 single-seed numbers
  and the round-robin mean (two seeds at grid edges) are provisional.
- **Commit-message numbers that the files give differently**: the round-robin ratios (commit `2650bf19`: 0.71 / 0.79 /
  1.02) versus 0.71 / 0.41 / 0.93 from the same JSONs with a 5-point vertex and two edge seeds included; the river
  $k=16$ fraction under a flat teacher (note: 0.28–0.33) versus 0.21–0.22 on the last three pairs below $\eta^*$.
- **SGD-m (R5)**: the V7 ratio scatters 1.04–1.34 over two seeds and H3's SGD-m arms are at the grid edge, so whether the
  toy reproduces the real SGD ratio 1.57 is unresolved.
- The heavy-tailed noise model (N2) has no result.
