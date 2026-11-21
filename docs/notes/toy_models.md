# LoRA toy models: settings and measured behaviour

## 1. Purpose and use

This note maps toy settings to the behaviour of the loss-optimal step size, so that a reader can predict how a new toy will behave before running it. The behaviours are $S^*$, its rank exponent, whether the optimum is floor- or progress-limited, $t^*$ and $p$.
- Start from the knob table (§3). Each cell names the family (§4, F1–F23) that measured it, and each family names its files.
- Real-model targets are in §2. Disagreements, and numbers that were not reproduced, are in §5.
- All paths are relative to `~/lora`. Results are single-seed unless seeds are listed. This note merges two drafts, `docs/notes/toy_models/linear.md` and `docs/notes/toy_models/nonlinear.md`. In those drafts the $S^*$ values were recomputed from each JSON's ladders with `lora_playground.toy.analysis.ladder_optimum` (a quadratic vertex in $\log\bar S$ through the 3 grid points around the lowest loss; 5 points in the deep toy), or with the readout script named in the entry.

**Symbols** (following `docs/notes/sstar_rank_invariance.md` §2).
- $S=\|B\,\mathrm dA+\mathrm dB\,A\|_F$ is the merged first-order step (in the deep toy, the median over layers). $\bar S$ is its run mean, $S^*$ (or $\bar S^*$) the loss-optimal value at horizon $T$, and $\eta^*$ the grid-best learning rate.
- $S_F^*$ is the same quantity as $S^*$, written with an $F$ where it is contrasted with $S_x=\|U\Sigma_x^{1/2}\|_F$. $S_x$ is the input-weighted feature change, $U$ the merged step and $\Sigma_x$ the input covariance.
- **Ratio** is $S^*_{256}/S^*_{16}$ unless stated. The **rank exponent** $e_r$ is the slope of $\ln S^*$ against $\ln r$, computed over r16–r256 from non-edge points unless stated, so $e_r=\ln(\text{ratio})/\ln16$. For example, ratio 0.78 is $e_r=-0.09$ and ratio 1.25 is $e_r=+0.08$.
- One-step probe along the step: $f(t)=at+bt^2$, with $t^*=-a/(2b)$ the line-search minimum. $\kappa_u=2b/\bar S^2$ is the curvature along the step. It is written $\kappa_u$ so that it does not collide with the progress exponent $\kappa$ of eq. (1) below; the nonlinear draft writes it as $\kappa$.
- $p=\mathrm d\ln b/\mathrm d\ln\bar S$ near $\eta^*$, so $\kappa_u\propto\bar S^{p-2}$. A per-mode step on a fixed quadratic gives $p\ge2$ (`results/toy/theory/predictions.md` P2).
- $F$ is the floor, $F=L(T)-L(\text{drained})$, where the drained loss is taken after 500 more steps at $\eta/10$. $\nu=\mathrm d\ln F/\mathrm d\ln\bar S$. $q=F/\bar S^2$. $\beta=-\mathrm dL_{\rm drained}/\mathrm d\ln\bar S$ is the progress per e-fold of $S$. The ansatz is $\bar S^*=\sqrt{\beta/2q}$ (`docs/notes/shared_step_size.md` §2.1). $k_D$ is the eval-loss curvature along $D=BA_T-BA_{\rm drained}$.
- In eq. (1) of the invariance note, progress $\propto r^\beta S^{-\kappa}$ and floor $\propto r^\alpha S^\nu$, which give $S^*\propto r^{(\beta-\alpha)/(\kappa+\nu)}$ (eq. 2).
- $m$ and $N$ are the mean-path and noise cross terms of eq. (0). $\mathrm{SNR}_W=n/B_{\rm simple}$ for a batch of $n$, with $B_{\rm simple}=\operatorname{tr}C/\|\bar g\|^2$, and $\omega$ is the selectivity of that note.
- $s_m=(1-\beta_1)/(1+\beta_1)$, which is $1/19$ at $\beta_1=0.9$. $g=\bar S^*/\eta^*$.
- $\sigma_n$ is the label-noise standard deviation, $\alpha$ the teacher's singular-value exponent ($i^{-\alpha}$), and $x_\alpha$ the $\Sigma_x$ eigenvalue exponent ($i^{-x_\alpha}$).

## 2. Real-model targets

| quantity | target | source |
|---|---|---|
| $e_r$ of $S^*$ (Frobenius) | $-0.051$ (Llama), $-0.085$ (Qwen) | `sstar_rank_invariance.md` §1 |
| $e_r$ of $S_x^*$ | $-0.17$ to $-0.26$ (Llama, from $S_F$'s $-0.05$ and the fall of $\rho$) | `sstar_rank_invariance.md` §12 |
| ratio at $T=2000$ | Llama-3.2-1B 1.02; Qwen2.5-0.5B pretrained 0.79; gate R3 0.78 | `shared_step_size.md` §1.3–1.4; `results/toy/valid_h3/gate_table.txt` header |
| ratio against $T$ (Llama) | 0.59 / 0.66 / 0.78 / 0.95 at $T$ = 500 / 1000 / 2000 / 4000 | `results/e8_sstar_mechanism.json` `free_T4000` |
| $t^*(\eta^*)$ | 0.5–0.8 around $\eta^*$; 0.59 (Qwen gate); $t^*-\tfrac12\approx0.09$ (Qwen r16 / r256) | `shared_step_size.md` §3.1; `valid_h3/gate_table.txt`; `results/toy/theory/derivation.md` §3 |
| $p$ | **1.23 (r16) / 1.35 (r256)**, Qwen gate; **≈0.7–1.0** from fp32 ladders, $\kappa_u\propto\bar S^{-0.97\ldots-1.34}$ | `valid_h3/gate_table.txt` header; `shared_step_size.md` §3.1 (these disagree; §5) |
| $\nu$ | 0.86 (Llama), 0.98 (Qwen); per rank 0.76–0.95 / 0.89–1.09 | `sstar_rank_invariance.md` §1, §7 |
| $\kappa$ (progress exponent) | 2.06 (Llama), 1.17 (Qwen) | `sstar_rank_invariance.md` §7 |
| quarter-batch shift of $S^*$ | 0.59 | one of `sstar_rank_invariance.md` §1, `shared_step_size.md` §3.1, `derivation.md` §3/§6 (the linear draft cites these jointly) |
| $\mathrm d\ln S^*/\mathrm d\ln T$ | $-0.1$ (Qwen) to $-0.14$ (Llama) | as above |
| other Qwen gate targets | $g$ ratio 1.8; $L_{\min}$ ratio 0.98; SGD ratio 1.57 | `valid_h3/gate_table.txt` header |
| $c=\|BA\|^*/S^*$ (PoLoRA) | 111–134 | F4 |

## 3. Knob → behaviour

"Real" in the last column means the targets of §2. Exponents are of $S^*$ over r16–r256 unless a range is stated.

| knob | effect on $S^*$ | $S^*$ rank exponent | floor / $t^*$ / $p$ | reproduces real regime? |
|---|---|---|---|---|
| **Gradient noise** ($\sigma_n/\sqrt{\text{batch}}$; only this ratio matters when label noise dominates, F12) | $S^*$ rises as noise falls (toy F 0.0015 → 0.0059 at r16 between $\sigma_n=4$ and 0.125) (F5) | high noise: ≈0 to +0.14 (F1, F4); none: +0.34 polar (F1), +0.38 to +0.50 Adam (F13); very low ($\le0.008$ at batch 1024): ratio 2.3–3.7; intermediate: ratio 0.39–0.69 (F5). **rank_lr, `frob`:** $e_r(S_F^*)$ −0.02±0.05 (b16), +0.14±0.02 (b1024), +0.17±0.02 (exact); $e_r(S_x^*)$ −0.20±0.03 / −0.21±0.03 / −0.06±0.05 (F14) | high noise: $t^*$ 8–9 with $\beta_1=0.9$, ≈1 without; low noise: $t^*$ 0.55–0.60 (F5) | linear: sharing needs high noise and $t^*\approx0.5$ needs low noise, never both (F5). rank_lr at batch 16 matches the real $S_F$ / $S_x$ pair |
| **Batch at fixed label noise** | 4× smaller batch: $S^*\times$0.71–0.72 at T2000, 0.54–0.59 at T20000 (F2, F4) | polora_w: ratio ≈0.5 (b32) ↔ ≈2 (b256–1024) (F13); V7: 1.30→1.11 over b64→2048 (F16); rank_lr: $S_F$ goes from flat to +0.14 between b16 and b1024 (F14) | V7 $t^*$ moves toward the band only at large batch (F16) | batch shift matches the real 0.59 only at $T\gtrsim10^4$ (F2) |
| **Step map** | momentum $\times\sqrt{s_m}$ (F9) | normalized (polar / signSGD / polora / `frob`): ≈0 to +0.14; SGD: −0.11 (linear), −0.18 to −0.24 (CE); Adam: r4–64 fits near 0, but r16→64 falls 0.6–0.9× (F1, F4, F13, F15) | SGD: $t^*$ 0.5–0.8 at the stability edge; $p$ 1.8 (linear SGD), ≈0 (SGD-m, V7), 12 (SGD-m, linear) (F5, F7, F16) | normalized maps match the sign and size best; SGD-m ratio (real 1.57) unresolved (F16, F19) |
| **Teacher spectrum $\alpha$ / `teacher_k`** | | linear: $\alpha=0$ +0.4 to +0.7; $\alpha=0.5$ ≈0; $\alpha\ge0.75$ ratio 0.33–0.47; k4 0.82–0.90; k8–k16 1.04–1.39 (F4, F13). V7: $\alpha\le0.5$ ratio 2.2–3.9, via $\beta_{256}/\beta_{16}$ 3.3–4.5; $\alpha\ge1$ 0.77–1.4 (F16, F17). Power-law teacher in rank_lr: positive (F14) | flat teacher: floor share at $\bar S^*$ $\le0.05$ (F17); k8 raises r16 $t^*$ to 0.92 (F5) | linear MSE: $\alpha\approx0.5$ or k8–k16; tanh head: $\alpha\ge1$ |
| **$\Sigma_x$ anisotropy $x_\alpha$** | | $x_\alpha=0$: +0.3 to +0.4 (Adam linear), ratio 0.9–1.1 (V7); $x_\alpha=1$: ≈0 with noise; $x_\alpha=2$: ratio 1.7–2.4 via $q_{256}/q_{16}$ 0.16–0.23; linear $x_\alpha$ 1.5: ratio 1.4–2.2 (F13, F15, F16, F17) | $x_\alpha=0$: Q head $t^*$ 0.65–10 (progress-limited); $x_\alpha=2$: lowest V7 $p$ (1.13 / 0.88), $k_D$ ratio 0.25–0.36 (F16, F17) | $x_\alpha\approx1$ needed |
| **$A$ trained vs frozen** | small change (F1) | frozen: +0.02 to +0.11 more positive (linear polar, F1); ratio 1.92 over r16–r128 (ReLU CE, F11); ratio 3–4.7 at the rank ceiling (F10). rank_lr calibration: frozen random $A$ gives $S_x\approx S_F$ (F14) | frozen: $\kappa_u$ flat, $p=2.00$; trained: $p<2$ from erosion of $A$'s stiff-direction rows (F8, F19) | trained $A$ is needed for any $p<2$; $p$ still never reaches 1.2–1.4 in linear toys |
| **Momentum $\beta_1$** | $S^*\times\sqrt{s_m}$ (0.229 at 0.9, per-mode model) (F9) | raises the ratio (polar b64: 1.02 → 1.39) (F4) | $t^*-\tfrac12$ grows by ≈$1/s_m=19$; floor not stationary at $T=2000$ ($\tau_C\sim T$) (F6, F7) | real $t^*-\tfrac12\approx0.09$ is reached only at low noise (F5) |
| **Horizon $T$** | $S^*\propto T^{-0.1}$ (polar, no momentum, T3k–20k, F2); $T^{-0.24}$ (per-mode, F9) | toy F: +0.09–0.12 → −0.005 / −0.19 (T2000 → 8000, two seeds); low noise: ratio 2.8 → 3.65; rank landscape: more positive at T8000 (F4, F5, F18); one layer: ratio falls 1.50 → 1.33; D4: 0.63 → 0.81 to T2000, then 0.63 at T4000 (F20) | | $T$ exponent of $S^*$ matches −0.1 to −0.14 (F2); ratio-vs-$T$ trend matched by D4 to T2000 only |
| **Nonlinearity / state-dependent curvature** | | tanh head with $w_0=0$ (adapter builds the layer): ratio 1.1–1.3 ($e_r\approx+0.05$); dominant frozen base ($w_0\ge0.5$): 1.1–1.6; quadratic head: 0.77–1.4 (F16). Two-layer tanh at $d\le2048$: capacity-limited (F15) | $w_0=0$ tanh: $p$ 1.1–1.6, $t^*$ 0.5–0.6, $\nu$ 0.9–1.3; $w_0\ge0.5$: $p$ rises toward 2; quadratic: $p$ 1.6–2.6 (F16, F17) | $t^*$ and $p$ yes, ratio no (one layer) |
| **Depth / number of adapted layers** | | D2–D4 all pairs trained: ratio $<1$ (0.63–0.81); one trained pair of four: 1.04–1.23; D≥6: r256 jumps to a low-rate minimum, ratio 0.25–0.45. Deep linear Adam −0.03, deep tanh −0.20 (r4–64, T3000) (F15, F20) | D2–D4: $p$ 0.8–1.4, $t^*$ 0.50–0.59; $q_{256}/q_{16}$ 1.1–1.5 against 0.5–0.7 at one layer; cross-layer share of $k_D$ 0.65 at r256 (F20) | ratio, $t^*$, $p$ yes to T2000; late-$T$ trend no |
| **Normalization (RMSNorm after the adapted layer)** | | Adam: same as no norm (+0.03 / −0.06 at T3000) (F15) | PoLoRA V3: $p$ 2.00 / 1.64, ratio 0.67 (F16) | no |
| **Noise model** | | $C\propto\Omega\otimes\Sigma$ with steep $\Omega$: ratio 0.29–0.9; label noise with $\Omega=I$: 1.37; mult: 2.12 (F19) | aligned $C$: floor equilibrates, $t^*\to0.5$; r256 $p$ 1.05–1.62, r16 $p\approx2$; $\Omega=I$: $t^*\approx8$; output-isotropic $C$: $t^*$ 3.9 (F19) | $t^*$ yes, $p$ at one rank only |
| **Merged step held at $S$** (rank landscape) | | low-rank teacher: −0.05 to +0.05; full-rank flat teacher or T8000: +0.15 to +0.21 (F18) | selectivity $s$ falls ≈$r^{-0.3}$ (F18) | sharing yes; the $\omega$-to-$S^*$ link is weaker than eq. (5) predicts |
| **Rank near width / rank ceiling** | flat to $r\approx0.25$–$0.4\,d$, falls beyond; $S^*\propto d^{-0.8}$ (F3) | strongly positive at the rank-$r$ ceiling (ratio 3–4.7, growing with $T$) (F10) | | keep $r\ll d$ and off the ceiling |
| **Uninformative top direction / spike** | barely changes $S^*$ | none (y1 +0.005 against p1 0.000; spike 500 −0.03) (F1) | | neutral |

**CE LoRA toy: knob → LLM-comparison observable (F22).** These rows use different behaviours from the table above: the optimizer-comparison gaps and probes of the LLM scorecard. One knob is moved at a time from sweep G ($m=128$, $a=1.5$, $\beta=0.15$, $N=144$k, $r=16$, $k^*=16$, B128). Gap columns give $\Delta/\mathrm{KL}$ in % at each arm's tuned lr. They are WSD50 − linear (identity r side), cosine − linear (whitened), identity − whitened r side, merged − standard (Nyström, DiMuon). $\rho$ is $\rho(\sigma,h^{GN})$ at $t/T=1$, and the probe columns are medians over nys_mfro and dimuon_mfro and over modules $m_1$, $m_L$. The G row gives values; every other row gives the change from G, with a sign flip marked → (toward the LLM's sign) or ← (away from it). Cells are one seed. The rows marked 3s were re-run on seeds 0–2 and give the 3-seed change against the 3-seed G, with the per-seed signs of the gap in brackets. The paired seed sd of a gap at G is 0.04–0.15 pp.

| setting | WSD−lin | cos−lin | id−wh | merged Nys | merged DiMuon | $\rho$ end | $s_\pi$ | $\gamma_B$ |
|---|---|---|---|---|---|---|---|---|
| LLM target | −0.47 (Δ/CE) | +1.26 | −0.23 | −0.73 | +0.15 | +0.63 | −0.11 | 0.58 |
| G (3s): values | +0.12 (+++) | −0.19 (−−−) | +0.09 (+++) | −0.59 (−−−) | −0.06 (−−−) | −0.65 | −0.52 | 1.45 |
| $a$ 1 / 2 | +0.24 / −0.08 → | −0.14 / +0.38 → | −0.24 → / −0.47 → | +0.21 / −0.29 | +0.02 → / +0.11 → | +0.40 / +0.58 | −0.02 / +0.06 | −0.03 / +0.01 |
| $a$ 2 (3s) | −0.15 → (+−−) | +0.26 → (+++) | −0.41 → (−−−) | −0.06 | +0.12 → (+−+) | +0.40 | +0.06 | +0.03 |
| $\beta$ −1 / 0.5 | −0.44 → / +0.11 | −0.87 / +0.15 | +0.33 / −0.09 | −1.62 / +0.44 | −0.28 / −0.14 | −0.28 / +0.37 | +0.42 / 0.00 | −0.22 / +0.03 |
| $\beta$ −1 (3s; cosine and standard Nyström at the lr-grid edge) | −0.57 → (−+−) | −0.94 | +0.91 | −3.12 | −0.10 | −0.22 | +0.43 | −0.25 |
| $k^*$ 4 / 64 | +0.01 / −0.14 → | +0.24 → / −0.05 | −0.27 → / −0.13 | +0.63 ← / −0.52 | −0.04 / −0.21 | **+1.36 →** / −0.12 | +0.22 / +0.01 | +0.09 / −0.08 |
| $k^*$ 4 (3s) | −0.05 (+++) | +0.21 → (+++) | −0.25 → (−−−) | +0.62 ← (+++) | +0.02 (−−−) | **+1.43 →** | +0.27 | +0.09 |
| $m$ 32 / 512 | +0.37 / −0.18 → | +0.21 / +0.01 | −0.11 / +0.09 | +0.28 / −0.23 | −0.05 / −0.05 | +0.08 / −0.11 | +0.05 / +0.01 | −0.12 / +0.13 |
| $N$ 72k / 288k | −0.04 / +0.07 | +0.09 / −0.08 | +0.05 / −0.14 | −0.60 / +0.34 | +0.05 → / −0.02 | −0.06 / +0.10 | +0.07 / 0.00 | −0.05 / +0.09 |
| $\tau_{\max}$ 1 / 4 | realizable teacher (KL → 0.003, gaps ±3–15 pp) / +0.01 | — / +0.19 | — / −0.12 | — / +0.31 | — / +0.03 → | +0.08 / −0.13 | 0.00 / +0.03 | −0.21 / +0.05 |
| zipf 0.5 / 1.5 | +0.21 / +0.03 | 0.00 / +0.15 | −0.13 / −0.08 | +0.43 / +0.13 | −0.03 / −0.05 | +0.05 / +0.09 | −0.04 / +0.12 | +0.18 / −0.01 |
| align 0.5 / 1 | +0.13 / +0.15 | +0.15 / +0.13 | −0.19 → / −0.16 → | +0.70 ← / +0.68 ← | +0.02 → / +0.03 → | +0.36 / +0.39 | +0.22 / +0.23 | +0.14 / +0.09 |
| depth $L=4$ | +0.17 | +0.04 | −0.12 | +0.49 | −0.05 | −0.12 | +0.12 | −0.02 |
| two-part teacher $f_{\rm flat}$ 0.3 / 0.7 | +0.34 / +0.18 | −0.09 / −0.02 | −0.28 → / −0.22 → | +0.24 / +0.35 | +0.08 → / +0.05 → | −0.25 / −0.28 | +0.08 / +0.10 | −0.06 / −0.05 |
| output exponent $\epsilon$ 1.5 / 3 | −0.06 / +0.04 | +0.11 / +0.19 | −0.23 → / −0.21 → | +0.10 / +0.04 | +0.04 → / −0.01 | −0.21 / −0.26 | −0.35 / −0.50 | −0.15 / −0.17 |
| $a$ 2 + $k^*$ 4 (3s) | −0.02 (+++) | +0.21 → (−++) | −0.65 → (−−−) | +0.55 (−−−) | +0.05 (−−−) | +1.12 → | +0.08 | +0.05 |
| $k^*$ 4 + $\beta$ −1 / $a$ 2 + $\beta$ −1 (1 seed; nys_mfro and standard Nyström at the lr-grid edge) | +0.22 / +0.11 | −0.08 / −0.44 | −0.63 → / −0.28 → | −13.3 / −2.30 | −0.01 / +0.68 → | +1.23 → / −0.34 | +0.27 / +0.32 | +0.11 / −0.06 |

- Only $k^*=4$ (a teacher of lower rank than the adapter) makes $\rho$ positive in both arms and both modules. At 3 seeds it is +0.78 at the end and +0.79 at $t/T=0.25$, against the LLM's +0.63 / +0.83. It keeps $\rho>0$ when combined with $a=2$ or $\beta=-1$. Alignment, $a=2$ and $\beta=0.5$ raise $\rho$ by 0.4–0.6 but leave the median ≤ 0 (−0.25 at $a=2$ over 3 seeds). The two-part teacher, the output exponent and $\beta=-1$ lower it.
- The identity-vs-whitened r-side gap (T2) takes the LLM's sign under $a=2$, $k^*=4$ and their combination (3 seeds, −−− in each), and at one seed under $a=1$, alignment, the two-part teacher and the output exponent.
- No knob flips WSD − linear robustly: $\beta=-1$ gives −0.44 with seed signs −+−, and $a=2$ −0.02 with +−−. Cosine − linear takes the LLM's sign under $a=2$ / $k^*=4$, but at +0.02 to +0.07% $\Delta/\mathrm{KL}$ it is 20–60 times smaller than the LLM's +1.26% $\Delta/\mathrm{CE}$, so the size is not matched.
- The DiMuon merged-rule gap stays within ±0.12 pp of G under every knob except $\beta=-1$ (−0.28; its combinations sit at lr-grid edges) and $k^*=64$ (−0.21, one seed). The paired seed sd is 0.08 pp.
- $\gamma_B$ is 1.2–1.6 in every trained cell. The output exponent lowers it at the init to 0.74 / 0.87 ($\epsilon=3$; `gamma0_ab`), but during training it rises back to 1.26. The output-side power $p_B$ of $m_L$ stays at 1.0–1.4 for nys_mfro and 0.6–0.9 for dimuon_mfro (LLM 0.26).
- Rank ratio $k^*/r$ (F22 *rank ratio*, 3 seeds): $\rho$ at the end depends on $k^*/r$ alone across a $k^*$ sweep and an $r$ sweep (+0.70 to +0.76 at $k^*/r\le0.25$, +0.01 / +0.10 at 0.5, −0.75 to −0.97 at 0.75–1). The identity − whitened r-side gap is −−− in every cell with $k^*/r\le0.25$. At a fixed teacher ($k^*=4$) it shrinks as $r$ falls toward $k^*$ (−0.25 / −0.16 / −0.06% at $r$ = 32 / 16 / 8). Along $k^*$ at $r=16$ it is not monotone ($k^*=12$: −0.12%, −−−, between +0.02% at 8 and +0.09% at 16).

**Floor laws [measured].** $F=\ell\operatorname{tr}C/4$ and $F=\tfrac14\operatorname{tr}(JC)$ hold to ≤5% at small $\ell\lambda_{\max}$ for every step map tried (F9, F10b). $\nu$ is 1.0–1.17 per-mode (F9), 0.82–1.58 in toy F (F6), 0.9–1.3 for one tanh layer and 0.61–1.00 at D4 (F17, F20). A 5-parameter fit of eq (1) to $L(T)$ alone gives ν 3–4 in the D4 toy because it assigns the turn-up of the drained loss above $S^*$ to the floor; the measured $F$ there has ν 0.6–1.1 (F23). The real values are 0.86 (Llama) / 0.98 (Qwen), so the toys' $\nu\approx1$ agrees with them.

**Rules that predicted correctly across families.**
1. $p<2$ needs curvature that changes with the trained state or the factor state (P2). A nonlinear head counts only when the adapter moves the preactivations by $O(1)$ (F16). In linear toys the only source is erosion of $A$'s rows (F8, F19).
2. $t^*(\eta^*)\to\tfrac12$ needs the floor to equilibrate within $T$. Anisotropic inputs with a nonlinear head do this (F16), as does noise aligned with a steep output curvature (F19). Without momentum, $t^*\approx1$ (F7).
3. A rank-free $S_F^*$ needs gradient noise (F1, F14). Without noise, normalized linear toys give $e_r\approx+0.17$ to +0.5, and the feature change $S_x^*$ is closer to flat (F14).
4. One adapted layer gives ratio $>1$. Several jointly trained pairs give ratio $<1$ (F20). Predict the ratio from $\sqrt{\beta/2q}$: $\beta$ moves with the teacher spectrum, and $q$ with the input spectrum and depth (F17).
5. In linear toys the ladder is a deterministic function of the spectra, batch, noise and rank. `--meanflow` predicts $S^*$ to 0.84–1.09 (F6), and the frozen-A signSGD theory predicts it with no fitted parameters (F12).

## 4. Families

Each family below is one toy (or a few closely related runs) with its files and verdict.

**Linear toys.** `lora_playground/toy/linear.py` is the former `scripts/toy/mse_lora_toy.py`; the same seed gives the same trajectory. Its population is $x\sim\mathcal N(0,\Sigma_x)$, $\Sigma_x\propto i^{-x_\alpha}$, teacher $D^*\propto i^{-\alpha}$, and student $W_0+BA$ with $B_0=0$. The defaults are $d=1024$, batch 64, $\alpha=0.5$, $x_\alpha=1$, $\sigma_n=4$, $\beta_1=0$. The step maps are `polar`, `polora` ($\rho=\eta/(\sigma_{\max}A+\sigma_{\max}B)$), `signsgd`, `sgd` and `frob`. Several runs are duplicates at the same seed with diagnostics added, and each is counted once: `y0=x0=q0`, `y1=x1=u1≈u6`, `y2=x2`, `y3=x3=u3`, `cal/q1≈cal/F0` (at $T\le2000$), and `mech/pq*`, `mech/drop*` = `cal/F1`, `F4`, `v0`.

**F1. Polar and signSGD without momentum** (`results/toy/{p1,p2,p3,y0–y3,w1–w8,u5,v0,v1}_*.json`). Setting: $T=3000$, $r\in\{4,16,64,256\}$; `u*`, `w*` and `y*` have one uninformative top direction. Question: is $S^*$ rank-free on a linear landscape? Outcome:
- With noise and $A$ trained, $e_r$ is between 0.000 and +0.017 (p1, p3, y1, y3), and seeds w1 / w2 give −0.043 / +0.014. With $A$ frozen, $e_r$ is +0.022 (p2) and +0.106 (y2); y0 gives −0.035.
- Noise-free stepping gives **+0.341** (v1, ratio 2.58) for polar with $A$ trained, and +0.040 (v0) and +0.010 (w6) for signSGD.
- Batch 16 gives +0.058 (w4) and $T=6000$ gives +0.018 (w3).
- $\eta^*$ falls with rank in every run (exponent −0.15 to −0.50), and r4 sits below the plateau.

Verdict: sharing in this toy needs the noise floor.

**F2. Long horizon** (`results/toy/z_polar_long_r{4,16,64,256}_b{16,64}.json`, as y1 with $T=20000$). Outcome:
- $e_r$ is +0.028 (b64) and +0.038 (b16).
- $S^*_{b16}/S^*_{b64}$ is 0.54–0.59 at T20000, against 0.37–0.44 at T3000.
- $\mathrm d\ln S^*/\mathrm d\ln T$ over T3k–20k is −0.095 (r16) and −0.117 (r256).

Verdict: the batch and horizon dependence matches the real model only at $T\gtrsim10^4$.

**F3. Width and rank near $d$** (`rs_d512.json`, `rs_d1024.json`, `rc_d2048.json`, `ba_norm_polar.json`). Outcome:
- $S^*$ is flat to $r\approx0.25$–$0.4\,d$; for example $d=2048$ gives 0.00142 (r16), 0.00154 (r64), 0.00153 (r256), then 0.00104 (r1536).
- $S^*\propto d^{-0.8}$ at fixed rank.
- $\|BA\|_F$ at the optimum is 0.179 / 0.171 / 0.182 at r16 / 64 / 256, as flat as $S^*$.

The commit's fitted $r_c/d$ was not reproduced.

**F4. Calibration screen** (`results/toy/cal/`, $T=2000$; chose "toy F" = polora, $\beta_1=0.9$, batch 1024, $\sigma_n=4$, $\alpha=0.5$, uninformative top 1). Outcome:
- Steep teachers give low ratios: polar $\alpha$ 1 / 1.5 give 0.78 / 0.47, and polora $\alpha$ 1 / 0.75 give 0.33 / 0.45.
- Momentum raises the ratio (v0 1.02 → w0 1.39).
- SGD gives 0.74 ($e_r=-0.106$; `F4_sgd_nomom`, `q1s2_sgd`).
- Toy F over 5 seeds gives 1.28–1.48 (`cal/summary_ba_vs_s.json`). Over horizon it gives 1.32 / 1.30 / 1.03 / 0.92 at T1000 / 2000 / 4000 / 8000 (`cal/F0_s0_T8000.json`).
- $c=\|BA\|^*/S^*$ is 180–190 against the real 111–134. Its r256/r16 ratio is 0.97–1.02 up to T2000.
- The quarter-batch shift (`F2` vs `q1`) is 0.71 / 0.72.

**F5. Regime gate on toy F** (`results/toy/valid/readout_gate.txt`, gate in `scripts/toy/valid_gate.py`). R1 is $0.5<t^*(\eta^*)\le0.75$ at both ranks with $t^*$ monotone; R2 is $1\le p\le1.6$ at both ranks. Outcome:
- R2 fails in all 13 runs ($p$ 1.62–12).
- R1 passes only for $\sigma_n\le0.25$ at batch 1024. There the ratio is 2.3–3.7 and r16 has learned only 0.56–0.59 of the reducible loss.
- At $\sigma_n=4$, $t^*$ is 8.5 / 9.2 and the ratio 1.47.
- Variants k8, $x_\alpha$ 0.5 and $\alpha$ 1 fail R1.

Verdict: in the linear toy, $t^*\approx\tfrac12$ and sharing are mutually exclusive.

**F6. P1 and mean-flow predictor** (`valid/readout_p1.txt`, `valid/readout_mpl.txt`). Outcome:
- The identity $t^*-\tfrac12=D/(2b)$ is exact in all 6 rows.
- The closed form $\nu\tau_C/(2\omega_{\rm eff}s_mT)$ misses by 2–10×. For example, toy F r256 measures 12.0 against a predicted 38.9, with $\tau_C=5293$ steps.
- `--meanflow`, built from spectra only, predicts $S^*$ to 0.84–1.09 at every rank, and the ratio as 1.28 / 0.62 / 3.53 against measured 1.47 / 0.69 / 2.99.

**F7. Mechanism readouts** (`results/toy/mech/readout_{frozen,claimB,pq,mpl_L0free}.txt`; runs F, v0, sgd at $T=2000$ with `--pq_probe`). Outcome:
- Without momentum (v0) the run is state-frozen: per-bin vertex 0.86–1.15, $S_{\rm vert}/S^*$ 0.97–1.02, $t^*$ 0.77 / 1.14 / 1.02.
- In F, $S_{\rm vert}/S^*$ is 7.8–9.8 and $t^*$ 8.3–11.0.
- $p$ is 1.94–2.12 in F and v0, and 1.77–1.79 in sgd.
- The drop test gives $\kappa_{\rm drop}$ 3.2–3.8 against the stationary-noise $\kappa_{\rm noise}$ 0.07–0.13, which is 25–50× smaller.

**F8. Factor-state channel** (`results/toy/theory/fs_*.log`, `theory/search_regime.json`). Outcome:
- On a fixed quadratic with a per-mode step, $\min p$ is 2.000 over 152 random quadratics.
- The LoRA step lowers $\kappa_u$ with $\eta$ (fs_r16: 24.6 → 12.9, as $\|A\|_F$ goes 4.02 → 2.94). Freezing $A$ makes it flat (15.97 → 15.61).
- $p$ is 1.63 (r16) and 1.84–1.88 (r256), from `derivation.md` §4a.

Verdict: $p<2$ comes only from erosion of $A$'s rows.

**F9. Per-mode normalized-step central flow** (`results/toy/normstep_cf/`, 300 modes). Outcome:
- $F=\ell\operatorname{tr}C/4$ holds to 0–5%.
- $\beta_{\rm p}=\nu F^*$ holds to 0.88–1.30.
- $\nu$ is 1.00–1.17.
- $S^*_{0.9}/S^*_{0}=0.229=\sqrt{s_m}$.
- $S^*\propto T^{-0.24}$, and 4× tr C gives $S^*\times0.62$.

**F10b. Step-response floor estimator** (`results/toy/step_response_floor/{nonpolar,polar,rowconc}.log`). Outcome:
- $F_{\rm true}/(\operatorname{tr}JC/4)$ is 0.979–1.000 at $\ell\lambda_{\max}=0.05$, 0.70–0.82 at 1.5, and 0.08–0.28 with negative-curvature modes.
- When 90% of tr C is on one row, the estimator holds (0.89–0.98) while $\ell\operatorname{tr}C/4$ over-predicts 1.6×.

**F10. Rank-$r$ ceiling, frozen $A$** (`sstar_toy_m256_r{16,128}`, `scripts/toy/toy.py frozenA_cpu`, $d=256$, full-rank teacher). The ratio $S^*_{128}/S^*_{16}$ is 3.00 → 4.65 over $T$ = 250 → 4000, with r16 on its rank-16 optimum. Verdict: this is the gate failure of `shared_step_size.md` §4.1.

**F12. Frozen-A signSGD with exact quadratic** (`results/toy/m1–m4`, `scripts/toy/toy.py linear --opt signsgd`, $A$ frozen without `--train_A`). Outcome:
- $e_r$ over all ranks is +0.16 to +0.33. Over r16–256 it is ≈−0.04 to 0, and r4 carries the slope.
- m4 (batch 1024, $\sigma_n=16$) matches m2 (batch 64, $\sigma_n=4$) to ≤3%, so only $\sigma_n/\sqrt{\text{batch}}$ matters.
- The parameter-free theory (`scripts/toy/mse_signsgd_theory.py`, `m2_theory_corr.log`) gets $\eta^*$ within 4%, $S^*$ within 7% and the exponents (+0.134 against +0.158). It over-predicts r64 by 35% in m4.

**F13. Linear with momentum on every map** (`scripts/toy/toy.py shared`; $\beta_1=0.9$, $\sigma_n=0.1$, batch 32). Outcome:
- Wide Adam at $d=4096$ gives $e_r$ −0.05 / −0.02 / +0.05 over r4–64 (base / seed 1 / batch 8). Its $S^*$ falls 0.68× / 0.60× / 0.88× from r16 to r64. polora_w gives −0.12 with a 0.38× fall (`wide_*_d4096_a0.5*.json`).
- A flat teacher gives +0.71 (Adam) and +0.40 (SGD) (`ladder_d1024_*_a0.0.json`). No label noise gives +0.38 to +0.50 with $\eta^*$ rank-free (`scan4_adam_*_n0.0.json`).
- In `rd_polora_d1024_*`, batch 32 gives ratio 0.51–0.57 while batch 256 / 1024 give 2.74 / 1.94–2.13. The gradient noise/signal of $G_B$ is 7.6 / 9.3 at b32 against 3.5 / 4.1 at b1024 (`rd_gnoise_*`).
- Probe on `probe_wide_adam.jsonl` (`scripts/toy/probe_readout.py`): $N$/signal is 0.48–0.49 (real AdamW 0.48), and $S^*_{\rm pred}/S^*_{\rm grid}$ at r4 / 16 / 64 is 0.49 / 0.58 / 0.73 with $\beta$ from the $\eta^*$ swap arm. It is 0.72 / 0.73 / 0.80 with $\beta$ = drop of $(L-F_{\rm ema})$ between the 0.5× and 2× runs per unit $\ln\bar S$ and $q=F_{\rm ema}/\bar S^2$ at $\eta^*$. That is the $\sqrt{\nu/2}\approx0.69$–0.80 low bias expected for $\nu\approx1$ (F17) (coordinator re-derivation).

**F14. Which step measure is rank-free: $S_F$ or $S_x$** (`results/toy/rank_lr/k2_xa1.5_seed{0,1,2}.json`; `lora_playground/toy/experiments/rank_lr.py`, run via `scripts/toy/toy.py rank_lr`).
- Setting: linear toy with `--opt frob` (polar factor directions, merged step rescaled to $\|U\|_F=S$). $d=256$, `teacher_k` 2, $A$ trained, $x_\alpha=1.5$, $\sigma_n=1$, $\beta_1=0.9$, $T=1000$, 25 values of $S$ in $[10^{-3},10^{-1}]$, $r\in\{4,8,16,32,64\}$, batch 16, 1024 and exact gradient.
- $S^*$ is the vertex of the **last-tenth mean** loss. A constant-$S$ normalized step oscillates on an exact gradient, so the final-iterate loss cannot be used there. $S_x^*$ is the run mean of $S_x$ at that optimum. Exponents are over r4–64 (the `exponents` field), given as mean ± standard error over 3 seeds. No point sits at a grid edge.

| batch | $e_r(S_F^*)$ | $e_r(S_x^*)$ | per seed $S_F$ / $S_x$ |
|---|---|---|---|
| 16 | −0.02±0.05 | −0.20±0.03 | −0.086, −0.050, +0.089 / −0.269, −0.168, −0.176 |
| 1024 | +0.14±0.02 | −0.21±0.03 | +0.165, +0.093, +0.148 / −0.158, −0.247, −0.215 |
| exact | +0.17±0.02 | −0.06±0.05 | +0.202, +0.174, +0.139 / +0.023, −0.043, −0.144 |

- $B_{\rm simple}$ at the optimum is 1.3–3.2×10⁴ at batch 16 and 5.3×10⁴–1.8×10⁵ (about 10⁵) at batch 1024. So batch 1024 is still below the critical batch.
- Calibration: frozen random $A$ gives $S_x\approx S_F$, and a power-law teacher gives a positive $S^*$ exponent.
- Verdict: with gradient noise, $S_F^*$ is the near-rank-free quantity and $S_x^*$ falls as $r^{-0.2}$. This matches the real model ($S_F$ −0.05; $S_x$ −0.17 to −0.26). Without noise, $S_x^*$ is the flatter one, which is µA's invariant (arXiv 2602.06204). That side is weaker, because one seed gives −0.144.

**Nonlinear and cross-entropy toys.**

**F15. Single-matrix CE, two-layer tanh and deep linear, with Adam / SGD / signSGD** (`scripts/toy/toy.py shared_ce`, `shared_cenorm`, `shared_nl`, `shared_deep`; outputs at the top level of `results/toy/`). Readout: `scripts/toy/toy_exponents.py`.
- CE Adam gives $e_r$ +0.03 at T3000 (RMSNorm, $d=2048$, `cenorm_adam_d2048.json`; −0.04 in `abl_A0`). No norm gives −0.06 (`abl_A1`). A flat teacher gives +0.14 (`abl_A4`). Isotropic $\Sigma_x$ gives −0.55, a failed calibration (`abl_A3`).
- SGD gives −0.18 to −0.24 for $T\ge1000$ (`c2s*`, `c6*`), and SGD without momentum gives −0.19 (`c5_sgd_nomom`). signSGD with momentum gives −0.07, batch 1024 gives −0.04 (`c11`), and frozen-A signSGD gives +0.01 (`c13`).
- $\eta^*\propto r^{-0.3\ldots-0.66}$ throughout.
- Two-layer tanh: PoLoRA-w $d=512$ gives +0.27 to +0.34 (`nl1_polora_w_d512_a0.5.json`), and Adam $d=2048$ gives +0.07 → +0.29 (`nl_wide_adam_d2048_a0.5.json`). The slope-ratio gate fails (0.42–0.50 against the real 0.7–0.9) because the low ranks are capacity-limited.
- Deep linear Adam gives −0.03 (`deep_adam_d4096_a0.5.json`). Deep tanh gives +0.03 → −0.20 over T100–3000 (`deep_tanh_d4096_a0.5.json`).
- Mechanism readouts are in `shared_step_size.md` §4.2 and were not re-derived.

**F11. Frozen-$A$ ReLU CE** (`scripts/toy/toy.py nn_relu`, `results/toy/nn2_r{16,128}_{a,b}.json`). $\bar S^*$ is 0.056 (r16) and 0.108 (r128), a ratio of 1.92 ($e_r=+0.31$).

**F16. Nonlinear-head regime search: H2 and single-layer fan-out** (`scripts/toy/toy.py nonlinear_h2`, `results/toy/valid_h2/{gate_table,mech_table,PREDICTIONS}.txt`; `results/toy/fan/{V7,Q}_*.json`, grids in `scripts/toy/fan/grid_*.txt`, readout `scripts/toy/fan/readout.py`). V7 is the `mlp` tanh head with CE, $w_0=0$, dnorm 32, $\alpha=1.5$, $x_\alpha=1$, PoLoRA $\beta_1=0.9$, batch 1024, $T=2000$. Q is the same with `--act id --loss mse`.
- V1–V4 (small adapter on a large base): the curvature equals its value at $BA=0$ to within 3%, and the runs fail R1 and R2.
- V7 (seeds 0–2) passes R1 and R2: $t^*$ 0.51–0.57, $p$ 1.13–1.54. It fails R3 with ratio 1.14–1.29 (real 0.78), and its $g$ ratio is 1.89–2.33.
- $p$ rises with $w_0$ (r16: 1.43 / 1.58 / 1.78 at $w_0$ = 0.1 / 0.25 / 0.5).
- The fall of $\lambda_{\max}$ is $-0.15$ to $-0.64$ per e-fold of $\bar S$, against $-1.05$ needed for edge pinning, so edge pinning is refuted.
- SGD-m on V7 gives ratio 1.04 / 1.34 (real 1.57) with $p\approx0$.
- Batch (V7 seed 1): ratio 1.30 / 1.24 / 1.23 / 1.11 at 64 / 256 / 1024 / 2048 (`V7_batch64_s1.json`, `V7_b256_s0.json`, `V7_s1.json`, `V7_batch2048_s1.json`). Quadratic ablation: 1.25 / 0.94 (`V7quad_batch{64,2048}_s1.json`).
- Fan-out:
  - The ratio is 0.77–1.4 for V7 at $\alpha\ge1$, $x_\alpha\le1$ and for most Q settings. The V7 median is ≈1.15, never 0.78.
  - The ratio breaks under a flat teacher (2.5–3.9) or a steep input ($x_\alpha=2$: 2.2).
  - $p$ is set by the head: tanh-CE 1.1–1.9, Q 1.6–2.6.
  - $b_{256}/b_{16}$ at matched $\bar S$ is 0.14–0.29 (V7) and 0.81–0.95 (Q).
  - $t^*$ is 0.5–0.6 in every V7 setting.
  - With signal on the stiffest inputs (offset 0), Q gives 0.61 and V7 gives 1.69.

**F17. Drain runs: ansatz, floor geometry, progress dimension** (`results/toy/fan/{dr,fl,fl2,rv}_*`, `scripts/toy/fan/{ansatz_check,floor_readout}.py`; `dr`, `fl` and `fl2` are the same runs). The V7 CE-tanh drain test (`results/toy/drain/V7_*`) gives ratio 1.29 / 1.22 at $x_\alpha=1$ and 2.24 / 2.03 at $x_\alpha=2$, with floor $L-L_{\rm drained}$ 0.015–0.028.
- $\sqrt{\beta/2q}$ tracks the measured ratio over 0.9–2.6 in 13 settings.
- There are two breaking routes. A flat teacher raises $\beta_{256}/\beta_{16}$ (3.26–4.50). A steep input lowers $q_{256}/q_{16}$ (0.16–0.23) through $k_D$ (0.25–0.36), while $(\|D\|/\bar S)^2$ ratio stays at 0.49–0.64.
- The absolute $\bar S^*$ is predicted low (e.g. 0.036 against 0.052 at r16) because $\nu$ is 0.9–1.3, not 2 [inferred: bias $\sqrt{\nu/2}$ = 0.69–0.80, against the measured 0.69 / 0.78].
- Progress dimension (`rv_*`): $k=4$ directions keep 0.69–1.03 of the progress where sharing holds. Under a flat teacher, r256 keeps 0.06–0.10 at $k=4$. At $k=16$ it keeps 0.21 / 0.22 (median of the 3 rate pairs below $\eta^*$), or 0.28 / 0.33 on the pair just below $\eta^*$ (the value in `shared_step_size.md` §4.3). Over all pairs below $\eta^*$ the range is 0.18–0.49 (`rv_V7_al0.5_xa0.0_s{1,2}_r256.json`, `fluct.river.loss_frac["16"]`).

**F18. Rank landscape with merged step held at $S$** (`scripts/toy/toy.py landscape`, `results/toy/rank_landscape/`; $H=\Sigma_x\otimes\Sigma_o$, noise $\sigma^2H$, rank-8 teacher). Outcome:
- $e_r$ over $r\ge8$ is −0.054 to +0.050 (d128 variants), +0.10 / +0.14 for `d512`, and +0.15 to +0.21 for a full-rank teacher with `wstar_alpha` 0.2, or at T8000.
- $q_{\rm rand}=R$ exactly, which is (F1) of the invariance note.
- The selectivity $s$ falls ≈$r^{-0.3}$ (`d128_noisy`: 3.16 → 1.07 over r4–128) while $R$ goes 0.048 → 0.038.

**F19. Gradient-noise-model toy H3** (`scripts/toy/toy.py noise_h3`, `results/toy/valid_h3/{gate_table,predictions}.txt`; linear, $H=\Omega\otimes\Sigma$, PoLoRA, batch 1024). Outcome:
- Label noise with $\Omega=I$ (N0) gives $t^*$ 8.1 / 9.9 and ratio 1.37.
- $C\propto\Omega\otimes\Sigma$ with steep $\Omega$ (N4, N4n1, N4w2, Sw2c0*) brings r16 $t^*$ to 0.51–0.79, with ratio 0.29–0.90. Output-isotropic noise (N4i) leaves $t^*$ at 3.9.
- R2 never passes at both ranks (0 of 33 rows): r256 $p$ reaches 1.05–1.62 while r16 stays at 1.54–2.09.
- $p<2$ comes from $A$'s rows drifting onto flat $\Sigma$ directions. The $\Sigma$-weighted value goes 1.25 → 0.6 at r16, while the output mix of the $B$ step is flat in $\eta$. This is P2 channel 1.
- The $g$ ratio is 2.7–4.0. The SGD-m arms are at the grid edge, and N2 (heavy-tailed) has no result (`N2_heavy_nu3_s1.log`).
- Low-rank-teacher variants (`results/toy/p1/`, uninformative top 16 or 64, $T=4000$) give ratio 1.4–2.2 and $e_r$ +0.13 to +0.28. `U16x15`, `U64x1` and `U64x15` cannot be read (optimum at the lowest lr).

**F20. Deep residual toy** (`scripts/toy/toy.py deep`; `results/toy/fan/{fine,fineT4k,deep,deepT4k,xp,dfl}_*`, `results/toy/kdsplit/`; $d=512$, V7-like layers, PoLoRA per pair, 5 seeds in `fine_*`).

| setting | ratio at $T$ = 500 / 1000 / 2000 (/ 3000 / 4000) | $p$ r16 / r256 | $t^*$ r16 / r256 |
|---|---|---|---|
| D1 | 1.50 / 1.43 / 1.33 | 1.49–1.63 / 1.23–1.54 | 0.52–0.63 / 0.66–0.75 |
| D4, all pairs trained | 0.63 / 0.69 / 0.81 / 0.67 / 0.63 (log sd 0.25–0.35) | 0.80–1.16 / 0.97–1.41 | 0.50–0.54 / 0.53–0.59 |
| D4, one trained pair | 1.23 / 1.11 / 1.04 | 1.61–1.68 / 1.37–1.44 | 0.64–0.70 / 0.89–1.02 |
| D4, round-robin | all seeds 0.69 / 0.63 / 0.96; edge seeds excluded 0.74 / 0.80 / 1.02 (seed 1 at a grid edge at every $T$, seed 3 at T1000) | 1.03–1.27 / 1.08–1.52 | 0.50–0.55 / 0.54–0.59 |
| D2 (1 seed) | 1.27 / 0.90 / 0.86 / 0.88 / 0.92 | 1.12–1.28 / 1.19–1.29 | 0.50–0.51 / 0.57–0.60 |
| D6–D12 | 0.25–0.92 at T2000; $\eta^*$ ratio 0.06–0.14 in 4 of 5 runs | 0.91–0.99 / 1.67–1.84 | |

- In one layer $q_{256}/q_{16}$ is 0.52–0.73. In four layers it is 1.10–1.45, with $k_D$ ratio 1.27–1.61 (`deep_floor_readout.py dfl_*`).
- The cross-layer share of $k_D$ is 0.65–0.66 at r256 against 0.30–0.47 at r16 (`kdsplit/D4_xa1_s*`).
- Cross/self gradient coupling is higher at r256 in 12 of 12 cells (`xp_D4_*`).
- Verdict: joint training of several pairs is the ingredient that gives ratio $<1$ and its early rise [inferred chain via $q$]. Round-robin per seed at T500 / 1000 / 2000: [0.52 0.83 0.75 0.58 0.79], [0.36 0.58 0.38 1.04 0.79], [0.72 1.45 0.96 0.84 0.85]. The late-$T$ approach to 1 is not reproduced.

**F21. Rank dependence of the constant of the floor relation, $c=F/(\tfrac S4N)$** (`results/toy_cslope/deltas.json`, sensitivity `deltas_offset{-2,-1,1}.json`; readout `python scripts/toy/toy.py cslope`, `lora_playground/toy/experiments/cslope.py`; runs `scripts/toy/cslope_runs.sh` on top of `results/toy/rank_floor/`).
- Setting: the F14 toy (`rank_noise`, $d=256$, `teacher_k` 2, $x_\alpha=1.5$, $\sigma_n=1$, isotropic label noise, $\beta_1=0.9$, `frob` merged step held at $S$, 25 values of $S$), $r\in\{4,\dots,64\}$, 10 seeds per configuration.
- $F=L_T-L_{\rm drain}$, with the drain running 1000 steps at $S/10$. $N=\mathbb E\langle\xi,u-\bar u\rangle$ is measured at the drained state with the buffer resampled.
- $S_1$ is the grid point at the shared $S^*$ (the geometric mean over ranks), and $S_2=1.468\,S_1$, against Llama's $0.051/0.036=1.417$.
- The c-slope is $s_c=\Delta\ln c/\Delta\ln S$. The gap is $\delta=s_c(64)-s_c(4)$, a rank ratio of 16, and its SE is the standard error over seeds. Calibration requires $F,N>0$ and $\nu\in(0.5,2)$ in every cell.

| configuration | $\delta\pm$SE | $c$ at r4 → r64 (at $S_1$) | calibration |
|---|---|---|---|
| polar, T4000, b16 | +0.31 ± 0.11 | 1.85 → 0.70 | pass |
| polar, T4000, b16, $x_\alpha=1.0$ | +0.11 ± 0.07 | 1.90 → 1.09 | pass |
| polar, T4000, b16, $d=512$ | +0.23 ± 0.09 | 1.47 → 0.42 | 1 cell ($\nu=2.04$) |
| polar, T4000, b1024 | +0.12 ± 0.11 | 3.91 → 1.73 | pass |
| polar, T1000, b16 | +0.14 ± 0.08 | 2.64 → 1.25 | pass |
| polar, $\beta_1=0$, T1000, b16 | −0.23 ± 0.05 | 0.62 → 0.28 | 1 cell ($\nu=0.46$) |
| normalised SGD on factors, T4000, b16 | −0.47 ± 0.15 | 1.93 → 1.15 | fails: r64 $\nu$ 0.0–0.46 in 9 of 10 seeds |
| normalised SGD on factors, T1000, b16 | −0.26 ± 0.06 | 2.94 → 1.99 | fails at r32–64 |

- Moving $S_1$ by −2 to +1 grid points changes the polar T4000 b16 $\delta$ to +0.09 to +0.31, and the $x_\alpha=1.0$ $\delta$ to +0.11 to +0.15. The sign is stable and the size is not.
- $c$ falls with rank in every configuration, as on Llama (2.04 → 1.48, r16 → r256). The polar step with momentum gives $\delta>0$, while $\beta_1=0$ and normalised SGD give $\delta<0$.
- Normalised SGD does not restore a rank-free $c$ here. Its r64 floor is nearly flat in $S$ at every placement tried, and why is not established.

Verdict: with momentum, the polar toy gives $\delta$ of +0.1 to +0.3, against Llama's $0.06\pm0.19$. The configurations scatter by about 0.2, comparable to their SEs, and the sign depends on the step map.

**F22. CE LoRA teacher-student toy: teacher input alignment, LLM scorecard rows T1–T7** (`scripts/toy/lora_teacher_ce_harden.py`, knob `--teacher_input_align` in `scripts/toy/lora_teacher_ce.py`, CPU test `tests/test_toy_ce_teacher_align.py`; records `results/lora_teacher_ce/harden/`, report `results/lora_teacher_ce/harden_summary.txt`; scorecard rows `harden_rows` in `scripts/toy/toy_llm_scorecard.py`).
- Setting: sweep G of the CE toy ($m=128$, $a=1.5$, $\beta=0.15$, $N=144{,}000$, $r=16$, batch 128, $T=1125$), Blackwell only (data fingerprint checked). The knob rotates the teacher's $k$ input singular vectors toward $\Sigma_x$'s top-$k$ eigenvectors by angle $\text{align}\cdot\pi/2$ at fixed output signal energy $\operatorname{tr}(D_1\Sigma_xD_1^\top)$. With the knob at 0 the 27-cell sweep-G batch reproduces the ramp-sweep finals bit for bit.
- Today's teacher is not drawn independently of $\Sigma_x$: its input weight energy is $\propto\lambda^{-(1-\beta)/a}=\lambda^{-0.57}$, i.e. on flat directions.
- Gradient tilt $\gamma_A$ (slope of $\log\|Gv_j\|^2$ on $\log\lambda_j$; LLM 1.02 at every checkpoint). At the init (`gamma0`, CPU) align 0 / 0.5 / 1 give $\gamma$ (m1) 1.50 / 2.05 / 2.08, and $\beta=-1$ gives 1.00. Mid-run (sigcurv probe, $t/T=0.5$) align 0 gives 1.35–1.43 and align 1 1.43–1.59. Alignment moves $\gamma$ away from the LLM.
- $\rho(\sigma,h^{GN})$ of m1 at the end, over lr $\times\{0.5,1,2\}$ of the tuned lr, DiMuon and Nyström merged rule, one seed: align 0 gives 0 of 6 cells positive, align 1 gives 4 of 6, $\beta=-1$ 0 of 6, `kstar` 64 and 256 0 of 12.
- Cancellation $s_\pi$ on the m1 input side is −0.97 to −1.22 at align 0, −0.41 to −0.76 at align 1 (the m1 output side goes from about −0.5 to about −0.9), and −1.2 to −1.5 at $\beta=-1$. A 4× lr range moves it by at most 0.07, and `kstar` 64 / 256 leave it at −0.9 to −1.2.
- The net-displacement slope $s_N=s_E+s_\pi$ on the m1 input side follows the teacher's weight exponent: −0.57 / −0.60 at align 0 (teacher −0.57), −0.05 / −0.20 at align 1, −0.88 / −0.94 at $\beta=-1$. In this toy the learned $W$ inherits the teacher's spectrum, which sets $\rho$; the step size and the rank deficit do not.
- Scorecard at sweep G (Δ/KL; LLM Δ/CE): T1 identity-r-side WSD50 − linear +0.12% (LLM −0.47%), cosine − linear −0.19% (LLM +1.26%), quadratic − linear −0.14% (LLM ≥ +2.06%); T2 identity − whitening +0.09% (LLM −0.23%); T3 merged rule on Nyström −0.59% (LLM −0.73%, aligned), on DiMuon −0.06% (LLM +0.15%); T4 SNR shape at $f=0.25$ 0.13 (LLM 0.16, aligned), at the end 0.007 (LLM 0.08); T7 $p_A$ 0.19–0.38 (LLM 0.29 → 0.43), $\gamma_B$ 1.3–1.8 against the LLM's 0.6. The toy's teacher entropy is 4.13 nats against KL ≈ 0.12, so every toy Δ/CE is about 35 times smaller than its Δ/KL.

Verdict: hypothesis H (signal on flat input directions causes $\rho<0$) is contradicted by $\gamma$. Aligning the teacher flips $\rho$ in some cells but pushes $\gamma$ further from the LLM, and the teacher that matches $\gamma$ ($\beta=-1$) makes $\rho$ and $s_\pi$ worse. A single power-law teacher ties $\gamma$ (the residual) and $s_N$ (the learned part) to one exponent, while the LLM has a residual tilted to flat directions ($\gamma\approx1$) and a learned displacement that is not ($s_N\approx0$). The alignment sweep was not run (gate: $\gamma$ and $\rho$ must move together).

*Knob → observable map* (`lora_teacher_ce_harden.py knobmap` / `knobmap_report` / `knobmap_summary`; new knobs `--n_layers`, `--teacher_flat_frac` and `--teacher_out_exp` in `lora_teacher_ce.py`, each with a CPU test in `tests/test_toy_ce_knobmap.py`; records in `results/lora_teacher_ce/knobmap/` (screen, `interact/`, superseded edge passes in `edge/`) and `results/lora_teacher_ce/knobmap_s3/`; report `results/lora_teacher_ce/knobmap_summary.txt`; LLM targets from `toy_llm_scorecard.knobmap_llm_targets`).
- Setting: each knob is moved one at a time from G, at two levels. A setting runs 8 arms × 7 lrs (0.35–2.83 × the arm's G-tuned lr) in one batch. The arms are onesided Nyström-mfro under linear, WSD50 and cosine; whitened Nyström-mfro under linear and cosine; standard Nyström; DiMuon; and DiMuon-mfro. $B_{\rm noise}$ probes are on the WSD cells, and sigcurv + persist probes run on nys_mfro and dimuon_mfro at their tuned lr. A setting with a tuned lr at a grid edge was re-run with each arm's grid centred on its first-pass optimum (`recentre=`). One setting takes 3.5–8 min on one RTX PRO 6000. The screen has 22 settings at one seed, 3 pairwise interactions, and 3-seed confirmations of G, $a=2$, $k^*=4$, $a=2+k^*=4$ and $\beta=-1$.
- New knobs:
  - $L$ adapted layers in series. The middle layers have an orthogonal base and a D2-like teacher delta, drawn from their own generators, so $m_1$ and $m_L$ keep the L = 2 base, teacher and init.
  - Two-part teacher: $\Delta_1^*$ = today's delta rotated into $\Sigma_x$'s top-$k$ eigenspace plus a $\beta=-1$ delta, with output signal energies $(1-f)E_0$ and $fE_0$.
  - Output exponent $\epsilon$: the teacher's output-side energy is reweighted by $j^{\epsilon}$ along the base model's output curvature order (Zipf class order for $D_2$; $W_2^\top(\operatorname{diag}\pi-\pi\pi^\top)W_2$ for $D_1$), at fixed signal energy.
  - At their defaults all three reproduce the sweep-G finals bit for bit (27-cell batch, lr 0.55, seeds 0–2). $L=4$ learns (KL 0.65 → 0.133). Its tuned lr is about half of G's and interior after re-centring.
- Outcome: the table in §3. $\rho>0$ comes only with a teacher of lower rank than the adapter ($k^*=4$). The identity-vs-whitened r-side ranking (T2) takes the LLM's sign under $a=2$ and $k^*=4$. The cosine-vs-linear sign flips under the same knobs, but its size stays 20–60× short. WSD − linear and the DiMuon merged-rule gap do not flip at 3 seeds. The persist and output-side observables stay off target in every setting: $s_E$, $s_\pi$ and $s_N$ by 2–7× ($s_\pi$ is aligned only with $\beta=-1$), $\gamma_B$ by 2.1–2.7× and $p_B$ by 2–2.6×. The late SNR (f = 1) is aligned only at $k^*=4$. The output exponent moves $\gamma_B$ at the init (1.69 → 0.74 on $m_1$) but only 1.43 → 1.26 in training, and it makes $s_\pi$ worse (−0.52 → −1.0).
- Best settings by count of the 17 observables aligned (3 seeds): $k^*=4$ 8, $a=2$ 7, $a=2+k^*=4$ 6, $\beta=-1$ 5, G 4. $k^*=4$ gets $\rho$, T2, the sign of cosine − linear, the late SNR and $p_A$/$\gamma_A$, but flips the Nyström merged-rule gain away from the LLM. $a=2+k^*=4$ keeps that gain's sign (−0.04%, 18× short), with T2 at −0.56% and $\rho$ +0.47 at the end.

Verdict: no setting in this family matches the LLM on the lr-schedule rows (WSD − linear, the size of cosine − linear), on the DiMuon merged-rule row, or on the output side ($\gamma_B$, $p_B$). The r-side ranking and the sign of $\rho$ are reachable, with a teacher of lower rank than the adapter and a steeper input spectrum. Use the toy with $k^*<r$ for the r-side and $\rho$ questions only.

*Rank ratio $k^*/r$* (`lora_teacher_ce_harden.py knobmap <dir> seeds=0,1,2 grid=0.5,0.71,1.0,1.41,2.0 <name>:kstar=..,r=..,arms=rside[,recentre=<record>]`, report `rankratio_summary`; records `results/lora_teacher_ce/rankratio/` and, re-centred where pass 1 sat at a grid edge, `rankratio/pass2/`; report `results/lora_teacher_ce/rankratio_summary.txt`).
- Setting: sweep G B128. One sweep holds $r=16$ and sets $k^*\in\{2,4,8,12,16,24,32\}$; the other holds $k^*=4$ and sets $r\in\{4,8,16,32\}$. Each setting runs nys_onesided_mfro and nys_mfro (linear) × 5 lrs (×√2 steps) × 3 seeds in one batch (2 min on one RTX PRO 6000), with probes at each arm's tuned lr. The gap is $L(\text{identity})-L(\text{whitened})$ as Δ/KL. After re-centring every arm is bracketed. Sanity: $k^*=16$ and $k^*=4$ reproduce the knob map's 3-seed gaps (+0.087% / −0.160%) and nys_mfro's $\rho$ (−0.77/−0.82, +0.84/+0.80) exactly.
- $\rho$ (median over both arms and $m_1$, $m_2$; $t/T=1$) is +0.70 / +0.76 at $k^*/r=0.125$ ($k^*=2$; $r=32$), +0.72 at 0.25, +0.01 / +0.10 at 0.5 ($k^*=8$; $r=8$), −0.75 at 0.75, −0.79 / −0.97 at 1, and −0.89 / −0.81 at 1.5 / 2.
- The participation ratio $(\sum\sigma^2)^2/\sum\sigma^4$ of the learned $\Delta W$ (nys_mfro, $m_1$) tracks $\min(k^*,r)$. It is 2.3 / 4.3 / 8.0 / 10.6 at $k^*$ = 2 / 4 / 8 / 12 ($r=16$), 3.3–4.5 at $k^*=4$ for every $r$, and 13.6–14.0 for $k^*\ge16$.
- Gap: −−− in all four cells with $k^*/r\le0.25$ (−0.13, −0.16, −0.16, −0.25%; paired seed sd 0.02–0.06 pp). At $k^*=4$ it is −0.25 / −0.16 / −0.06% at $r$ = 32 / 16 / 8 (−−− each), about 0.1 pp per halving of $r$. $r=4$ is unresolved (−0.31%, +−−, sd 0.52 pp): its finals jump by about 0.003 between neighbouring lrs. At $r=16$ the gap is +0.02% (+−+) at $k^*=8$, −0.12% (−−−) at 12, +0.09% (+++) at 16, +0.03% (++−) at 24 and +0.10% (−++) at 32.
- Mechanism M: does full $C^{-1/2}$ spend the step on noisy low-$C$ directions? This uses `arms=rsmech` at $k^*$ = 4 and 16, $r=16$, 3 seeds, each arm at its own bracketed lr. The arms are toy-local r-side direction whiteners `nys_mfro_top{k}` (whiten the top-$k$ eigendirections of $C$, a constant on the rest) and `nys_mfro_damp{δ}` ($(C+(\delta_0+\delta)\lambda_{\max}I)^{-1/2}$) in `lora_teacher_ce_batched.py`, built through optim's decoupled r-side branch with the product estimator kept (optim.py unchanged). Their end points equal nys_mfro and `--cw_rside_direction identity` bit for bit (`tests/test_toy_ce_rside_ops.py`). The probe `rsnr` reads $C_B$, $C_A$ from the optimizer and takes 32 fresh minibatch gradients at $t/T$ 0.25 and 1. Records are in `rankratio/mech/`.
  - At $k^*=4$, whitening only the top 4 directions equals identity (+0.005% against identity, −+−) and beats full whitening by 0.155% (−−−). Top-8 is back at full (−0.03%), and damping with δ = 0.1 or 1 sits at identity.
  - At $k^*=16$, top-4 / top-8 recover full whitening (+0.02 / +0.00%), and the identity direction loses 0.15% (+++).
  - Full whitening puts 97–100% of the step's energy outside the top-4 $C$ directions at $k^*=4$ and 88–96% at $k^*=16$ (75% is uniform; the identity direction gives 74–76%).
  - At $t/T=0.25$ the per-direction minibatch SNR $\|\mu_j\|^2/s_j^2$ of the top-4 directions is 2–5× that of the rest at $k^*=4$ (A side 0.17 vs 0.05 on $m_1$, 0.16 vs 0.03 on $m_2$) and about equal at $k^*=16$. Every direction's SNR is ≤ 0.25, and all are at noise level at $t/T=1$, so it is the relative SNR, not "SNR ≪ 1", that separates the two settings.

Verdict: $\rho$ is a smooth function of $k^*/r$, with its sign change near 0.5. The gap is smooth only along $r$ at a fixed teacher, so the toy predicts an adapter-rank change through $r$ at fixed $k^*$, not through $k^*/r$ alone. At $k^*<r$ the identity direction wins because full whitening moves nearly all of the step onto the $C$ directions beyond the top $k^*$, whose gradients have 2–5× lower SNR. Whitening only the top $k^*$ directions gains nothing over identity there.

**F23. Eq (1) loss model and a per-layer step multiplier in the deep toy** (`python scripts/toy/toy.py layer_step {fit,sweep,readout,calib}`, `lora_playground/toy/experiments/layer_step.py`; decomposed fit and calibration `layer_calib {ladder,fit,stageb,readb}`, `lora_playground/toy/experiments/layer_calib.py`, records `results/toy/layer_calib/`; knobs `lmult` / `lnoise` of `lora_playground.toy.deep.run`; CPU test `tests/test_toy_layer_step.py`; records `results/toy/layer_step/`: `stage1.json`, `ladder_D4_s*.json`, `sweep_r{16,256}_sg{1e-3,1e-2}_s{1,2,3}.json`, `readout_*.json`, `calib_r*.json`).
- Setting: F20 D4 (d=512, all four pairs trained, PoLoRA per pair, $\beta_1=0.9$, batch 1024, $T=2000$), r16 and r256. The `fine_D4_*` ladders could not be reused: the current code builds a different instance at the same seed (initial loss 4.22 against 4.02 at seed 1), so the 22-rate ladder was re-run for seeds 1–5 (`ladder_D4_s*.json`, ~25 s per seed on an RTX PRO 6000).
- Stage 1: eq (1) of `~/scikb/docs/proofs/sstar.md`, $L=L_0+\bar A(S/S_0)^{-\kappa}+F(S/S_0)^{\nu}$ with $S_0=S^*$, fitted by least squares in $\ln S$ to the seed-mean ladder; CIs from 1000 bootstraps over seeds. r16: $\kappa=0.87$ [0.79, 0.93], $\nu=3.0$ [1.6, 4.0], residual RMS 0.0016 against a seed sd of 0.0135 (sem 0.006; largest residual 0.7 sem). The 3-parameter quadratic in $\ln S$ gives 0.0082. r256: $\kappa$ goes to its lower bound 0 with $\bar A\to\infty$, so the progress term is $-\beta\ln S$ and $\kappa$ is not identified. Over the full ladder the RMS is 0.018 against a seed sd of 0.011 (4 sem at the worst point); within $|\ln(S/S^*)|\le\ln4$ it is 0.0043. Over that window r16's $\kappa$ and $\nu$ are not identified either (CIs reach 0).
- Stage 2 (r16 is the primary rank): layer 0's step is $mS$, $m\in\{1/4,1/2,1,2,4\}$, at the ladder rates nearest $S^*$ and $2S^*$, 3 seeds. Each of the 24 slots runs in one batched pass (~20 s at r16, ~65 s at r256). With $m=1$ and zero noise the trainer is bitwise unchanged (asserted on the GPU in every run, and in the CPU test). Shares: $q_i$, the drop in drained loss when only layer $i$ trains, is 0.25 for every layer. This share is saturated, since the four single-layer drops sum to 3.4× the joint drop. $p_j$, the swap floor $L_T-L_T[\text{layer }j\leftarrow\text{drained}]$ normalized over layers, is 0.26–0.28 for layer 0. The fitted $F$ is 7× smaller than the drained floor at r16 (0.015 against 0.104 at $S^*$).
- Noise knob: weight-space noise of std $\sigma$ on layer 0, entering as $B^\top\xi$, $\xi A^\top$. It cannot raise layer 0's floor share above its no-noise value. $p_0$ is 0.28 / 0.28 / 0.21 / 0.10 / 0.05 at $\sigma$ = 0 / 1e-3 / 3e-3 / 1e-2 / 3e-2 (r16). The polar step is normalized, so noise displaces signal instead of enlarging the step: progress falls ($L_T$ 0.45 → 0.63) while the floor stays flat. Runs were made at $\sigma$=1e-3 (share ≈ 0.28–0.29, the nearest to 30%) and at 1e-2.
- Outcome (r16; $\Delta L=L(m)-L(1)$ paired within seed). Predictions use the stage-1 fit plus $p_j$ and $q_j$: (sep) $\Delta=q_j\bar A s^{-\kappa}(m^{-\kappa}-1)+p_jFs^{\nu}(m^{\nu}-1)$, and (agg), which uses $\hat S=\sum_iq_iS_i$ ($c=1$) in the progress term. The measured optimum is $m=1/4$ in every cell. At $S^*$ without noise its gain of 0.005 is below the paired sd of 0.016, and both forms predict $m=1$. At $2S^*$ the gain is 0.046, against 0.021 (sep) and 0.024 (agg). For $m>1$ both forms overpredict the loss: at $m=4$, $S^*$ they give +0.26 against a measured +0.09. Residual RMS is 0.07–0.8 (sep) and 0.07–0.8 (agg), against a paired sd of 0.008–0.022, and the two forms are within 5% of each other. At $\sigma$=1e-2, slowing the noisy layer gains 0.065 ($S^*$) and 0.166 ($2S^*$), while both forms predict ≤ 0.008. At r256 (log-limit progress) agg beats sep without noise (RMS 0.020 vs 0.041 at $S^*$), but both miss by 2–15 paired sd.
- Verdict (5-parameter fit to $L(T)$): eq (1) fits the shared step at r16 but not at r256 (κ not identified), and it does not transfer to a single layer's step in either form. Superseded for the exponents by the decomposed fit below: the $\nu\approx3$ above is not a floor exponent.
- *ν = 3 diagnosis* (`python scripts/toy/toy.py layer_calib {ladder,fit}`, `lora_playground/toy/experiments/layer_calib.py`; records `results/toy/layer_calib/`; RTX PRO 6000 unless named). Eq (1) is fitted the way it is fitted on Llama (`sstar_rank_invariance.md` §7): the drained loss $\bar L$ (500 steps at $\eta/10$) to $L_0+\bar A s^{-\kappa}$ and $F=L(T)-\bar L$ to $F^*s^{\nu}$, $s=S/S^*$, within $|\ln s|\le\ln4$ and below the minimum of $\bar L$; CIs from 500 bootstraps over seeds. At the F23 setting $F$ is nearly linear: local $\mathrm d\ln F/\mathrm d\ln S$ is 0.4–1.0 (r16) and 0.9–1.1 (r256) across the ladder (`timing_bw.json`; one seed, and the same on an RTX A6000, `timing.json`). The steep rise of $L(T)$ above $S^*$ is in $\bar L$, which turns up at $s\approx1.2$–1.4 and reaches 3–4× its minimum at r256. The 5-parameter fit assigns that rise to the floor (ν 3–4 on the same ladders). A 2000-step drain (`drain/a2_d2000.json`, α=2) lowers $\bar L$ by a constant 0.02 at r16 (continued progress) and by 0.02 → 0.10 rising with $S$ at r256, so above $S^*$ part of the r256 rise is floor that 500 steps do not drain, but $\bar L$ still turns up at $s\approx1.8$.
- *Calibration screen* (seed 1, `screen1/`; 3 seeds, `round2/`): batch 256, $T$ 6000, α 2 / 3, dnorm 16, $x_\alpha$ 0.5 and combinations. A steeper teacher (α 2–3) raises the r16 κ (0.7 → 1.4–1.5); dnorm 16 moves the r256 turn-up of $\bar L$ above $S^*$ at batch 1024 (one seed: κ 2.4, ν 0.97) but leaves the r16 κ at 0.8; batch 256 raises ν to 0.8–0.9. $T$ 6000 and $x_\alpha$ 0.5 lower κ to 0–0.7. At batch 1024 with dnorm 16 the 3-seed r16 κ is 0.75–0.95 and the r256 $\bar L$ is linear in $\ln S$ (κ 0).

| setting (3 seeds, 24 lrs) | r16 κ | r16 ν | r16 rms / seed sd | r256 κ | r256 ν | r256 rms / seed sd |
|---|---|---|---|---|---|---|
| α 3, dnorm 16, batch 256 (`round2/a3dn16b256`) | 1.49 [1.29, 1.67] | 0.82 [0.81, 0.82] | 0.0068 / 0.0088 (15 lrs) | 1.66 [1.60, 1.72] | 0.47 [0.40, 0.54] | 0.0084 / 0.0187 (2 lrs above $S^*$) |
| α 1.2, dnorm 16, batch 256 (`round2/dn16b256`) | 1.54 [1.54, 1.64] | 0.84 [0.83, 0.87] | 0.0027 / 0.0027 (12 lrs) | 1.63 [1.60, 1.66] | 0.58 [0.52, 0.63] | 0.0085 / 0.0087 (2 lrs above $S^*$) |
| α 3, dnorm 16, batch 1024 | 0.95 [0.74, 1.21] | 0.58 [0.54, 0.65] | 0.0017 / 0.0070 | 0.00 [0, 0.03] | 1.07 [1.01, 1.13] | 0.0032 / 0.0054 |

  Both batch-256 settings meet the Llama band at r16, with an interior optimum. At r256 neither does: $\bar L$ has its minimum at $s\approx1.2$, so the r256 optimum is set by the turn-up of $\bar L$ and not by the floor balance of eq (1), and only 2 rates above $S^*$ are usable.
- *Stage B on α 3, dnorm 16, batch 256, r16* (`layer_calib stageb` / `readb`, `stageb/a3dn16b256{,ext,L3}_r16_s{1,2,3}.json`, readouts `stageb/readout_*.json`). Layer $j$'s step is $mS$; for each $(S, m)$ one slot drains all layers and its twin drains only layer $j$ with the others frozen (`drain_lmult` knob of `deep.run`, bitwise-neutral at 1, CPU test). $F_0=L(T)-L(\text{layer-0-only drain})$; $\Delta\bar L$ is the change in the all-layer drained loss; 3 seeds, paired. Shares measured at $m=1$: $q_0=0.25$, the substitution ratio $\sum_i$ single-layer drop / joint drop is 3.6 ($S^*$) and 3.8 ($2S^*$), and $F_0/F=0.58$. Predictions written before the run with $q=p=1/4$: at $S^*$ (sep) best $m=1$, (agg) best $m=2$ (gain 0.003); at $2S^*$ (sep) $m=1/2$ (0.001), (agg) $m=1/8$ (0.006).

| $m$ | 0 | 1/16 | 1/4 | 1/2 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|---|---|
| $\Delta L$ at $S^*$ (paired sd) | −0.009 (0.001) | −0.009 (0.001) | −0.008 (0.001) | −0.005 (0.001) | −0.005 (0.001) | **−0.026 (0.005)** | −0.021 (0.008) | +0.011 (0.007) |
| (sep) / (agg) at $S^*$ | ∞ / −0.001 | +0.43 / −0.001 | +0.039 / −0.001 | +0.006 / −0.001 | +0.008 / +0.005 | +0.029 / +0.019 | +0.069 / +0.053 | +0.14 / +0.12 |
| $\Delta\bar L$ at $S^*$ | −0.001 | −0.001 | −0.001 | −0.001 | −0.008 | −0.035 | −0.044 | −0.038 |
| $\Delta L$ at $2S^*$ | **−0.019 (0.000)** | −0.017 (0.000) | −0.012 (0.001) | −0.008 (0.001) | −0.007 (0.006) | −0.006 (0.008) | +0.028 (0.013) | |
| (sep) / (agg) at $2S^*$ | ∞ / −0.025 | +0.13 / −0.023 | −0.003 / −0.017 | −0.009 / −0.011 | +0.022 / +0.021 | +0.063 / +0.059 | +0.14 / +0.13 | |

  - $m=1$ is a local maximum of $L(m)$ at $S^*$. The best is $m=4$ (interior; gain 0.026, 16% of $L$), with a second branch falling monotonically to $m=0$ (freezing layer 0 gains 0.009). At $2S^*$ the best is the edge $m=0$ (gain 0.019). Layer 3 gives the same shape ($S^*$: $m=4$ gains 0.017 ± 0.007; $2S^*$: $m=1/4$ gains 0.007), so it is not specific to layer 0.
  - Floor: $F_0\propto m^{0.65\text{–}0.72}$ ($S^*$; per seed 0.62–0.75) and $m^{0.56\text{–}0.65}$ ($2S^*$), below the shared ν of 0.82. Removing layer 0 entirely lowers the all-layer floor by 0.0085 of 0.029 (29%), while its own-drain floor is 58% of it: own-drain floors do not add.
  - Progress: slowing layer 0 down to $m=0$ costs no drained loss (+0.000 to −0.001 at $S^*$), consistent with the substitution ratio 3.6. Raising it to $m=4$–8 lowers $\bar L$ by 0.035–0.044, more than raising all layers from $S^*$ to $2S^*$ does (≈0.02 on the ladder).
- Verdict: (sep) fails at small $m$ because progress is substitutable (it charges $q_0\bar A(m^{-\kappa}-1)$, infinite at $m=0$, where the measured cost is zero). (agg) gets the small-$m$ branch at $2S^*$ (−0.025 against −0.019) but not at $S^*$, and it gets the sign wrong at $m=2$–8: it charges the floor with $p_0=0.58$ and the shared ν (+0.035 at $m=4$, measured all-layer floor change +0.009) and credits progress through $\hat S=\sum_iq_iS_i$ (−0.016 at $m=4$, measured −0.035). The per-layer step is not governed by the shared $\nu$ and $\kappa$: one layer's floor rises as $m^{0.6\text{–}0.7}$ with a share near $1/4$, and one layer's larger step buys more progress than a joint step of the same total. Neither form can produce the local maximum at $m=1$. r256 was not run (not calibrated).

## 5. Open and contradictory

1. **No toy meets all targets.**
   - Linear: R2 fails in all 13 gate runs, and R1 passes only at ratio 2.3–3.7 (F5).
   - One tanh layer gets $t^*$ and $p$, but its ratio is 1.1–1.3 (F16).
   - D4 matches the ratio to T2000, then gives 0.63 at T4000 against the real 0.95 (F20).
   - H3 gets $p$ in the band at one rank only (F19).
2. **Which real $p$.** The gate target is 1.23 / 1.35 (`valid_h3/gate_table.txt` header). `shared_step_size.md` §3.1 gives $\kappa_u\propto\bar S^{-0.97\ldots-1.34}$, that is $p\approx0.7$–1.0. D4's r16 $p$ of 0.8–1.2 passes the second target and partly fails the first.
3. **Round-robin ratios (resolved).** Commit `2650bf19` quotes 0.71 / 0.79 / 1.02. Re-derived from `results/toy/fan/fine_D4rr_s1..5.json`, the all-seed mean is 0.69 / 0.63 / 0.96, and excluding edge seeds gives 0.74 / 0.80 / 1.02, which matches the commit to within 0.03. The nonlinear draft's 0.41 at T1000 is wrong (F20).
4. **River $k=16$ fraction (not a contradiction).** The note's 0.28–0.33 is the rate pair just below $\eta^*$, and the draft's 0.21–0.22 is the median of the three pairs below it. Both are correct (F17).
5. **Probe ansatz.** `probe_wide_adam.jsonl` gives $S^*_{\rm pred}/S^*_{\rm grid}$ = 0.49–0.73 (swap-arm $\beta$) or 0.72–0.80 (drop-based $\beta$, consistent with the $\sqrt{\nu/2}$ bias). `shared_step_size.md` §4.1 quotes 0.86–1.09, which has no recorded source and was not reproduced (F13).
6. **Non-monotone wide Adam / polora_w.** `shared_step_size.md` §4.1 calls these rank-free (r4–64 $e_r$ −0.01 to −0.12, reproduced). Within those fits, $S^*$ falls from r16 to r64 by 0.68× (Adam) and 0.38× (polora_w, low-lr grid), so the three-point fit hides a rise-then-fall (F13).
7. **Matched-$\bar S$ curvature.** $b_{256}/b_{16}$ is below 1 in every one-layer toy (0.14–0.95). The real value is quoted as 1.16–1.44 in commit `fb378ccf`, which has not been checked against a results file. The deep runs have no matched-$\bar S$ readout (F16).
8. **Stationary floor in momentum toys.** $\kappa_{\rm drop}$ and $\kappa_{\rm noise}$ differ by 25–50× (F7), and the P1 closed form misses by 2–10× (F6). The $s_m$ factor is unconfirmed.
9. **Selectivity and $S^*$.** $s\propto r^{-0.3}$ with $\kappa+\nu\approx3$ predicts $e_r\approx-0.1$ by eq. (5). The measured value is −0.05 to +0.05; this is untested (F18).
10. **Noise dependence in toy F is non-monotone.** The ratio is 1.47 / 0.39 / 0.69 / 2.77 / 2.8–3.0 at $\sigma_n$ = 4 / 1 / 0.5 / 0.25 / 0.125. The dip is single-seed (F5).
11. **Horizon drift in toy F** runs from positive to zero or negative, while the real exponent is negative and drifts toward zero (F4, F5).
12. **Signal on the stiffest inputs** gives Q 0.61 and V7 1.69 (F16). This is unexplained.
13. **SGD-m (R5)** is unresolved. V7 gives 1.04 / 1.34 and H3's SGD-m arms are at the grid edge, against the real 1.57.
14. **rank_lr exact-gradient side.** $e_r(S_x^*)$ of −0.06±0.05 rests on seeds +0.023 / −0.043 / −0.144, so "$S_x$ rank-free without noise" is weaker than the noisy-batch result (F14).
15. **Deep-toy seed scatter.** The log sd at D4 is 0.25–0.35, and D2 and D6–D12 are single-seed (F20). The heavy-tailed noise model (N2) has no result (F19).
16. **Normalised SGD and (3).** `sstar_rank_invariance.md` open question 1 says normalised SGD restores (3) in the toys. In F21 its $c$ still falls with rank (1.93 → 1.15), and its r64 floor fails $F\propto S^\nu$ at the shared $S$. The restoration claim is not reproduced in this toy (F21).
17. **CE LoRA teacher-student toy (optimizer comparisons).** This toy is outside F1–F21 except for F22. Its comparisons with the LLM are listed in `preconditioner_batch_mystery.md` §4 under "Faithfulness to the LLM", and as rows T1–T7 of `results/alignment/scorecard.md` (F22). Aligned at sweep G: the merged rule's gain for Nyström, the SNR fall to $f=0.25$, $p_A$ and $\gamma_A$ within 2×. Not aligned: the lr-schedule and r-side rankings (T1, T2, wrong sign), the late SNR collapse (10× deeper than the LLM's), $\rho<0$ for every arm, cancellation $s_\pi$ about five times the LLM's (median of sides), and the output-side gradient tilt $\gamma_B$ (2.5×). F22 traces $\rho$ to the teacher's weight spectrum, which the learned $W$ inherits; teacher alignment alone cannot match $\gamma$ and $\rho$ together. The knob map (F22, §3) finds $\rho>0$ and the LLM's r-side sign only with a teacher of lower rank than the adapter ($k^*=4$) or $a=2$. None of the 11 knobs (22 settings, 3 interactions) fixes the lr-schedule rows, the DiMuon merged-rule row or the output side ($\gamma_B$, $p_B$). Do not use the toy for lr-schedule shape or where $W$ grows; use it for the r-side preconditioner only at $k^*/r\le0.25$, where $\rho>0$ and the r-side gap has the LLM's sign in every cell (F22 rank ratio).
