# Stronger preconditioners at large batch: the batch-128 tie

DRAFT.

## 1. Question

The noisy quadratic model (NQM, Zhang et al., arXiv 1907.04164) predicts that a stronger preconditioner gains more over a weaker one as the batch grows, because preconditioning raises the critical batch. On Llama-3.2-1B LoRA r256 (OpenMathInstruct-2, packed, linear decay to 0, same tokens at both batches), the opposite holds.
- At batch 16 the tuned eval loss is ordered by preconditioner strength: Nyström PoLoRA (low-rank plus diagonal whitening) beats PoLoRA (diagonal whitening), which beats DiMuon (diagonal momentum-energy conditioner).
- At batch 128 the three tie, and DiMuon is ahead of Nyström by a few seed spreads.

Tuned final eval loss $L^*$ (one seed per lr, every optimum interior; `results/alignment/llm_batch_penalty.json`):

| optimizer | $L^*$ at B16 (lr) | $L^*$ at B128 (lr) | relative penalty $\mathrm{pen}$ |
|---|---|---|---|
| DiMuon | 0.3475 (0.003) | 0.3495 (0.01) | +0.56% |
| PoLoRA | 0.3477 (0.055) | 0.3510 (0.1) | +0.93% |
| Nyström | 0.3455 (0.055) | 0.3508 (0.1) | +1.52% |

$$\mathrm{pen} = \frac{L^*(B128) - L^*(B16)}{L^*(B16)}.$$

- The seed spread of the final loss on this workload is $\sigma \approx 0.0004$ (PoLoRA, 3 seeds, `logs/e2_seeds_rr_arms_llama32_openmath_r256_gpuxl`).
- The batch penalty grows with preconditioner strength, so the batch-16 ordering collapses at batch 128.
- The best learning rate grows with batch more slowly for the polar optimizers than for DiMuon:

| optimizer | lr exponent $x = \ln(\eta^*_{128}/\eta^*_{16})/\ln 8$ |
|---|---|
| DiMuon | 0.51 |
| PoLoRA | 0.30 |
| Nyström | 0.26 |

$\eta^*$ is the parabola vertex in $\ln \eta$ through the grid optimum and its neighbours (`results/alignment/scorecard.md` row 3).

## 2. Where the gap goes during training

The final gaps are what remains of larger mid-run leads after the learning-rate decay. Define the equal-lr gap $g(t) = L_{\rm Nys}(t) - L_{\rm PoLoRA}(t)$ and the survival $S = g(T)/g(T/4)$.

| batch | $g(T/4)$ | $g(T)$ | $S$ |
|---|---|---|---|
| 16 (lr 0.055) | −0.0164 | −0.0022 | 0.14 |
| 128 (lr 0.1) | −0.0057 | −0.0002 | 0.03 |

(`results/alignment/scorecard.md` row 2.) The batch effect therefore lives mostly in how much of the mid-run lead survives the decay.

**Short-decay branches (item 6)** (`scripts/diag/branch_decay_run.sh`; logs in `results/branch_decay/`):
- trunk: the tuned batch-16 run with its full linear schedule, halted at the midpoint;
- branch: from that checkpoint, a linear decay to 0 over one eighth of the trunk's remaining steps, at batch 16 or batch 128;
- both trunks reproduce their reference runs at every eval step to within 0.001.

| branch | $g$ at step 4500 | $g$ at end | $S$ | band-model prediction of $S$ |
|---|---|---|---|---|
| batch 16 | −0.0103 | −0.0046 | 0.44 | 0.25 |
| batch 128 | −0.0103 | −0.0010 | 0.10 | 0.20 |

- Decaying at batch 128 keeps less of the lead than decaying at batch 16, so batch size acts through the decay phase.
- The two branches match in steps, not tokens: the batch-128 branch sees eight times as many tokens during its decay. Its token-matched batch-16 counterpart already exists, because the second half of the full batch-16 reference run is a linear decay from the same lr over the same tokens. Measured from the reference runs' own step-4500 gap (−0.0112), it keeps $S = 0.20$.
- Batch size and tokens therefore both erase the lead during the decay:

  | decay | tokens in the decay | $S$ |
  |---|---|---|
  | batch 16, short branch | 1× | 0.44 |
  | batch 16, second half of the full run | 8× | 0.20 |
  | batch 128, branch | 8× | 0.10 |
- The band model (`results/bandfit/item6_prediction.json`, written before the branches ran) gets the direction right and both sizes wrong, under-predicting the batch-16 survivor and over-predicting the batch-128 one by about a factor of two each.
- Half of the batch-128 branch's loss of lead happens in its first 50 steps.

## 3. Ruled out

Each entry gives the test and its result.

1. **Centering the curvature statistics.** Same-lr runs with and without centering differ by at most 0.0003 in final loss at both batches, with identical trajectories (scorecard row 7a). In the toy, the in-training descent ratio is 1.00–1.02.
2. **A stale low-rank refresh at batch 128.** An eight-times-faster refresh restores the batch-128 mid-run lead to near its batch-16 size, but leaves the final gap unchanged (scorecard row 2fr):

   | batch-128 Nyström refresh period | $g(T/4)$ | $g(T)$ |
   |---|---|---|
   | 200 steps (default) | −0.0057 | −0.0002 |
   | 25 steps (`logs/bsz_lowrank_lin0_k256_*_b128_tok`) | −0.0135 | −0.0002 |

   A refresh warmup (`--lowrank_refresh_warmup`) adds refreshes only before the first regular one, so it is not expected to change the final loss either.
3. **Task saturation in the toy.** The toy's floor, measured by population-objective minimization, is $L_\infty = 0.1787$ (`results/lora_teacher_ce/floor_summary.txt`), well below the tuned losses. The LLM floor is not identified from runs of up to 18000 steps (scorecard row 11).
4. **Conditioner power, conditioner source and r × r whitening** as causes of the momentum split (§5).
5. **A stronger r-side (rank-side) preconditioner as a missing lever.** Expected effect at most about 0.001, from three independent checks:
   - *LLM ablation.* DiMuon with its r-side diagonal conditioner set to identity (`logs/lin0_dimuon_dside_llama32_openmath_r256`, batch 16, linear decay) ends at 0.34752 at the tuned lr 0.003, against 0.34751 with it.
   - *One-step prediction* at a step-1000 DiMuon checkpoint (`results/dimuon_cond/onestep_dimuon_r256_s1000.json`, line-search predicted decrease): $2.54\times10^{-5}$ with both conditioners and $2.54\times10^{-5}$ with the d-side one only. It predicted the null the ablation then measured.
   - *Toy, full r × r* (sweep G setting, 3 seeds, every optimum interior): r × r whitening on or off changes the tuned loss by at most 0.0003 under either magnitude rule (`results/lora_teacher_ce/rside_2x2_summary.txt`); a K-FAC r-side factor $C_A = B^\top\mathbb E[\delta\delta^\top]B$, $C_B = A\Sigma_xA^\top$ on DiMuon under the merged rule ties at power $-1/4$ and loses about 0.0006 at power $-1/2$ (`results/lora_teacher_ce/kfac_rside_summary.txt`).
   
   - *Toy, training-level search* over per-singular-direction step sizes $k_i \propto \sigma_i^{\gamma(t)} h_i^{\delta(t)}$ on top of DiMuon with the merged rule, and explicit schedules $\gamma(t)$ from $-1 \to +1$: every effect on the final KL is at most $0.5\times10^{-4}$, against at least $5\times10^{-4}$ from the shape of the lr schedule in the same runs (`results/lora_teacher_ce/gamma_cos/summary.txt`).
   - *Why it is small.* Under a polar step an r-side factor inside the polar map only rotates the step, and outside it only rescales the $r$ singular directions of $W$, whose spread $\sigma_{\max}/\sigma_{\min}$ is 3–4 in the toy (`lora_effective_schedule.md` §7).
   - *Signal is not ordered by $\sigma$.* In the toy the per-direction signal-to-noise ratio is not correlated with $\sigma_i$ after early training (Spearman 0.0–0.35), and it falls far below 1 in every direction late (`results/lora_teacher_ce/snrfilter_probe.jsonl`).

   The LLM ablation covers DiMuon's diagonal r side only; the full r × r case rests on the toy. Decision: the r side is not pursued as a curvature lever. Its job is to facilitate factor balance with the simplest mild conditioning; serious preconditioning belongs on the d side.

   **Factor balance recurs across the evidence.** Imbalance is $(\|A\|_F^2 - \|B\|_F^2)/(\|A\|_F^2 + \|B\|_F^2)$.
   - LLM, DiMuon, batch 16 (`ab_split_theory.md` §7): splits that leave the factors imbalanced lose, in the order of their final imbalance.
   - LLM, Nyström, batch 128: the merged rule keeps the factors near balance (+0.02, against −0.22 at batch 128 and −0.41 at batch 16 under the standard rule) and produces the batch-128 gain (§6).
   - Toy: forced rebalancing recovers 0.8–1.0 of the merged rule's batch-128 gain (`results/lora_teacher_ce/rebal_summary.txt`), and fixing only the merged rule's time profile also restores factor growth and balance (`results/lora_teacher_ce/mspec_summary.txt`).
   - Toy, standard-rule Nyström at batch 128: a short low-start warmup (5% of training from 0.3 × peak) removes the batch-128 penalty, 0.12446 → 0.12347 (21 SE), by preventing the imbalance that full-lr first steps create from $B = 0$ (−0.33 / −0.67 at 1% of training under linear decay, −0.08 / −0.08 with the warmup); it does nothing for the merged-rule arms (`results/lora_teacher_ce/ramp_summary.txt`).

   In these runs balance comes mainly from the magnitude rule (equal factor-step norms) and from the first steps of the schedule, not from the r-side conditioner. The imbalance pattern differs between the toy (batch-128 specific) and the LLM (larger at batch 16), so the early-phase mechanism is established in the toy only.

## 4. Toy model

**Setup.** A cross-entropy LoRA teacher-student toy (`scripts/toy/lora_teacher_ce.py`, batched runner `scripts/toy/lora_teacher_ce_batched.py`; migration into `lora_playground/toy/` planned). The optimizers are the project's own classes. Knobs:
- $a$, the input-spectrum exponent; $\beta$, the source exponent of the teacher;
- $m$, labelled examples per toy "sequence", so a step at batch $B$ sees $B m$ examples but only $B$ sequences of gradient noise;
- $N$, sequences per run, so a run at batch $B$ takes $T = N/B$ steps.

**Calibration findings.**
- With one label per sequence ($m = 1$) the toy was far more noise-dominated per step than the LLM and overstated every gap by an order of magnitude or more (scorecard rows 1 and 5). At $m = 32$ the gaps reach the LLM's scale.
- The horizon controls the batch penalty: at $N = 64{,}000$ a batch-128 run is less than half as long as the LLM's (table below). The canonical toy horizon is now $N = 144{,}000$, which gives the LLM's step counts at both batches.

Relative batch penalty in the toy ($m = 32$, $a = 1$, $\beta = 0.15$, 3 seeds, every optimum interior; `results/lora_teacher_ce/horizon_m32_summary.txt`):

| $N$ | steps at B16 / B128 | DiMuon | PoLoRA | Nyström |
|---|---|---|---|---|
| 64,000 | 4000 / 500 | +1.4% | +2.7% | +2.8% |
| 128,000 | 8000 / 1000 | +0.26% | +1.8% | +1.8% |
| 256,000 | 16,000 / 2000 | −0.3% | +0.8% | +0.7% |
| LLM | 9000 / 1125 | +0.56% | +0.93% | +1.52% |

- At $N = 128{,}000$ the toy reproduces the reversal of the ordering:

  | $N = 128{,}000$ | $L^*$ Nyström | $L^*$ DiMuon |
  |---|---|---|
  | batch 16 | 0.1870 | 0.1889 |
  | batch 128 | 0.1904 | 0.1894 |
- The toy's penalties are too spread out at that horizon, with DiMuon's too small and PoLoRA's too large against the LLM. At $m = 256$ and $512$ ($N = 144{,}000$) the penalties match the LLM's but Nyström's batch-16 lead disappears (`results/lora_teacher_ce/abmap_m512_summary.txt`).
- The working setting is $m = 128$, $a = 1.5$, $\beta = 0.15$, $N = 144{,}000$ (sweep G). There Nyström's batch-16 lead over DiMuon is −0.00032 ± 0.00004, smaller than the LLM's, and its batch-128 gap is +0.00089 ± 0.00005, the LLM's sign (`results/lora_teacher_ce/radius_summary.txt`, header).
- Across the $(a, \beta, m)$ map the distance to the LLM targets is flat (0.86–1.14 over the top twelve settings), so the fit does not single out a setting (`results/lora_teacher_ce/abmap_v2_summary.txt`).

**Faithfulness to the LLM.** Each item compares a toy prediction with the LLM measurement made afterwards (sweep G unless stated).
1. *Merged rule.* The toy predicted the merged rule's gain for Nyström but a tie with DiMuon; the LLM shows a Nyström win (§6). Sign right for Nyström, DiMuon comparison wrong.
2. *r-side conditioning.* Two T-step oracles in the toy put the r-side headroom at $\le 10^{-4}$ (`results/lora_teacher_ce/zo_rside_summary.txt`, `mgds_summary.txt`). In the LLM, dropping the r × r whitening changes the final loss by 0.0008 (§6), so the toy cannot rule on the r side.
3. *lr schedule.* At sweep G the toy ranks the schedules cosine $\approx$ quadratic $<$ linear by $2$–$5\times10^{-4}$. The LLM ranks them linear $<$ cosine $<$ quadratic, by 0.0044 and at least 0.0072. Of eight one-knob moves, only $a = 2$ reproduces the LLM ordering (bracketed, 3 seeds), and its gaps ($+0.6$ and $+3.9\times10^{-4}$) are about 20 times smaller than the LLM's (`results/lora_teacher_ce/snr_schedule_summary.txt`).
4. *SNR over training.* With $\mathrm{SNR} = B/B_{\rm noise}$ and $B_{\rm noise} = \operatorname{tr}\Sigma/\|\bar g\|^2$, the LLM's SNR at the end of the batch-128 WSD run is 0.08 times its value at $t/T = 0.1$, falling 6× by $t/T = 0.25$ and again during the decay (`results/sigma_curvature/wsd_trajectory_summary.txt`). The toy falls to 0.06–0.08 times in every setting (same file as item 3), so the shapes agree. An earlier LLM ratio of 1.1 compared an early state of a batch-16 linear-decay run with a constant-lr state, and does not describe one trajectory.
5. *Where $W$ grows relative to curvature.* Let $\rho$ be the Spearman correlation between the singular values $\sigma_i$ of $W = sBA$ and the exact Gauss–Newton curvature along $u_iv_i^\top$. In the LLM, $\rho$ has opposite signs for the two optimizers: +0.71 (DiMuon) against −0.93 (Nyström). These two checkpoints also differ in batch, rank of the low-rank part, r side, magnitude rule and step count. A Nyström run with the merged rule and identity r side at batch 128 has $\rho = +0.63$ at its end (`lora_effective_schedule.md` §8), so the optimizer alone does not set the sign. In the toy, $\rho < 0$ for every arm and both batches (`results/sigma_curvature/summary.txt`, parts 1–2).
6. *Initialization.* The toy's metagradient search found no initialization better than the standard $B = 0$ (`results/lora_teacher_ce/mgds_summary.txt`). This has not been tested in the LLM.
7. *Which knob moves which row.* A one-at-a-time scan of 11 toy knobs (`results/lora_teacher_ce/knobmap_summary.txt`; table in `toy_models.md` §3) finds that a teacher of lower rank than the adapter ($k^* = 4 < r = 16$) is the only setting that makes $\rho$ positive. It also gives the LLM's r-side ordering, identity ahead of whitening, as does a steeper input spectrum ($a = 2$). No setting gives the LLM's sign for WSD versus linear decay, or for the merged rule under DiMuon, and none matches the output-side gradient tilt.

## 5. Momentum sensitivity and the adaptive step radius

**LLM fact.** At batch 128, lowering momentum from $\beta_1 = 0.9$ to 0.5 leaves DiMuon unchanged and costs Nyström 0.0031 (each lr bracketed).

**Toy reproduction** ($m = 32$, $N = 64{,}000$, 4 seeds, every optimum interior). $\Delta = L^*(\beta_1{=}0.5) - L^*(\beta_1{=}0.9)$, paired over seeds (`results/lora_teacher_ce/momentum_v2_summary.txt`, `momentum_v2b_summary.txt`):

| variant | what it removes | $\Delta$ at B128 |
|---|---|---|
| DiMuon | — | −0.0026 ± 0.0002 |
| DiMuon, conditioner power −1/2 | weaker conditioner | −0.0010 ± 0.0003 |
| DiMuon, conditioner from a β = 0.99 gradient-energy average | momentum-built conditioner | −0.0026 ± 0.0002 |
| PoLoRA | — | +0.0052 ± 0.0007 |
| Nyström | — | +0.0056 ± 0.0008 |
| PoLoRA without Nesterov | Nesterov lookahead | +0.0029 ± 0.0005 |
| PoLoRA one-sided ($C_A = C_B = I$) | r × r whitening | +0.0045 ± 0.0000 |
| PoLoRA unpinned | $\sigma_{\max}(W)$ pin and the radius | +0.0026 ± 0.0002 |
| PoLoRA with flat radius $\rho = \eta$ | adaptive radius only | −0.0003 ± 0.0003 |

- Only removing the adaptive radius $\rho = \eta/(\sigma_{\max}(A) + \sigma_{\max}(B))$ brings $\Delta$ to zero.
- The unpinned variant also has a flat radius but keeps $\Delta > 0$, so the cause is the radius acting with the pin, not the radius alone.
- At batch 16 the toy reverses the family split: DiMuon's $\Delta$ is +0.0043. The LLM has no batch-16 momentum runs.

**The radius and the batch penalty (hypothesis).** In the same toy runs the radius also sets the lr exponent and the batch penalty ($\beta_1 = 0.9$):

| arm | $x$ | $L^*(128) - L^*(16)$ |
|---|---|---|
| DiMuon | 0.52 | +0.0027 |
| PoLoRA | 0.33 | +0.0052 |
| Nyström | 0.27 | +0.0054 |
| PoLoRA, flat radius | 0.56 | +0.0024 |

**Four-batch scan at the working setting** (sweep G, 3 seeds, batches 16–128, linear decay, every optimum interior; `results/lora_teacher_ce/radius_summary.txt`). Besides the flat radius, two Frobenius magnitude rules were tested:
- *per-factor Frobenius* (`--cw_fro_magnitude`): $\|dX\|_F = c_X\eta$;
- *merged Frobenius* (`--cw_merged_fro`): $dA$, $dB$ scaled to unit Frobenius norm, then one scalar per pair so that $\|\tfrac{\alpha}{r}(B\,dA + dB\,A)\|_F = \eta$.

| arm | pen | $x$ |
|---|---|---|
| PoLoRA, standard | +1.23% | 0.32 |
| Nyström, standard | +1.19% | 0.27 |
| Nyström, flat radius | +0.41% | 0.53 |
| Nyström, per-factor Frobenius | +0.39% | 0.55 |
| Nyström, merged Frobenius | +0.49% | 0.52 |
| DiMuon | +0.20% | 0.53 |
| DiMuon, merged Frobenius | +0.18% | 0.53 |

- Every rule that drops the standard radius brings the whitening arms' penalty to within 0.3 percentage points of DiMuon's and their lr exponent to DiMuon's. The pre-registered check G1 holds.
- In the toy none of them makes Nyström beat DiMuon at batch 128: Nyström with the merged rule minus DiMuon with the merged rule is +0.0003 ± 0.0000 (G2 fails).

## 6. The merged rule in the LLM

Batch 128, every flag as the corresponding standard batch-128 run, one seed per lr, final eval loss; the bold entry is each arm's optimum, interior in every row (`logs/mfro_lowrank_lin0_k256_llama32_openmath_r256_b128{,_hi}`, `logs/mfro_dimuon_lin0_llama32_openmath_r256_b128{,_lo}`):

| lr | 0.06 | 0.11 | 0.2 | 0.34 | 0.6 | 1.0 |
|---|---|---|---|---|---|---|
| Nyström, merged rule | | 0.35695 | 0.34944 | **0.34823** | 0.35663 | 0.37751 |
| DiMuon, merged rule | 0.36271 | 0.35304 | **0.35000** | 0.35432 | 0.37366 | |

Tuned batch-128 finals:

| arm | tuned final |
|---|---|
| Nyström, merged rule | 0.34823 |
| DiMuon, standard rule | 0.3495 |
| DiMuon, merged rule | 0.35000 |
| Nyström, standard rule | 0.35077 |

- With matched effort, Nyström beats the better DiMuon arm by 0.0013, about three times the seed spread $\sigma \approx 0.0004$, and DiMuon with the merged rule by 0.0018. The batch-128 tie is broken.
- The merged rule helps Nyström by 0.0025 and changes DiMuon by +0.0005. For DiMuon it differs from the standard rule mainly in the time profile of the merged step (`lora_effective_schedule.md` §3), while for Nyström it also keeps the factors balanced (§3 item 5).
- The toy predicted the penalty reduction for Nyström but a tie with DiMuon (G2), so here the toy under-predicts.
- Why the merged rule helps is the subject of `lora_effective_schedule.md`: the standard rules realize a different schedule from the one they are given.

**r side and lr schedule under the merged rule** (Nyström, batch 128, one seed per lr, final eval loss; `logs/mfro_lowrank_{lin0_onesided,lin0_onesided_lrbr,cos,cos_lrbr,hold0sq_lr051,hold0sq_lrbr}_k256_llama32_openmath_r256_b128`). "Identity r side" drops the r × r whitening (`precond="one-sided"`); "quadratic" is $(1-t/T)^2$ with no hold:

| arm | lr 0.2 | lr 0.34 | lr 0.51 | lr 0.6 | lr 0.68 | tuned final |
|---|---|---|---|---|---|---|
| r × r whitening, linear decay | 0.34944 | **0.34823** | | 0.35663 | | 0.34823 |
| identity r side, linear decay | 0.34745 | **0.34742** | | 0.35505 | | 0.34742 |
| r × r whitening, cosine | 0.35276 | **0.35260** | 0.35778 | | | 0.35260 |
| r × r whitening, quadratic | | **0.35540** | 0.35707 | | 0.36119 | $\le 0.35540$ (lower edge) |

- Dropping the r × r whitening improves the final loss by 0.0008, about 2σ. During training the whitened arm leads and the identity arm overtakes it late. Switching from whitening to the identity at 35% of training is worse than either arm: tuned 0.34934 (lr 0.2 / 0.34 / 0.48: 0.34981 / **0.34934** / 0.35227; `logs/mfro_lowrank_lin0_rswitch035_*`). At lr 0.34 it is 0.0025 behind both arms at step 500, so the switch itself costs loss that the run never recovers.
- Linear decay beats cosine by 0.0044 and quadratic by at least 0.0072. The toy predicted the opposite ordering (§4, faithfulness list).

**The r side across d-side preconditioners.** Each row compares an identity r side with the optimizer's own r-side conditioner, each at its tuned lr (linear decay, one seed per lr). $\Delta$ = identity minus the conditioned arm:

| d side | batch, rule | $\Delta$ | source |
|---|---|---|---|
| DiMuon (momentum-energy diagonal) | 16, standard | +0.00001 | `logs/lin0_dimuon_dside_llama32_openmath_r256` |
| PoLoRA (diagonal KL fit) | 128, standard | −0.0023 (identity's optimum 0.035, bracketed by 0.02: 0.35223 and 0.06: 0.34969) | `logs/bsz_kldiag_lin0_llama32_openmath_r256_b128{,_hi,_onesided,_onesided_lo,_onesided_lo2}` |
| Nyström (diagonal + rank 256) | 128, merged | −0.0008 | the table above |

- The identity r side is never worse. Its tuned lr is lower, by about 3× for PoLoRA.
- For Nyström, a 2 × 2 that separates the r-side matrices in the step direction from those in the curvature estimator (lr 0.34; `logs/mfro_lowrank_lin0_{estprod_diride,estide_dirprod}_*`) gives 0.34827 and 0.34803 for the two mixed arms, against 0.34823 (both whitened) and 0.34742 (both identity). Only the both-identity arm stands out.
- Switching from whitening to identity during training costs about 0.003 at step 625, whether the switch is abrupt, ramped over 170 steps or applied to the direction only (branches from one step-394 checkpoint; `logs/mfro_lowrank_lin0_rswbranch_{hard,ramp170,dironly}_*`).

**Why the identity r side.** The evidence has three levels.
1. *Established.* An r-side conditioner can only rotate the polar step (measured overlap ≥ 0.988) or reshuffle its size across $W$'s r directions (`lora_effective_schedule.md` §7). Whitening by $C^{-1/2}$ shifts step energy toward low-$C$ directions, which follows from its form and is measured: with whitening, the smallest 64 of 256 directions receive 35–55% of the step, against 25% with identity (`results/rside_noise/summary.txt`).
2. *Supported.* In the LLM the low-$C$ directions have somewhat lower per-direction gradient SNR. The median within-matrix Spearman(SNR, $c$) is +0.09 to +0.55, the high-$C$ directions have 1.3–1.9× the SNR of the rest, and whitening lowers the SNR-weighted step energy to 0.87–0.95 of identity's. These come from matched steps at two checkpoints, each taken from a single run, so the comparison is clean within a state but not across states. In the CE toy with spare adapter rank, the SNR contrast is about 3×, and whitening only the top-$k^*$ directions removes the penalty (`docs/notes/toy_models.md` F22).
3. *Not established.* That this channel accounts for the size of the gaps (0.0008 Nyström, 0.0023 PoLoRA). Under the tuned lr, which grows roughly as $\sqrt B$, the temperature $\eta/\sqrt B$ is nearly batch-invariant, so batch size gives no clean prediction. At batch 128 the whitened-minus-identity gap does not grow with lr (+0.0020 / +0.0008 / +0.0016 at lr 0.2 / 0.34 / 0.6). Ruled out as explanations: the valley-wall channel (`lora_effective_schedule.md` §8), a schedule warp, and the toy's spare-rank story taken literally (LLM adapters fill about 68% of their rank).

**Schedule against batch size.** Nyström with the merged rule and identity r side, tuned finals, every optimum interior:

| batch, steps | linear | WSD50 | WSD50 − linear |
|---|---|---|---|
| 16, 9000 | 0.34405 | 0.34426 | +0.0002 |
| 16, 1125 | 0.42440 | 0.42472 | +0.0003 |
| 128, 1125 | 0.34742 | 0.34578 | −0.0016 |

(`logs/mfro_lowrank_{lin0,wsd50}_onesided{,_lo,_ms1125,_ms1125_lo}_k256_llama32_openmath_r256_b16`.) At equal step count, only the larger batch makes holding the peak lr pay off, so the schedule preference follows the noise per step, not the number of steps.
- DiMuon prefers linear decay at batch 16, where WSD50 − linear is +0.0018 (`logs/rebuttal_wsd50_dimuon_*`).
- From the smaller batch to the larger, the tuned peak lr grows by less than $\sqrt 8$: 2.5× under WSD50 and about 2.3× under linear decay.

**Hold fraction at batch 128.** The schedule holds the peak lr $\eta$ for $t < hT$ and then decays it linearly to 0 at $T$, so $h = 0$ is linear decay and $h = 0.5$ is WSD50. Both optimizers are bracketed in $h$ and in lr, and their optima differ (bold = each row's optimum, final eval loss at the canonical horizon).

Nyström with the merged rule, identity r side and $k = 256$ (`logs/mfro_lowrank_lin0_onesided{,_lrbr}_k256_llama32_openmath_r256_b128`, `logs/mfro_lowrank_wsd{25,50,75}_onesided_k256_llama32_openmath_r256_b128`):

| $h$ | lr 0.10 | lr 0.14 | lr 0.20 | lr 0.28 | lr 0.34 | lr 0.6 | tuned final |
|---|---|---|---|---|---|---|---|
| 0 | | | 0.34745 | | **0.34742** | 0.35505 | 0.34742 |
| 0.25 | | 0.34838 | **0.34617** | 0.34675 | | | 0.34617 |
| 0.5 | | 0.34691 | **0.34578** | 0.34743 | | | 0.34578 |
| 0.75 | 0.34933 | **0.34788** | 0.34807 | | | | 0.34788 |

DiMuon, standard rule (`logs/bsz_dimuon_{lin0,wsd25,wsd50,wsd50_lo,cos}_llama32_openmath_r256_b128`):

| schedule | lr 2.5e-3 | lr 3.5e-3 | lr 5e-3 | lr 5.5e-3 | lr 7e-3 | lr 1e-2 | lr 1.7e-2 | tuned final |
|---|---|---|---|---|---|---|---|---|
| $h = 0$ | | | | 0.35292 | | **0.34946** | 0.36617 | 0.34946 |
| $h = 0.25$ | | | 0.35109 | | **0.34910** | 0.35398 | | 0.34910 |
| $h = 0.5$ | 0.36062 | 0.35429 | **0.35085** | | 0.35190 | 0.36084 | | 0.35085 |
| cosine | | | | 0.35436 | | **0.35306** | 0.37475 | 0.35306 |

- Nyström is best at WSD50. The shortest hold is within 1σ of it, and the longest trails it by 0.0021.
- DiMuon is best with the shortest hold, which ties linear decay within 1σ. Both beat WSD50 and cosine.
- At each optimizer's best schedule, Nyström leads DiMuon by 0.0033, about 8σ.

**Low-rank size and refresh warmup** (Nyström, WSD50, batch 128). The rank $k$ is `--lowrank_rank`, the rank of the Nyström part of the input-side metric. Refresh warmup (`--lowrank_refresh_warmup`) adds refreshes of that part at steps 1, 2, 4, … before the first periodic refresh at step 200 (`logs/mfro_lowrank_wsd50_onesided_kscan_llama32_openmath_r256_b128`, `logs/mfro_lowrank_wsd50_onesided_rwarm_k256_llama32_openmath_r256_b128`):

| arm | lr 0.14 | lr 0.20 | lr 0.28 | tuned final |
|---|---|---|---|---|
| $k = 128$ | 0.34743 | **0.34659** | 0.34870 | 0.34659 |
| $k = 256$ | 0.34691 | **0.34578** | 0.34743 | 0.34578 |
| $k = 512$ | 0.34675 | **0.34519** | 0.34751 | 0.34519 |
| $k = 256$, refresh warmup | 0.34652 | **0.34602** | 0.34648 | 0.34602 |

- The tuned final improves monotonically with $k$, but each step is at most 2σ (single seed), and at lr 0.28 $k = 512$ does not beat $k = 256$.
- Refresh warmup leaves the tuned final within 1σ and flattens the lr curve (table).
- The largest $k$ adds 9.7 ms/step over $k = 256$ (optimizer step plus steady refresh, `results/timing/k512_vs_k256.txt`), under 0.1% of a step at the larger batch.

**Horizon-matched step speedup at batch 128.** The question is how many steps Nyström needs to reach DiMuon's best batch-128 final, $L^\star_\text{DiMuon} = 0.34910$ ($h = 0.25$). Nyström WSD50 runs at shorter horizons $T$ (`logs/mfro_lowrank_wsd50_onesided_hzn_k256_llama32_openmath_r256_b128`; $T = 1125$ from the hold-fraction table):

| lr | $T = 800$ | $T = 900$ | $T = 1000$ | $T = 1125$ |
|---|---|---|---|---|
| 0.20 | 0.35879 | 0.35386 | 0.35032 | 0.34578 |
| 0.28 | 0.36071 | 0.35588 | 0.35217 | 0.34743 |

Linear interpolation of the lr-0.20 row between $T = 1000$ and $T = 1125$ gives the horizon $T^\star$ at which Nyström reaches $L^\star_\text{DiMuon}$, and the step speedup $S$:

$$T^\star = 1000 + 125\,\frac{0.35032 - 0.34910}{0.35032 - 0.34578} \approx 1034,\qquad S = \frac{1125}{T^\star} \approx 1.09.$$

- $S$ is a lower bound, because the lr is not tuned at $T < 1125$: lr 0.20 beats lr 0.28 at every horizon, and the lower edge is unbracketed.
- The bracketing arm (lr 0.14 at $T = 900$ and $1000$, `params/mfro_lowrank_wsd50_onesided_hznlo_k256_llama32_openmath_r256_b128.json`) is queued.

**Per-step overhead over DiMuon.** With diagnostics off, the recipe's extra time per step over DiMuon is the optimizer step plus the amortized low-rank refresh (every 200 steps):

| term | ms/step | source |
|---|---|---|
| optimizer step, recipe − DiMuon (compiled step) | 14 | `results/timing/recipe_vs_dimuon_final.txt` |
| steady refresh, $k = 256$, 1.12 s / 200 | 6 | `results/timing/k512_vs_k256.txt` |
| total | 20 | |

- The total is about 0.2% of the 11.455 s batch-128 DiMuon step, so the wall-clock speedup equals $S$ to that precision.
- The first refresh of each process can take several seconds longer than later ones, which is a one-time cost and is excluded. The steady refresh is dominated by `eigh(Kfull)` (80–88% of it).

**Best tuned finals** (same tokens at both batches; every optimum interior unless marked):

| optimizer | batch 16 | batch 128 |
|---|---|---|
| Nyström, merged rule, identity r side | 0.34405 (linear) | 0.34578 (WSD50) |
| Nyström, standard rule | 0.34551 | 0.35077 |
| DiMuon, standard rule | 0.34751 | 0.34910 ($h = 0.25$) |
| PoLoRA, standard rule | 0.34774 (whitened) | 0.34870 (identity r side) |
| AdamW | 0.35314 | 0.36260 ($\beta_2$ scaled) |

## 7. Theory models tested

**NQM** (`scripts/theory/nqm_protocol{,_v2,_v3,_v4}.py`, `results/nqm_protocol/summary{,_v2,_v3,_v4}.txt`). The diagonal NQM run under our protocol (fixed tokens, linear decay, lr tuned per arm and batch), with each of the following added in turn:
- an estimated EMA conditioner and noise $\propto H^q$;
- heavy-ball and Nesterov momentum;
- a normalized step;
- noise tied to the loss or to the modes.

In no variant does the strong preconditioner's batch-128 gain disappear (at most one borderline cell), and in the momentum variant the sensitivity to $\beta_1$ sits on the weak arm, the opposite of the LLM. The NQM's large-batch gain is bias in the flat modes, which the weak arm cannot reach in the token budget.

**Toy decompositions** (`results/lora_teacher_ce/radius_{I,J,K}_summary.txt`, 3 seeds unless noted):
- *Schedule (I).* With the merged rule, Nyström minus DiMuon is −0.0016 at both batches under a constant lr and −0.0016 / −0.0019 at the end of a WSD stable phase, but −0.0003 / −0.0002 after the WSD decay and −0.0001 / +0.0003 after the linear decay. The decay removes most of the gain.
- *Critical batch (I, 2 seeds).* Tokens to reach DiMuon's batch-16 loss at $N = 72{,}000$ double at batch 282 for Nyström and 341 for PoLoRA, but not by batch 512 for DiMuon. The strong preconditioner has the *lower* critical batch in the toy, the reverse of the NQM.
- *Drain (J).* A constant-lr checkpoint at 90% of the run, then a low-lr drain: the checkpoint gap −0.0016 / −0.0019 (batch 16 / 128) falls to −0.0004 to −0.0009 after the drain. Most of the constant-lr gain is the noise floor, the rest bias.
- *Exact quadratic (K).* The same optimizers on a quadratic in the merged weights, noise calibrated to the toy: with the standard rules, Nyström minus DiMuon is −10.7% at batch 16 and −2.0% at batch 128. The gain shrinks with batch, which the NQM never produces; it survives at batch 128, which the cross-entropy toy does not. With the merged rule Nyström loses at batch 128 (+33%), unexplained.

## 8. Open

1. Why Nyström reaches the progress-limited side at batch 128 while DiMuon stays noise-limited at both batches (`results/schedule_fsl/theory_phase_summary.txt`).
2. The merged rule helps Nyström at batch 16 too (0.34405 with identity r side against 0.34551 standard). The identity r side and the merged rule have not been separated at batch 16.
3. Which configuration difference turns $\rho$ negative in the batch-16 Nyström run but not in the batch-128 merged-rule run (`lora_effective_schedule.md` §8).
4. Why a larger batch during the decay erases more of the lead at equal tokens (§2).
5. Why the merged rule is pathological on the exact quadratic at batch 128 (K).
6. The toy's noise structure is assumed Fisher-aligned and has not been checked against the Gauss–Newton structure measured in the LLM (`sstar_rank_invariance.md` §9).
7. The low-rank refresh can fail with an ill-conditioned eigendecomposition; seen, not fixed.
8. Pending: the lower lr edge of the horizon-matched speedup (§6), lr 0.14 at $T = 900$ and $1000$ (job 7522794, group `logs/mfro_lowrank_wsd50_onesided_hznlo_k256_llama32_openmath_r256_b128`).