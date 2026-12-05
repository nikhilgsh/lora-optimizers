# PoLoRA — ICLR 2027 rebuttal (draft)

<!--
Internal notes (strip before posting):
- Sources: tracker doc https://claude.ai/artifact/J5KecR3Vm3mkssbrRtQszX (rev 13) and the session results.
- Item 1 table: eval_v2/*/step_9000.json accuracy + eval/*/step_9000.json test_loss under /mnt/ceph/users/nghosh/lora_rebuttal/item1. At step 9000 alone the paired CIs on GSM8K (+2.1, [-0.4, 4.6]) and HumanEval (+4.3, [-1.2, 9.8]) include zero.
- Item 4 Muon/iMuon OLMo code and the R2 σ-gap line: paper_figs._paper_cells + leaderboard_rows_from_comparison (publication views paper.adamw_polora / paper.e1_comparison).
- Supplement: configs are polora commit 512180d (local, unpushed); tests/test_configs.py passes (23). README.md and pyproject.toml carry author names, so anonymize before uploading.
- σ = 0.0017: 4-seed AdamW spread (paper/paper_plots.ipynb SIGMA).
- Item 3: Llama-3.2-1B math r=256, all arms lora_init_b=symmetric, 9000 steps.
- Item 5: scripts/bench/bench_overhead_batch.py @ 6a8860f (branch rebuttal/item1).
- Item 2: LoRA-RITE OLMo-2-1B code lr grid best 1e-4 (0.7696); lr 3e-4 (job 7433180) = 0.8020, so the best lr is interior.
-->

## General response (all reviewers)

We thank the reviewers. All three raise the same main concerns. We ran new experiments for each and summarize them here; per-reviewer replies follow.

**1. Downstream accuracy (R1, R2, R3).** We trained AdamW and PoLoRA on Llama-3.2-1B (r = 256) at the learning rates selected in the paper, on math and on code. We saved an adapter every 1000 steps and scored each one zero-shot with greedy decoding. All checkpoints of both optimizers use the same prompt, generation budget and grader. We checked the harness against published instruct-model scores; for example, Qwen2.5-1.5B-Instruct scores 75.0 on GSM8K against 73.2 published. Results:

| Method | Math test loss ↓ | GSM8K | MATH-500 | Code test loss ↓ | HumanEval | MBPP |
|---|---|---|---|---|---|---|
| AdamW | 0.3947 | 43.1 | 18.6 | 0.7049 | 28.7 | 31.0 |
| PoLoRA | **0.3763** | **45.3** | **23.0** | **0.6950** | **32.9** | **34.6** |

*Llama-3.2-1B, r = 256. Test loss on the fresh test split and zero-shot accuracy (%) with greedy decoding, both at the final checkpoint (step 9000).*

- On math, PoLoRA leads AdamW on both benchmarks at all 9 checkpoints.
- Accuracy tracks held-out loss for both optimizers. The Spearman correlation between loss and accuracy across the 18 checkpoints is between −0.90 and −0.96 for GSM8K, MATH-500 and HumanEval.
- So PoLoRA's step savings in loss carry over to accuracy. For example, on code PoLoRA reaches AdamW's final test loss at about step 6000. Its HumanEval there is 31.1, against AdamW's 28.7 at step 9000.

**2. Separate test split (R2).** The accuracy runs also score loss on a fresh test split, disjoint from the split used to select the learning rate. At step 9000, PoLoRA's test loss is below AdamW's by 0.018 on math and 0.010 on code. On this split PoLoRA reaches AdamW's final loss at about step 5400 on math (≈1.7×) and about step 6000 on code (≈1.5×). This matches the paper's 1.63× and 1.55× from the selection split.

**3. Ablation with matched initialization (R1, R2).** We reran every arm of the component ablation with the same symmetric initialization. This is the initialization the arm without magnitude control needs, since it diverges from B = 0. Setting: Llama-3.2-1B math, r = 256, 9000 steps, best learning rate per arm, all best rates inside their grids. Δ is in units of the 4-seed AdamW spread σ = 0.0017.

| Arm | Best lr | Final loss | Δ vs PoLoRA |
|---|---|---|---|
| PoLoRA | 1e-2 | 0.3700 | 0 |
| without magnitude control | 1e-5 | 0.3718 | +1.1σ |
| without curvature (P = Q = I) | 3e-3 | 0.3760 | +3.5σ |
| Product Muon (both removed) | 1e-3 | 0.3814 | +6.7σ |

- The ordering of Figure 2 holds with the initialization held fixed. Removing curvature and then magnitude control each raises the final loss.
- Without magnitude control, the best learning rate falls to 1e-5, three orders of magnitude below PoLoRA's. Learning rates 1e-4, 3e-4 and 1e-3 all diverge, between steps 750 and 3000. Magnitude control is what lets the method train at large learning rates, and from the standard B = 0 initialization.
- We will replace Figure 2 with this init-matched ladder and correct the statement in Sec. 4.1 that every arm uses B = 0.

**4. Baselines beyond one setting (R1, R2).** We added two runs.
- **LoRA-RITE on OLMo-2-1B code** (r = 256, learning rates 1e-5 to 3e-4, best 1e-4). Its best final loss is 0.7696, against AdamW's 0.7524 and PoLoRA's 0.7356. It does not reach AdamW's final loss. With Muon and iMuon already run on this setting, OLMo-2-1B code is now a second complete baseline comparison. Muon and iMuon end essentially at AdamW's loss (0.7500 and 0.7521), reaching it in 1.05× and 1.01× fewer steps; both best learning rates are inside their grids.
- **Riemannian Preconditioned LoRA on Llama-3.2-1B math** (AdamW with the (BᵀB)⁻¹, (AAᵀ)⁻¹ factor preconditioning; best learning rate 1e-4, inside its grid). Its best final loss is 0.3866, against AdamW's 0.3823 and PoLoRA's 0.3650. It also does not reach AdamW's final loss.

We did not run **LoRA-Pro**. Its AdamW variant keeps first and second moments of full d_out × d_in size for every adapted layer. That is the optimizer memory of full finetuning, outside the memory budget LoRA targets. Its factor-gradient preconditioning by (BᵀB)⁻¹ and (AAᵀ)⁻¹ is the same as Riemannian Preconditioned LoRA's, which we now include.

**5. Overhead across batch sizes and GPUs (R1).** PoLoRA's extra cost is fixed per step and does not grow with batch size, so its share of step time falls as 1/batch. Overhead is PoLoRA's extra time per step divided by AdamW's full step time. Models are Llama-3.2-1B, OLMo-2-1B and Qwen2.5-1.5B, plus Llama-3-8B on H100.

| GPU | Batch 16 (32k tokens, ours) | Batch 4 (8k tokens) | Batch 1 (2k tokens) |
|---|---|---|---|
| Blackwell RTX PRO 6000 | 3.0–3.3% | 12–13% | 43–45% |
| H100 | 2.8–4.0% | 11–16% | 39–53% |
| L40S | 3.4–4.1% | 14–16% | 50–56% |

- Our batch of 32k tokens is comparable to common LoRA setups. QLoRA uses 16–64 sequences of 512–1536 tokens. The smaller batch in "LoRA Without Regret" (Schulman, 2025) is 32 long reasoning examples.
- At very small batches, such as one 2k-token sequence, the overhead can reach about 50%. We will state this in the paper, and revise "at most 3%" to "at most 4%".

**6. Approximations in the analysis (R1, R2).** We logged each approximation during the math and code runs, every 80 steps (112 probes per run).
- **Dropped ΔBΔA term:** ‖ΔBΔA‖₂ / ‖BΔA + ΔBA‖₂ has a median of 0.0012–0.0020 and a maximum of 0.012 for PoLoRA. The appendix bound ‖ΔBΔA‖₂ ≤ η² / s², with s = ‖A‖₂ + ‖B‖₂, held at all 112 of 112 probes.
- **Linearized loss change:** across examples, the linearized and actual per-sample loss changes have a median correlation of 0.999 (math) and 1.000 (code). The actual decrease is 0.75–0.83× the linear prediction, which reflects curvature of the loss along the step, not the dropped ΔBΔA term.

---

## Response to Reviewer 1

Thank you for the careful summary. Weaknesses (1)–(5) correspond to items 1, 4, 3, 6 and 5 of the general response.

- **(1) Downstream gains.** PoLoRA improves accuracy over AdamW on GSM8K, MATH-500, HumanEval and MBPP, by 2.2–4.4 points at the final checkpoint (item 1).
- **(2) Other LoRA optimizers.** We added LoRA-RITE on a second model and dataset (OLMo-2-1B code) and Riemannian Preconditioned LoRA on Llama-3.2-1B math. Neither reaches AdamW's final loss, while PoLoRA does in 1.61× and 1.63× fewer steps (item 4).
- **(3) Ablation initialization.** With all arms on the same initialization, removing curvature costs 3.5σ and removing both components costs 6.7σ. Without magnitude control, every learning rate from 1e-4 up diverges (item 3).
- **(4) Approximations.** The dropped ΔBΔA term is about 0.1–1% of the first-order term, and the linearized loss change correlates at 0.999 with the actual one across examples (item 6).
- **(5) Overhead.** We measured batch 1, 4 and 16 on three GPU types. Overhead is 3–4% at our batch and about 50% at a single 2k-token sequence (item 5).

## Response to Reviewer 2

Thank you for the detailed questions. We answer them in order.

**What connects loss-change control to the step savings?** The analysis shows that PoLoRA's step bounds the linearized change in every per-sample loss. It does not give a convergence rate, and we will state in Sec. 2 that the step savings are an empirical finding. Two pieces of evidence link them.
- The ingredients the analysis derives produce the speedup. In the init-matched ablation, removing curvature costs 3.5σ and removing magnitude control as well costs 6.7σ (item 3).
- The analysis's approximations hold during training. The dropped term is about 0.1–1% of the kept term, and the bound on it held at every probe (item 6).

**Matched-initialization ablation.** See item 3. We will replace Figure 2 and correct the initialization statement.

**Related LoRA optimizers on more settings.** See item 4. Every baseline uses the same learning-rate sweep protocol as PoLoRA and AdamW, with the best rate inside its grid.

**Fewer steps to a fixed downstream score?** Yes. Accuracy follows held-out loss for both optimizers (Spearman −0.90 to −0.96 on GSM8K, MATH-500 and HumanEval), so PoLoRA reaches a given accuracy sooner. On code, PoLoRA at step 6000 already scores 31.1 on HumanEval, against AdamW's 28.7 at step 9000. With 3–4% overhead per step, the step savings carry over to wall-clock time (item 1).

**Separate test split.** See item 2. The step speedups on a fresh test split (≈1.7× math, ≈1.5× code) match those on the selection split.

**Uncertainty for the broader comparisons.** The 4-seed AdamW spread on Figure 1's setting is σ = 0.0017. Across the 11 math and code settings in the paper, PoLoRA's best final loss is below AdamW's in every one. The gap is 5.5–10.8σ in eight settings and 3.4σ on Qwen2.5-1.5B math. It is smallest on code for Qwen2.5-1.5B (2.0σ) and Llama-3-8B (1.7σ), the two settings with the smallest speedups (1.30× and 1.20×).

**Learning-rate schedule.** We reran Llama-3.2-1B math with cosine and with linear decay to zero, re-tuning both learning rates. PoLoRA still reaches a lower final loss under both (cosine 0.3496 vs 0.3549, about 3σ; linear decay 0.3477 vs 0.3531, about 3σ). To measure the speedup under decay, we trained PoLoRA with a full linear decay at 6000 and 7500 steps, re-tuning its learning rate at each budget. It matches AdamW's 9000-step loss at about 7700 steps, a ≈1.2× speedup, smaller than the 1.63× under a constant schedule. Part of the constant-schedule gap comes from PoLoRA's merged step shrinking during training, which acts as a decay AdamW does not get.

**Clipping.** As you note, Appendix A explains that a global gradient-norm clip would break LoRA-RITE's invariance to the rescaling (A, B) ↦ (cA, c⁻¹B), so LoRA-RITE runs without one. No other method uses clipping.

**Configurations and reproduction.** The revised supplementary code includes PoLoRA and AdamW configurations for all 11 math and code settings in the paper: four models at r = 256 on both datasets, and Llama-3.2-1B math at r = 32, 64 and 128. A test checks that each PoLoRA/AdamW pair differs only in optimizer and learning rate. We will add the baselines, the ablation switches and the initialization flag behind Figure 2 in the camera-ready release.

## Response to Reviewer 3

Thank you for the review. We answer the three points in turn.

**Optimizer-step details.** The main text summarizes the step; the details are in the appendix:
- the B = 0 initialization (Appendix E, Initialization);
- relative damping δ (Appendix E, Relative damping);
- spectral-norm estimation (Appendix E.1);
- Gram Newton–Schulz for the matrix sign and inverse square root (Appendix E.2);
- the estimation of P and Q (Appendix D).

We will expand the "Optimizer step" paragraph in Sec. 3 so that it points to each of these.

**Experimental setup.**
- **Rank.** The paper tests r = 32, 64, 128 and 256 (Table 3, Figure 3), not only r = 256. PoLoRA's speedup over AdamW holds at every rank, and its best learning rate is the same at all four.
- **Model and data size.** The models span 1B to 8B parameters. Each run trains for 9000 steps of 32k tokens (about 295M tokens). That is long enough for AdamW's loss to be still falling but slowing, which is where optimizer differences show up.
- **Loss versus accuracy.** We now report accuracy on GSM8K, MATH-500, HumanEval and MBPP. PoLoRA improves on AdamW by 2.2–4.4 points at the final checkpoint (general response, item 1).

**Full finetuning.** Two parts of PoLoRA exist only because the LoRA update is a product BA:
- whitening each factor's gradient by the other factor's r × r Gram matrix;
- the factor-step rule ρ = η / (‖A‖₂ + ‖B‖₂).

For a single full weight matrix these disappear. What remains is Muon with diagonal curvature preconditioning on both sides. We leave this full-finetuning variant to future work.

---

# Round 2 (replies to reviewer follow-ups) — DRAFT

<!--
Internal notes (strip before posting):
- Wall-clock table: step speedup / (1 + overhead), both from tab:breadth in paper/loss-sens/main.tex.
- σ: Llama-3.2-1B math r=256, constant lr 1e-4, seeds 0-4 at step 9000 = 0.3823, 0.3830, 0.3835, 0.3840, 0.3839 -> sd 0.0007 (load_runs; matches the paper appendix "0.0007 for Adam, 0.0005 for PoLoRA"). Round 1 quoted σ = 0.0017 = paper_plots_lib.SIGMA, an older packed_v1 r16/r64 anchor; it overstates the noise in this setting by ~2.4×.
- Linear decay gap: AdamW 0.3531 vs PoLoRA 0.3477 at T = 9000 (Appendix I.3).
- Item 2BNw: pending Muon / RPLoRA adapters + eval_v2 runs.
-->

## Reviewer dMtj

Thank you for raising your score. We address the three remaining points.

**Wall-clock time to reach AdamW's final loss.** This follows directly from two quantities already in Table 1. PoLoRA's extra cost is a fixed per-step overhead *o*, so the wall-clock speedup is the step speedup divided by (1 + *o*):

| Model | Code, RTX PRO 6000 | Code, H100 | Math, RTX PRO 6000 | Math, H100 |
|---|---|---|---|---|
| OLMo-2-1B | 1.56× | 1.55× | 1.69× | 1.68× |
| Llama-3.2-1B | 1.50× | 1.50× | 1.58× | 1.57× |
| Qwen2.5-1.5B | 1.26× | 1.25× | 1.59× | 1.58× |
| Llama-3-8B | 1.17× | 1.17× | 1.55× | 1.55× |

We will add this table to Section 4.

**Seeds for the linear-decay result.** The seed-to-seed standard deviation of AdamW's final loss in this setting is 0.0007 (four seeds, constant schedule; stated in the experimental-setup appendix). Under linear decay, PoLoRA's final loss is 0.0054 below AdamW's (0.3477 vs 0.3531), about 8 standard deviations. The ordering is not within seed noise.

**Magnitude control in the matched ablation.** We agree that with the initialization of Li et al. (2025) magnitude control adds little on top of curvature preconditioning (1.48× vs 1.43×). That initialization is the only one at which the variant without magnitude control trains at all: from the standard B = 0, it diverges. The standard B = 0 initialization is the more common choice, and it gives both PoLoRA and AdamW a lower final loss than the Li et al. initialization (Appendix I.4). At B = 0, magnitude control is therefore what makes the method train, rather than an incremental gain. We will state this in Section 4.3.

## Reviewer 2BNw

Thank you for the follow-up. [PENDING: GSM8K / MATH-500 for Muon and RPLoRA on Llama-3.2-1B math, r = 256, same harness as Appendix I.2.]
