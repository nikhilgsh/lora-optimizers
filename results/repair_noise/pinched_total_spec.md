# Total-injection test of the pinched noise law

## Question

Does the side-pinched linear injection reproduce the measured T3/40 within 2× at steps 250, 4500 and 7500, for both arms?

The step-2000 per-mode test (`b_table.log`) gives pinched/realized = 3–5× (geo-mean) on the top 20. The coherent law is 200–600× above realized.

## Estimator

At a checkpoint state, take the mean map at b_seq = 61.6 documents, exactly as `results/flipflop/modes_wrap.py` builds it:

- M = Kᵀ ∘ half, with P_eff = M Mᵀ;
- H = Mᵀ G M, with G the held-out Gauss–Newton (LORA_SHARP_GN_CTX = 32);
- y_j = half(K g_j), for held-out documents j = 1..n (n = 128), in Z space. This is the coordinate of the realized steps.

The two laws are

    I_coh = ½ (ν / b_seq) tr(H Cov_j(y))
    I_pin = ½ (ν / b_seq) Σ_s tr(H_ss Cov_j(y_s))

where s runs over the 224 factors and H_ss is the s-th diagonal block of H.

Hutchinson over documents with multiplier weights, so no per-block products are needed:

    ŷ = Σ_j (w_j − w̄) y_j / √(n−1)

- coherent: one Gaussian weight w_j per document, shared by all factors, so E[ŷᵀHŷ] = tr(H Cov).
- pinched: independent Gaussian weights w_{j,s} per document and factor, so the cross-factor terms vanish in expectation and E[ŷᵀHŷ] = Σ_s tr(H_ss Cov_ss).

Settings:

- 8 draws per law, which is 16 Sandwich products H ŷ per state and arm, about 20 s each. Report the mean and the SE over draws.
- Check: ν/b_seq · ŷᵀŷ / (n−1) should equal ν·trPCov of the mean map.

## Implementation (already written)

Implemented in `results/repair_noise/stepmap_wrap.py` with `RN_MODE=inj` (function `_injection`). `RN_NDRAW` sets the draws (default 8). The output is `b_<arm><suffix>_inj.json`, plus a line `RN_INJ coherent … | pinched …`.

Launch with `results/repair_noise/run_b.sh <arm> <gpu>` and these variables:

- `RN_MODE=inj`
- `RN_STEP=<S>`
- `RN_CKPT=<checkpoint dir>`
- `RN_SUFFIX=_inj<S>`

run_b.sh resumes the checkpoint with its own resolved command and halts after step S+1. The mean-map hook runs at that point, and `fit_scales` uses the step S → S+1.

Memory: about 61 GB peak in the step-2000 run, plus 16 × 0.7 GB of accumulators, so roughly 75 GB. Use rtxblackwell (96 GB); an A6000 runs out of memory in the mean map.

## Checkpoints, and the T3/40 each must match

The checkpoints are the ones the T3 units were measured from (`results/gap_model/floor_model.py` `measured_injection`).

| arm | step | RN_CKPT | measured T3/40 |
|---|---|---|---|
| cand | 250 | /mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12/ckpt250 | 6.45e-4 |
| ℓ=1 | 250 | same ckpt250; its T3 unit `iter250_l1` is the level-one continuation from it (`results/step_decomp/decomp.py` docstring). Verify the meta command carries `--lowrank_track_level_one`, or add it. | 7.46e-4 |
| cand | 4500 | /mnt/ceph/users/nghosh/lora_ckpt/sharpen_decay/lin_cand_lr0.12/keep/ckpt_step4500 | 3.59e-5 |
| ℓ=1 | 4500 | /mnt/ceph/users/nghosh/lora_ckpt/sharpen_decay/lin_cand_l1_lr0.12/keep/ckpt_step4500 | 4.44e-5 |
| cand | 7500 | …/sharpen_decay/lin_cand_lr0.12/keep/ckpt_step7500 | 3.73e-6 |
| ℓ=1 | 7500 | …/sharpen_decay/lin_cand_l1_lr0.12/keep/ckpt_step7500 | 4.6e-6 |

Optional consistency row: step 2000 (long_pair ckpt_step2000). Its realized top-20 injection is 1.7e-6 (cand) and 2.6e-6 (ℓ=1), from `b_table.log`.

## Readout

The law passes if I_pin / (T3/40) lies in [0.5, 2] at all six cells. Report I_coh beside it; it should repeat Table A0's 9–100× excess.

Two caveats on the comparison:

- T3 is window-centred and uses the true Hessian on the decomp probe batch, while H here is held-out GN. A 1.3–1.5× difference between the two is not by itself a failure.
- The realized-step coherent share is about 0.27 (`coherent_share.log`). That share is drift, not injection, so no factor is applied to I.

## Known open issue this test does not settle

Why realized steps lose cross-side coherence. Candidates:

- (i) training-batch noise differs from held-out per-document noise;
- (ii) restoring.

The discriminator for (i) is the train-microbatch projection of steps 2001–2040.
