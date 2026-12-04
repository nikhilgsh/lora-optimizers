# estimator_fa: divergence calibration gate and factor-analysis decomposition of polon's d-side metric

Question: is there a divergence D between N(0, Σ*) (Σ* = T + θ*I) and a rank-k + diagonal model whose minimiser
over the budget class gives a principled estimator of the d-side metric? The gate (U2) comes first: D must order
the five trained arms by their final loss. U3 decomposes polon's gap to the minimiser of D, and is meaningful only
once some D passes. Predictions: `PREDICTION.md` (committed before any number was computed).

## Files

| file | role |
|---|---|
| `gpu_capture.py` | U1: split-half S_h = Σ_b x_bᵀx_b and m_h = Σ_b x_b (B16 batches) per side, plus polon's stored pair state |
| `run_gpu.sh`, `run_gpu_part.sh` | U1 runners (smoke + full; split parts on disjoint batch ranges) |
| `merge_parts.py` | sums split parts per half |
| `estimator_fa.py` | U2 arm scores (s, KLf, KLr, J, Q), polon refresh emulation, FA fixed point, U3 16-combo grid; `selftest` |
| `quad_theta.py` | Quad / QuadM / QuadM2 arm scores and the θ-argmin of each criterion for P = (T_1 + θI)⁻¹ |
| `summarize.py` | gate table (Kendall τ, flipped pairs) and Shapley shares |
| `run_cpu.sh`, `run_quad.sh` | one process per side on the genx allocation |

Large outputs live on ceph: `/mnt/ceph/users/nghosh/estimator_fa_T/` (`step<N>[_n512]/` T captures,
`rows/<tag>/` per-side JSON).

## Commands

```bash
# U1, on a GPU allocation (srun --jobid=<id> --overlap ...)
bash results/estimator_fa/run_gpu.sh <ckpt>/ckpt_step562 s562                  # n = 64 B16 batches per half
bash results/estimator_fa/run_gpu_part.sh <ckpt>/ckpt_step562 0 256 _p0         # n = 512 per half, in two parts
bash results/estimator_fa/run_gpu_part.sh <ckpt>/ckpt_step562 512 256 _p1
python results/estimator_fa/merge_parts.py $TD/step562_n512 $TD/step562_p0 $TD/step562_p1
# U2 + U3 and the Quad add-on, on the genx allocation
python results/estimator_fa/estimator_fa.py selftest
bash results/estimator_fa/run_cpu.sh  $TD/step562 $TD/rows/s562_n64
bash results/estimator_fa/run_quad.sh $TD/step562 $TD/rows/q562_n64
python results/estimator_fa/summarize.py $TD/rows/s562_n64
```
`<ckpt>` = `/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1`,
`$TD` = `/mnt/ceph/users/nghosh/estimator_fa_T`.

## Results

(filled in below after the runs)
