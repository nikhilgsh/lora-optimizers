#!/bin/bash
#SBATCH -p gpu
#SBATCH --constraint=h100-80gb
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --mem-per-gpu=160G
#SBATCH --ntasks=1
#SBATCH --job-name=mfro_lowrank_lin0_onesided_k256_llama32_openmath_r256_b128
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# ETA: 3.62
# CELLS: 1
# MAX_STEPS: 1125
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 11.6 s/step (reference mfro_lowrank_lin0_k256_llama32_openmath_r256_b128 lr 0.34 on H100 PCIe: 12587 s train / 1125 steps + 9 evals x 32 s + load; smoke step-20 train_elapsed equal across the 3 arms (290-295 s))
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.
# PURPOSE: cell (3) of 3: identity r side (--precond one-sided: C_B = C_A = I_r in the direction and the estimators; the d-side diag + rank-k Nystrom metric kept), linear decay, lr 0.34, on Nystrom PoLoRA + cw_merged_fro at B128 / 1125 steps; every other flag = reference lr 0.34 cell. CE-toy bracket (results/lora_teacher_ce/gamma_cos/summary.txt TEST 2b): cosine and hold-T/4+(1-u)^2 are both optimal at x1.00 the tuned linear peak at B128 and B16 (x0.85 and x1.15 worse), so lr = 0.34 (the LLM-tuned linear peak) is used unchanged
# REUSE_CHECK: reference arm = mfro_lowrank_lin0_k256_llama32_openmath_r256_b128 lr 0.34 (linear, product, final eval 0.34823) is reused, not rerun; no on-disk run uses hold_power or precond one-sided on kl-lowrank-polar-lora (both added in baf725d0); derivation considered: the final loss under a different lr trajectory / r-side preconditioner cannot be derived from stored runs (the CE toy gives the prior, not the LLM number)
# PREDICTION: final eval within +-0.001 of 0.34823 (identity r side does not lose; smoke step 40 train loss +1.6% vs product, expected to close); > 0.34923 means the r x r whitening carries real gain under the merged rule
# COST_CUTS: seeds=1 (reference seed 0; seeds only if a gap is within ~2x of sigma); steps=1125 (the reference horizon, needed for a like-for-like final eval); amortize=3 concurrent 1-GPU jobs, one cell each, no shared trunk (the schedules diverge from step 1 for cos and at t=281 for hold, and one-sided from step 1); one_run=eval every 125 gives each trajectory; downscale=none (the question is this LLM cell; the CE toy already ran the downscaled version)
# HARDWARE: H100 PCIe (feature h100-80gb), matching the reference run (mfu_peak_tflops 756 = H100 PCIE); smoke ran on H100 PCIe too
# SMOKE: .tmp_launch/sched_os_llm/smoke_out/verdict.txt (40 steps per arm, production wrapper, SMOKE_VERDICT: PASS)

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export CHECKPOINT_EVERY=125   # as in the reference run (= eval_every)
export TASK_FILE="/mnt/home/nghosh/lora/logs/mfro_lowrank_lin0_onesided_k256_llama32_openmath_r256_b128/run_info/tasks"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
