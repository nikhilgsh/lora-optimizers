#!/bin/bash
#SBATCH -p gpu
#SBATCH --constraint=rtxblackwell
#SBATCH --mem-per-gpu=160G
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=8:00:00
#SBATCH --ntasks=3
#SBATCH --job-name=mfro_lowrank_wsd50_onesided_hblk_k256_llama32_openmath_r256_b128
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# ETA: 3.91
# CELLS: 3
# MAX_STEPS: 1125
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 12.5 s/step (B128 recipe reference 11.6 s/step Blackwell eager + head-block overhead allowance)
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.
# PURPOSE: head-block-diagonal d-side base (--head_block_base on) under the Nystrom k256 rank-k part on the q/k/v_proj B and o_proj A sides, B128 WSD50 one-sided merged-fro recipe; tests whether the offline head structure (head-block-diag truth closes 0.90-0.99 of the diagonal KL on q/k B) improves the trained loss.
# REUSE_CHECK: reference arm (head_block_base off) = mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128, finals 0.34691/0.34578/0.34743 at lr 0.14/0.20/0.28, reused; no on-disk run has head_block_base=on, and its trained-loss effect cannot be derived offline.
# COST_CUTS: seeds=1 (one-seed ordering against the reused off arm; spread measured on this recipe family); steps=1125 (canonical B128 horizon, the comparison is at the final loss); amortize=one 3-task disBatch allocation, off arm reused from disk; one_run=each run read at every eval (125-step cadence) rather than separate horizons; downscale=none (the effect is about the 1B head layout that the offline evidence measured); 3 lrs bracket the reference optimum 0.20; 3 x 1125 x 12.5 s = 11.7 GPU-h
# PREDICTION: best final within +-0.002 of 0.34578; sign uncertain (B16 smoke: on 0.0016 below off at step 40).

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export STEP_COMPILE_MODE=off   # head_block_base is eager-only (enable_step_compile raises)
export TASK_FILE="/mnt/home/nghosh/lora/logs/mfro_lowrank_wsd50_onesided_hblk_k256_llama32_openmath_r256_b128/run_info/tasks"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
