#!/bin/bash
#SBATCH -p gpu
#SBATCH --constraint=h100-80gb
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --mem-per-gpu=160G
#SBATCH --ntasks=3
#SBATCH --job-name=mfro_lowrank_lin0_k256_llama32_openmath_r256_b128
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# PURPOSE: does the merged Frobenius magnitude rule (--cw_merged_fro: per pair ||(alpha/r)(B dA + dB A)||_F = lr) beat the standard Nystrom rule at B128 / 1125 steps / linear decay on Llama-3.2-1B OpenMath r256; ladder lr {0.11, 0.2, 0.34} brackets the reference's own median merged step (~0.2 x schedule; merged_tangent_over_lr ~2.03 at lr 0.1)
# REUSE_CHECK: no on-disk LLM run uses cw_merged_fro (logs/*: flag added in 6b154641); reference arm = bsz_lowrank_lin0_k256_llama32_openmath_r256_b128_ext (standard rule, lr 0.1, final eval 0.35077) plus the DiMuon B128 baseline, both reused, not rerun; derivation considered: the mfro step size is derived from the reference's merged_step norms (this sets the ladder), but the loss under a per-pair-equalized merged step cannot be derived from any stored run, and the CE toy only covers toy scale
# PREDICTION: (pre-registered from toy sweeps R/F/G) best mfro final eval < 0.35077 (standard Nystrom B128) and within ~0.001 of 0.3495 (DiMuon B128): the merged rule removes most of the B128 penalty but does not turn the preconditioner into a large-batch win (toy G2 failed: nys_mfro - dimuon +0.0002). >= 0.35077 falsifies the toy magnitude-rule account; < 0.3485 contradicts G2. merged/lr = 1 per pair, floor hits 0
# COST_CUTS: seeds=1 (reference seed 0; seeds only if the gap is within ~2x of sigma); steps=1125 (the reference horizon, needed for a like-for-like final eval); amortize=one 3-task disBatch allocation, no trunk; one_run=eval every 125 gives the whole trajectory per cell; downscale=none (the question is about this LLM cell); batch 16 deferred; one variant (merged_fro) only; reuse of the existing Nystrom and DiMuon B128 baselines
# HARDWARE: H100 PCIe (feature h100-80gb), matching the reference run (mfu_peak_tflops 756 = "H100 PCIE" in lora_playground/mfu.py)
# ETA: 3.62
# CELLS: 3
# MAX_STEPS: 1125
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 11.6 s/step (reference bsz_lowrank_lin0_k256_llama32_openmath_r256_b128_ext on H100 PCIe: 12552 s train + 9 evals x 32 s + load over 1125 steps; mfro/ref step ratio 1.001 in the 40-step H100 smoke)
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export CHECKPOINT_EVERY=125   # the reference run checkpointed every 125 (= eval_every)
export TASK_FILE="/mnt/home/nghosh/lora/logs/mfro_lowrank_lin0_k256_llama32_openmath_r256_b128/run_info/tasks"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
