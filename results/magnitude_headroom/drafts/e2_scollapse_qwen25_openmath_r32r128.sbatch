#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus-per-task=h100_pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --ntasks=8
#SBATCH --job-name=e2_scollapse_qwen25_openmath_r32r128
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# ETA: 7.50
# CELLS: 8
# MAX_STEPS: 9000
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 3.0 s/step (Qwen2.5-1.5B r256 kl-diag Blackwell 2.474 x1.2 MI300X ratio; conservative for r<=128)
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export TASK_FILE="/mnt/home/nghosh/lora/logs/e2_scollapse_qwen25_openmath_r32r128/run_info/tasks"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
