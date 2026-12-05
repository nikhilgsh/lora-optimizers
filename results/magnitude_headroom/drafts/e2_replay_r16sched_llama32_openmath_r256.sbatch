#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus-per-task=h100_pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --job-name=e2_replay_r16sched_llama32_openmath_r256
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# ETA: 4.50
# CELLS: 1
# MAX_STEPS: 9000
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 1.8 s/step (kl-diag r256 MI300X 1.74 s/step + controller Grams (unmeasured, small))
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export TASK_FILE="/mnt/home/nghosh/lora/logs/e2_replay_r16sched_llama32_openmath_r256/run_info/tasks"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
