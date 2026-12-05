#!/bin/bash
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-gpu=160G
#SBATCH --cpus-per-task=8
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --job-name=mq_rebal_a_t5
#SBATCH --constraint="a100-80gb"
#SBATCH --time=14:00:00
# ETA: 7.5
# CELLS: 1
# MAX_STEPS: 9000
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 3.0 s/step ASSUMED for A100-80GB (2x the measured H100 PCIe 1.49 s/step, results/bench/lowrank_h100_v2/diag.log; A100 unmeasured) -> 9000*3.0*1.5 = 11.3h
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export TASK_FILE="/mnt/home/nghosh/lora/multiqueue/e2_rebalance_h100/tasks/mq_rebal_a_t5"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
