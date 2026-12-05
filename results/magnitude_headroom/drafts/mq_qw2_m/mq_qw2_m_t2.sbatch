#!/bin/bash
#SBATCH --gpus-per-task=1
#SBATCH --mem=160G
#SBATCH --cpus-per-task=12
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
#SBATCH -p eval
#SBATCH --ntasks=1
#SBATCH --job-name=mq_qw2_m_t2
#SBATCH --constraint="amdgpu"
#SBATCH --time=16:00:00
# ETA: 7.50
# CELLS: 1
# MAX_STEPS: 9000
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 3.0 s/step (Qwen2.5-1.5B r256 kl-diag Blackwell 2.474 x1.2 MI300X ratio; conservative for r<=128)
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate /mnt/ceph/users/nghosh/envs/ffcv-pl-rocm
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export TASK_FILE="/mnt/home/nghosh/lora/multiqueue/e2_scollapse_qwen2/tasks/mq_qw2_m_t2"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
