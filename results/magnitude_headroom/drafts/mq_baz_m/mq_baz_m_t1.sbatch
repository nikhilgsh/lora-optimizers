#!/bin/bash
#SBATCH --gpus-per-task=1
#SBATCH --mem=160G
#SBATCH --cpus-per-task=12
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
#SBATCH -p eval
#SBATCH --ntasks=1
#SBATCH --job-name=mq_baz_m_t1
#SBATCH --constraint="amdgpu"
#SBATCH --time=02:00:00
# ETA: 0.6
# CELLS: 1
# MAX_STEPS: 1000
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 1.74 s/step kl-diag-polar-lora r256 MI300X (slowest route) -> 1000*1.74*1.5 = 0.73h + model load/compile
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate /mnt/ceph/users/nghosh/envs/ffcv-pl-rocm
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export TASK_FILE="/mnt/home/nghosh/lora/multiqueue/e2_bazscale/tasks/mq_baz_m_t1"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
