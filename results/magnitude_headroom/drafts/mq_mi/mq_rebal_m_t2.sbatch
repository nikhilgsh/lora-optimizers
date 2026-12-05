#!/bin/bash
#SBATCH --gpus-per-task=1
#SBATCH --mem=160G
#SBATCH --cpus-per-task=12
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
#SBATCH -p eval
#SBATCH --ntasks=1
#SBATCH --job-name=mq_rebal_m_t2
#SBATCH --constraint="amdgpu"
#SBATCH --time=11:00:00
# ETA: 5.7
# CELLS: 1
# MAX_STEPS: 9000
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 2.27 s/step kl-diag-polar-lora K=10, MI300X ROCm, results/magnitude_headroom/rebalance_smoke_rocm/chain.out (evals 20->30) -> 9000*2.27*1.5 = 8.5h
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate /mnt/ceph/users/nghosh/envs/ffcv-pl-rocm
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export TASK_FILE="/mnt/home/nghosh/lora/multiqueue/e2_rebalance_h100/tasks/mq_rebal_m_t2"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
