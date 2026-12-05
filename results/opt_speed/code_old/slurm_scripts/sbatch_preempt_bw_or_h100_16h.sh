#!/bin/bash
#SBATCH -p gpupreempt
#SBATCH --qos=gpupreempt
#SBATCH --requeue
#SBATCH --constraint="rtxblackwell|h100"
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --mem-per-gpu=160G
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err

# Blackwell OR H100 (80 GB fits the ~55 GB dense-metric arm), no reservation (rocky9 no longer exists), gpupreempt + --requeue, 16h wall (a 9000-step run at ~3.4 s/step x 1.5), 160G host RAM per GPU
# for the kl-rotdiag-polar-lora dense-metric arm (~55 GB GPU, large pinned state).

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs

source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -euo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false

module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
