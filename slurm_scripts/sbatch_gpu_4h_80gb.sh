#!/bin/bash
#SBATCH -p gpu
#SBATCH --constraint=a100-80gb|h100|h200|rtxblackwell
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# gpu partition, any 80 GB-class card (A100-80GB, H100, H200, Blackwell); 4 h wall for short single-GPU tasks
# (about 1 h measured) so the job can backfill. Counts against the gpu QoS cap.

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs

source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false

module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
