#!/bin/bash
#SBATCH -p eval
#SBATCH --gpus-per-task=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --mem-per-gpu=100G
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err

# eval partition (own QOS, 32-GPU per-user cap), 16h wall. L40S (CUDA, ffcv-pl): Dimuon Llama-1B r256 measured 9.7k tok/s, ~2.65 s/step wall-inclusive (results/dimuon_smoke_l40s).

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
