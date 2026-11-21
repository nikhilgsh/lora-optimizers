#!/bin/bash
#SBATCH -p gpu
#SBATCH --constraint=rtxblackwell
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:30:00
#SBATCH --mem-per-gpu=160G
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# Blackwell RTX PRO 6000, 8.5h wall >= 9000 x 2.23 s/step (wall-inclusive: 2.09 train + 35.5 s eval / 250 steps, 40-step smoke) x 1.5 = 8.36h.
cd /mnt/home/nghosh/lora
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
