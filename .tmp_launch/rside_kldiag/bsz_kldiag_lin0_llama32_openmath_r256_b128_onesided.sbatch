#!/bin/bash
#SBATCH -p gpu
#SBATCH --constraint=rtxblackwell
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --mem-per-gpu=160G
#SBATCH --ntasks=3
#SBATCH --job-name=bsz_kldiag_lin0_llama32_openmath_r256_b128_onesided
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# PURPOSE: diagonal PoLoRA (kl-diag-polar-lora, standard rule) B128/1125/linear, single change vs reference bsz_kldiag_lin0_llama32_openmath_r256_b128{,_hi}: --precond one-sided (C_B = C_A = I_r in direction and estimator); lr 0.06/0.1/0.17 = x0.6/x1/x1.7 of the tuned 0.1
# REUSE_CHECK: whitened reference reused, not rerun: product finals lr 0.055/0.1/0.17/0.3 = 0.35625/0.35096/0.35386/0.37295 (bracketed at 0.1); no merged-rule kl-diag B128 group exists; derivation considered: the identity-r-side loss is not derivable from stored product runs (different update every step)
# PREDICTION: tie-or-better, as for DiMuon (tie) and Nystrom (identity -0.0008): best one-sided final in [0.3495, 0.3525] vs product 0.35096, optimum at lr 0.1 (0.06 and 0.17 both worse)
# COST_CUTS: seeds=1 (reference is seed 0; DiMuon/Nystrom comparisons were single-seed); steps=1125 (the reference horizon, needed for the paired final); amortize=none (each lr is its own trajectory); one_run=evals every 125 from each run; downscale=none (LLM cell question); lr=3 points, the minimum that brackets
# HARDWARE: RTX PRO 6000 Blackwell (reference task 0/1 ran on Blackwell, _hi on H100; class mixing accepted for loss comparisons)
# ETA: 3.62
# CELLS: 3
# MAX_STEPS: 1125
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 11.6 s/step (reference bsz_kldiag_lin0_llama32_openmath_r256_b128 wall 12925-13010 s / 1125 steps, Blackwell, wall-inclusive)
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export TASK_FILE="/mnt/home/nghosh/lora/logs/bsz_kldiag_lin0_llama32_openmath_r256_b128_onesided/run_info/tasks"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
