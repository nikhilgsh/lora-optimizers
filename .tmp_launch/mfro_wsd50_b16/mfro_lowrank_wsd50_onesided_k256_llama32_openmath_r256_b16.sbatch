#!/bin/bash
#SBATCH -p gpu
#SBATCH --constraint=rtxblackwell
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:30:00
#SBATCH --mem-per-gpu=160G
#SBATCH --ntasks=3
#SBATCH --job-name=mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b16
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# PURPOSE: B16 WSD50 (hold peak lr 50% of 9000 steps, then linear to 0) on the B128 best arm (Nystrom k256 + cw_merged_fro + precond one-sided, B128 WSD50 lr 0.20 final 0.34578); bs4 x ga4 = 32768 tok/step as lowrank_linear_llama32_openmath_r256_k256. No B16 anchor: lr {0.08,0.13,0.20} from standard-rule B16 optimum 0.055 x ~3.4 (merged-rule optimum shift at B128) x ~0.7 (WSD optimum vs linear) = ~0.13
# REUSE_CHECK: no B16 run of this arm exists (overlap audit: 3/3 new); B16 standard-rule (product, linear, lr 0.055, final 0.34551) and B128 WSD50/linear arms reused, not rerun; a B16 merged-rule loss cannot be derived from B128 or standard-rule runs
# PREDICTION: best at lr 0.13 (0.08 and 0.20 both worse, bracketing); best final below standard-rule B16 linear 0.34551 by >= 0.002 if the merged-rule + one-sided gain transfers from B128
# COST_CUTS: seeds=1 (B128 references are seed 0; seeds only if a gap is within ~2x sigma); steps=9000 (same token budget as the B128 1125-step references, needed for like-for-like final eval); amortize=one 3-task disBatch allocation per group, both groups submitted together; one_run=eval every 250 gives the whole trajectory per cell; no kept checkpoints, no persist probe (rolling keep-last-2, deleted on clean finish); downscale=none (question is about this LLM cell at B16); 3 lrs is the minimum that brackets. expected 3 x 5.58 h = 16.7 GPU-h per group (25 GPU-h at the 8.5 h wall); no further cut applies
# HARDWARE: Blackwell RTX PRO 6000; the B16 standard-rule reference ran on L40S and the B128 arms on Blackwell/H100 -- final eval loss not hardware-dependent beyond kernel noise
# TIMING_BASIS: 9000 x 2.23 s/step (2.087 train s/step steps 21-40 of the Blackwell smoke + 35.5 s eval / 250) x 1 task/gpu x 1.5 = 8.36h <= 8.5h
# ETA: 5.58
# CELLS: 3
# MAX_STEPS: 9000
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 2.23 s/step (Blackwell RTX PRO 6000 40-step smoke .tmp_launch/mfro_wsd50_b16/smoke_out: 2.087 train s/step (steps 21-40) + 35.5 s eval / 250 steps)
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export TASK_FILE="/mnt/home/nghosh/lora/logs/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b16/run_info/tasks"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
