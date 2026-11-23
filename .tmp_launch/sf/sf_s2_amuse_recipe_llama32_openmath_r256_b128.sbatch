#!/bin/bash
#SBATCH -p gpu
#SBATCH --constraint=rtxblackwell
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem-per-gpu=160G
#SBATCH --ntasks=3
#SBATCH --job-name=sf_s2_amuse_recipe_llama32_openmath_r256_b128
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# ETA: 4.34
# CELLS: 3
# MAX_STEPS: 1125
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 13.9 s/step (13.4 s/step Blackwell kl-lowrank-polar-lora k256 B128 eager step (.tmp_launch/wsd50/tmpl_bw_7h.sh header) + 0.33 sf_eval_y + ~0.1 SF update/logging (A6000 bench: 43 ms update; nuclear proxy 2 s per 50 steps))
# PURPOSE: Stage-2 SF, recipe AMUSE arm (run in parallel with Stage 1 by user decision): the same AMUSE spec around kl-lowrank-polar-lora k256 cw_merged_fro precond one-sided, config of mfro_lowrank_wsd50_onesided_k256 log_1 (WSD50 lr 0.20 final 0.34578), lr {0.14,0.20,0.28}; eval_loss at x
# PREDICTION: best lr 0.20 or 0.28; best final within +-0.002 of 0.34578; ladder-edge best -> queue the next lr
# COST_CUTS: seeds=1 (references are seed 0; seed spread sigma~0.0004); steps=1125 (reference horizon: the gate is a final-loss question); amortize=one allocation per arm, one model load per cell; one_run=evals every 125 at x and y give the anytime trajectory; pre-gate: compare eval_loss(x) at step 625 against the WSD reference at 625 and kill cells clearly behind; downscale=none (toy done in docs/notes/precond_schedule_decoupling.md); Polyak cells dropped after the B16 smoke (SF+ m=1 diverged on DiMuon)
# REUSE_CHECK: reference reused: mfro_lowrank_wsd50_onesided_k256 (0.14/0.20/0.28 finals in its logs) and mfro_lowrank_lin0_onesided (0.20 0.34745); argv diffed against log_1's command: only schedule, SF and diagnostics (persist probe, keep_fracs, diagnostics cadence) differ
# HARDWARE: Blackwell RTX PRO 6000 (all references ran on Blackwell)
# SWEEP_SCOPE: pilot
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export CHECKPOINT_EVERY=125   # = eval_every; rolling keep_last 2, rmtree on clean finish
export STEP_COMPILE_MODE=off  # the references ran the eager optimizer step
export TASK_FILE="/mnt/home/nghosh/lora/logs/sf_s2_amuse_recipe_llama32_openmath_r256_b128/run_info/tasks"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
