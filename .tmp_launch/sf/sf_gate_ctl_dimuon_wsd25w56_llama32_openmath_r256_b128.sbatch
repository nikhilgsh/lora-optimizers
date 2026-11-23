#!/bin/bash
#SBATCH -p gpu
#SBATCH --constraint=rtxblackwell
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem-per-gpu=160G
#SBATCH --ntasks=1
#SBATCH --job-name=sf_gate_ctl_dimuon_wsd25w56_llama32_openmath_r256_b128
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# ETA: 4.38
# CELLS: 1
# MAX_STEPS: 1125
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 14.0 s/step (14.0 s/step Blackwell dimuon-lora B128 eager step (.tmp_launch/dimuon_wsd50))
# PURPOSE: Control for the SF gate: DiMuon WSD25 lr 7e-3 = bsz_dimuon_wsd25 log_1 (0.34910) + 56-step linear warmup only; separates the warmup from Schedule-Free in the AMUSE comparison
# PREDICTION: within +-0.001 of 0.34910 (warmup of 5% of a run at a moderate lr rarely moves the final)
# COST_CUTS: seeds=1 (references are seed 0; seed spread sigma~0.0004); steps=1125 (reference horizon: the gate is a final-loss question); amortize=one allocation per arm, one model load per cell; one_run=evals every 125 at x and y give the anytime trajectory; pre-gate: compare eval_loss(x) at step 625 against the WSD reference at 625 and kill cells clearly behind; downscale=none (toy done in docs/notes/precond_schedule_decoupling.md); Polyak cells dropped after the B16 smoke (SF+ m=1 diverged on DiMuon)
# REUSE_CHECK: the no-warmup run is bsz_dimuon_wsd25 log_1; no warmup hold_power run exists (hold_power rejected warmup before 7ff55a5f)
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
export TASK_FILE="/mnt/home/nghosh/lora/logs/sf_gate_ctl_dimuon_wsd25w56_llama32_openmath_r256_b128/run_info/tasks"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
