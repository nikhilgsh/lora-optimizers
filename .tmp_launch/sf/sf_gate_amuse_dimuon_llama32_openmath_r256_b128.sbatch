#!/bin/bash
#SBATCH -p gpu
#SBATCH --constraint=rtxblackwell
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem-per-gpu=160G
#SBATCH --ntasks=5
#SBATCH --job-name=sf_gate_amuse_dimuon_llama32_openmath_r256_b128
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# ETA: 4.53
# CELLS: 5
# MAX_STEPS: 1125
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 14.5 s/step (14.0 s/step Blackwell dimuon-lora B128 eager step (.tmp_launch/dimuon_wsd50) + 0.33 sf_eval_y + ~0.1 SF update/logging (A6000 bench: 43 ms update; nuclear proxy 2 s per 50 steps))
# PURPOSE: Stage-1 SF gate, DiMuon AMUSE arm: is AMUSE Schedule-Free (alpha=lr*min(1,t/56), beta_t=1-(56/t)^0.8 (1-0.6) after T0=56, c_t from lr^2 weights) around dimuon-lora at least as good as tuned WSD25 0.34910 (@7e-3) / linear 0.34946 (@1e-2), B128 Llama-3.2-1B OpenMath r256 1125 steps? eval_loss is at x
# PREDICTION: best lr 1e-2 or 1.4e-2; best final within +-0.002 of 0.34910 (55% credence <= 0.34950); if the best sits at a ladder edge (5e-3 or 2e-2) queue the next lr before any comparison
# COST_CUTS: seeds=1 (references are seed 0; seed spread sigma~0.0004); steps=1125 (reference horizon: the gate is a final-loss question); amortize=one allocation per arm, one model load per cell; one_run=evals every 125 at x and y give the anytime trajectory; pre-gate: compare eval_loss(x) at step 625 against the WSD reference at 625 and kill cells clearly behind; downscale=none (toy done in docs/notes/precond_schedule_decoupling.md); Polyak cells dropped after the B16 smoke (SF+ m=1 diverged on DiMuon)
# REUSE_CHECK: baselines reused: bsz_dimuon_wsd25 (5e-3 0.35109 / 7e-3 0.34910 / 1e-2 0.35398), bsz_dimuon_lin0 (5.5e-3 0.35292 / 1e-2 0.34946 / 1.7e-2 0.36617); no Schedule-Free run exists and an averaged-iterate final cannot be derived from decaying-schedule runs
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
export TASK_FILE="/mnt/home/nghosh/lora/logs/sf_gate_amuse_dimuon_llama32_openmath_r256_b128/run_info/tasks"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
