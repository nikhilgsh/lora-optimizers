#!/bin/bash
#SBATCH -p gpu
#SBATCH --constraint=h100-80gb
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --mem-per-gpu=160G
#SBATCH --ntasks=2
#SBATCH --job-name=mfro_lowrank_lin0_onesided_lrbr_k256_llama32_openmath_r256_b128
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# ETA: 3.62
# CELLS: 2
# MAX_STEPS: 1125
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 11.6 s/step (reference mfro_lowrank_lin0_k256_llama32_openmath_r256_b128 lr 0.34 on H100 PCIe: 12587 s train / 1125 steps + 9 evals x 32 s + load; lr does not change per-step cost)
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.
# PURPOSE: lr bracket of the one-sided (identity r side) linear cell (running centre lr 0.34 = job 7506132): lr {0.20, 0.60}, every other flag identical to it. User rule: LLM comparisons always sweep lr
# REUSE_CHECK: the centre lr of each bracket is already running (7506194 no-hold 0.51, 7506128 cosine 0.34, 7506132 one-sided 0.34) and is not rerun; reference mfro_lowrank_lin0_k256_llama32_openmath_r256_b128 lr 0.34 (linear, product, final 0.34823) reused; no on-disk run has these (schedule, precond, lr) tuples (overlap check: all cells new); derivation considered: the loss at another lr cannot be derived from one lr's run, and the project rule is that LLM comparisons need each arm's lr bracketed (optimum strictly inside the grid)
# PREDICTION: optimum interior (0.34 best of {0.20, 0.34, 0.60}); best final within +-0.001 of 0.34823 (identity r side does not lose). Note: lr 0.60 is above the merged-rule ladder run so far ({0.11, 0.2, 0.34}); check its early evals and train_norms for a blow-up
# COST_CUTS: seeds=1 (reference seed 0; seeds only if a gap is within ~2x of sigma); steps=1125 (reference horizon, like-for-like final eval); amortize=the 2 new lrs of one arm in one 2-task disBatch job (1 H100 each), concurrent with the running centre cell; one_run=eval every 125 gives each trajectory; downscale=none (the CE toy already ran the downscaled bracket); 2 lrs per arm, the minimum that brackets the running centre
# HARDWARE: H100 PCIe (feature h100-80gb), matching the reference run and the running centre cells
# SMOKE: not re-run: only lr differs from the running centre cell; the schedule / precond code paths passed the 40-step H100 smoke (.tmp_launch/sched_os_llm/smoke_out/verdict.txt) and the hold_frac 0 trace was CPU-checked (.tmp_launch/sched_os_llm/lr_trace_h0.txt)

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export CHECKPOINT_EVERY=125   # as in the reference run (= eval_every)
export TASK_FILE="/mnt/home/nghosh/lora/logs/mfro_lowrank_lin0_onesided_lrbr_k256_llama32_openmath_r256_b128/run_info/tasks"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
