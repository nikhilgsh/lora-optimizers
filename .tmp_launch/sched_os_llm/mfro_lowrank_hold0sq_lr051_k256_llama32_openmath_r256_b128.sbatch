#!/bin/bash
#SBATCH -p gpu
#SBATCH --constraint=h100-80gb
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --mem-per-gpu=160G
#SBATCH --ntasks=1
#SBATCH --job-name=mfro_lowrank_hold0sq_lr051_k256_llama32_openmath_r256_b128
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# ETA: 3.62
# CELLS: 1
# MAX_STEPS: 1125
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 11.6 s/step (reference mfro_lowrank_lin0_k256_llama32_openmath_r256_b128 lr 0.34 on H100 PCIe: 12587 s train / 1125 steps + 9 evals x 32 s + load; schedule does not change per-step cost)
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.
# PURPOSE: replaces the hold-T/4 cell (job 7506130, cancelled): no-hold quadratic decay lr = 0.51 (1 - t/T)^2 (--lr_scheduler_type hold_power --hold_frac 0 --decay_power 2) at 1.5 x the tuned linear peak 0.34, on Nystrom PoLoRA + cw_merged_fro at B128 / 1125 steps; every other flag = the cosine / linear cells and the reference lr 0.34 cell. ONE peak only: the result is a bound on this schedule's best, and a bracket (e.g. x1.3 / x1.75) follows only if it wins. Toy basis (results/lora_teacher_ce/hold_balance_summary.txt): with peaks bracketed, no-hold (1-t/T)^2 is best at 1.5 x lr* at both B and matches hold T/4 at B128 (Delta vs linear -5.30e-4 vs -5.14e-4) and beats it at B16 (-4.73e-4 vs -3.80e-4)
# REUSE_CHECK: reference arm = mfro_lowrank_lin0_k256_llama32_openmath_r256_b128 lr 0.34 (linear, final eval 0.34823) reused, not rerun; no on-disk LLM run uses hold_power (added in baf725d0) or lr 0.51 with the merged rule (that ladder stopped at 0.34); derivation considered: the final loss under this lr trajectory cannot be derived from stored runs (the CE toy gives the prior, not the LLM number)
# PREDICTION: final eval <= 0.34823 with gain in 0.0003-0.003 (CE toy B128: no-hold (1-t/T)^2 at 1.5x -5.3e-4 vs linear, -0.43% relative -> ~-0.0015 here); > 0.34823 means the toy's tuned-schedule ranking does not transfer, or 0.51 is past this cell's stable peak (check early eval / train_norms for a blow-up before reading it as a schedule effect)
# COST_CUTS: seeds=1 (reference seed 0; seeds only if the gap is within ~2x of sigma); steps=1125 (the reference horizon, needed for a like-for-like final eval); amortize=one 1-GPU job, concurrent with the cosine and one-sided cells, no shared trunk (lr differs from step 0); one_run=eval every 125 gives the trajectory; downscale=none (the CE toy already ran the downscaled version, this is the LLM transfer check); single peak instead of a 3-point bracket (bracket only if it wins)
# HARDWARE: H100 PCIe (feature h100-80gb), matching the reference run and the cosine / one-sided cells
# SMOKE: not re-run. The only changes from the smoked hold_power cell are hold_frac 0.25 -> 0 and lr 0.34 -> 0.51: the same scheduler code path (hold_power_lambda; with H = 0 the hold branch is skipped and u = t/T), the same wrapper positionals and the same optimizer path. The 40-step H100 smoke of hold_power at hold_frac 0.25 passed (.tmp_launch/sched_os_llm/smoke_out/verdict.txt), and a CPU check confirms hold_frac 0 is accepted and the lr is 0.51 (1-t/T)^2 exactly (max error 0.0, .tmp_launch/sched_os_llm/lr_trace_h0.txt). Not covered: stability at lr 0.51, above the merged-rule ladder {0.11, 0.2, 0.34}; the merged rule fixes the per-pair step norm at lr, so 0.51 is a 1.5x larger step, the same factor as the toy's tuned optimum

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export CHECKPOINT_EVERY=125   # as in the reference run (= eval_every)
export TASK_FILE="/mnt/home/nghosh/lora/logs/mfro_lowrank_hold0sq_lr051_k256_llama32_openmath_r256_b128/run_info/tasks"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
