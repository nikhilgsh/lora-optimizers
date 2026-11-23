#!/bin/bash
#SBATCH -p gpu
#SBATCH --constraint=rtxblackwell
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem-per-gpu=160G
#SBATCH --ntasks=4
#SBATCH --job-name=sf_gate_polyak_dimuon_llama32_openmath_r256_b128
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# ETA: 4.50
# CELLS: 4
# MAX_STEPS: 1125
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 14.4 s/step (14.0 s/step Blackwell smoke of dimuon-lora B128 via sweep_dimuon_generic.sh (.tmp_launch/dimuon_wsd50 header) + 0.33 s/step for sf_eval_y (9 extra evals x ~41 s / 1125); SF outer-loop overhead to be confirmed by the SF smoke)
# PURPOSE: Stage-1 SF gate, Polyak arm: is ScheduleFree+-style Polyak step (beta=0.9, alpha = warmup_t*m*max(0,N)/EMA<g,d>, warmup 56, c-warmup 112) around DiMuon standard rule (dimuon-lora) at least as good as tuned WSD25 0.34910 at B128, Llama-3.2-1B OpenMath r256, 1125 steps? m in {0.5,1,2} with I_t on (SF+) and I off at m=2/(2-beta)=1.818; --lr 1e-2 only sets where the base direction is evaluated (inert under polyak for linear-in-lr DiMuon)
# PREDICTION: SF+ (I on) runs cold: best I-on cell at m=2 (grid edge -> queue m=4), I-off m=1.818 beats SF+ m=1; best Polyak final 0.350-0.353 (behind WSD25 by >2 sigma_cell, 65% credence)
# COST_CUTS: seeds=1 (references are seed 0; cell seed spread sigma~0.0004 from e2_seeds_rr_arms, 3 PoLoRA seeds); steps=1125 (reference horizon, cannot shorten: the gate is a final-loss question); amortize=one disBatch allocation per arm, model load once per cell; one_run=evals every 125 at x plus y (sf_eval_y) give the whole anytime trajectory; early kill at step 625 (nearest eval to 562) kills a cell whose eval_loss(x) > 0.40417 (worst tuned baseline at 625: WSD50@5e-3) and cancels the job if all its cells fail; downscale=none (the question is about this LLM cell; toy already done in docs/notes/precond_schedule_decoupling.md); pruned rho=0.6 (AMUSE E.2: rho=0.8 consistently best) and beta_init=0.4 (deferred to a 1-cell follow-up at the winning lr only if AMUSE is within 2 sigma of WSD25). Full grid 16 cells = 72 GPU-h -> this gate 7 cells = 31.5 GPU-h
# REUSE_CHECK: baselines reused, not rerun: bsz_dimuon_wsd25 (5e-3 0.35109 / 7e-3 0.34910 / 1e-2 0.35398), bsz_dimuon_lin0 (5.5e-3 0.35292 / 1e-2 0.34946 / 1.7e-2 0.36617), bsz_dimuon_wsd50(+_lo) (2.5e-3 0.36062 / 3.5e-3 0.35429 / 5e-3 0.35085 / 7e-3 0.35190 / 1e-2 0.36084); no Schedule-Free run exists in logs/ and an averaged-iterate final loss cannot be derived from the decaying-schedule runs (no checkpoints of z retained)
# HARDWARE: Blackwell RTX PRO 6000 (all WSD25/WSD50/linear references ran on Blackwell, ~16.2k tok/s)
# SWEEP_SCOPE: pilot (emitted via submit.sh --emit-pending with SWEEP_SCOPE=pilot)
# GATE: do not submit until the SF smoke (implementer) passes, including resume from a CHECKPOINT_EVERY checkpoint with SF state; re-emit if scripts/sweep/sweep_dimuon_generic.sh or schedule_free.FLAGS change (run_info/sweep.sh is a frozen copy)
# Emitted by submit.sh --emit-pending: task file pre-generated in-session.

cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export CHECKPOINT_EVERY=125   # = eval_every; rolling keep_last 2 (wrapper default), rmtree on clean finish
export STEP_COMPILE_MODE=off  # the WSD25/WSD50/linear references ran step_compile=False; also avoids CUDA-graph replay under the SF param swap
export TASK_FILE="/mnt/home/nghosh/lora/logs/sf_gate_polyak_dimuon_llama32_openmath_r256_b128/run_info/tasks"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
