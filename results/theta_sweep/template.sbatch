#!/bin/bash
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=160G
#SBATCH --time=08:00:00
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# ETA: 4.3
# CELLS: 1
# MAX_STEPS: 9000
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 1.70 s/step polon_seed1_ref job 7587963 on rtxblackwell (sacct Elapsed 04:13:42 = 15222 s / 9000 steps = 1.691 s/step wall-inclusive; + raw placement 0.2%, results/damped_smoke/timing.out); 9000 x 1.70 x 1 x 1.5 = 6.4 h -> 08:00 (ETA 4.3 h = 53% of wall)
# TIMING_BASIS: measured on rtxblackwell (the control run, identical command except the damped flags)
# PURPOSE: theta sweep of polon's damped-inverse d-side metric: placement {raw, whitened} x theta_tilde {3e-4, 3e-3} (3x, 30x polon's floor delta=1e-4, added on top), --damped_theta_rule fixed; control = results/polon_seed1/ref.out (same command, seed 0, lr 0.12 Nesterov, 9000 steps); checkpoints kept at 2000/4500/7000/8500 for model checks.
# REUSE_CHECK: no run on disk has --damped_placement with --damped_theta_rule fixed at 9000 steps (results/damped_smoke is 260 steps, boundary rule); the control polon_seed1/ref (seed 0) is reused, not rerun. Quantities that could be derived from disk, and why no derivation decides: the final-loss effect of extra d-side damping cannot be derived from polon's logged state (the theta model's prediction from results/theta_ladder_xf is what this sweep tests, so deriving it from that model would be circular); a per-setting fit of an existing grid has no damped arm to fit; the polon_seed1 ref/d8 same-seed pair gives the noise estimate but not the damped effect; the toy does not reproduce the 9000-step loss. A training run is the only measurement.
# LR_ANCHOR: ref=polon B16 linear 9000 steps Llama-3.2-1B OpenMath r256 best 0.12 grid {0.12,0.19,0.30} final 0.34405 (polon_seed1/ref 0.34456); this lr 0.12 because the sweep changes only the d-side damping against the seed-0 control at its tuned lr.
# PREDICTION: see docs/plans/theta_sweep_prediction.md
# COST_CUTS: seeds=1 (paired with the seed-0 control on the same data order); steps=9000 (canonical horizon; the linear-to-0 schedule depends on max_steps, so it cannot be shortened); amortize=control reused, one GPU per cell, all 4 concurrent; one_run=4 retained checkpoints serve every later model check; downscale=none (the question is about this r256 production config); arms=2x2, no edge arm beyond the requested grid
# SMOKE: log=/mnt/home/nghosh/lora/results/theta_sweep/smoke/smoke.log; launcher=results/theta_sweep/run_cell.sh (same path); local RTX A6000, 30 steps, lowrank_refresh 5; raw θ̃=3e-3 yield@10 (exit 76, handoff) + resume to 30 rc=0; whitened θ̃=3e-3 rc=0; θ̃/δ=30 on 224/224 sides; peak_mem_gb=26.6; models=production; batch=production
cd /mnt/home/nghosh/lora
mkdir -p slurm_logs disbatch_logs results/theta_sweep
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export TASK_FILE="/placeholder"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs"
