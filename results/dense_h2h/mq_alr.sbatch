#!/bin/bash
#SBATCH -p gpu
#SBATCH --job-name=dense_h2h
#SBATCH --constraint="rtxblackwell|h100|h200|a100-80gb"
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=120G
#SBATCH --time=07:00:00
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# NEW_RUNS: lr bracket of arm A (best lr 0.14 at the grid edge in the finals), approved by the user
# RESUBMIT_OK: not a resubmission but a new cell (A lr 0.1); job 7604281 failed on the DISBATCH PREFIX launcher bug fixed in 864c842c, and this launcher has since run 9 cells to step 1125 with rc 0
# ETA: 4.0
# CELLS: 1
# MAX_STEPS: 1125
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 11.63 s/step dense arm A on rtxblackwell, job 7603891 (results/dense_h2h/smoke/timing_blackwell.txt: 11.44 s/step non-refresh wall at B128 bs4 x accum32 + dense refresh 38.2 s / 200 steps = 0.19 s/step; polon eager 11.54, polon trunk train_elapsed 13236 s / 1125 = 11.77); 1125 x 11.63 x 1 x 1.5 = 5.45 h + 9 evals and compile ~0.3 h -> 06:00 on rtxblackwell; --time 07:00 covers h100/h200 at up to 1.15x the rtxblackwell step
# TIMING_BASIS: measured on rtxblackwell, production shape; D differs from A only in the exponent applied inside the same eigh
# PURPOSE: bracket arm A (c=0.45 p=1) below its edge optimum lr 0.14: A at lr 0.1. Same protocol and run_cell.sh as dense_h2h. Partners: dense_h2h_fast log_0..2 (A lr 0.14/0.2/0.28 = 0.34362/0.34411/0.34715).
# REUSE_CHECK: no dense run on disk at lr < 0.14; A lr grid {0.14,0.2,0.28} has its optimum at the low edge. Derivation considered: a per-setting quadratic fit in log lr of the 3 existing A finals would put the optimum off-grid by extrapolation (not a measurement); the polon lr curve as a calibration does not transfer (its optimum is 0.2, A at 0.14); same-seed replicate spread 1.1e-4 already known; so the value at lr 0.1 cannot be derived from disk.
# LR_ANCHOR: ref=polon B128 WSD50 best lr 0.2 grid {0.14,0.2,0.28} final 0.34578; B now on the same lr grid, E at the best lr.
# PREDICTION: A@0.1 final within 1e-3 of A@0.14 (0.34362), most likely above it (A@0.14 vs A@0.2 differ by only 0.5e-3, so the curve is flat near 0.14). Kill of "A bracketed at 0.14": A@0.1 < 0.34362.
# COST_CUTS: seeds=1 (paired, same data order; same-seed spread 1.1e-4 vs step-875 gaps 4e-3); steps=1125 (WSD50 tied to max_steps); amortize=reuses the 9 dense_h2h cells and 3 polon partners; one_run=eval every 125 steps; downscale=none; arms=only the two edges (θ below, lr both sides of B), no A lr 0.1 until finals
# SMOKE: log=results/dense_h2h/smoke/verdict.txt SMOKE_VERDICT: PASS; local RTX A6000, from step 0, 40 steps, bs1 x accum16, lowrank_refresh_every 20 (refresh inside the smoke), polon vs A vs D traces point by point: finite, decreasing, |A - polon| <= 0.024 nats, δ_eff on 448/448 side-refreshes equals c·mean/max exactly, finite, > 0; production-shape memory measured on rtxblackwell (job 7603891): A peak 54.5 GB at bs4 (polon 25.9 GB) on a 96 GB card; launcher=results/dense_h2h/run_cell.sh (same flags as smoke/smoke_cell.sh at production batch / cadence)
# CHECKPOINTS: NO_CHECKPOINTS=1. The dense state is 2 d x d fp32 per side (~29 GB per checkpoint); a resume without it would seed the dense metric from polon's (`_dense_after_load`). Partition gpu is not preemptible; a lost cell is rerun from step 0.
cd /mnt/home/nghosh/lora
GROUP=dense_h2h_bracket_llama32_openmath_r256_b128
mkdir -p slurm_logs disbatch_logs "logs/$GROUP/run_info/logs"
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export NO_CHECKPOINTS=1
python - "$GROUP" <<'EOF'
import json, os, subprocess, sys, datetime
g = sys.argv[1]
d = f"logs/{g}/run_info"
json.dump({"group": g, "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
           "data_pipeline_version": "packed_v1.1", "n_gpus": 1, "scope": ["polar_family", "diagnostics"],
           "purpose": "dense_h2h: explicit dense damped-inverse d-side metric vs polon, B128 WSD50, from scratch "
                      "(results/dense_h2h/PREDICTION.md)",
           "sbatch_script": "results/dense_h2h/dense_h2h.sbatch", "sweep_script": "results/dense_h2h/run_cell.sh",
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "submitted_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds")},
          open(f"{d}/meta.json", "w"), indent=2)
EOF
export TASK_FILE="/mnt/home/nghosh/lora/results/dense_h2h/cells_alr.tasks"
cp results/dense_h2h/run_cell.sh "$TASK_FILE" "logs/$GROUP/run_info/" 2>/dev/null || true
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs/${SLURM_JOB_NAME:-dense_h2h_bracket}"
n=$(ls logs/$GROUP/run_info/logs/log_*.out 2>/dev/null | wc -l)
done_n=$(grep -l '"step": 1125' logs/$GROUP/run_info/logs/log_*.out 2>/dev/null | wc -l)
echo "DENSE_H2H_BRACKET_ARTIFACTS: $done_n cells of this group reached step 1125 ($n logs); per-cell launcher exit codes are authoritative"
