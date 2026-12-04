#!/bin/bash
#SBATCH -p gpu
#SBATCH --job-name=dense_h2h
#SBATCH --constraint="rtxblackwell|h100|h200|a100-80gb"
#SBATCH --ntasks=3
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=120G
#SBATCH --time=07:00:00
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# NEW_RUNS: θ- and lr-bracket of arm B, approved by the user after the step-875 read-out
# ETA: 4.0
# CELLS: 3
# MAX_STEPS: 1125
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 11.63 s/step dense arm A on rtxblackwell, job 7603891 (results/dense_h2h/smoke/timing_blackwell.txt: 11.44 s/step non-refresh wall at B128 bs4 x accum32 + dense refresh 38.2 s / 200 steps = 0.19 s/step; polon eager 11.54, polon trunk train_elapsed 13236 s / 1125 = 11.77); 1125 x 11.63 x 1 x 1.5 = 5.45 h + 9 evals and compile ~0.3 h -> 06:00 on rtxblackwell; --time 07:00 covers h100/h200 at up to 1.15x the rtxblackwell step
# TIMING_BASIS: measured on rtxblackwell, production shape; D differs from A only in the exponent applied inside the same eigh
# PURPOSE: bracket the dense damped-inverse arm B (θ = 0.1125·tr(Td)/d, best of c ∈ {0.11,0.45,1.8} at step 875, at the grid edge in both θ and lr): E c=0.028125 lr 0.2; B lr 0.14; B lr 0.28. Same protocol and run_cell.sh as dense_h2h (B128 WSD50, 1125 steps, from scratch, Llama-3.2-1B OpenMath r256). Partners: dense_h2h_fast log_3 (B lr 0.2), polon c0dab2b9 log_{0,1,2}.
# REUSE_CHECK: no dense run on disk at c < 0.1125 or with c=0.1125 at lr != 0.2 (dense_h2h_fast holds c ∈ {0.1125,0.45,1.8}, c=0.1125 only at lr 0.2); cannot be interpolated because B is the grid-edge optimum in both axes.
# LR_ANCHOR: ref=polon B128 WSD50 best lr 0.2 grid {0.14,0.2,0.28} final 0.34578; B now on the same lr grid, E at the best lr.
# PREDICTION: results/dense_h2h/PREDICTION_bracket.md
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
export TASK_FILE="/mnt/home/nghosh/lora/results/dense_h2h/cells_bracket.tasks"
cp results/dense_h2h/run_cell.sh "$TASK_FILE" "logs/$GROUP/run_info/" 2>/dev/null || true
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs/${SLURM_JOB_NAME:-dense_h2h_bracket}"
n=$(ls logs/$GROUP/run_info/logs/log_*.out 2>/dev/null | wc -l)
done_n=$(grep -l '"step": 1125' logs/$GROUP/run_info/logs/log_*.out 2>/dev/null | wc -l)
echo "DENSE_H2H_BRACKET_ARTIFACTS: $done_n cells of this group reached step 1125 ($n logs); per-cell launcher exit codes are authoritative"
