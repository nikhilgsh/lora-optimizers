#!/bin/bash
#SBATCH -p gpu
#SBATCH --job-name=dense_h2h
#SBATCH --constraint="rtxblackwell|h100|h200|a100-80gb"
#SBATCH --ntasks=9
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=120G
#SBATCH --time=07:00:00
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# RESUBMIT_OK: multiqueue race copies of the running A100 job 7604638 on faster routes; earlier: launcher bug (DISBATCH PREFIX without trailing space -> every task exit 127 in 16 s); fixed in 864c842c; exact task line verified through local disBatch (rc 0, 2/2 evals); sbatch_lint now renders disBatch commands (ml_utils 693e510)
# ETA: 4.0
# CELLS: 9
# MAX_STEPS: 1125
# TASKS_PER_GPU: 1
# TIMING_MEASURED: 11.63 s/step dense arm A on rtxblackwell, job 7603891 (results/dense_h2h/smoke/timing_blackwell.txt: 11.44 s/step non-refresh wall at B128 bs4 x accum32 + dense refresh 38.2 s / 200 steps = 0.19 s/step; polon eager 11.54, polon trunk train_elapsed 13236 s / 1125 = 11.77); 1125 x 11.63 x 1 x 1.5 = 5.45 h + 9 evals and compile ~0.3 h -> 06:00 on rtxblackwell; --time 07:00 covers h100/h200 at up to 1.15x the rtxblackwell step
# TIMING_BASIS: measured on rtxblackwell, production shape; D differs from A only in the exponent applied inside the same eigh
# PURPOSE: head-to-head of the explicit dense damped-inverse d-side metric (--lowrank_dense_ref, damping θ = c·tr(Td)/d per side, power p) against polon (kl-lowrank-polar-lora) on polon's B128 WSD50 protocol, from scratch, 1125 steps, Llama-3.2-1B OpenMath r256. Cells: A c=0.45 p=1 lr {0.14,0.2,0.28}; B c=0.1125 p=1 lr 0.2; C c=1.8 p=1 lr 0.2; D c=0.45 p=0.5 lr {0.14,0.2,0.28}; log_8 = polon lr 0.2 at this commit (same-code reference and hardware control: cells may land on rtxblackwell, h100, h200 or a100-80gb). Paired polon runs on disk: logs/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128 log_{0,1,2} (c0dab2b9, same command, from scratch, lr 0.14/0.2/0.28 constant across its preemption resumes): 0.34691 / 0.34578 / 0.34743.
# REUSE_CHECK: no run on disk applies the dense metric from step 0 (the only lowrank_dense_ref runs are diagnostics branched at step 562 with Td seeded from polon's metric, the confound this protocol removes); the polon partners are reused, not rerun (trunk lr == branch lr at every rung, so no polon cell is added). Derivation considered: the dense metric's final-loss effect cannot be derived from polon's logs (they carry only the rank-k metric) or from the step-562 dense branches (seeded state, decay half only).
# LR_ANCHOR: ref=polon B128 WSD50 1125 steps Llama-3.2-1B OpenMath r256 best lr 0.2 grid {0.14,0.2,0.28} final 0.34578; A and D are bracketed on the same grid, B and C at polon's best lr only.
# PREDICTION: results/dense_h2h/PREDICTION.md (A_best <= 0.34596; B, C within 1e-3 of A@0.2; D_best > A_best; kill: A_best > 0.34678)
# COST_CUTS: seeds=1 (paired with the seed-0 polon runs on the same data order; same-seed spread 1.1e-4); steps=1125 (canonical B128 horizon of the polon ladder; WSD50 depends on max_steps, cannot shorten); amortize=polon partners reused, 8 cells concurrent on one 8-GPU node; one_run=each cell logs eval every 125 steps and the optimizer diagnostics every 100; downscale=none (the question is about this r256 production config); arms=B, C only at the best lr, no D variants beyond A's lr grid
# SMOKE: log=results/dense_h2h/smoke/verdict.txt SMOKE_VERDICT: PASS; local RTX A6000, from step 0, 40 steps, bs1 x accum16, lowrank_refresh_every 20 (refresh inside the smoke), polon vs A vs D traces point by point: finite, decreasing, |A - polon| <= 0.024 nats, δ_eff on 448/448 side-refreshes equals c·mean/max exactly, finite, > 0; production-shape memory measured on rtxblackwell (job 7603891): A peak 54.5 GB at bs4 (polon 25.9 GB) on a 96 GB card; launcher=results/dense_h2h/run_cell.sh (same flags as smoke/smoke_cell.sh at production batch / cadence)
# CHECKPOINTS: NO_CHECKPOINTS=1. The dense state is 2 d x d fp32 per side (~29 GB per checkpoint); a resume without it would seed the dense metric from polon's (`_dense_after_load`). Partition gpu is not preemptible; a lost cell is rerun from step 0.
cd /mnt/home/nghosh/lora
GROUP=dense_h2h_fast_llama32_openmath_r256_b128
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
export TASK_FILE="/mnt/home/nghosh/lora/results/dense_h2h/cells_fast.tasks"
cp results/dense_h2h/run_cell.sh "$TASK_FILE" "logs/$GROUP/run_info/" 2>/dev/null || true
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs/${SLURM_JOB_NAME:-dense_h2h_fast}"
n=$(ls logs/$GROUP/run_info/logs/log_*.out 2>/dev/null | wc -l)
done_n=$(grep -l '"step": 1125' logs/$GROUP/run_info/logs/log_*.out 2>/dev/null | wc -l)
echo "DENSE_H2H_FAST_ARTIFACTS: $done_n cells of this group reached step 1125 ($n logs); per-cell launcher exit codes are authoritative"
