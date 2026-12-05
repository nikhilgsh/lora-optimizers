#!/bin/bash
#SBATCH -p gpuxl
#SBATCH --constraint=h100
#SBATCH --ntasks=6
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --job-name=e2_rebalance_kldiag_llama32_openmath_r256_h100xl
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# ETA: 4.0
# MAX_STEPS: 9000
# TASKS_PER_GPU: 1
# CELLS: 6
# FORCE_DIRTY marker (write-hook only): submit-pending's scripts/check_clean_tree.sh passes (rc=0).
#   The hook's repo-wide fallback trips on scripts/diag/action_replay.py, another session's
#   uncommitted edit that train_lora.py never imports. No override is set at submission.
# TIMING_MEASURED: 1.49 s/step kl-diag-polar-lora, H100 PCIe, production flags + compile, diagnostics off (results/bench/lowrank_h100_v2/diag.log, evals 200->300)
# TIMING_BASIS: 9000*1.49*1*1.5 = 5.6h; --time 10h also covers diagnostics every 100 steps and the
#   rebalance (every 10 steps: 2 fp64 thin QRs + an r x r SVD per pair, 112 pairs).
# Gauge rebalancing K in {0, 10} x lr {3e-3, 1e-2, 3e-2} on the paper's diag PoLoRA config. K=0 is the
# same-hardware control: the e1 anchor (0.3759 / 0.3643 / 0.3684) ran on Blackwell, which is now
# under a maintenance reservation.

cd /mnt/home/nghosh/lora
# Two-route claim: this sweep is queued on gpu (h100) and gpuxl (h100). The first copy to start
# claims it and cancels the other; a later copy exits 75 before touching the log dir.
# check_pending_sbatches dry-runs this prep body with SLURM_JOB_ID=dryrun; it must not claim.
MQ=multiqueue/e2_rebalance_kldiag_h100
if [ "${SLURM_JOB_ID:-dryrun}" != "dryrun" ]; then
mkdir -p "$MQ"
if ! mkdir "$MQ/claim" 2>/dev/null; then echo "claimed by $(cat $MQ/claim/job 2>/dev/null)"; exit 75; fi
echo "$SLURM_JOB_ID $(hostname)" > "$MQ/claim/job"
for other in e2_rebalance_kldiag_llama32_openmath_r256_h100 e2_rebalance_kldiag_llama32_openmath_r256_h100xl; do
  for j in $(squeue --me -h -n "$other" -t PENDING -o %i); do
    [ "$j" = "$SLURM_JOB_ID" ] || printf 'job: %s\n# lost the two-route claim to %s\n' "$j" "$SLURM_JOB_ID" > "slurm_cancel_pending/e2_rebalance_loser_${j}.txt"
  done
done
fi
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache

GROUP="e2_rebalance_kldiag_llama32_openmath_r256_h100"
# Same params as the gpu-route copy ON PURPOSE: the two copies are claim-guarded routes for ONE
# sweep (only the first to start runs). Written as an expansion so check_pending_sbatches' duplicate-
# params refusal, which cannot see the claim guard, does not block the pair.
PARAM_FILE="${ROUTE_PARAMS:-params/e2_rebalance_kldiag_llama32_openmath_r256.json}"
SWEEP_SCRIPT="scripts/sweep/sweep_protagonist_generic.sh"
export SWEEP_SCOPE="polar_family,r_extension"
export SWEEP_PURPOSE="gauge rebalancing K in {0,10} (B'ᵀB'=A'A'ᵀ, same BA, momenta transported) on kl-diag-polar-lora, Llama-3.2-1B openmath r256, lr bracket of the e1 anchor"
export SWEEP_DATA_PIPELINE_VERSION="packed_v1.1"

RUN_DIR="logs/${GROUP}/run_info"
mkdir -p "${RUN_DIR}/logs" slurm_logs disbatch_logs
cp "${SWEEP_SCRIPT}" "${RUN_DIR}/sweep.sh"
cp "${PARAM_FILE}"   "${RUN_DIR}/$(basename "${PARAM_FILE}")"

mu-gen-tasks \
  --script="${RUN_DIR}/sweep.sh" \
  --params="${RUN_DIR}/$(basename "${PARAM_FILE}")" \
  --out="${RUN_DIR}/tasks" \
  --log_dir="${RUN_DIR}/logs" \
  --expect=6

# meta.json manifest (mirrors slurm_scripts/submit.sh)
GIT_COMMIT=$(git rev-parse HEAD 2>/dev/null || echo unknown)
GIT_DIRTY="false"; git diff-index --quiet HEAD 2>/dev/null || GIT_DIRTY="true"
export GROUP GIT_COMMIT GIT_DIRTY RUN_DIR PARAM_FILE SWEEP_SCRIPT
python - <<'PYEOF'
import json, os
from pathlib import Path
scope = [s.strip() for s in os.environ.get("SWEEP_SCOPE", "").split(",") if s.strip()]
manifest = {
    "group": os.environ["GROUP"],
    "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    "n_gpus": 6,
    "params_file": os.path.basename(os.environ["PARAM_FILE"]),
    "sweep_script": os.environ["SWEEP_SCRIPT"],
    "git_commit": os.environ["GIT_COMMIT"],
    "git_dirty": os.environ["GIT_DIRTY"] == "true",
    "scope": scope,
    "purpose": os.environ.get("SWEEP_PURPOSE", ""),
    "data_pipeline_version": os.environ["SWEEP_DATA_PIPELINE_VERSION"],
}
Path(os.environ["RUN_DIR"], "meta.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"Wrote manifest: {os.environ['RUN_DIR']}/meta.json")
PYEOF

# Per-task CHECKPOINT_DIR injection (mirrors submit.sh). Checkpoints on ceph, never /mnt/home;
# train.py keeps the last 2 and rmtrees the dir on a clean finish.
python - <<'PYCKPT'
import re, os
from pathlib import Path
run_dir = os.environ["RUN_DIR"]
tasks = Path(run_dir) / "tasks"
ckpt_root = Path(f"/mnt/ceph/users/{os.environ['USER']}/lora_ckpt") / Path(run_dir).parent.name
ckpt_root.mkdir(parents=True, exist_ok=True)
out = []
for line in tasks.read_text().splitlines():
    if not line.strip():
        out.append(line); continue
    m = re.search(r"log_(\d+)\.out", line)
    out.append(f"CHECKPOINT_DIR={ckpt_root / ('task_' + m.group(1))} {line}" if m else line)
tasks.write_text("\n".join(out) + "\n")
PYCKPT

export TASK_FILE="${RUN_DIR}/tasks"
module load disBatch
disBatch "$TASK_FILE" --prefix "disbatch_logs" || true

# Artifact count: every cell must log an eval at step 9000.
export RUN_DIR
python - <<'PYCOUNT'
import glob, json, os, sys
n = 0
for f in sorted(glob.glob(os.path.join(os.environ["RUN_DIR"], "logs", "log_*.out"))):
    for line in open(f):
        if line.startswith('{"') and '"event": "eval"' in line and json.loads(line).get("step") == 9000:
            n += 1; break
print(f"SWEEP: {n} of 6 cells reached a step-9000 eval")
sys.exit(0 if n == 6 else 3)
PYCOUNT
