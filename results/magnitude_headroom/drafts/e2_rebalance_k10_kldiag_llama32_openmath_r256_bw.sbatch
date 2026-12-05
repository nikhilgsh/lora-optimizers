#!/bin/bash
#SBATCH -p gpu
#SBATCH --constraint=rtxblackwell
#SBATCH --reservation=rocky9
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --job-name=e2_rebalance_k10_kldiag_llama32_openmath_r256_bw
#SBATCH --output=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/slurm_logs/slurm_%j.err
# ETA: 4.0
# MAX_STEPS: 9000
# TASKS_PER_GPU: 1
# CELLS: 3
# FORCE_DIRTY marker (write-hook only): submit-pending's scripts/check_clean_tree.sh passes (rc=0).
#   The hook's repo-wide fallback trips on scripts/diag/action_replay.py, another session's
#   uncommitted edit that train_lora.py never imports. No override is set at submission.
# TIMING_KEY: blackwell/Llama-3.2-1B/r256/kl-diag-polar-lora/ns8/k1
# TIMING_BASIS: registry 1.434 s/step, measured on the 3-task e1_kldiag_llama32_openmath_r256_bw
#   group this sweep mirrors; 9000*1.434*1*1.5 = 5.4h. --time 10h also covers the rebalance cost
#   (every 10 steps: 2 fp64 thin QRs + an r x r SVD per pair, 112 pairs; measured by the local run).
# Gauge rebalancing (--cw_rebalance_every 10) on the paper's diag PoLoRA config, same 3-lr bracket
# as the anchor e1_kldiag_llama32_openmath_r256_bw (0.3759 / 0.3643 / 0.3684 at 3e-3/1e-2/3e-2).

cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_PROJECT=lora-sweeps
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache

GROUP="e2_rebalance_k10_kldiag_llama32_openmath_r256_bw"
PARAM_FILE="params/e2_rebalance_k10_kldiag_llama32_openmath_r256.json"
SWEEP_SCRIPT="scripts/sweep/sweep_protagonist_generic.sh"
export SWEEP_SCOPE="polar_family,r_extension"
export SWEEP_PURPOSE="gauge rebalancing K=10 (B'ᵀB'=A'A'ᵀ, same BA, momenta transported) on kl-diag-polar-lora, Llama-3.2-1B openmath r256, lr bracket of the e1 anchor"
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
  --expect=3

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
    "n_gpus": 3,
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
print(f"SWEEP: {n} of 3 cells reached a step-9000 eval")
sys.exit(0 if n == 3 else 3)
PYCOUNT
