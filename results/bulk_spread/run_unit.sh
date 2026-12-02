#!/bin/bash
# run_unit.sh <tag> <gpu> <k> <metric> <probes>: one bulk-spread unit (bspread_wrap.py, MS_MODE=bulk) at polon s4500, one GPU.
# Resume + one step as results/repair_noise/run_b.sh; precond_sharpness.measure replaced. env: MS_ITERS, MS_DRY.
set -o pipefail
TAG=$1; G=$2; KC=$3; MET=$4; NP=$5; ST=4500
R=/mnt/home/nghosh/lora; O=$R/results/bulk_spread
K=/mnt/ceph/users/nghosh/lora_ckpt/ema_polon_lin0_k256_llama32_openmath_r256_b16/task_2/ckpt_step$ST
[ -f $K/_COMPLETE.json ] || { echo "no complete ckpt $K"; exit 2; }
SCR=/mnt/ceph/users/nghosh/lora_ckpt/bulk_spread/scratch_$TAG
mkdir -p $O/logs $SCR
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$G TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_ms_$TAG
export LORA_CHECKPOINT_IDENTITY=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['checkpoint_identity'])" $K/meta.json)
args=$(python - "$K/meta.json" <<'PY'
import json, shlex, sys
cmd = shlex.split(json.load(open(sys.argv[1]))["cfg_snapshot"]["command"])[1:]
drop2 = {"--checkpoint_dir", "--resume_from", "--checkpoint_keep_last", "--checkpoint_every", "--checkpoint_keep_fracs",
         "--halt_after_step", "--save_adapter_steps", "--save_adapter_dir", "--sharpness_every", "--lowrank_track_dsharp"}
drop1 = {"--resume_replay_original_dataloader", "--resume_replay_fast"}
out, i = [], 0
while i < len(cmd):
    if cmd[i] in drop2: i += 2; continue
    if cmd[i] in drop1: i += 1; continue
    out.append(cmd[i]); i += 1
print(" ".join(shlex.quote(x) for x in out))
PY
)
cd $R
export MS_MODE=${MS_MODE:-bulk} MS_ITERS=${MS_ITERS:-20} LORA_SHARP_BSEQ=61.6 MS_OUT=$O/$TAG MS_K=$KC MS_METRIC=$MET MS_PROBES=$NP
echo "$TAG gpu $G k $KC metric $MET probes $NP iters ${MS_ITERS:-40} dry ${MS_DRY:-0} args: $args" > $O/logs/$TAG.cmd
eval timeout ${MS_TIMEOUT:-6600} python -u $O/bspread_wrap.py $args --resume_from $K --resume_replay_original_dataloader \
  --resume_replay_fast --checkpoint_dir $SCR --checkpoint_every 100000 --halt_after_step $((ST + 1)) \
  --sharpness_every $((ST + 1)) --sharpness_ctx 384 > $O/logs/$TAG.out 2> $O/logs/$TAG.err
rc=$?; echo "$TAG rc=$rc $(date +%H:%M)"
