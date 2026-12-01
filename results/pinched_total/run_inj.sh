#!/bin/bash
# run_inj.sh <tag> <ckpt> <step> <gpu> [extra train flags]: whole-network coherent vs side-pinched injection
# (results/repair_noise/stepmap_wrap.py, RN_MODE=inj) at <ckpt>; same resume recipe as results/repair_noise/run_b.sh,
# outputs in results/pinched_total/. Spec: results/repair_noise/pinched_total_spec.md.
set -o pipefail
TAG=$1; K=$2; ST=$3; G=$4; shift 4; EXTRA="$*"
R=/mnt/home/nghosh/lora; O=$R/results/pinched_total
[ -f $K/_COMPLETE.json ] || { echo "no complete ckpt $K"; exit 2; }
mkdir -p $O/logs /mnt/ceph/users/nghosh/lora_ckpt/pinched_total/scratch_$TAG
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$G TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_pt_$TAG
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
export LORA_SHARP_MEAN=1 LORA_SHARP_GN_CTX=32 LORA_SHARP_NOISE_N=128 LORA_SHARP_BSEQ=16 LORA_SHARP_MEAN_ITERS=40 \
       LORA_SHARP_MEAN_TOPK=20 LORA_SHARP_MEAN_HOST_BASIS=1 LORA_SHARP_REALIZED=0
export RN_MODE=inj RN_OUT=$O/$TAG RN_VEC=/dev/null RN_REAL=/dev/null RN_BSEQ=61.6
echo "$TAG ckpt $K step $ST gpu $G args: $args $EXTRA" > $O/logs/$TAG.cmd
eval timeout 3000 python -u $R/results/repair_noise/stepmap_wrap.py $args $EXTRA --resume_from $K \
  --resume_replay_original_dataloader --resume_replay_fast \
  --checkpoint_dir /mnt/ceph/users/nghosh/lora_ckpt/pinched_total/scratch_$TAG \
  --checkpoint_every 100000 --halt_after_step $((ST + 1)) --sharpness_every $((ST + 1)) --sharpness_ctx 128 \
  --sharpness_lanczos 12 --sharpness_topk 4 > $O/logs/$TAG.out 2> $O/logs/$TAG.err
rc=$?; echo "$TAG rc=$rc $(date +%H:%M)"; [ -f $O/${TAG}_inj.json ]
