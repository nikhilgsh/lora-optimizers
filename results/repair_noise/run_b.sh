#!/bin/bash
# run_b.sh <arm> <gpu>: hypothesis B (stepmap_wrap.py) at step 2000 of <arm>, one GPU. Same resume/command as
# results/flipflop/run.sh step (2), with the mean-map hook replaced; no adapters saved, no Lanczos (saved Ritz vectors).
# env: RN_NDOCS (smoke: documents in the projection pass), RN_SUFFIX (output-name suffix)
set -o pipefail
ARM=$1; G=$2; ST=${RN_STEP:-2000}; SFX=${RN_SUFFIX:-}
R=/mnt/home/nghosh/lora; O=$R/results/repair_noise; C=/mnt/ceph/users/nghosh/lora_ckpt/flipflop
K=${RN_CKPT:-/mnt/ceph/users/nghosh/lora_ckpt/long_pair/$ARM/ckpt_step$ST}
[ -f $K/_COMPLETE.json ] || { echo "no complete ckpt $K"; exit 2; }
mkdir -p $O/logs /mnt/ceph/users/nghosh/lora_ckpt/repair_noise/scratch_$ARM$SFX
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$G TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_rn_$ARM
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
export RN_OUT=$O/b_$ARM$SFX RN_VEC=$C/$ARM/ritz_vectors.pt RN_REAL=$R/results/flipflop/${ARM}_modes.pt RN_BSEQ=61.6
echo "$ARM gpu $G args: $args" > $O/logs/b_$ARM$SFX.cmd
eval timeout 3600 python -u $O/stepmap_wrap.py $args --resume_from $K --resume_replay_original_dataloader \
  --resume_replay_fast --checkpoint_dir /mnt/ceph/users/nghosh/lora_ckpt/repair_noise/scratch_$ARM$SFX \
  --checkpoint_every 100000 --halt_after_step $((ST + 1)) --sharpness_every $((ST + 1)) --sharpness_ctx 128 \
  --sharpness_lanczos 12 --sharpness_topk 4 > $O/logs/b_$ARM$SFX.out 2> $O/logs/b_$ARM$SFX.err
rc=$?; echo "$ARM B rc=$rc $(date +%H:%M)"; [ -f $O/b_${ARM}$SFX.json ]
