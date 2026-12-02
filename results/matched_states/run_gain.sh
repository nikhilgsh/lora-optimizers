#!/bin/bash
# run_gain.sh <gpu> <arm: polon|d8> <step> <swap metric>: eff_gain unit (eff_gain_hook.py), resume + one step, own vs swapped d-side delta
# at the matched polon state polon_seed1/polon/ckpt_step<step> (lr 0.12, Nesterov). Output $O/k64_s<step>_<metric>_p<seed>.json
set -o pipefail
G=$1; ARM=$2; ST=$3; MET=$4; SEED=$5; KC=64
TAG=eff_gain_${ARM}_s${ST}
R=/mnt/home/nghosh/lora; O=$R/results/matched_states
case $ARM in polon) K=/mnt/ceph/users/nghosh/lora_ckpt/polon_seed1/polon/ckpt_step$ST;;
  d8) K=/mnt/ceph/users/nghosh/lora_ckpt/polon_seed1/d8/ckpt_step$ST;;
  cand) K=/mnt/ceph/users/nghosh/lora_ckpt/sharpen_decay/lin_cand_lr0.12/keep/ckpt_step$ST;; *) exit 3;; esac
[ -f $K/_COMPLETE.json ] || { echo "no complete ckpt $K"; exit 2; }
SCR=/mnt/ceph/users/nghosh/lora_ckpt/matched_states/scratch_$TAG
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
export LORA_SHARP_BSEQ=61.6 MS_OUT=$O/$TAG MS_K=$KC MS_METRIC=$MET MS_PROBES=1 MS_MODE_GAIN=1 MS_SEED=$SEED MS_ITERS=${MS_ITERS:-20} MS_NU_EXPECT=0.0706
echo "$TAG gpu $G step $ST k $KC metric $MET seed $SEED iters $MS_ITERS dry ${MS_DRY:-0} args: $args" > $O/logs/$TAG.cmd
eval timeout 1500 python -u $O/eff_gain_hook.py $args --resume_from $K --resume_replay_original_dataloader \
  --resume_replay_fast --checkpoint_dir $SCR --checkpoint_every 100000 --halt_after_step $((ST + 1)) \
  --sharpness_every $((ST + 1)) --sharpness_ctx 384 > $O/logs/$TAG.out 2> $O/logs/$TAG.err
rc=$?; rm -rf $SCR; echo "$TAG rc=$rc $(date +%H:%M)"; exit $rc
