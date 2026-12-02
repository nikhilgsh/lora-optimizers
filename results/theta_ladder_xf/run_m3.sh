#!/bin/bash
# run_m3.sh <metric th<theta>> : one cross-fit deflated bulk-moment unit (xf_ladder.py MS_MODE=m3, k = 64, Q = 20-step
# Lanczos of M_A from seed 1000, 8 Rademacher probes seeds 5000-5007 shared by every rung) at the matched polon state
# polon_seed1/polon/ckpt_step4500 (lr 0.12, Nesterov). Runs on whatever GPU CUDA_VISIBLE_DEVICES names.
# SPLIT: Q selected on GN contexts [0,64); tau, mu2, mu3 on the disjoint sets [64,128), [128,192), [192,256); mean-map noise on [256,384)
set -o pipefail
MET=$1; ST=4500; KC=64; NP=${MS_PROBES:-8}
TAG=m3_s${ST}_${MET}
R=/mnt/home/nghosh/lora; O=$R/results/theta_ladder_xf
K=/mnt/ceph/users/nghosh/lora_ckpt/polon_seed1/polon/ckpt_step$ST
[ -f $K/_COMPLETE.json ] || { echo "no complete ckpt $K"; exit 2; }
SCR=/mnt/ceph/users/nghosh/lora_ckpt/theta_ladder_xf/scratch_$TAG
mkdir -p $O/logs $SCR
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_xf_$TAG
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
export MS_M3_TB=${MS_M3_TB:-0} MS_MODE=m3 LORA_SHARP_BSEQ=61.6 MS_OUT=$O/$TAG MS_K=$KC MS_METRIC=$MET MS_PROBES=$NP MS_SEED=1000 MS_BSEED=5000 \
  MS_ITERS=20 MS_NU_EXPECT=0.0706
echo "$TAG gpu $CUDA_VISIBLE_DEVICES host $(hostname) metric $MET probes $NP dry ${MS_DRY:-0} args: $args" > $O/logs/$TAG.cmd
eval timeout ${MS_TIMEOUT:-4200} python -u $O/xf_ladder.py $args --resume_from $K --resume_replay_original_dataloader \
  --resume_replay_fast --checkpoint_dir $SCR --checkpoint_every 100000 --halt_after_step $((ST + 1)) \
  --sharpness_every $((ST + 1)) --sharpness_ctx 384 > $O/logs/$TAG.out 2> $O/logs/$TAG.err
rc=$?; rm -rf $SCR; echo "$TAG rc=$rc $(date +%H:%M)"; exit $rc
