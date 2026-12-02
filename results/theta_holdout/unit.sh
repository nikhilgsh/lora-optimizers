#!/bin/bash
# unit.sh <kind: m3|k64|fx> <arm: l1|cand> <metric>: one held-out scoring unit at the arm's s4500 state, running the frozen
# model scripts unchanged (m3: theta_ladder_xf/xf_ladder.py MS_MODE=m3 exactly as run_m3.sh; k64: matched_states/mspec_ladder.py
# exactly as run_slq.sh, one probe seed 1000; fx: worktree score_metric.py full, rules <metric> = comma list, no Lanczos, no nl).
# Only the checkpoint path and output directory differ from those launchers.
# SPLIT: Q selected on GN contexts [0,64); tau, mu2, mu3 on the disjoint sets [64,128), [128,192), [192,256); k64 rule on B = [64,128); mean-map noise on [256,384)
set -o pipefail
KIND=$1; ARM=$2; MET=$3; ST=4500; KC=64
R=/mnt/home/nghosh/lora; O=$R/results/theta_holdout
case $ARM in l1) K=/mnt/ceph/users/nghosh/lora_ckpt/sharpen_decay/lin_cand_l1_lr0.12/keep/ckpt_step$ST;;
  cand) K=/mnt/ceph/users/nghosh/lora_ckpt/sharpen_decay/lin_cand_lr0.12/keep/ckpt_step$ST;; *) echo "bad arm"; exit 3;; esac
[ -f $K/_COMPLETE.json ] || { echo "no complete ckpt $K"; exit 2; }
TAG=${KIND}_${ARM}_s${ST}_${MET//,/_}
mkdir -p $O/logs
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_ho_$TAG
echo "$TAG start $(date +%H:%M) host $(hostname) gpu $CUDA_VISIBLE_DEVICES" >> $O/logs/units.txt
if [ $KIND = fx ]; then
  W=$R/.claude/worktrees/agent-aa1141f5a2cd097b3
  (cd $W && PYTHONPATH=$W timeout 5000 python -u scripts/diag/score_metric.py full --ckpt "$K" --rules "$MET" --lanczos "" \
     --n_samples 2 --out $O/$TAG.pt > $O/logs/$TAG.log 2>&1)
  rc=$?; echo "$TAG rc=$rc $(date +%H:%M)" >> $O/logs/units.txt; exit $rc
fi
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
SCR=/mnt/ceph/users/nghosh/lora_ckpt/theta_holdout/scratch_$TAG
mkdir -p $SCR
cd $R
if [ $KIND = m3 ]; then
  export MS_MODE=m3 LORA_SHARP_BSEQ=61.6 MS_OUT=$O/$TAG MS_K=$KC MS_METRIC=$MET MS_PROBES=8 MS_SEED=1000 MS_BSEED=5000 \
    MS_ITERS=20 MS_NU_EXPECT=0.0706
  PY=$R/results/theta_ladder_xf/xf_ladder.py; TO=4200
else
  export LORA_SHARP_BSEQ=61.6 MS_OUT=$O/$TAG MS_K=$KC MS_METRIC=$MET MS_PROBES=1 MS_SEED=1000 MS_ITERS=20 MS_NU_EXPECT=0.0706
  PY=$R/results/matched_states/mspec_ladder.py; TO=6000
fi
echo "$TAG args: $args" > $O/logs/$TAG.cmd
eval timeout $TO python -u $PY $args --resume_from $K --resume_replay_original_dataloader \
  --resume_replay_fast --checkpoint_dir $SCR --checkpoint_every 100000 --halt_after_step $((ST + 1)) \
  --sharpness_every $((ST + 1)) --sharpness_ctx 384 > $O/logs/$TAG.out 2> $O/logs/$TAG.err
rc=$?; rm -rf $SCR; echo "$TAG rc=$rc $(date +%H:%M)" >> $O/logs/units.txt; exit $rc
