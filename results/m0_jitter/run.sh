#!/bin/bash
# run.sh <arm> : M0 jitter unit for one long_pair arm (lin_cand_lr0.12 or lin_cand_l1_lr0.12).
# From results/t_vs_gn/level_cont.sh: take the step-2000 checkpoint's own command line from meta.json (minus the
# checkpoint/resume/halt flags, nothing else dropped, so arm X keeps --lowrank_track_level_one), run 40 more steps
# saving every iterate to ceph, then score.py: forward-only loss at w_2000, w_2001, w_2040, w̄ (factor and weight mean)
# on the same 50 seed-1 batches as jfun_accum.py (train split) plus 50 seed-1 eval-split batches.
# Pin the GPU with CUDA_VISIBLE_DEVICES before calling. Logs: results/m0_jitter/<arm>.{cont.out,cont.err,score.log}
set -o pipefail
arm=$1; ST=2000
R=/mnt/home/nghosh/lora; O=$R/results/m0_jitter; F=/mnt/ceph/users/nghosh/lora_ckpt/long_pair/$arm
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export LORA_CHECKPOINT_IDENTITY="polon_clean/$arm" TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_m0_$arm
args=$(python - "$F/ckpt_step$ST/meta.json" <<'PY'
import json, shlex, sys
cmd = shlex.split(json.load(open(sys.argv[1]))["cfg_snapshot"]["command"])[1:]
drop = {"--checkpoint_dir", "--resume_from", "--checkpoint_keep_last", "--checkpoint_every", "--checkpoint_keep_fracs",
        "--halt_after_step"}
out, i = [], 0
while i < len(cmd):
    if cmd[i] in drop:
        i += 2; continue
    out.append(cmd[i]); i += 1
print(" ".join(shlex.quote(x) for x in out))
PY
)
echo "$args" > $O/$arm.args
cd $R
D=$F/iter$ST
n=$(ls $D/adapter_step*.safetensors 2>/dev/null | wc -l)
if [ "$n" -ne 40 ]; then
  t0=$(date +%s)
  eval timeout 2400 python -u train_lora.py $args --resume_from $F/ckpt_step$ST --halt_after_step $((ST + 40)) \
      --save_adapter_steps $(seq -s, $((ST + 1)) $((ST + 40))) --save_adapter_dir $D > $O/$arm.cont.out 2> $O/$arm.cont.err
  echo "continuation rc=$? wall $(( $(date +%s) - t0 ))s"
  n=$(ls $D/adapter_step*.safetensors 2>/dev/null | wc -l)
fi
echo "iterates $n of 40"; [ "$n" -eq 40 ] || exit 3
[ -f $O/$arm.score.json ] || timeout 1800 python -u $O/score.py --ckpt $F/ckpt_step$ST --iter_dir $D \
    --out $O/$arm.score.json > $O/$arm.score.log 2>&1
grep SCORE_OK $O/$arm.score.log || exit 4
echo M0_UNIT_DONE $arm
