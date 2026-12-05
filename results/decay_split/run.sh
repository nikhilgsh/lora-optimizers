#!/bin/bash
# run.sh: three-term split of the 40-step loss change at decay-phase states of the candidate (lin_cand_lr0.12) and the
# l=1 arm (lin_cand_l1_lr0.12). Per state S: (1) 40-step continuation from the kept checkpoint with the checkpoint's
# own command (rebuilt from meta.json as results/t_vs_gn/level_cont.sh does), per-step adapters saved; both arms in
# parallel on GPUs 0, 1; (2) the 42 gradient passes of results/step_decomp/decomp.py (w_0..w_40, wbar; same seed-1
# 50 batches), each unit split in two halves over the 4 GPUs (decomp_part.py); (3) split.py.
# usage (inside the allocation): bash results/decay_split/run.sh 4500 7500
set -o pipefail
R=/mnt/home/nghosh/lora; O=$R/results/decay_split; B=/mnt/ceph/users/nghosh/lora_ckpt/sharpen_decay
C=/mnt/ceph/users/nghosh/lora_ckpt/decay_split
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd $R
ARMS="lin_cand_lr0.12 lin_cand_l1_lr0.12"

cont() {  # arm step gpu
  local arm=$1 s=$2 g=$3 K=$B/$1/keep/ckpt_step$2 D=$C/$1_$2 L=$O/logs/$1_$2
  local n=$(ls $D/adapter_step*.safetensors 2>/dev/null | wc -l)
  [ "$n" -eq 40 ] && return 0
  local ident args
  ident=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['checkpoint_identity'])" $K/meta.json)
  args=$(python - "$K/meta.json" <<'PY'
import json, shlex, sys
cmd = shlex.split(json.load(open(sys.argv[1]))["cfg_snapshot"]["command"])[1:]
drop = {"--checkpoint_dir", "--resume_from", "--checkpoint_keep_last", "--checkpoint_every", "--checkpoint_keep_fracs",
        "--halt_after_step", "--save_adapter_steps", "--save_adapter_dir"}
flags = {"--resume_replay_original_dataloader", "--resume_replay_fast"}
out, i = [], 0
while i < len(cmd):
    if cmd[i] in drop:
        i += 2; continue
    if cmd[i] in flags:
        i += 1; continue
    out.append(cmd[i]); i += 1
print(" ".join(shlex.quote(x) for x in out))
PY
)
  mkdir -p $D $C/scratch_ckpt/$1_$2
  echo "$arm $s gpu $g identity $ident args: $args" > $L.cont.cmd
  export CUDA_VISIBLE_DEVICES=$g LORA_CHECKPOINT_IDENTITY=$ident TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_ds_$1
  eval timeout 2700 python -u train_lora.py $args --resume_from $K --resume_replay_original_dataloader \
    --resume_replay_fast --checkpoint_dir $C/scratch_ckpt/$1_$2 --checkpoint_every 1000 --checkpoint_keep_last 1 \
      --halt_after_step $((s + 40)) --save_adapter_steps $(seq -s, $((s + 1)) $((s + 40))) --save_adapter_dir $D \
      > $L.cont.out 2> $L.cont.err
  n=$(ls $D/adapter_step*.safetensors 2>/dev/null | wc -l)
  echo "$arm $s iterates $n of 40 $(date +%H:%M)"; [ "$n" -eq 40 ]
}

part() {  # arm step lo hi gpu
  local out=$O/$1_$2_p$3.pt
  [ -f $O/$1_$2.pt ] && return 0
  if [ -f $out ] && python -c "import torch,sys; sys.exit(0 if len(torch.load(sys.argv[1],weights_only=False)['kind'])==$(($4-$3)) else 1)" $out; then return 0; fi
  rm -f $out
  # LOWMEM=1 (44 GB L40S): decomp_lowmem.py, D on host + row-chunked microbatches; else decomp_part.py
  local py=$O/decomp_part.py; [ -n "$LOWMEM" ] && py=$O/decomp_lowmem.py
  CUDA_VISIBLE_DEVICES=$5 timeout 7000 python -u $py --ckpt $B/$1/keep/ckpt_step$2 --iter_dir $C/$1_$2 \
    --out $out --lo $3 --hi $4 > $O/logs/$1_$2_p$3.log 2>&1
  echo "$1 $2 part $3 rc=$? $(date +%H:%M)"
}

for s in "$@"; do
  for a in $ARMS; do
    until [ -f $B/$a/keep/ckpt_step$s/_COMPLETE.json ]; do sleep 60; done
  done
  echo "state $s ready $(date +%H:%M)"
  cont lin_cand_lr0.12 $s 0 & p0=$!
  cont lin_cand_l1_lr0.12 $s 1 & p1=$!
  wait $p0 || { echo "CONT_FAIL cand $s"; exit 3; }
  wait $p1 || { echo "CONT_FAIL l1 $s"; exit 3; }
  [ -n "$CONT_ONLY" ] && { echo "CONT_ONLY: continuations done for $s"; continue; }
  # Staggered: each part peaks at ~60 GB host RAM while loading 41 iterates and stacking D before moving it to the
  # GPU (four at once were OOM-killed at --mem 256G); start the next once the previous logs "model + data loaded".
  i=0
  for spec in "lin_cand_lr0.12 0 21" "lin_cand_lr0.12 21 42" "lin_cand_l1_lr0.12 0 21" "lin_cand_l1_lr0.12 21 42"; do
    set -- $spec
    part $1 $s $2 $3 $i &
    lg=$O/logs/$1_${s}_p$2.log
    [ -f $O/$1_$s.pt ] || timeout 900 bash -c "until grep -q 'model + data loaded\|Error\|Killed' $lg 2>/dev/null; do sleep 10; done"
    i=$((i + 1))
  done
  wait
  python $O/split.py > $O/split_after_$s.txt 2>&1; cat $O/split_after_$s.txt
done
echo DECAY_SPLIT_DONE
