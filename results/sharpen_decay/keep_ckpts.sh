#!/bin/bash
# keep_ckpts.sh: copy the continuations' resumable checkpoints at chosen decay-phase steps to keep/ before the
# rolling keep-last-2 (and the clean-finish rmtree) removes them. Copies only checkpoints with _COMPLETE.json.
# Exits when every (arm, step) is kept or both jobs have left the queue.
B=/mnt/ceph/users/nghosh/lora_ckpt/sharpen_decay
STEPS="4500 6000 7500 8500"
ARMS="lin_cand_lr0.12 lin_cand_l1_lr0.12"
while true; do
  left=0
  for a in $ARMS; do for s in $STEPS; do
    dst=$B/$a/keep/ckpt_step$s; src=$B/$a/ckpt/ckpt_step$s
    [ -f $dst/_COMPLETE.json ] && continue
    left=$((left+1))
    if [ -f $src/_COMPLETE.json ]; then mkdir -p $B/$a/keep && cp -r $src $dst.tmp && mv $dst.tmp $dst && echo "kept $a $s $(date +%H:%M)"; fi
  done; done
  [ $left -eq 0 ] && { echo KEEP_DONE; exit 0; }
  n=$(squeue -h -j 7577631,7577647 2>/dev/null | wc -l)
  [ "$n" -eq 0 ] && { echo "JOBS_GONE left=$left"; exit 1; }
  sleep 120
done
