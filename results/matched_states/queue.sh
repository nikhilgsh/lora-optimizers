#!/bin/bash
# queue.sh <gpu>: pull tasks from tasks.txt in order (atomic mkdir claim in claims/), run each on this GPU.
D=/mnt/home/nghosh/lora/results/matched_states
G=$1; mkdir -p $D/claims $D/logs
while read -r kind a b c e; do
  [ -z "$kind" ] && continue
  id="${kind}_${a}_${b}_${c}_${e}"
  mkdir $D/claims/$id 2>/dev/null || continue
  echo "gpu $G start $id $(date +%H:%M)" >> $D/logs/queue_gpu$G.log
  if [ "$kind" = fx ]; then bash $D/run_fx.sh $G $a; else bash $D/run_slq.sh $G $a $b $c $e; fi >> $D/logs/queue_gpu$G.log 2>&1
done < $D/tasks.txt
echo "gpu $G QUEUE_DONE $(date +%H:%M)" >> $D/logs/queue_gpu$G.log
