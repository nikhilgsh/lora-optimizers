#!/bin/bash
# Race watcher for dense_h2h: A100 job 7604638 vs the multiqueue fast copies (multiqueue/dense_h2h_fast).
# Every 5 min:
#   - a fast copy that has claimed cell i (claims/cells_fast__task<i>) -> kill the A100 run of log_i on its node
#     (own job; its launcher log names the host), once.
#   - after CUTOFF (the fast copy can no longer finish before the A100 run: A100 at 19.4 s/step, fast ~3.8 h total,
#     break-even A100 step ~420), drop a cancel for every still-unclaimed fast target and exit.
# No Slurm commands: cancels go through slurm_cancel_pending/ (the daemon executes them).
set -u
REPO=/mnt/home/nghosh/lora
B=$REPO/multiqueue/dense_h2h_fast
CUTOFF_EPOCH=${CUTOFF_EPOCH:?seconds-since-epoch after which unclaimed fast copies are cancelled}
LOG=$REPO/results/dense_h2h/race_watch.log
declare -A killed
while :; do
  for i in 0 1 2 3 4 5 6 7 8; do
    [ -n "${killed[$i]:-}" ] && continue
    c=$B/claims/cells_fast__task$i
    [ -f "$c/job" ] || continue
    host=$(grep -h "DENSE_H2H_START log_$i " $REPO/results/dense_h2h/log_$i.launcher.log | tail -1 | grep -o 'host=[^ .]*' | cut -d= -f2)
    [ -n "$host" ] || continue
    ssh -o BatchMode=yes "$host" "for p in \$(pgrep -u $USER -f 'run_cell.sh [^ ]+ [^ ]+ [^ ]+ log_$i\$'); do pkill -TERM -P \$p; kill -TERM \$p; done" \
      && echo "$(date +%F_%T) cell $i claimed by fast copy ($(cat $c/job)); killed A100 log_$i on $host" >> "$LOG"
    killed[$i]=1
  done
  if [ "$(date +%s)" -ge "$CUTOFF_EPOCH" ]; then
    f=$REPO/slurm_cancel_pending/dhf_cutoff_$(date +%s).txt
    echo "# dense_h2h race cutoff: unclaimed fast copies can no longer beat the A100 runs" > "$f"
    for t in $(ls $B/tasks); do
      cell=$(grep -o 'cells_fast__task[0-9]*' $B/tasks/$t | head -1)
      [ -f "$B/claims/$cell/job" ] && continue   # claimed: the multiqueue reap cancels the other route's copy
      jid=$(awk -v n="$t" '$3==n{print $2}' ~/.local/state/jobtrack/submissions.tsv | tail -1)
      [ -n "$jid" ] && echo "job: $jid" >> "$f"
    done
    echo "$(date +%F_%T) cutoff reached; cancel drop $f: $(grep -c '^job:' $f) jobs" >> "$LOG"
    exit 0
  fi
  sleep 300
done
