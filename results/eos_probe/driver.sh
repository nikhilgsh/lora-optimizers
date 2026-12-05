#!/bin/bash
# driver.sh "<arm>:<step> ..." : one lane per GPU (4), each takes the next unclaimed unit (mkdir lock) whose source
# checkpoint is complete; exits when no ready unit is left, so the allocation ends with the work.
O=/mnt/home/nghosh/lora/results/eos_probe; UNITS="$1"; NG=${2:-4}
lane() {
  local g=$1
  while true; do
    local took=""
    for u in $UNITS; do
      a=${u%%:*}; s=${u##*:}
      mkdir $O/.claim_${a}_s$s 2>/dev/null || continue
      took=$u; break
    done
    [ -z "$took" ] && { echo "lane $g done"; return; }
    bash $O/run_unit.sh ${took%%:*} ${took##*:} $g >> $O/driver.log 2>&1
  done
}
for g in $(seq 0 $((NG - 1))); do lane $g & done
wait; echo DRIVER_DONE >> $O/driver.log
