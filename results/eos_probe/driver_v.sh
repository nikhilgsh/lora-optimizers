#!/bin/bash
# driver_v.sh <units file> [n_gpus]: as driver.sh, units one per line "<arm> <step> [tag] [extra train_lora flags...]",
# run by run_unit_v.sh; a lane takes the next unclaimed line (mkdir lock) and exits when none is left.
O=/mnt/home/nghosh/lora/results/eos_probe; UF=$1; NG=${2:-4}
lane() {
  local g=$1
  while true; do
    local took=""
    while read -r a s tag extra; do
      [ -z "$a" ] && continue
      mkdir $O/.claim_${a}_s$s$tag 2>/dev/null || continue
      took="$a $s $tag"; ex="$extra"; break
    done < $UF
    [ -z "$took" ] && { echo "lane $g done"; return; }
    set -- $took
    EXTRA="$ex" bash $O/run_unit_v.sh $1 $2 $g $3 >> $O/driver.log 2>&1
  done
}
for g in $(seq 0 $((NG - 1))); do lane $g & done
wait; echo DRIVER_DONE >> $O/driver.log
