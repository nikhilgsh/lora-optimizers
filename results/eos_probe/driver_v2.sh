#!/bin/bash
# driver_v2.sh <units file> [n_gpus]: driver_v.sh plus a readiness check. A lane takes the next unclaimed line
# "<arm> <step> [tag] [extra flags...]" whose source checkpoint is complete; while unclaimed lines remain that are
# not ready yet (sharpen_decay keep/ copies still arriving) it waits 60 s; it exits when no unclaimed line is left.
O=/mnt/home/nghosh/lora/results/eos_probe; UF=$1; NG=${2:-4}; C=/mnt/ceph/users/nghosh/lora_ckpt
src() { if [ "$2" -le 2000 ]; then echo $C/long_pair/$1/ckpt_step$2; else echo $C/sharpen_decay/$1/keep/ckpt_step$2; fi; }
lane() {
  local g=$1
  while true; do
    local took="" waiting=0
    while read -r a s tag extra; do
      [ -z "$a" ] && continue
      [ -d $O/.claim_${a}_s$s$tag ] && continue
      if [ ! -f $(src $a $s)/_COMPLETE.json ]; then waiting=1; continue; fi
      mkdir $O/.claim_${a}_s$s$tag 2>/dev/null || continue
      took="$a $s $tag"; ex="$extra"; break
    done < $UF
    if [ -z "$took" ]; then
      [ $waiting -eq 1 ] && { sleep 60; continue; }
      echo "lane $g done" >> $O/driver.log; return
    fi
    set -- $took
    EXTRA="$ex" bash $O/run_unit_v.sh $1 $2 $g $3 >> $O/driver.log 2>&1
  done
}
for g in $(seq 0 $((NG - 1))); do lane $g & done
wait; echo DRIVER_DONE >> $O/driver.log
