#!/bin/bash
# second pass: the trunk checkpoints that exist now (trunks rotate with keep_last 2)
set -o pipefail
C=/mnt/ceph/users/nghosh/lora_ckpt/branch_decay_b16
L=/mnt/home/nghosh/lora/.tmp_launch/scorecard_llm.sh
for arm in polora nys; do
  ck=$(ls -d $C/$arm/trunk/ckpt_step* | sort -V | tail -1); s=${ck##*ckpt_step}
  [ "$arm" = nys ] && [ "$s" = 500 ] && continue
  timeout 1200 bash $L ${arm}_lin_b16_s$s $ck --K 256
done
echo CHAIN2DONE
