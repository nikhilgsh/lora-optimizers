#!/bin/bash
# drop_wave.sh <wave name> <units file> <time>: when every unit's source checkpoint (keep/ckpt_step<N>/_COMPLETE.json)
# exists, drop the allocation request that runs that wave (driver_v.sh on 4 GPUs).
W=$1; UF=$2; T=$3; C=/mnt/ceph/users/nghosh/lora_ckpt/sharpen_decay
while true; do
  ok=1
  while read -r a s _; do [ -f $C/$a/keep/ckpt_step$s/_COMPLETE.json ] || ok=0; done < $UF
  [ $ok -eq 1 ] && break
  sleep 60
done
cat > /mnt/home/nghosh/lora/alloc_pending/eos_probe_$W.alloc <<EOT
# PURPOSE: edge-of-stability probe, $W: 30-step continuations with read-only precond_sharpness / dsharp probes at the decay-phase states in $UF
# REUSE_CHECK: no precond_sharpness / dsharp events exist for these states; wave 1 covered steps 500 and 2000
# PREDICTION: a_max / 13.57 <= 0.2 (SDE) or within 1.5x of 1 (edge); level-one >= candidate at matched steps
# COST_CUTS: seeds=1; steps=30 per state; amortize=continuations from kept checkpoints; one_run=both probes per continuation; downscale=none; batch=4 units on 4 GPUs, one wave
-p gpu
-N1
-G4
--mem=256G
-c32
-C rtxblackwell
--time=01:00:00
--job-name=eos_probe_$W
# WORKER: bash /mnt/home/nghosh/lora/results/eos_probe/driver_v.sh $UF 4
EOT
echo "dropped $W $(date +%H:%M)"
