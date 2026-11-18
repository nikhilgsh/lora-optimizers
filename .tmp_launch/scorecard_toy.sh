#!/bin/bash
# toy probes for the alignment scorecard, one process per cell, in parallel (runs inside the scorecard allocation)
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora/scripts/toy
export PYTHONPATH=/mnt/ceph/users/nghosh/loratoy_src_ce:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=/mnt/home/nghosh/lora/results/alignment/toy_probes.jsonl
logd=/mnt/home/nghosh/lora/results/alignment/logs
common="--base_scale 1 --delta_scale 0.3 --K 2048 --b 32 --groups 16 --n_gbar 262144"
timeout 300 python lora_teacher_ce_scorecard.py --out $out --cells x:0:0:0 --init_only $common > $logd/toy_init.log 2>&1
for c in nys:16:0.3:0 nys:128:1.0:0 dimuon:16:0.03:0 dimuon:128:0.055:0 polora:16:0.3:0 polora:128:1.0:0; do
  timeout 3000 python lora_teacher_ce_scorecard.py --out $out --cells $c $common > $logd/toy_${c//:/_}.log 2>&1 &
done
wait
echo ALLDONE
