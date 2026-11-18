#!/bin/bash
# calibration probe: B16-equivalent toy with m = 32 examples per "sequence" (B = 512, T = 4000, N = 2.048M), 1 seed
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora/scripts/toy
export PYTHONPATH=/mnt/ceph/users/nghosh/loratoy_src_ce:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=/mnt/home/nghosh/lora/results/alignment/calib_m32.jsonl
logd=/mnt/home/nghosh/lora/results/alignment/logs
for o in nys polora; do for lr in ${CAL_LRS:-0.3 0.55 1 1.8}; do
  timeout 1500 python lora_teacher_ce.py --out $out --opts $o --Bs ${CAL_B:-512} --lrs $lr --seeds 0 --N 2048000 --T_ref 4000 \
    --base_scale 1 --delta_scale 0.3 > $logd/calib_${o}_B${CAL_B:-512}_${lr}.log 2>&1 &
done; done
wait; echo CALIBDONE
