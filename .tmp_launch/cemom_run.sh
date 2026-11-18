#!/bin/bash
# Run CE-toy momentum cells (scripts/toy/ce_momentum.py) from a task file, 16 one-thread processes on the GPU.
# Task line: opt beta1 B lr seed [extra flags]; output results/lora_teacher_ce/momentum_cells/<tag>.json (skipped if present)
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora/scripts/toy
export PYTHONPATH=/mnt/ceph/users/nghosh/loratoy_src_cemom:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
R=/mnt/home/nghosh/lora/results/lora_teacher_ce
one() {
  read -r o b B lr s extra <<< "$1"
  tag="${o}_b${b}_B${B}_lr${lr}_s${s}${extra:+_probe}"
  [ -s $R/momentum_cells/$tag.json ] && return 0
  timeout 3000 python ce_momentum.py --out $R/momentum_cells/$tag.json --opt $o --beta1 $b --B $B --m 32 --lr $lr --seed $s \
    --N 64000 --base_scale 1 --delta_scale 0.3 $extra > $R/momentum_logs/$tag.log 2>&1 || echo "FAIL $tag" >> $R/momentum_logs/failures.txt
}
export -f one; export R
grep -v '^#' "$1" | xargs -P ${NPROC:-16} -I{} bash -c 'one "{}"'
echo ALLDONE "$1"
