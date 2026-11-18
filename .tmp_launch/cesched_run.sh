#!/bin/bash
# CE LoRA toy schedules: run each line "<opt> <B> <lr> <seed> <schedule>" of a cell file as its own process,
# P at a time, one BLAS thread each, on the allocation this runs inside (srun --jobid=<id> --overlap).
# usage: cesched_run.sh <cellfile> <P> <out.jsonl> <script_dir>
set -eo pipefail
cells=$1; P=$2; out=$3; sdir=$4
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
export PYTHONPATH=/mnt/ceph/users/nghosh/loratoy_src_ce OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
logd=results/lora_teacher_ce/schedules_logs; mkdir -p $logd
export out sdir logd
grep -v '^#' "$cells" | xargs -P "$P" -L 1 bash -c '
  sch=$5; extra=""; [ "$sch" != linear ] && extra="--schedule $sch"
  python $sdir/lora_teacher_ce.py --out $out --opts $1 --Bs $2 --lrs $3 --seeds $4 --base_scale 1 --delta_scale 0.3 $extra \
    > $logd/${5}_${1}_B${2}_${3}_s${4}.log 2>&1 || echo "FAIL $*" >> $logd/FAILED' _
echo ALLDONE
