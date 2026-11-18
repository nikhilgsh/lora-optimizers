#!/bin/bash
# Fan out lora_teacher.py cells as parallel processes on one GPU allocation.
# usage: lora_teacher_driver.sh <jobid> <out.jsonl> <seeds> <N> "<opt>:<lrs>" ... -- [extra lora_teacher args]
set -eo pipefail
job=$1; out=$2; seeds=$3; N=$4; shift 4
specs=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do specs+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
extra=("$@")
for spec in "${specs[@]}"; do
  opt=${spec%%:*}; lrs=${spec#*:}
  for B in 16 128; do
    srun --jobid="$job" --overlap -n 1 -c 2 bash -c "source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl && cd /mnt/home/nghosh/lora && export PYTHONPATH=${SRC:-/mnt/ceph/users/nghosh/loratoy_src} OMP_NUM_THREADS=1 && python ${SCRIPT:-scripts/toy/lora_teacher.py} --out $out --opts $opt --Bs $B --lrs $lrs --seeds $seeds --N $N ${extra[*]}" > /dev/null 2>&1 &
  done
done
wait
echo done
