#!/bin/bash
# CE LoRA toy horizon cells: usage cehor_run.sh <N> <P> "opt:B:lr1,lr2,..." ...   (seeds 0,1,2; one process per (opt,B,lr,seed))
# out: results/lora_teacher_ce/horizon_N<N>.jsonl ; T_ref = N/16 (refresh = refresh_frac x batch-16 T, the cal_a1 rule)
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
export PYTHONPATH=/mnt/ceph/users/nghosh/loratoy_src_ce OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
N=$1; P=$2; shift 2
SCR=/mnt/ceph/users/nghosh/loratoy_horizon_scripts/lora_teacher_ce.py
# TAG=fr TREF_DIV=128: refresh = refresh_frac x THIS batch-128 T (nys_fr); default TREF_DIV=16
TREF_DIV=${TREF_DIV:-16}; TAG=${TAG:-}
out=results/lora_teacher_ce/horizon${TAG:+_$TAG}_N$N.jsonl
logd=results/lora_teacher_ce/horizon_logs
for spec in "$@"; do
  IFS=: read -r opt B lrs <<<"$spec"
  for lr in ${lrs//,/ }; do for s in 0 1 2; do
    echo "python $SCR --out $out --opts $opt --Bs $B --lrs $lr --seeds $s --N $N --T_ref $((N/TREF_DIV)) --base_scale 1 --delta_scale 0.3 > $logd/${TAG:+${TAG}_}N${N}_${opt}_B${B}_${lr}_s$s.log 2>&1"
  done; done
done | xargs -P "$P" -I{} bash -c "{}"
echo ALLDONE
