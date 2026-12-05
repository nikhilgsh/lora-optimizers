#!/bin/bash
# genx worker: one process per metric (7 threads each), coupled model with own-channel signal; CPU only, no HF model
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=7 MKL_NUM_THREADS=7 OPENBLAS_NUM_THREADS=7
D=results/fspace
python $D/eval_metric.py polon > $D/fan_polon.log 2>&1 &
for th in 0 1e-4 1e-3 3e-3 1e-2 3e-2 1e-1 3e-1 1; do
    python $D/eval_metric.py ytheta $th > $D/fan_ytheta_$th.log 2>&1 &
done
wait
grep -h "alpha\*" $D/fan_*.log
grep -c EVAL_METRIC_DONE $D/fan_*.log
