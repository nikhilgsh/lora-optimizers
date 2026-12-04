#!/bin/bash
# All cand + θ units (4 U dtypes x 6 sides), one process at a time on <= 4 workstation cores (each unit < 2 min).
# d = 512 sides run 240 steps (their steps 20-80 are the 80-step table: the stream is deterministic);
# d = 8192 sides run 80 steps.
set -eo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SAVE=/mnt/ceph/users/nghosh/lowbit_estimator/cand
PY=~/miniforge3/envs/ffcv-pl/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=$ROOT
mkdir -p $SAVE
for udt in fp32 bf16 int8 int4sr; do
  for side in model.layers.5.self_attn.k_proj_B model.layers.11.self_attn.k_proj_B \
              model.layers.5.self_attn.v_proj_B model.layers.11.self_attn.v_proj_B; do
    $PY $ROOT/results/lowbit_estimator/cand_real.py $udt $side 240 $SAVE | grep '^{' >> $ROOT/results/lowbit_estimator/cand_log.jsonl
  done
  for side in model.layers.5.mlp.down_proj_A model.layers.11.mlp.down_proj_A; do
    $PY $ROOT/results/lowbit_estimator/cand_real.py $udt $side 80 $SAVE | grep '^{' >> $ROOT/results/lowbit_estimator/cand_log.jsonl
  done
done
n=$(ls $SAVE/cand_*.pt | wc -l)
echo "saved factor files: $n of 224"
[ "$n" -eq 224 ]
