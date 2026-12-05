#!/bin/bash
# Population split T* = M + covariance part at every checkpoint (pop_truth_estimators_score.py split).
#   usage: pop_truth_split.sh <code dir>
code=$1
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONPATH=$code PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
O=$code/results/pop_truth_early
mkdir -p $O/logs
rc=0
(cd "$code" && timeout 5000 python -u scripts/diag/pop_truth_estimators_score.py split --out $O/split.json \
    > $O/logs/split.log 2>&1) || rc=$?
echo "SPLIT_EXIT $rc"
