#!/bin/bash
# pop_truth_estimators_score.py score for one checkpoint and a list of sides on one GPU.
#   usage: pop_truth_estimators_score.sh <code dir> <step> <max_reps> <tag> <sides comma list>
code=$1; step=$2; reps=$3; tag=$4; sides=$5
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONPATH=$code PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
O=$code/results/pop_truth_early
mkdir -p $O/logs
rc=0
(cd "$code" && timeout 5000 python -u scripts/diag/pop_truth_estimators_score.py score \
    --dir /mnt/ceph/users/nghosh/dside_kl_fit/early_est_b16/step$step --step $step --max_reps $reps --sides $sides \
    --out $O/est${step}_$tag.json > $O/logs/est${step}_$tag.log 2>&1) || rc=$?
echo "ESTSCORE_EXIT $rc $step $tag"
