#!/bin/bash
# Score a list of sides with scripts/diag/pop_truth_early.py on one GPU, one after the other.
#   usage: pop_truth_early_score.sh <code dir> <tag> <steps> <extra args or ""> <side> [<side> ...]
code=$1; tag=$2; steps=$3; extra=$4; shift 4
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONPATH=$code PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
O=$code/results/pop_truth_early
mkdir -p $O/logs
rc=0
for s in "$@"; do
  (cd "$code" && timeout 3000 python -u scripts/diag/pop_truth_early.py --side $s --steps $steps $extra \
      --out $O/${s}${tag}.json > $O/logs/score_${s}${tag}.log 2>&1) || rc=$?
done
echo "SCORE_EXIT $rc $tag $*"
