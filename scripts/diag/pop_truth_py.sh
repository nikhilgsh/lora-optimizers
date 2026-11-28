#!/bin/bash
# Run one of the pop_truth_* analysis scripts on a GPU node.
#   usage: pop_truth_py.sh <code dir> <log name> <script under scripts/diag> [args...]
code=$1; log=$2; script=$3; shift 3
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONPATH=$code PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
O=$code/results/pop_truth_early
mkdir -p $O/logs
rc=0
(cd "$code" && timeout 5000 python -u scripts/diag/$script "$@" > $O/logs/$log.log 2>&1) || rc=$?
echo "PY_EXIT $rc $log"
