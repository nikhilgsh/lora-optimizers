#!/bin/bash
# CE LoRA toy batched-runner sweeps (A momentum_v2, B abmap_v2, C horizon_m32); code from a git-archive snapshot of
# commit b1ecfed9 at /mnt/ceph/users/nghosh/toysweep_src so edits to the shared tree cannot reach a running sweep.
# usage: toysweep_run.sh <log> <runner args...>
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
SRC=${SRC:-/mnt/ceph/users/nghosh/toysweep_src}
cd $SRC
export PYTHONPATH=$SRC OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
log=$1; shift
python -c "import sys; sys.path.insert(0, '$SRC/scripts/toy'); import lora_playground, torch, lora_teacher_ce_batched as tb; print(tb.__file__); print('lora_playground', lora_playground.__file__, 'gpu', torch.cuda.get_device_name(0))" > $log 2>&1
python $SRC/scripts/toy/${SCRIPT:-lora_teacher_ce_batched.py} "$@" >> $log 2>&1
echo SWEEPDONE >> $log
