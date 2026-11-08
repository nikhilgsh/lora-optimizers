#!/bin/bash
# CPU readouts in the ffcv-pl env (run on the allocation node)
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
CUDA_VISIBLE_DEVICES= exec python "$@"
