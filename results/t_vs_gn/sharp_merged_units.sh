#!/bin/bash
# sharp_merged_units.sh <units> <logname>: one subset of sharp_merged.py --deflate units (fan-out across allocations);
# --skip_existing leaves any unit whose output json already exists.
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache OMP_NUM_THREADS=16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/home/nghosh/lora
python -u results/t_vs_gn/sharp_merged.py --units "$1" --tf32 --lanczos_m 20 --n_probes 10 --probe_group 1 --deflate \
    --skip_existing > results/t_vs_gn/sharp_merged_$2.log 2>&1
echo "run rc=$? units $1"
