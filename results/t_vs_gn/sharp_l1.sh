#!/bin/bash
# sharp_l1.sh <units> <logname>: lambda_1..5 only (lanczos_full m = 20, exact residuals, no traces) of raw checkpoints,
# l = 1 run vs candidate -> results/t_vs_gn/sharp_merged_{rule}_{point}_l1cmp_defl.json
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache OMP_NUM_THREADS=16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/home/nghosh/lora
python -u results/t_vs_gn/sharp_merged.py --units "$1" --tf32 --lanczos_m 20 --n_probes 0 --deflate --tag _l1cmp \
    > results/t_vs_gn/sharp_l1_$2.log 2>&1
echo "run rc=$? units $1"
