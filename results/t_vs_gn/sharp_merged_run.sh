#!/bin/bash
# sharp_merged_run.sh: the full run of sharp_merged.py --deflate (6 units; noise floor set B at w̄500 only): reorthogonalised Lanczos, plain and deflated paired Hutchinson
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache OMP_NUM_THREADS=16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/home/nghosh/lora
python -u results/t_vs_gn/sharp_merged.py --units phi:w500:AB,cand:w500:AB,phi:w250:A,cand:w250:A,phi:raw2000:A,cand:raw2000:A \
    --tf32 --lanczos_m 20 --n_probes 10 --probe_group 1 --deflate > results/t_vs_gn/sharp_merged_run.log 2>&1
echo "run rc=$? jsons $(ls results/t_vs_gn/sharp_merged_{phi,cand}_{w250,w500,raw2000}_defl.json 2>/dev/null | wc -l) (expect 6)"
