#!/bin/bash
# sharp_sets.sh <point>: sets mode of sharp_merged.py at one point (20 disjoint 16-row sets, both rules, 2 paired
# Hutchinson probes + lanczos_full m = 6 per set and rule) -> results/t_vs_gn/sharp_sets_<point>.json
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache OMP_NUM_THREADS=16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/home/nghosh/lora
python -u results/t_vs_gn/sharp_merged.py --n_sets 20 --sets_point "$1" --tf32 --lanczos_m 6 --n_probes 2 \
    > results/t_vs_gn/sharp_sets_$1.log 2>&1
echo "run rc=$? sets $(python -c "import json; print(len(json.load(open('results/t_vs_gn/sharp_sets_$1.json'))['sets']))" 2>/dev/null) (expect 20)"
