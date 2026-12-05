#!/bin/bash
# sharp_merged.sh: worker for the merged-weight Hessian sharpness / trace comparison (sharp_merged.py).
# Phase 1 times one HVP and one hvp_multi group on the H100 and projects the total; phase 2 waits (up to 15 min) for
# results/t_vs_gn/sharp_merged.args (extra flags chosen from the projection), then runs all 6 units in one process.
set -o pipefail
R=/mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache OMP_NUM_THREADS=8
cd $R
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u results/t_vs_gn/sharp_merged.py --units phi:w250 --sets A --time_only > results/t_vs_gn/sharp_merged_time.log 2>&1
echo "time_only rc=$?"
for i in $(seq 1 90); do [ -f results/t_vs_gn/sharp_merged.args ] && break; sleep 10; done
[ -f results/t_vs_gn/sharp_merged.args ] || { echo "no args file, exiting"; exit 1; }
ARGS=$(cat results/t_vs_gn/sharp_merged.args)
echo "running with: $ARGS"
eval python -u results/t_vs_gn/sharp_merged.py $ARGS > results/t_vs_gn/sharp_merged_run.log 2>&1
echo "run rc=$? jsons $(ls results/t_vs_gn/sharp_merged_{phi,cand}_{w250,w500,raw2000}.json 2>/dev/null | wc -l) (expect 6)"
