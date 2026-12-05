#!/bin/bash
# launch.sh: one run.py worker per allocated GPU (shared lock-file queue), then the overlap pass (overlap.py) on one GPU.
set -o pipefail
R=/mnt/home/nghosh/lora
M=$R/results/sharpen_decay/measure
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $R
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv > $M/logs/nvidia_smi_start.txt
DEADLINE=$(( $(date +%s) + ${WALL_MIN:-120}*60 - 5*60 ))
IFS=',' read -ra G <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
echo "job $SLURM_JOB_ID GPUs ${G[*]} on $(hostname) $(date +%H:%M)" >> $M/logs/launch.log
pids=()
for i in "${!G[@]}"; do
  CUDA_VISIBLE_DEVICES=${G[$i]} python -u $M/run.py worker --gpu_tag $i --deadline $DEADLINE --lz_slots ${LZ_SLOTS:-1} > $M/logs/worker${SLURM_JOB_ID}_$i.log 2>&1 &
  pids+=($!)
  sleep 20
done
for p in "${pids[@]}"; do wait $p; echo "worker pid $p rc=$?" >> $M/logs/launch.log; done
echo "workers done $(date +%H:%M); units $(ls $M/units/*.json 2>/dev/null | wc -l)" >> $M/logs/launch.log
if [ -f $M/overlap.py ] && [ -z "$(python $M/run.py list | grep -v done)" ]; then
  CUDA_VISIBLE_DEVICES=${G[0]} python -u $M/overlap.py > $M/logs/overlap.log 2>&1
  echo "overlap rc=$?" >> $M/logs/launch.log
fi
