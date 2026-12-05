#!/bin/bash
# Launch the 4 coh.py processes (one per GPU, two units each) inside an allocation:
#   srun --jobid <id> --overlap -N1 -n1 bash results/span_coherence/run.sh
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12
D=results/span_coherence
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader > $D/gpus_at_start.txt
i=0
for c in iter250 iter250_l1; do
  for h in a b; do
    [ $h = a ] && ts=0,10 || ts=20,30
    CUDA_VISIBLE_DEVICES=$i python -u $D/coh.py --ckpt $F/ckpt250 --iter_dir $F/$c --ts $ts --out $D/${c}_$h.pt > $D/${c}_$h.log 2>&1 &
    i=$((i+1))
  done
done
wait
echo ALL_DONE
