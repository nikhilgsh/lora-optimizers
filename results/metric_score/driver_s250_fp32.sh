#!/bin/bash
# Step-250 floor coefficient and a paired N check with the fp32 GN (the first step-250 run used the bf16 GN, which
# inflates the Hutchinson floor). 4 shards with the cross-shard noise reduce (each noise gradient computed once):
# 8 probes, samples b = 0..3 (one per shard, N and N_in), all five rules.
#   srun --jobid=<id> --overlap -n1 -c32 --gres=gpu:4 bash results/metric_score/driver_s250_fp32.sh
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a9ff541596e3e2169
F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12
COMM=/mnt/ceph/users/nghosh/metric_score/comm/s250_fp32
cd "$W"
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONPATH=$W PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
rm -rf "$COMM"          # this script's own reduce scratch from an earlier attempt
mkdir -p "$COMM" results/metric_score/s250_cand_fp32
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python -u scripts/diag/score_metric.py run --ckpt $F/ckpt250 \
    --prep /mnt/ceph/users/nghosh/metric_score/prep250.pt --rules cand,l1,polonlike,I,qinv \
    --n_samples 4 --split_per_rank 0 --n_probe 8 --rank $i --nrank 4 --comm_dir "$COMM" \
    --out results/metric_score/s250_cand_fp32/shard$i.pt > results/metric_score/s250_cand_fp32/shard$i.log 2>&1 &
done
wait
grep -l METRIC_SCORE_SHARD_OK results/metric_score/s250_cand_fp32/shard*.log | wc -l
