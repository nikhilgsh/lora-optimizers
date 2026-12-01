#!/bin/bash
# Score the step-2000 and step-4500 states, one state per GPU (each state's noise gradients computed once),
# GN central difference in fp32. Launch inside the allocation:
#   srun --jobid=<id> --overlap -n1 -c32 --gres=gpu:4 bash results/metric_score/driver.sh
# Probes run first, then samples; every sample is saved as it lands, so a cut-short run keeps what finished.
# The step-250 state was scored earlier with the bf16 GN (kp_test's precision) by the previous driver version:
#   score_metric.py run --ckpt $F/ckpt250 --prep /mnt/ceph/users/nghosh/metric_score/prep250.pt --exact \
#     --rules cand,l1,polonlike,I,qinv --gn_bf16 --rank i --nrank 4  (i = 0..3; that version recomputed the noise per rank)
# Analyze: python scripts/diag/score_metric.py analyze results/metric_score/s*
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a9ff541596e3e2169
C=/mnt/ceph/users/nghosh/lora_ckpt
cd "$W"
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONPATH=$W PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
UNITS=(
  "s2000_cand|$C/long_pair/lin_cand_lr0.12/ckpt_step2000"
  "s2000_l1|$C/long_pair/lin_cand_l1_lr0.12/ckpt_step2000"
  "s4500_cand|$C/sharpen_decay/lin_cand_lr0.12/keep/ckpt_step4500"
  "s4500_l1|$C/sharpen_decay/lin_cand_l1_lr0.12/keep/ckpt_step4500"
)
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
for i in 0 1 2 3; do
  IFS='|' read -r tag ck <<< "${UNITS[$i]}"
  mkdir -p "results/metric_score/$tag"
  CUDA_VISIBLE_DEVICES=$i python -u scripts/diag/score_metric.py run --ckpt "$ck" --rules cand,l1,I,qinv \
    --n_samples 32 --within_per_rank 16 --split_per_rank 1 --n_probe 8 \
    --out "results/metric_score/$tag/shard0.pt" --rank 0 --nrank 1 > "results/metric_score/$tag/shard0.log" 2>&1 &
done
wait
grep -l METRIC_SCORE_SHARD_OK results/metric_score/s*/shard0.log | wc -l
