#!/bin/bash
# Score every state with scripts/diag/score_metric.py, sharded 4 ways: GPU i runs shard i of every state, in order.
# Prerequisite (once, ~13 GB of shares per dir read on one GPU): score_metric.py prep --ckpt $F/ckpt250 \
#   --shares $F/bar250_s1,$F/bar250_s2 --out /mnt/ceph/users/nghosh/metric_score/prep250.pt
# Launch inside the allocation:  srun --jobid=<id> --overlap -n1 -c32 --gres=gpu:4 bash results/metric_score/driver.sh
# Logs: results/metric_score/<tag>/shard<i>.log ; analyze: python scripts/diag/score_metric.py analyze results/metric_score/s*
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a9ff541596e3e2169
C=/mnt/ceph/users/nghosh/lora_ckpt
F=$C/t_vs_gn/redo/lin_cand_lr0.12
cd "$W"
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONPATH=$W PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
# tag | ckpt | extra args   (polonlike only where moment shares exist: step 250; elsewhere it equals l := 1)
UNITS=(
  "s250_cand|$F/ckpt250|--prep /mnt/ceph/users/nghosh/metric_score/prep250.pt --exact --rules cand,l1,polonlike,I,qinv"
  "s2000_cand|$C/long_pair/lin_cand_lr0.12/ckpt_step2000|--rules cand,l1,I,qinv"
  "s2000_l1|$C/long_pair/lin_cand_l1_lr0.12/ckpt_step2000|--rules cand,l1,I,qinv"
  "s4500_cand|$C/sharpen_decay/lin_cand_lr0.12/keep/ckpt_step4500|--rules cand,l1,I,qinv"
  "s4500_l1|$C/sharpen_decay/lin_cand_l1_lr0.12/keep/ckpt_step4500|--rules cand,l1,I,qinv"
)
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
for i in 0 1 2 3; do
  (
    for u in "${UNITS[@]}"; do
      IFS='|' read -r tag ck extra <<< "$u"
      mkdir -p "results/metric_score/$tag"
      [[ -f "results/metric_score/$tag/shard$i.done" ]] && continue
      # shellcheck disable=SC2086
      CUDA_VISIBLE_DEVICES=$i python -u scripts/diag/score_metric.py run --ckpt "$ck" $extra \
        --out "results/metric_score/$tag/shard$i.pt" --rank $i --nrank 4 > "results/metric_score/$tag/shard$i.log" 2>&1 \
        && touch "results/metric_score/$tag/shard$i.done"
    done
  ) &
done
wait
ls results/metric_score/*/shard*.done | wc -l
