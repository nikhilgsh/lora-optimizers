#!/bin/bash
# Smoke for the 3 new LLM cells (hold_power, cosine, one-sided Nystrom), one arm per invocation:
#   bash .tmp_launch/sched_os_llm/smoke.sh <hsq|cos|os>
# Production config of logs/mfro_lowrank_lin0_k256_llama32_openmath_r256_b128 task 2 (lr 0.34, merged_fro,
# B=128 = bs4 x ga32, max_steps 1125, compile) through the production wrapper. Smoke-only changes:
# killed after the step-40 train_step line (so the lr follows the REAL 1125-step schedule for steps 0-40),
# eval every 20, checkpoint every 20 into a smoke dir (removed at the end), merged_step every 5.
set -o pipefail
arm=$1
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
O=.tmp_launch/sched_os_llm/smoke_out; mkdir -p $O
C=/mnt/ceph/users/nghosh/lora_ckpt/sched_os_smoke/$arm; rm -rf $C; mkdir -p $C
nvidia-smi --query-gpu=index,name,memory.used --format=csv > $O/$arm.gpu.txt
W=scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh
case "$arm" in
    hsq) sched=hold_power; precond=product;   hf=0.25; dp=2 ;;
    cos) sched=cosine;     precond=product;   hf=none; dp=none ;;
    os)  sched=linear;     precond=one-sided; hf=none; dp=none ;;
    *) echo "arm must be hsq|cos|os" >&2; exit 2 ;;
esac
CHECKPOINT_DIR=$C CHECKPOINT_EVERY=20 MERGED_STEP_EVERY=5 setsid bash $W 3.4e-1 kl-lowrank-polar-lora 0 1e-4 0.9 \
    meta-llama/Llama-3.2-1B data/openmath_instruct_2_2m_packed_seq2048_llama32 256 gram_ns 1e-12 0 256 64 200 0 1 \
    off compact $sched 1125 0 0 32 20 0.99 10 0 1 $precond $hf $dp > $O/$arm.out 2> $O/$arm.err &
P=$!
t0=$(date +%s)
while kill -0 $P 2>/dev/null; do
    if grep -q '"event": "train_step".*"step": 40[,}]' $O/$arm.out 2>/dev/null; then
        sleep 2; kill -TERM -- -$P 2>/dev/null; sleep 5; kill -KILL -- -$P 2>/dev/null; break
    fi
    if [ $(( $(date +%s) - t0 )) -gt 2400 ]; then echo "TIMEOUT" >> $O/$arm.exit; kill -KILL -- -$P; break; fi
    sleep 5
done
wait $P; echo "$arm wrapper exit $? after $(( $(date +%s) - t0 )) s" >> $O/$arm.exit
ls $C >> $O/$arm.exit 2>&1
rm -rf $C
echo SMOKE_DONE >> $O/$arm.exit
