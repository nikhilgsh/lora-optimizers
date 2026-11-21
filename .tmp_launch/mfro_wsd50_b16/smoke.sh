#!/bin/bash
# B16 WSD50 merged-rule Nystrom smoke through the production wrapper: lr 0.20 (largest cell), hold_power hold_frac 0.5
# decay_power 1, max_steps 40 (hold ends at step 20), B16 (bs4 x ga4), every other positional = the B16 sweep params.
# Smoke-only: eval every 20, checkpoint every 15 (rolling keep-last-2 pruning + clean-finish rmtree), train_loss_every 1 (lr per step).
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
O=.tmp_launch/mfro_wsd50_b16/smoke_out; rm -rf $O; mkdir -p $O
C=/mnt/ceph/users/nghosh/lora_ckpt/mfro_wsd50_b16_smoke; rm -rf $C; mkdir -p $C
nvidia-smi --query-gpu=index,name,memory.used --format=csv > $O/gpu.txt
W=scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh
ARGS="2e-1 kl-lowrank-polar-lora 0 1e-4 0.9 meta-llama/Llama-3.2-1B data/openmath_instruct_2_2m_packed_seq2048_llama32 256 gram_ns 1e-12 0 256 64 200 0 1 off compact hold_power 40 0 0 4 20 0.99 10 0 1 one-sided 0.5 1 none"
export CHECKPOINT_EVERY=15 TRAIN_LOSS_EVERY=1
T0=$(date +%s)
CHECKPOINT_DIR=$C/task bash $W $ARGS > $O/smoke.out 2> $O/smoke.err
echo "exit $? wall_s $(( $(date +%s) - T0 ))" > $O/exit.txt
ls -la $C/task >> $O/exit.txt 2>&1
echo SMOKE_DONE >> $O/exit.txt
# Linear arm (B16 linear baseline group): lr 0.30 (largest cell), linear to 0 over max_steps 10, no warmup.
LARGS="3e-1 kl-lowrank-polar-lora 0 1e-4 0.9 meta-llama/Llama-3.2-1B data/openmath_instruct_2_2m_packed_seq2048_llama32 256 gram_ns 1e-12 0 256 64 200 0 1 off compact linear 10 0 0 4 10 0.99 10 0 1 one-sided none none none"
T0=$(date +%s)
CHECKPOINT_DIR=$C/lin bash $W $LARGS > $O/lin.out 2> $O/lin.err
echo "lin exit $? wall_s $(( $(date +%s) - T0 ))" >> $O/exit.txt
echo LIN_DONE >> $O/exit.txt
