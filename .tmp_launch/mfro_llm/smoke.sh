#!/bin/bash
# cw_merged_fro LLM smoke: reference arm (standard Nystrom, lr 0.1, --no-cw_merged_fro) and merged-fro arm
# (lr 0.2, --cw_merged_fro), seed 0, B=128 (bs4 x ga32), through the production wrapper, one GPU each.
# Smoke-only changes vs production: 40 steps, constant lr (= first 40 of 1125 linear steps to within 3.5%),
# eval every 20 (marginal s/step between evals), checkpoint every 20 (rolling, deleted on finish),
# merged_step every 5.
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
O=.tmp_launch/mfro_llm/smoke_out; mkdir -p $O
C=/mnt/ceph/users/nghosh/lora_ckpt/mfro_smoke; rm -rf $C; mkdir -p $C
nvidia-smi --query-gpu=index,name,memory.used --format=csv > $O/gpu.txt
W=scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh
COMMON="0 1e-4 0.9 meta-llama/Llama-3.2-1B data/openmath_instruct_2_2m_packed_seq2048_llama32 256 gram_ns 1e-12 0 256 64 200 0 1 off compact constant 40 0 0 32 20 0.99 10 0"
CUDA_VISIBLE_DEVICES=0 CHECKPOINT_DIR=$C/ref CHECKPOINT_EVERY=20 MERGED_STEP_EVERY=5 \
  bash $W 1e-1 kl-lowrank-polar-lora $COMMON 0 > $O/ref.out 2> $O/ref.err &
P1=$!
CUDA_VISIBLE_DEVICES=1 CHECKPOINT_DIR=$C/mfro CHECKPOINT_EVERY=20 MERGED_STEP_EVERY=5 \
  bash $W 2e-1 kl-lowrank-polar-lora $COMMON 1 > $O/mfro.out 2> $O/mfro.err &
P2=$!
wait $P1; echo "ref exit $?" > $O/exit.txt
wait $P2; echo "mfro exit $?" >> $O/exit.txt
python .tmp_launch/mfro_llm/smoke_verdict.py $O/ref.out $O/mfro.out > $O/verdict.txt 2>&1
ls $C/ref $C/mfro >> $O/exit.txt 2>&1
echo SMOKE_DONE >> $O/exit.txt
