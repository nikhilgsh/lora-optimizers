#!/bin/bash
# Qwen2.5-1.5B recipe smoke through the production wrapper: B128 (batch 4 x accum 32), r256, kl-lowrank-polar-lora k256,
# merged-fro, one-sided, hold_power h=0.5, eager optimizer step. max_steps 40 / halt 20 / keep fracs 0.25,0.5 (= steps 10, 20),
# Nystrom refresh every 8 (refreshes at 8, 16) so halt + keep-steps + refresh paths all run.
# Failure-mode checklist (production -> smoke -> verification):
#  - model/data load: Qwen/Qwen2.5-1.5B + qwen25 packed data (same) -> config event model_name/data_dir
#  - memory: batch 4 x seq 2048 r256 (same) -> peak_memory_mb in eval event < 96 GB
#  - Nystrom refresh: every 200 -> every 8 -> refresh events / nref in checkpoint meta >= 2
#  - keep-at-steps + halt: 0.25,0.5 of 1125 + halt 562 -> 0.25,0.5 of 40 + halt 20 -> ckpt_step10 and ckpt_step20 exist, halt_after_step event
#  - learning: train_loss slope over 20 steps (decreasing) and finite
#  - timing: s/step on Blackwell (same hardware), wall-inclusive from train_elapsed_sec
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false
export STEP_COMPILE_MODE=off TRAIN_LOSS_EVERY=1 OPTIM_DIAGNOSTICS_EVERY=1000 CHECKPOINT_EVERY=100000
export CHECKPOINT_DIR=/mnt/ceph/users/nghosh/lora_ckpt/_smoke_qwenrob/task_0
rm -rf /mnt/ceph/users/nghosh/lora_ckpt/_smoke_qwenrob; mkdir -p "$CHECKPOINT_DIR"
pos=(2e-1 kl-lowrank-polar-lora 0 1e-4 0.9 Qwen/Qwen2.5-1.5B data/openmath_instruct_2_2m_packed_seq2048_qwen25 256
     gram_ns 1e-12 0 256 64 8 0 1 off compact hold_power 40 0 0 32 20 0.99 10 0 1 one-sided 0.5 1 none
     none none both 0 none 20 none 0.25,0.5 0 off off off)
set +e
bash scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh "${pos[@]}" > .tmp_launch/qwenrob/smoke.log 2>&1
echo "SMOKE_EXIT $?" >> .tmp_launch/qwenrob/smoke.log
ls -la /mnt/ceph/users/nghosh/lora_ckpt/_smoke_qwenrob/task_0 >> .tmp_launch/qwenrob/smoke.log
