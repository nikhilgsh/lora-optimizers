#!/bin/bash
# head_block_base offline validation, one arm per GPU on allocation hblk_branch:
#  1. branch replay of the B128 Nystrom WSD50 lr0.20 recipe (task_1) from ckpt_step281 to step 600 with
#     head_block_base=<arm>, same data stream (--resume_replay_original_dataloader), production wrapper, eager
#     optimizer step, checkpoint at 600 on ceph;
#  2. truth pass + realized-metric capture at that checkpoint (scripts/diag/head_block_score.py gpu, 48 draws).
set -eo pipefail
arm=$1; gpu=$2
cd /mnt/home/nghosh/lora
eval "$(~/miniforge3/bin/conda shell.bash hook)" && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$gpu HF_HOME=/mnt/home/nghosh/ceph/hf_cache OMP_NUM_THREADS=8
export STEP_COMPILE_MODE=off TRAIN_LOSS_EVERY=1 OPTIM_DIAGNOSTICS_EVERY=100 WANDB_MODE=offline
CK=/mnt/ceph/users/nghosh/lora_ckpt/hblk_branch/$arm
OUT=/mnt/home/nghosh/lora/results/head_block_base/logs
mkdir -p "$CK" "$OUT"
export BRANCH_CHECKPOINT_DIR=$CK CHECKPOINT_EXTRA_STEPS=600
P=/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1/ckpt_step281
if [ ! -f "$CK/ckpt_step600/_COMPLETE.json" ]; then
  pos=(2e-1 kl-lowrank-polar-lora 0 1e-4 0.9 meta-llama/Llama-3.2-1B data/openmath_instruct_2_2m_packed_seq2048_llama32 256
       gram_ns 1e-12 0 256 64 200 0 1 off compact hold_power 1125 0 0 32 125 0.99 10 0 1 one-sided 0.5 1 none
       none none both 0 "$P" 600 600 none 0 off off "$arm")
  bash scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh "${pos[@]}" > "$OUT/branch_$arm.log" 2>&1
fi
python -u scripts/diag/head_block_score.py gpu --ckpt "$CK/ckpt_step600" --n_draws 48 \
    --acc_out /mnt/ceph/users/nghosh/head_block_base/acc_$arm.pt > "$OUT/truth_$arm.log" 2>&1
echo "DONE $arm" >> "$OUT/truth_$arm.log"
