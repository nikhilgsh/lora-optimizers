#!/bin/bash
# eval-split (never trained, per-document) B_noise: late vs base ratio, to compare with the train-tail ratio
set -o pipefail
C=/mnt/ceph/users/nghosh/lora_ckpt
L=/mnt/home/nghosh/lora/.tmp_launch/scorecard_llm.sh
timeout 1200 bash $L base_evaldocs base --K 240 --split eval
timeout 1200 bash $L nys_const3e-2_b16_s9000_evaldocs $C/lowrank_llama32_openmath_r256_9k_k256_ref200_compact_lr3e-2/task_0/ckpt_step9000 --K 240 --split eval
timeout 1200 bash $L nys_lin_b16_s500_evaldocs $C/branch_decay_b16/nys/trunk/ckpt_step500 --K 240 --split eval
echo CHAIN3DONE
