#!/bin/bash
# B_noise at the LLM checkpoints, sequentially (runs inside the scorecard allocation)
set -o pipefail
C=/mnt/ceph/users/nghosh/lora_ckpt
L=/mnt/home/nghosh/lora/.tmp_launch/scorecard_llm.sh
timeout 1200 bash $L base base --K 256
timeout 1200 bash $L nys_lin_b16_s500 $C/branch_decay_b16/nys/trunk/ckpt_step500 --K 256
timeout 1200 bash $L polora_lin_b16_s500 $C/branch_decay_b16/polora/trunk/ckpt_step500 --K 256
timeout 1200 bash $L dimuon_const1e-3_b16_s1000 $C/e15_cbs2_dimuon/r256_lr1e-3/ckpt_step1000 --K 256
timeout 1200 bash $L nys_const3e-2_b16_s9000 $C/lowrank_llama32_openmath_r256_9k_k256_ref200_compact_lr3e-2/task_0/ckpt_step9000 --K 256
echo CHAINDONE
