#!/bin/bash
# cont.sh: the step-400 full-Phi run (tag tgn, same flags as phi_short.sh + the tracker flags) resumed for 40 steps,
# saving the live LoRA factors after every step 401..440 to ceph (iterates for the central-flow test).
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
C=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn
STEPS=$(seq -s, 401 440)
timeout 1500 bash /mnt/home/nghosh/lora/.tmp_launch/polon_clean/arm.sh tgn /mnt/home/nghosh/lora none \
    --data_dir /mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32 \
    --halt_after_step 440 --eval_every 100 \
    --lowrank_track oi --lowrank_track_start first --lowrank_track_floor --lowrank_track_diag \
    --lowrank_track_u_dtype bf16 --precond_delta 1e-8 --lowrank_sketch_stride 1 \
    --resume_from $C/ckpt_step400 --save_adapter_steps "$STEPS" --save_adapter_dir $C/iterates \
    > /mnt/home/nghosh/lora/results/t_vs_gn/cont.out 2> /mnt/home/nghosh/lora/results/t_vs_gn/cont.err
echo CONT_EXIT $?
