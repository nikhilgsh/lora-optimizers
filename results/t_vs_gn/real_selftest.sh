#!/bin/bash
# dstep.sh <phi|cand>: step 401 from the step-400 checkpoint under one d-side diagonal, saving the factors after it.
# Flags = .tmp_launch/polon_clean/arm.sh + phi_short.sh + the tracker flags, verbatim (as cont.sh).
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export REAL_RULE=phi REAL_SELFTEST=1 DSTEP_RULE=x LORA_CHECKPOINT_IDENTITY="polon_clean/tgn"
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_polon_clean_tgn
R=/mnt/home/nghosh/lora; C=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn; O=$R/results/t_vs_gn
cd $R
timeout 1200 python -u $O/real_wrap.py \
    --model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 \
    --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 \
    --compile --batch_size 4 --grad_accum_steps 4 --max_steps 9000 --eval_every 250 --seed 0 \
    --lora_r 256 --lora_alpha 256 \
    --lr 8e-2 --lr_scheduler_type hold_power --hold_frac 0.5 --decay_power 1 \
    --optimizer kl-lowrank-polar-lora --precond one-sided --cw_merged_fro --precond_delta 1e-4 \
    --polar_method polar_express --muon_ns_steps 6 \
    --lowrank_rank 256 --lowrank_oversample 16 --lowrank_refresh_every 200 --lowrank_refresh_warmup \
    --lowrank_sketch_stride 2 --lowrank_probe rademacher --lowrank_ny_store resid8 --cw_momentum_dtype bf16 \
    --log_basic_diagnostics --optim_diagnostics_every 100 \
    --data_dir /mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32 \
    --halt_after_step 401 --eval_every 100 \
    --lowrank_track oi --lowrank_track_start first --lowrank_track_floor --lowrank_track_diag \
    --lowrank_track_u_dtype bf16 --precond_delta 1e-8 --lowrank_sketch_stride 1 \
    --resume_from $C/ckpt_step400 --save_adapter_steps 401 --save_adapter_dir $C/real_selftest \
    > $O/real_selftest.out 2> $O/real_selftest.err
echo REAL_SELFTEST_EXIT $?
