#!/bin/bash
# run.sh: phi_short.sh / polon_clean arm.sh recipe (flags verbatim) + the full-Phi tracker flags (tag snr, halt 400),
# through snr_wrap.py: raw tracker rows of 10 sides over steps 200-400 into results/snr_dir/blocks (ceph).
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
R=/mnt/home/nghosh/lora; O=$R/results/snr_dir; CODE=$R
cd $CODE; export PYTHONPATH=$CODE SNR_CODE=$CODE SNR_BLOCKS=$O/blocks SNR_START=200 SNR_END=400
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export LORA_CHECKPOINT_IDENTITY="polon_clean/snr"
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_polon_clean_snr
(git -C $CODE rev-parse HEAD; git -C $CODE status --short lora_playground train_lora.py) > $O/code_state.txt
timeout 3600 python -u $O/snr_wrap.py \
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
    --halt_after_step 400 --eval_every 100 \
    --lowrank_track oi --lowrank_track_start first --lowrank_track_floor --lowrank_track_diag \
    --lowrank_track_u_dtype bf16 --lowrank_track_log_every 100 --precond_delta 1e-8 --lowrank_sketch_stride 1 \
    > $O/train.out 2> $O/train.err
echo "RUN_EXIT $?"
