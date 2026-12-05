#!/bin/bash
# arm.sh (.tmp_launch/polon_clean) flags + phi_short.sh's data/halt/eval + the brief's tracker flags, through pn_wrap.py.
# usage: run.sh <tag> <halt step> [extra args]
tag=$1; halt=$2; shift 2
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export PN_DIR=${PN_DIR:-/mnt/ceph/users/nghosh/precond_noise/$tag}
export LORA_CHECKPOINT_IDENTITY="precond_noise/$tag" TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_pn_$tag
cd /mnt/home/nghosh/lora
python -u results/precond_noise/pn_wrap.py \
    --model_name meta-llama/Llama-3.2-1B --data_dir /mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32 \
    --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 \
    --compile --batch_size 4 --grad_accum_steps 4 --max_steps 9000 --seed 0 \
    --lora_r 256 --lora_alpha 256 \
    --lr_scheduler_type hold_power --hold_frac 0.5 --decay_power 1 \
    --optimizer kl-lowrank-polar-lora --precond one-sided --cw_merged_fro \
    --polar_method polar_express --muon_ns_steps 6 \
    --lowrank_rank 256 --lowrank_oversample 16 --lowrank_refresh_every 200 --lowrank_refresh_warmup \
    --lowrank_probe rademacher --lowrank_ny_store resid8 --cw_momentum_dtype bf16 \
    --log_basic_diagnostics --optim_diagnostics_every 100 \
    --halt_after_step "$halt" --eval_every 100 \
    --lowrank_track oi --lowrank_track_start first --lowrank_track_floor --lowrank_track_rebase \
    --lowrank_track_shadow phi --lowrank_track_log_every 50 --lowrank_track_descent \
    --precond_delta 1e-8 --lowrank_sketch_stride 1 --lr 5e-2 "$@"
