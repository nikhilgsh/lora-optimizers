#!/bin/bash
# Record the per-step curvature-EMA inputs of kl-lowrank-polar-lora (pairs 49-55 = layer 7)
# from a resumed checkpoint at constant lr, into a separate dir. Args: tag ckpt lr max_steps grad_accum
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 NO_CHECKPOINTS=1
TAG=$1; CKPT=$2; LR=$3; MAXS=$4; GA=$5
OUT=/mnt/ceph/users/nghosh/lora_query_dump/staleness_$TAG
mkdir -p $OUT .tmp_launch/staleness/out
python -u train_lora.py --model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 \
  --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 --compile \
  --batch_size 4 --grad_accum_steps $GA --max_steps $MAXS --eval_every 100000 --lr $LR --lr_scheduler_type constant \
  --warmup_steps 0 --optimizer kl-lowrank-polar-lora --seed 0 --lora_r 256 --lora_alpha 256 --beta1 0.9 \
  --curvature_beta 0.99 --precond_refresh_every 10 --precond_delta 1e-4 --polar_method polar_express --muon_ns_steps 8 \
  --cw_picard_iters 1 --cw_nesterov --cw_metric_init 1e-12 --precond_method gram_ns --higham_iters 8 \
  --log_basic_diagnostics --optim_diagnostics_every 100 --lowrank_rank 256 --lowrank_oversample 64 \
  --lowrank_refresh_every 200 --no-lowrank_live_spectrum --lowrank_stagger 1 --lowrank_innovation off \
  --lowrank_state compact --resume_from $CKPT --resume_override_lr \
  --checkpoint_dir /mnt/ceph/users/nghosh/lora_ckpt/staleness_diag_run/$TAG --checkpoint_every 100000 \
  --dump_query_pairs 49,50,51,52,53,54,55 --dump_stream_dir $OUT/stream \
  > .tmp_launch/staleness/out/$TAG.out 2> .tmp_launch/staleness/out/$TAG.err
python -u scripts/diag/refresh_samples.py --stream_dir $OUT/stream --device cuda --batch $((4*GA)) \
  --out results/kron_headroom/staleness_$TAG.json > results/kron_headroom/staleness_$TAG.log 2> .tmp_launch/staleness/out/$TAG.score.err
