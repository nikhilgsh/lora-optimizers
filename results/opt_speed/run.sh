#!/bin/bash
# run.sh <unit: b16|b4>: the phi_short.sh / polon_clean arm.sh recipe (flags copied verbatim from
# .tmp_launch/polon_clean/arm.sh + phi_short.sh's data_dir / eval_every) + the full-Phi tracker flags, through
# prof_wrap.py with --optim_step_timing, window profile of steps 61-63, sync-debug on step 65, halt after 66.
unit=$1; CODE=$2; tag=$3
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
R=/mnt/home/nghosh/lora; O=/mnt/home/nghosh/lora/results/opt_speed/$tag/$unit; mkdir -p $O
cd $CODE; export PROF_CODE=$CODE PYTHONPATH=$CODE
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export LORA_CHECKPOINT_IDENTITY="opt_speed/$tag/$unit"
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_opt_speed_${tag}_$unit
export LORA_PROFILE_WINDOW=61:63 LORA_PROFILE_DIR=$O LORA_PROFILE_SECTIONS=1 SYNC_DEBUG_STEP=65
M="_lowrank_observe _oi_observe _oi_orth _cholqr2 _oi_commit _oi_dcommit _oi_write_U _oi_U _oi_clip _oi_first_state
_lowrank_group _lowp_U _lowrank_isqrt _lowrank_refresh _U _G _store _polar_ns_guarded _direction_op _split_direction_op
_polar_pair _smax_warm _multi_moment_smax _polar_poly_batched _rdinv_side _rdinv _innovation _dside_diag _fold_2pass_W
_sketch_stage_group _sketch_flush_pending _mfro_gram_sync _pq_fill _pq_observe _pq_select_cv _lf_sync _fcore_sync
_migrate_to_compact _oi_seed _refresh_due _small_side_sides _factor_scales _rr_frac_power _validate_factorwise_shadow_config
_cw_apply_grouped"
F="msign_gram_shared merged_fro_step merged_fro_step_wgram _merged_fro_tail _newton_schulz_batched _gram_mm _foreach_add_cast"
LM=""; for m in $M; do LM="$LM,obj:$m"; done; for f in $F; do LM="$LM,lora_playground.optim:$f"; done
export LORA_PROFILE_METHODS=${LM#,}
extra=(); [ "$unit" = b4 ] && extra=(--grad_accum_steps 1)
python -c "import lora_playground as l; print(\"LP_FILE\", l.__file__)" > $O/lp_file.txt
python -u /mnt/home/nghosh/lora/results/opt_speed/prof_wrap.py \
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
    --halt_after_step 66 --eval_every 100 \
    --lowrank_track oi --lowrank_track_start first --lowrank_track_floor --lowrank_track_diag \
    --lowrank_track_u_dtype bf16 --precond_delta 1e-8 --lowrank_sketch_stride 1 \
    --optim_step_timing "${extra[@]}" > $O/train.out 2> $O/train.err
echo "RUN_EXIT $unit $?"
