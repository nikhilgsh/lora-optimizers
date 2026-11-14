#!/bin/bash
# Batch-size test of k = 256 vs the diagonal metric (branched training, Merrill et al. arXiv 2505.23971).
# Each branch resumes the step-2000 constant-lr (3e-2) checkpoint of its arm (the river_probe runs) at batch
# 16k sequences and trains on 8000 sequences (k=1: 500 steps, k=4: 125, k=16: 32 -> 8192), then evaluates.
# lr = 3e-2 * sqrt(k) * m. The k=1 branches at m = 1, 2 (and diag 4) already exist in results/river_probe/branch/.
# Flags are copied from those branch runs' recorded command lines.
# Args: arm (diag|k256) k m. Output: results/river_probe/cbs/<arm>_k<k>_m<m>.{log,err}
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_$$
arm=$1; k=$2; m=$3
O=results/river_probe/cbs; mkdir -p $O
steps=$(( 2000 + (500 + k - 1) / k ))
lr=$(python -c "print(f'{3e-2*$k**0.5*$m:.4g}')")
COMMON="--model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 \
 --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 --compile \
 --batch_size 4 --grad_accum_steps $((4 * k)) --max_steps $steps --eval_every 100000 --lr $lr \
 --lr_scheduler_type constant --warmup_steps 0 --seed 0 --lora_r 256 --lora_alpha 256 --beta1 0.9 \
 --curvature_beta 0.99 --precond_refresh_every 10 --precond_delta 1e-4 --polar_method polar_express \
 --muon_ns_steps 8 --cw_picard_iters 1 --cw_nesterov --cw_metric_init 1e-12 --precond_method gram_ns \
 --higham_iters 8 --log_basic_diagnostics --optim_diagnostics_every 100 --allow_multi_epoch \
 --resume_from /mnt/ceph/users/nghosh/lora_ckpt/river_probe/$arm/ckpt_step2000 --resume_override_lr"
case $arm in
  diag) ARM="--optimizer kl-diag-polar-lora --cw_rebalance_every 0 --loss_delta_probe_batches 0 \
         --no-merged_step_spectrum --no-loss_delta_probe_fp32" ;;
  k256) ARM="--optimizer kl-lowrank-polar-lora --lowrank_rank 256 --lowrank_oversample 64 \
         --lowrank_refresh_every 200 --no-lowrank_live_spectrum --lowrank_stagger 1 --lowrank_innovation off \
         --lowrank_state compact" ;;
  *) echo "unknown arm $arm"; exit 2 ;;
esac
nvidia-smi --query-gpu=name --format=csv,noheader
python -u train_lora.py $COMMON $ARM > $O/${arm}_k${k}_m${m}.log 2> $O/${arm}_k${k}_m${m}.err
grep -q '"eval_loss"' $O/${arm}_k${k}_m${m}.log || { echo "no eval in ${arm}_k${k}_m${m}"; exit 3; }
echo "done $arm k$k m$m lr $lr steps $steps"
