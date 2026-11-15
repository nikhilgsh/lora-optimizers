#!/bin/bash
# omega probe: per_factor at constant S = 0.054 to step 1000, then per-branch update noise at that checkpoint
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate /mnt/ceph/users/nghosh/envs/ffcv-pl-rocm
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p /mnt/home/nghosh/lora/results/ab_split
if [ ! -f /mnt/home/nghosh/lora/results/ab_split/probe_noise.json ]; then
  python -u train_lora.py --model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 --compile --batch_size 4 --grad_accum_steps 4 --lr 3e-3 --optimizer dimuon-split-lora --seed 0 --lora_r 256 --lora_alpha 256 --lr_scheduler_type constant --log_basic_diagnostics --optim_diagnostics_every 100 --max_steps 1000 --eval_every 250 --cw_step_schedule results/ab_split/schedules/const_0.054.json --dms_split per_factor --weight_ema_betas 0.99,0.998 --merged_step_every 50 --merged_step_spectrum --save_adapter_steps 1000 --save_adapter_dir /mnt/ceph/users/nghosh/lora_ckpt/ab_split/probe/adapters --checkpoint_dir /mnt/ceph/users/nghosh/lora_ckpt/ab_split/probe/ckpt --resume_from /mnt/ceph/users/nghosh/lora_ckpt/ab_split/probe/ckpt --checkpoint_keep_last 2 --checkpoint_every 1000 --keep_checkpoints > /mnt/home/nghosh/lora/results/ab_split/probe_train.out 2> /mnt/home/nghosh/lora/results/ab_split/probe_train.err
  python -u scripts/diag/update_noise_run.py /mnt/home/nghosh/lora/results/ab_split/probe_train.out /mnt/ceph/users/nghosh/lora_ckpt/ab_split/probe/ckpt/ckpt_step1000 \
      /mnt/home/nghosh/lora/results/ab_split/probe_noise.json 12 2,4 > /mnt/home/nghosh/lora/results/ab_split/probe_noise.out 2> /mnt/home/nghosh/lora/results/ab_split/probe_noise.err
fi
python scripts/analysis/ab_split_readout.py wstar /mnt/home/nghosh/lora/results/ab_split/probe_noise.json /mnt/home/nghosh/lora/results/ab_split/probe_train.out /mnt/home/nghosh/lora/results/ab_split/w_star.json
echo PROBE_DONE
