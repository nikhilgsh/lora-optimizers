#!/bin/bash
# LLM base-model held-out loss L(0): one eval of the zero-B PEFT model through the production eval path
# (adamw lr 0, one step, eval_every 1; the step changes nothing). Same data/eval flags as the tuned runs' recorded command.
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache
timeout 1800 python train_lora.py --model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 \
  --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 \
  --batch_size 4 --grad_accum_steps 4 --max_steps 1 --eval_every 1 --lr 0 --lr_scheduler_type constant --warmup_steps 0 \
  --optimizer adamw --seed 0 --lora_r 256 --lora_alpha 256 --no-log_basic_diagnostics
