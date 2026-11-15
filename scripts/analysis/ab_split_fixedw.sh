#!/bin/bash
# usage: ab_split_fixedw.sh <S0 tag lo|mid|hi>
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate /mnt/ceph/users/nghosh/envs/ffcv-pl-rocm
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
tag=$1
for i in $(seq 1 720); do [ -f /mnt/home/nghosh/lora/results/ab_split/w_star.json ] && break; sleep 30; done
[ -f /mnt/home/nghosh/lora/results/ab_split/w_star.json ] || { echo "no w_star.json after 6 h"; exit 4; }
read -r w skip < <(python -c "import json;d=json.load(open('/mnt/home/nghosh/lora/results/ab_split/w_star.json'));print(d['w_star'], int(d['skip_fixed_w']))")
if [ "$skip" = "1" ]; then echo "SKIP fixed_w: w*=$w within 0.05 of an existing arm"; exit 3; fi
name=fw_$tag
case $tag in lo) sched=results/ab_split/schedules/lin_lo_T4000.json;; mid) sched=results/ab_split/schedules/lin_mid_T4000.json;; hi) sched=results/ab_split/schedules/lin_hi_T4000.json;; esac
echo "fixed_w arm w=$w S0 tag=$tag"
python -u train_lora.py --model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 --compile --batch_size 4 --grad_accum_steps 4 --lr 3e-3 --optimizer dimuon-split-lora --seed 0 --lora_r 256 --lora_alpha 256 --lr_scheduler_type constant --log_basic_diagnostics --optim_diagnostics_every 100 --max_steps 4000 --eval_every 250 --cw_step_schedule $sched --dms_split fixed_w --dms_w $w --weight_ema_betas 0.99,0.998 --merged_step_every 50 --merged_step_spectrum --save_adapter_steps 1000,2000,3000,4000 --save_adapter_dir /mnt/ceph/users/nghosh/lora_ckpt/ab_split/${name}/adapters --checkpoint_dir /mnt/ceph/users/nghosh/lora_ckpt/ab_split/${name}/ckpt --resume_from /mnt/ceph/users/nghosh/lora_ckpt/ab_split/${name}/ckpt --checkpoint_keep_last 2 --checkpoint_every 500
