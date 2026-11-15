#!/bin/bash
# Gauge-drift staleness of optimizer state, real run (lora_playground.gauge_transport.TrainGaugeRecorder):
# DiMuon (dimuon-lora) on Llama-3.2-1B / OpenMathInstruct-2 at r256 with the paper config of
# logs/lin0_dimuon_llama32_openmath_r256 (lr 3e-3) but constant lr, 1000 steps, no checkpoints; every step records each
# pair's gauge component and drift; at the end scores raw vs transported trackers on 64 fresh training gradients.
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_${USER}_$$"
OUT=/mnt/home/nghosh/lora/results/gauge_state
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv > "$OUT/real_dimuon_r256.gpu"
python -u train_lora.py \
    --model_name meta-llama/Llama-3.2-1B \
    --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 \
    --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa \
    --device cuda --bf16 --compile --batch_size 4 --grad_accum_steps 4 \
    --max_steps 1000 --eval_every 250 --lr 3e-3 --optimizer dimuon-lora --seed 0 \
    --lora_r 256 --lora_alpha 256 --lr_scheduler_type constant \
    --log_basic_diagnostics --optim_diagnostics_every 100 \
    --gauge_log_out "$OUT/real_dimuon_r256.npz" --gauge_score_K 64 \
    > "$OUT/real_dimuon_r256.out" 2> "$OUT/real_dimuon_r256.err"
test -f "$OUT/real_dimuon_r256.npz" && echo GAUGE_REAL_DONE
