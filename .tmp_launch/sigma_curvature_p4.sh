#!/bin/bash
# sigma vs curvature PART 4 (effective preconditioning power): LLM 3 ckpts, one model load (GPU 0; parts 1 re-run in
# the same pass into results/sigma_curvature/p4/), and the CE toy re-run with the power probe (GPU 1, toy4_B*.jsonl).
set -o pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
       MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=results/sigma_curvature; L=$O/logs_p4; mkdir -p $L $O/p4
git rev-parse HEAD > $L/commit.txt; git status --short scripts/diag scripts/toy lora_playground >> $L/commit.txt
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader > $L/gpus.txt
CK=/mnt/ceph/users/nghosh/lora_ckpt
( CUDA_VISIBLE_DEVICES=0 python -u scripts/diag/sigma_curvature.py --p4 --p3_ckpts "" \
    --ckpt dimuon_b16_s1000=$CK/e15_cbs2_dimuon/r256_lr1e-3/ckpt_step1000 \
    --ckpt mfro_dimuon_b128_s375=$CK/_rside_probe/b128_mfro_ckpt_step375 \
    --ckpt nystrom_k2048_b16_s9000=$CK/lowrank_llama32_openmath_r256_9k_k2048_ref200_compact/task_0/ckpt_step9000 \
    --out_dir $O/p4 > $L/llm.log 2> $L/llm.err && echo "llm DONE" >> $L/status.txt || echo "llm FAIL" >> $L/status.txt ) &
( export PYTHONPATH=scripts/toy:.
  CUDA_VISIBLE_DEVICES=1 python scripts/toy/ce_rng_device_check.py > $L/fingerprint.txt 2>&1
  for B in 128 16; do
    CUDA_VISIBLE_DEVICES=1 python -u scripts/toy/lora_teacher_ce_sigma_curv.py run $B $O/toy4_B$B.jsonl > $L/toy_B$B.log 2>&1 \
      && echo "toy B$B DONE" >> $L/status.txt || echo "toy B$B FAIL" >> $L/status.txt
  done ) &
wait
echo ALL_DONE >> $L/status.txt
