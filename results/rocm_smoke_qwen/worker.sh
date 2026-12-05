#!/bin/bash
# ROCm/MI300X smoke of the e4 protagonist task line (Qwen2.5-0.5B, compile, bf16), MAX_STEPS=60.
# Runs: A r16 lr6e-3 compile (has a finite CUDA reference: e4_reduce_qwen05_pretrained log_02),
#       B r256 lr6e-3 compile (exact r256 task line; CUDA reference is NaN from step 10),
#       C r16 lr6e-3 COMPILE=0 (eager s/step).
# No CHECKPOINT_DIR -> no checkpoint/resume (must not touch the production ckpt dirs).
REPO=/mnt/home/nghosh/lora; cd "$REPO"
OUT=$REPO/results/rocm_smoke_qwen
trap '[ -n "${SLURM_JOB_ID:-}" ] && printf "job: %s\n# rocm qwen smoke worker exited\n" "$SLURM_JOB_ID" > "$REPO/slurm_cancel_pending/rocmqwen-${SLURM_JOB_ID}.txt"' EXIT
source ~/miniforge3/etc/profile.d/conda.sh && conda activate /mnt/ceph/users/nghosh/envs/ffcv-pl-rocm
set -o pipefail
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false
export HF_HOME=${HF_HOME:-/mnt/home/nghosh/ceph/hf_cache}
{ hostname; python -c "import torch;print('hip',torch.version.hip,'torch',torch.__version__,'avail',torch.cuda.is_available(),'n',torch.cuda.device_count(),'name',torch.cuda.get_device_name(0),'arch',torch.cuda.get_device_properties(0).gcnArchName);x=torch.randn(1024,1024,device='cuda',dtype=torch.bfloat16);print('matmul_ok',float((x@x).float().norm()))"; python -c "import triton;print('triton',triton.__version__)"; } > $OUT/device.txt 2>&1
W=scripts/sweep/sweep_protagonist_generic.sh
run() { # name, compile, r, eval_every, timeout_s
  local name=$1 comp=$2 r=$3 ev=$4 to=$5
  echo "START $name $(date +%s)" >> $OUT/timeline.txt
  COMPILE=$comp MAX_STEPS=60 EVAL_EVERY=$ev MERGED_STEP_EVERY=50 LOG_DIAGNOSTICS=0 \
    timeout $to bash $W 6e-3 kl-diag-polar-lora 0 1e-4 0.9 Qwen/Qwen2.5-0.5B data/openmath_instruct_2_2m_packed_seq2048_qwen25 $r gram_ns 1e-12 0 0 none constant 8 1 4 1 \
    2> $OUT/$name.err | tee $OUT/$name.out | gawk '{print systime(), substr($0,1,200); fflush()}' > $OUT/$name.ts
  echo "END $name rc=$? $(date +%s)" >> $OUT/timeline.txt
}
run A_r16_compile 1 16 30 1150
run C_r16_eager 0 16 60 950
run B_r256_compile 1 256 60 1100
echo done >> $OUT/timeline.txt
