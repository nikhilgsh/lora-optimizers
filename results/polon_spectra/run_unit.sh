#!/bin/bash
# One polon spectra unit on one GPU of the allocation: bash run_unit.sh <gpu> <step>
# Output results/polon_spectra/fx_s<step>_polon.pt, log fx_s<step>_polon.log.
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3
D=/mnt/home/nghosh/lora/results/polon_spectra
cd "$W"
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONPATH=$W PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export LORA_SHARP_BSEQ=61.6
g=$1; step=$2
CK=/mnt/ceph/users/nghosh/lora_ckpt/ema_polon_lin0_k256_llama32_openmath_r256_b16/task_2/ckpt_step$step
CUDA_VISIBLE_DEVICES=$g nohup timeout 7000 python -u $D/extract_polon.py "$CK" $D/fx_s${step}_polon.pt \
  --rules polon,polon_d8,I,polon4,R1p --lanczos "" --n_noise 48 --n_samples 2 --n_batches 5 \
  --nl "polon:P;polon_d8:P;I:P" --nl_samples 10 > $D/fx_s${step}_polon.log 2>&1 &
echo "launched step $step on GPU $g pid $!"
