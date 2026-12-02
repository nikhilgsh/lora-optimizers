#!/bin/bash
# run_fx.sh <gpu> <step>: per-side spectra + ladder gains y[R] at the matched polon state (extract_ladder.py). Output fx_s<step>_polon.pt
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3
D=/mnt/home/nghosh/lora/results/matched_states
cd "$W"
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONPATH=$W PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache LORA_SHARP_BSEQ=61.6
g=$1; step=$2
CK=/mnt/ceph/users/nghosh/lora_ckpt/polon_seed1/polon/ckpt_step$step
CUDA_VISIBLE_DEVICES=$g timeout 5000 python -u $D/extract_ladder.py "$CK" $D/fx_s${step}_polon.pt \
  --rules polon,polon4,th1e-08,th1e-06,th0.01,th1,I --lanczos "" --n_noise 48 --n_samples 2 --n_batches 5 \
  > $D/logs/fx_s${step}_polon.log 2>&1
echo "fx $step rc=$? $(date +%H:%M)"
