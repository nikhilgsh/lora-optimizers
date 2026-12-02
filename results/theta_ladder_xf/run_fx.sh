#!/bin/bash
# run_fx.sh: per-side spectra + ladder gains y[R] at the matched polon state for the fine rungs (results/matched_states/extract_ladder.py,
# same flags as results/matched_states/run_fx.sh). Output fx_s4500_fine.pt; polon included so the signal differences are within one file.
# SPLIT: n/a, same pipeline and sample split as extract_polon.py (noise batches for side moments; selects no directions here)
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3
D=/mnt/home/nghosh/lora/results/theta_ladder_xf
cd "$W"
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONPATH=$W PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache LORA_SHARP_BSEQ=61.6
CK=/mnt/ceph/users/nghosh/lora_ckpt/polon_seed1/polon/ckpt_step4500
mkdir -p $D/logs
timeout 3000 python -u /mnt/home/nghosh/lora/results/matched_states/extract_ladder.py "$CK" $D/fx_s4500_fine.pt \
  --rules polon,th0.0001,th0.0003,th0.001,th0.003,th0.01 --lanczos "" --n_noise 48 --n_samples 2 --n_batches 5 \
  > $D/logs/fx_s4500_fine.log 2>&1
echo "fx fine rc=$? $(date +%H:%M)"
