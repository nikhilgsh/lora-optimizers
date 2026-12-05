#!/bin/bash
# run_fx.sh: per-side spectra + ladder gains y[R] at the matched polon state for the damped_placement sweep arms (extract_arms.py,
# same flags as results/matched_states/run_fx.sh). Output fx_s4500_xf.pt (fine rungs and sweep arms); polon4 included because score_metric builds side_stats["raw"] only when a NEW_RULES rule is present; polon included so the signal differences are within one file.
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
timeout 3000 python -u $D/extract_arms.py "$CK" $D/fx_s4500_xf.pt \
  --rules polon,polon4,th0.0003,th0.001,th0.003,raw3,raw30,wht3,wht30 --lanczos "" --n_noise 48 --n_samples 2 --n_batches 5 \
  > $D/logs/fx_s4500_xf.log 2>&1
echo "fx xf rc=$? $(date +%H:%M)"
