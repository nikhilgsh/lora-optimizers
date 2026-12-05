#!/bin/bash
# real_redo.sh: rerun the projection + held-out passes at 250 and 500 (the first driver passes hit the unpacked eval split)
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1
R=/mnt/home/nghosh/lora; O=$R/results/t_vs_gn; F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/fut
cd $R
d() { echo "$1$2:$F/ckpt_step$2.copy:$F/real_$1_$2/adapter_step$(($2 + 1)).safetensors"; }
run() { at=$1; shift; a=(); for x in "$@"; do a+=(--dir "$x"); done
  timeout 1500 python -u $O/cf_multi.py --at $F/ckpt_step$at.copy "${a[@]}" --out $F/real_at$at.pt --fish --heldout 160 \
    > $O/real_at$at.log 2>&1; echo "cf_multi at $at exit $?"; }
run 250 $(d cand 250) $(d phi 250)
run 500 $(d cand 500) $(d phi 500) $(d cand 250) $(d phi 250) $(d cand 750) $(d phi 750)
echo REAL_REDO_DONE
