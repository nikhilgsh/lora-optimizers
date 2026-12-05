#!/bin/bash
# real_driver.sh: swap self-test, then the real-state step pairs at long_cand 250/500/750, then the projections.
set -o pipefail
R=/mnt/home/nghosh/lora; O=$R/results/t_vs_gn; F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/fut
C4=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn
bash $O/real_selftest.sh
for t in 250 500 750; do
  bash $O/real_step.sh cand $t &
  bash $O/real_step.sh phi $t &
  wait
done
ls $F/real_*/
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1
cd $R
d() { echo "$1$2:$F/ckpt_step$2.copy:$F/real_$1_$2/adapter_step$(($2 + 1)).safetensors"; }
run() { at=$1; shift; out=$1; shift; a=(); for x in "$@"; do a+=(--dir "$x"); done
  timeout 1500 python -u $O/cf_multi.py --at $F/ckpt_step$at.copy "${a[@]}" --out $F/real_at$at.pt --fish --heldout 160 \
    > $O/real_at$at.log 2>&1; echo "cf_multi at $at exit $?"; }
run 250 x $(d cand 250) $(d phi 250)
run 500 x $(d cand 500) $(d phi 500) $(d cand 250) $(d phi 250) $(d cand 750) $(d phi 750)
run 750 x $(d cand 750) $(d phi 750) $(d cand 500) $(d phi 500)
run 1000 x $(d cand 750) $(d phi 750)
echo REAL_DRIVER_DONE
