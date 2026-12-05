#!/bin/bash
# heywood_ext.sh: κ (heywood_cal.py) and boosted-direction (boost_check.py) checks on the attention factors of all 16
# layers (q, k, v, o; A and B = 128 sides), including the near-Heywood k_proj / o_proj groups, for both rules' lr-0.12
# B16 runs at steps 1000 and 2000. T_ho = true-target second moment at the checkpoint weights on 50 fresh batches
# (two halves), never seen by the tracker.
set -o pipefail
R=/mnt/home/nghosh/lora; O=$R/results/t_vs_gn; F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/heyext
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 HF_HOME=/mnt/home/nghosh/ceph/hf_cache
cd $R
for rule in phi cand; do for ST in 1000 2000; do
  CK=/mnt/ceph/users/nghosh/lora_ckpt/long_pair/lin_${rule}_lr0.12/ckpt_step$ST
  SD=$F/${rule}_$ST
  [ -f $SD/accum_meta.json ] || JF_MODS=q_proj,k_proj,v_proj,o_proj timeout 3000 python -u $O/jfun_accum.py --ckpt $CK \
      --tdir $SD --n_batches 50 --seed 3 > $O/heyext_${rule}_$ST.accum.log 2>&1
  echo "$rule $ST shares $(ls $SD/L*.pt 2>/dev/null | wc -l) of 128"
  timeout 2400 python -u $O/heywood_cal.py $rule $CK $SD $O/heyext_kappa_${rule}_$ST.json > $O/heyext_kappa_${rule}_$ST.log 2>&1
  tail -n 1 $O/heyext_kappa_${rule}_$ST.log
  timeout 2400 python -u $O/boost_check.py $rule $CK $SD $O/heyext_boost_${rule}_$ST.json > $O/heyext_boost_${rule}_$ST.log 2>&1
  tail -n 1 $O/heyext_boost_${rule}_$ST.log
done; done
echo HEYEXT_DONE
