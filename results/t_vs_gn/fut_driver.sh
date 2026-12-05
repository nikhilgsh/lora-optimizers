#!/bin/bash
# fut_driver.sh: on the allocation, as each long_cand checkpoint lands (250, 500, 750, 1000): accumulate its 100 batches,
# then rerun fut.py with t0 = 250 and every t1 accumulated so far (results/t_vs_gn/fut_t1max<t>.json).
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1
R=/mnt/home/nghosh/lora; CK=/mnt/ceph/users/nghosh/lora_ckpt/long_pair/long_cand; F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/fut
O=$R/results/t_vs_gn
cd $R
t1args=()
for t in 250 500 750 1000; do
  until [ -f $CK/ckpt_step$t/_COMPLETE.json ]; do sleep 30; done
  echo "ckpt $t ready $(date +%T)"
  cp -r $CK/ckpt_step$t $F/ckpt_step$t.copy 2>/dev/null || true     # pin a copy against pruning
  bash $O/fut_accum.sh $F/ckpt_step$t.copy step$t > $O/fut_accum_$t.log 2>&1
  if [ $t -gt 250 ]; then
    t1args+=("$t:$F/ckpt_step$t.copy:$F/step${t}_s1,$F/step${t}_s2")
    timeout 1200 python -u $O/fut.py $F/ckpt_step250.copy $F/step250_s1,$F/step250_s2 $O/fut_t1max$t.json "${t1args[@]}" \
      > $O/fut_t1max$t.log 2>&1
    echo "analysis through t1=$t done $(date +%T)"
  fi
done
echo FUT_DRIVER_DONE
