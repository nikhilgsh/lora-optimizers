#!/bin/bash
# lag250_finish.sh: the step-250 accumulations that ran out of GPU memory when the two rules ran concurrently, now
# serial (cand s1, phi s1, phi s2; cand s2 is complete), then lag_an.py and stale_span.py for both rules.
set -o pipefail
R=/mnt/home/nghosh/lora; O=$R/results/t_vs_gn; F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/lag; ST=250
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TGN_ALL_Q=1 JF_FISH=1
cd $R
for rs in cand:1 phi:1 phi:2; do
  rule=${rs%:*}; s=${rs#*:}
  timeout 900 python -u $O/jfun_accum.py --ckpt $F/${rule}_ckpt$ST --tdir $F/${rule}_bar${ST}_s$s --n_batches 50 --seed $s \
    --iter_dir $F/${rule}_iter$ST > $O/lag_accum_${rule}_${ST}_$s.log 2>&1
  grep ACCUM_OK $O/lag_accum_${rule}_${ST}_$s.log || { echo "ACCUM_FAIL $rule $s"; exit 3; }
done
for rule in cand phi; do
  for s in 1 2; do n=$(ls $F/${rule}_bar${ST}_s$s/L*.pt | wc -l); [ "$n" -eq 38 ] || { echo "SHARES_FAIL $rule $s $n"; exit 4; }; done
  SH=$F/${rule}_bar${ST}_s1,$F/${rule}_bar${ST}_s2
  timeout 900 python -u $O/lag_an.py $rule $F/${rule}_ckpt$ST $SH $O/lag_an_${rule}_$ST.json > $O/lag_an_${rule}_$ST.log 2>&1
  grep LAG_AN_OK $O/lag_an_${rule}_$ST.log
  timeout 2400 python -u $O/stale_span.py $rule $F/${rule}_ckpt$ST $SH $O/stale_span_${rule}_$ST.json > $O/stale_span_${rule}_$ST.log 2>&1 &
done
wait
grep -h STALE_SPAN_OK $O/stale_span_*_$ST.log
echo LAG250_FINISH_DONE
