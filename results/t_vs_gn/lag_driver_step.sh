#!/bin/bash
# lag_driver_step.sh <rule> <step>: lag_driver.sh at another checkpoint step of results/long_pair: pin the checkpoint,
# 40-step continuation, losses, w̄ accumulation (2 x 50 batches), lag_an.py and stale_span.py.
set -o pipefail
rule=$1; ST=$2
R=/mnt/home/nghosh/lora; O=$R/results/t_vs_gn; F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/lag
[ -d $F/${rule}_ckpt$ST ] || cp -r /mnt/ceph/users/nghosh/lora_ckpt/long_pair/long_$rule/ckpt_step$ST $F/${rule}_ckpt$ST
bash $O/lag_cont.sh $rule $ST
n=$(ls $F/${rule}_iter$ST/adapter_step*.safetensors 2>/dev/null | wc -l); echo "$rule iterates: $n of 40"
[ "$n" -eq 40 ] || exit 3
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TGN_ALL_Q=1 JF_FISH=1
cd $R
timeout 900 python -u $O/lag_loss.py $F/${rule}_iter$ST $O/lag_loss_${rule}_$ST.json > $O/lag_loss_${rule}_$ST.log 2>&1
grep LAG_LOSS_OK $O/lag_loss_${rule}_$ST.log
for s in 1 2; do
  timeout 900 python -u $O/jfun_accum.py --ckpt $F/${rule}_ckpt$ST --tdir $F/${rule}_bar${ST}_s$s --n_batches 50 --seed $s \
    --iter_dir $F/${rule}_iter$ST > $O/lag_accum_${rule}_${ST}_$s.log 2>&1
done
SH=$F/${rule}_bar${ST}_s1,$F/${rule}_bar${ST}_s2
timeout 900 python -u $O/lag_an.py $rule $F/${rule}_ckpt$ST $SH $O/lag_an_${rule}_$ST.json > $O/lag_an_${rule}_$ST.log 2>&1
grep LAG_AN_OK $O/lag_an_${rule}_$ST.log
timeout 2400 python -u $O/stale_span.py $rule $F/${rule}_ckpt$ST $SH $O/stale_span_${rule}_$ST.json > $O/stale_span_${rule}_$ST.log 2>&1
grep STALE_SPAN_OK $O/stale_span_${rule}_$ST.log
echo LAG_DRIVER_DONE $rule $ST
