#!/bin/bash
# lag_driver.sh <rule>: continuation, losses, w̄ accumulation (true + sampled targets, 2 x 50 batches), analysis.
set -o pipefail
rule=$1
R=/mnt/home/nghosh/lora; O=$R/results/t_vs_gn; F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/lag
bash $O/lag_cont.sh $rule
n=$(ls $F/${rule}_iter/adapter_step*.safetensors 2>/dev/null | wc -l); echo "$rule iterates: $n of 40"
[ "$n" -eq 40 ] || exit 3
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TGN_ALL_Q=1 JF_FISH=1
cd $R
timeout 900 python -u $O/lag_loss.py $F/${rule}_iter $O/lag_loss_$rule.json > $O/lag_loss_$rule.log 2>&1
grep LAG_LOSS_OK $O/lag_loss_$rule.log
for s in 1 2; do
  timeout 900 python -u $O/jfun_accum.py --ckpt $F/${rule}_ckpt1000 --tdir $F/${rule}_bar_s$s --n_batches 50 --seed $s \
    --iter_dir $F/${rule}_iter > $O/lag_accum_${rule}_$s.log 2>&1
done
timeout 900 python -u $O/lag_an.py $rule $F/${rule}_ckpt1000 $F/${rule}_bar_s1,$F/${rule}_bar_s2 $O/lag_an_$rule.json \
  > $O/lag_an_$rule.log 2>&1
grep LAG_AN_OK $O/lag_an_$rule.log
echo LAG_DRIVER_DONE $rule
