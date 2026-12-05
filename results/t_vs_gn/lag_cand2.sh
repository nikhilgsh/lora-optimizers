#!/bin/bash
# lag_cand2.sh: after the Φ rerun finishes (its analysis log newer than its share-2 accumulation), rerun cand's share 2
# (lost to an out-of-memory error when both rules accumulated at once) and cand's analysis.
O=/mnt/home/nghosh/lora/results/t_vs_gn; F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/lag
until grep -q ACCUM_OK $O/lag_accum_phi_2.log 2>/dev/null && [ $O/lag_an_phi.log -nt $O/lag_accum_phi_2.log ] \
      && grep -q "LAG_AN_OK\|Error" $O/lag_an_phi.log; do sleep 20; done
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TGN_ALL_Q=1 JF_FISH=1
cd /mnt/home/nghosh/lora
timeout 900 python -u $O/jfun_accum.py --ckpt $F/cand_ckpt1000 --tdir $F/cand_bar_s2 --n_batches 50 --seed 2 \
  --iter_dir $F/cand_iter > $O/lag_accum_cand_2.log 2>&1
timeout 900 python -u $O/lag_an.py cand $F/cand_ckpt1000 $F/cand_bar_s1,$F/cand_bar_s2 $O/lag_an_cand.json > $O/lag_an_cand.log 2>&1
tail -1 $O/lag_an_phi.log; tail -1 $O/lag_an_cand.log
