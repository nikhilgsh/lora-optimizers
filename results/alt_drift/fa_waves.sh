#!/bin/bash
# Two waves of fa_fixed.py on the workstation GPU (fp32), each process under timeout 900:
# wave 1: precond_noise dumps at step 120, without and with the tracker's prior; wave 2: step-400 checkpoint, two halves.
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
cd /mnt/home/nghosh/lora
export FA_DEV=cuda FA_ITERS=3000 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
D=/mnt/ceph/users/nghosh/precond_noise/main; S=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn; O=results/alt_drift
timeout 900 python $O/fa_fixed.py dump $D 120 $O/fa_dump120.json > $O/fa_dump120.log 2>&1 &
FA_PRIOR=1 timeout 900 python $O/fa_fixed.py dump $D 120 $O/fa_dump120_prior.json > $O/fa_dump120_prior.log 2>&1 &
wait
SH=$S/T_share1,$S/T_share2,$S/T_share3,$S/T_share4
timeout 900 python $O/fa_fixed.py ckpt $S/ckpt_step400 $SH $O/fa_ckpt400_a.json L3_down_proj_A L3_up_proj_B L3_q_proj_A L3_q_proj_B L3_v_proj_B > $O/fa_ckpt400_a.log 2>&1 &
timeout 900 python $O/fa_fixed.py ckpt $S/ckpt_step400 $SH $O/fa_ckpt400_b.json L11_down_proj_A L11_up_proj_B L11_q_proj_A L11_q_proj_B L11_v_proj_B > $O/fa_ckpt400_b.log 2>&1 &
wait
echo FA_WAVES_DONE
