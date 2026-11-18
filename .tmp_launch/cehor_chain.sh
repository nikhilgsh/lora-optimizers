#!/bin/bash
# after pass1 finishes on <jobid>/<N>, run nys_fr (B128, refresh = refresh_frac x B128 T) and, for N=128000's alloc, the N=64000 Blackwell anchor
job=$1; N=$2; L=/mnt/home/nghosh/lora/results/lora_teacher_ce/horizon_logs
until grep -q -E "ALLDONE|error" $L/run_N${N}_pass1.out; do sleep 30; done
cd /mnt/home/nghosh/lora
G=(nys:128:0.3,0.55,1,1.8,3)
if [ "$N" = 128000 ]; then
  srun --jobid=$job --overlap -n 1 -c 16 bash -c "TAG=fr TREF_DIV=128 bash .tmp_launch/cehor_run2.sh 128000 16 ${G[*]} & TAG=fr TREF_DIV=128 bash .tmp_launch/cehor_run2.sh 64000 4 ${G[*]} & bash .tmp_launch/cehor_run2.sh 64000 6 nys:16:0.18,0.3,0.55 polora:16:0.18,0.3,0.55 nys:128:0.55,1,1.8 polora:128:0.3,0.55,1,1.8,3 dimuon:16:0.018,0.03,0.055 dimuon:128:0.03,0.055,0.1; wait" > $L/run_N${N}_pass2.out 2>&1
else
  srun --jobid=$job --overlap -n 1 -c 16 bash -c "TAG=fr TREF_DIV=128 bash .tmp_launch/cehor_run2.sh $N 15 ${G[*]}" > $L/run_N${N}_pass2.out 2>&1
fi
echo CHAIN_DONE >> $L/run_N${N}_pass2.out
