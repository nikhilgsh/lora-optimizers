#!/bin/bash
# Third paired seed (1003, 20 steps, k = 64) for polon, polon_d8 and identity on freed mspec2 GPUs 1, 2, 4.
O=/mnt/home/nghosh/lora/results/m_spectrum
cd $O
MS_SEED=1003 MS_ITERS=20 timeout 4000 bash run_unit.sh k64_polon_s1003 1 64 polon 1 > drv_k64_polon_s1003.txt 2>&1 &
MS_SEED=1003 MS_ITERS=20 timeout 4000 bash run_unit.sh k64_polon_d8_s1003 2 64 polon_d8 1 > drv_k64_polon_d8_s1003.txt 2>&1 &
MS_SEED=1003 MS_ITERS=20 timeout 4000 bash run_unit.sh k64_I_s1003 4 64 I 1 > drv_k64_I_s1003.txt 2>&1 &
wait
echo "s1003 done $(date +%H:%M)"
