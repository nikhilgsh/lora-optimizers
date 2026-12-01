#!/bin/bash
# Fourth paired seed (1004, 20 steps, k = 64): polon_d8 on mspec2 GPU 5 (polon on mspec GPU 0, identity on mspec GPU 2).
O=/mnt/home/nghosh/lora/results/m_spectrum
cd $O
MS_SEED=1004 MS_ITERS=20 timeout 4000 bash run_unit.sh k64_polon_d8_s1004 5 64 polon_d8 1 > drv_k64_polon_d8_s1004.txt 2>&1
