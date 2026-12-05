#!/bin/bash
# The 33 remaining d = 2048 sides of results/reaudit/rerun.py, 4 local workers x 4 threads (CPU only).
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
S=(
"L0_q_proj_A L11_q_proj_A L12_q_proj_B L14_q_proj_B L1_q_proj_B L3_v_proj_B L5_q_proj_B L7_q_proj_B L9_q_proj_B"
"L0_q_proj_B L11_q_proj_B L13_q_proj_A L15_q_proj_A L2_q_proj_A L4_q_proj_A L6_q_proj_A L8_q_proj_A"
"L10_q_proj_A L11_v_proj_B L13_q_proj_B L15_q_proj_B L2_q_proj_B L4_q_proj_B L6_q_proj_B L8_q_proj_B"
"L10_q_proj_B L12_q_proj_A L14_q_proj_A L1_q_proj_A L3_q_proj_B L5_q_proj_A L7_q_proj_A L9_q_proj_A"
)
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=. timeout 2400 \
    python results/reaudit/rerun.py results/reaudit/side ${S[$i]} > results/reaudit/small$i.log 2>&1 &
done
wait
grep -h RERUN_OK results/reaudit/small*.log | wc -l
echo SMALL_DONE
