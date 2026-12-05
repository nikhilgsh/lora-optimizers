#!/bin/bash
# Step-400 full-Φ / candidate population fixed points (fa_fixed.py ckpt mode) on 10 sides, GPU fp32, on an allocation.
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
cd /mnt/home/nghosh/lora
export FA_DEV=cuda FA_ITERS=3000 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
S=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn; O=results/alt_drift
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv > $O/fa_ckpt400.gpu.txt
timeout 2400 python $O/fa_fixed.py ckpt $S/ckpt_step400 $S/T_share1,$S/T_share2,$S/T_share3,$S/T_share4 \
    $O/fa_ckpt400.json > $O/fa_ckpt400.log 2>&1
python - <<'EOF'
import json
n = len(json.load(open("/mnt/home/nghosh/lora/results/alt_drift/fa_ckpt400.json")))
print(f"FA_CKPT400 {n} of 10 sides")
assert n == 10, n
EOF
