#!/bin/bash
# Cross-fit of the Φ/FA and cand/PPCA fixed points (crossfit.py): step 400 (T shares {1,2} vs {3,4}, both ways, 10 sides)
# and step 120 -> blocks 121..150 (precond_noise dumps, 6 sides), GPU fp32, on an allocation.
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
cd /mnt/home/nghosh/lora
export FA_DEV=cuda FA_ITERS=3000 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
S=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn; O=results/alt_drift
timeout 1500 python $O/crossfit.py dump /mnt/ceph/users/nghosh/precond_noise/main 120 150 $O/crossfit_dump120.json \
    > $O/crossfit_dump120.log 2>&1
timeout 2400 python $O/crossfit.py ckpt $S/ckpt_step400 $S/T_share1,$S/T_share2,$S/T_share3,$S/T_share4 \
    $O/crossfit_ckpt400.json > $O/crossfit_ckpt400.log 2>&1
python - <<'EOF'
import json
a = len(json.load(open("/mnt/home/nghosh/lora/results/alt_drift/crossfit_dump120.json")))
b = len(json.load(open("/mnt/home/nghosh/lora/results/alt_drift/crossfit_ckpt400.json")))
print(f"CROSSFIT dump120 {a} of 6, ckpt400 {b} of 10")
assert a == 6 and b == 10, (a, b)
EOF
