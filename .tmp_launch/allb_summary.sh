#!/bin/bash
# regenerate results/dimuon_cond/kfac/all_b.{txt,json} (multi-B paired-bootstrap table) from every gram shard; $1 = output stem
set -e   # no pipefail: ls of a not-yet-written shard glob must not abort
cd /mnt/home/nghosh/lora
K=results/dimuon_cond/kfac
OUT=${1:-all_b}
B16=$(ls $K/snrg_L1.json $K/snrg_x2.json $K/snrg_x1.json $K/snrg_g1.json $K/snrg_s1.json $K/st16_*.json $K/L16_*.json $K/dpw_*.json $K/cx16_*.json $K/mt16_*.json $K/kr16.json 2>/dev/null | tr '\n' ','); B16=${B16%,}
B64=$(ls $K/st64_r1.json $K/st64_r2.json $K/cx64_*.json 2>/dev/null | tr '\n' ','); B64=${B64%,}
B128=$(ls $K/st128_*.json $K/cx128_*.json $K/mt128_*.json $K/kr128.json 2>/dev/null | tr '\n' ','); B128=${B128%,}
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8
timeout 1500 python scripts/diag/dimuon_cond_onestep_summary.py --multib --out=$K/$OUT.json 16=$B16 64=$B64 128=$B128 > $K/$OUT.txt 2>&1
echo done $OUT
