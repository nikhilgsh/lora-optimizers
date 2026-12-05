#!/bin/bash
# run_analyze.sh <tdir> <out json> [ckpt dir]
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1
cd /mnt/home/nghosh/lora
python -u results/t_vs_gn/analyze.py --tdir "$1" --out "$2" ${3:+--ckpt "$3"}
