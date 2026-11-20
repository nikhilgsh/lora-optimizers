#!/bin/bash
# sigma vs curvature PART 5 (toy persistence of factor steps along fixed K-FAC eigvecs), B128 then B16, one GPU.
set -o pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=scripts/toy:.
O=results/sigma_curvature; L=$O/logs_p5; mkdir -p $L
git rev-parse HEAD > $L/commit.txt; git status --short scripts/toy lora_playground >> $L/commit.txt
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader > $L/gpus.txt
python scripts/toy/ce_rng_device_check.py > $L/fingerprint.txt 2>&1
for B in 128 16; do
  python -u scripts/toy/lora_teacher_ce_sigma_curv.py persist $B $O/toy5_B$B.jsonl > $L/toy_B$B.log 2>&1 \
    && echo "toy B$B DONE" >> $L/status.txt || echo "toy B$B FAIL" >> $L/status.txt
done
echo ALL_DONE >> $L/status.txt
