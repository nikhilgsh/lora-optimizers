#!/bin/bash
# CE toy SNR(t) + schedule-ranking knob scan (scripts/toy/lora_teacher_ce_snr_schedule.py), 6 Blackwell GPUs, one
# process per GPU. Sanity (bit-for-bit G repro, B_noise repro) runs first on GPU 0; nothing else starts unless it passes.
set -o pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONPATH=scripts/toy:. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
O=results/lora_teacher_ce/snr_schedule; L=$O/logs; mkdir -p $L
S=scripts/toy/lora_teacher_ce_snr_schedule.py
git rev-parse HEAD > $L/commit.txt; git status --short scripts/toy lora_playground >> $L/commit.txt
CUDA_VISIBLE_DEVICES=0 python scripts/toy/ce_rng_device_check.py > $L/fingerprint.txt 2>&1
CUDA_VISIBLE_DEVICES=0 python $S sanity $O/sanity.json > $L/sanity.log 2>&1 || { echo "SANITY FAIL" >> $L/status.txt; exit 1; }
echo "SANITY PASS" >> $L/status.txt
job() {  # job <gpu> <tag> <args...>
  local g=$1 tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$g python $S "$@" > $L/$tag.log 2>&1 && echo "$tag DONE" >> $L/status.txt || echo "$tag FAIL" >> $L/status.txt
}
( job 0 snr128 snr 128 $O/snr_B128.jsonl; job 0 N72 scan N72 $O/scan_N72.jsonl; job 0 a1 scan a1 $O/scan_a1.jsonl ) &
( job 1 snr16 snr 16 $O/snr_B16.jsonl; export SNR_OPT=dimuon_mfro SNR_CENTRE=0.55; job 1 Gdm scan G $O/scan_G_dimuon.jsonl ) &
( job 2 G scan G $O/scan_G.jsonl; job 2 k32 scan k32 $O/scan_k32.jsonl ) &
( job 3 k64 scan k64 $O/scan_k64.jsonl; job 3 b005 scan b005 $O/scan_b005.jsonl ) &
( job 4 bm01 scan bm01 $O/scan_bm01.jsonl; job 4 a2 scan a2 $O/scan_a2.jsonl ) &
( job 5 m32 scan m32 $O/scan_m32.jsonl; job 5 N288 scan N288 $O/scan_N288.jsonl ) &
wait
echo ALL_DONE >> $L/status.txt
