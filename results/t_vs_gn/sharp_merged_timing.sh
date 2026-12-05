source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 HF_HOME=/mnt/home/nghosh/ceph/hf_cache OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/home/nghosh/lora
python -u results/t_vs_gn/sharp_merged.py --units phi:raw2000 --sets A --time_only --tf32 --probe_group 2 > results/t_vs_gn/sharp_merged_time_tf32.log 2>&1
python -u results/t_vs_gn/sharp_merged.py --units phi:raw2000 --sets A --time_only --autocast bf16 --probe_group 2 > results/t_vs_gn/sharp_merged_time_bf16.log 2>&1
