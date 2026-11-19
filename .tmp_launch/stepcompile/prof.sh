source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora/.tmp_launch/stepcompile
export PYTHONPATH=/mnt/home/nghosh/lora OMP_NUM_THREADS=4
timeout 600 python prof.py polora 45 default 2>&1 | grep -v "Warning\|check(\|warn" 
