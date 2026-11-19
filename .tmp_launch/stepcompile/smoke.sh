source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora/.tmp_launch/stepcompile
export PYTHONPATH=/mnt/home/nghosh/lora OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv
for o in polora dimuon nys; do python cmp.py $o cuda inductor 30 45 none --fullgraph 2>&1 | grep -v "^W1118\|Profiler" | tail -6; done
