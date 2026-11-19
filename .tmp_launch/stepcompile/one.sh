source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora/.tmp_launch/stepcompile
export PYTHONPATH=/mnt/home/nghosh/lora OMP_NUM_THREADS=4
timeout 600 python time_step.py $1 $2 $3 /mnt/home/nghosh/lora/.tmp_launch/stepcompile/scratch_timing.jsonl 2>&1 | grep -v "check(\|FutureWarning\|warnings.warn\|TensorFloat32" | tail -${4:-4}
