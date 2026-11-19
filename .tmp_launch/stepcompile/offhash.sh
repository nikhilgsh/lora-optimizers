source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora/.tmp_launch/stepcompile
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
for rep in 1 2; do
TOYDIR=$PWD/head/scripts/toy PYTHONPATH=$PWD/head timeout 600 python offhash.py cuda 2>/dev/null | tail -1
PYTHONPATH=/mnt/home/nghosh/lora timeout 600 python offhash.py cuda 2>/dev/null | tail -1
done
