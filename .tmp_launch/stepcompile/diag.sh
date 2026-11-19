source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora/.tmp_launch/stepcompile
export PYTHONPATH=/mnt/home/nghosh/lora OMP_NUM_THREADS=4
for b in perturb aot_eager; do python cmp.py polora cuda $b 30 45 none --fullgraph 2>&1 | grep max_rel; done
python cmp.py dimuon cuda perturb 30 45 none 2>&1 | grep max_rel
