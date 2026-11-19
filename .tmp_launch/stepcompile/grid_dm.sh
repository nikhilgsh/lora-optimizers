source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
export PYTHONPATH=/mnt/home/nghosh/lora:/mnt/home/nghosh/lora/scripts/toy OMP_NUM_THREADS=2
D=/mnt/ceph/users/nghosh/toy_batched_bench
export LORA_DIMUON_EMULATE_CASTS=1 TORCHINDUCTOR_CACHE_DIR=/tmp/stepcompile_dm_cache_$$
rm -f $D/stepcompile_dimuon_emulate_m32_runs.jsonl
timeout 1200 python scripts/toy/lora_teacher_ce_batched.py --out $D/stepcompile_dimuon_emulate_m32_runs.jsonl \
    --opts dimuon --Bs 16,128 --ms 32 --seeds 0,1,2 --lrs "dimuon=0.003,0.01,0.03,0.1,0.3" \
    --N 64000 --base_scale 1 --delta_scale 0.3 --procs 2 --step_compile --step_compile_mode reduce-overhead > /mnt/home/nghosh/lora/.tmp_launch/stepcompile/grid_dm.log 2>&1
echo DM_DONE $?
rm -rf $TORCHINDUCTOR_CACHE_DIR
