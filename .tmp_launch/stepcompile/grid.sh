source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
export PYTHONPATH=/mnt/home/nghosh/lora:/mnt/home/nghosh/lora/scripts/toy OMP_NUM_THREADS=2
D=/mnt/ceph/users/nghosh/toy_batched_bench
for arm in no-step_compile step_compile; do
  rm -f $D/stepcompile_${arm}_m32_runs.jsonl
  export TORCHINDUCTOR_CACHE_DIR=/tmp/stepcompile_grid_cache_$$_${arm}
  extra=""; [ $arm = step_compile ] && extra="--step_compile_mode reduce-overhead"
  s=$(date +%s)
  timeout 2400 python scripts/toy/lora_teacher_ce_batched.py --out $D/stepcompile_${arm}_m32_runs.jsonl \
    --opts dimuon,polora,nys --Bs 16,128 --ms 32 --seeds 0,1,2 \
    --lrs "dimuon=0.003,0.01,0.03,0.1,0.3;polora=0.03,0.1,0.3,1,3;nys=0.03,0.1,0.3,1,3" \
    --N 64000 --base_scale 1 --delta_scale 0.3 --procs 6 --$arm $extra > /mnt/home/nghosh/lora/.tmp_launch/stepcompile/grid_${arm}.log 2>&1
  echo "{\"arm\": \"$arm\", \"rc\": $?, \"wall_sec\": $(( $(date +%s) - s )), \"runner_summary\": $(grep '"cells_per_sec"' /mnt/home/nghosh/lora/.tmp_launch/stepcompile/grid_${arm}.log | tail -1)}" >> /mnt/home/nghosh/lora/results/step_compile/grid_wall.jsonl
  rm -rf $TORCHINDUCTOR_CACHE_DIR
done
echo GRID_DONE
