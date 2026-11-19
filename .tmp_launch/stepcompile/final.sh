source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
W=/mnt/home/nghosh/lora/.tmp_launch/stepcompile
echo "== offhash"; bash $W/offhash.sh
echo "== llm"; bash $W/llm.sh
echo "== warm grid"
cd /mnt/home/nghosh/lora
export PYTHONPATH=/mnt/home/nghosh/lora:/mnt/home/nghosh/lora/scripts/toy OMP_NUM_THREADS=2
D=/mnt/ceph/users/nghosh/toy_batched_bench
export TORCHINDUCTOR_CACHE_DIR=/tmp/stepcompile_warm_cache_$$
GRID='--opts dimuon,polora,nys --Bs 16,128 --ms 32 --seeds 0,1,2 --base_scale 1 --delta_scale 0.3 --procs 6 --step_compile --step_compile_mode reduce-overhead'
LRS="dimuon=0.003,0.01,0.03,0.1,0.3;polora=0.03,0.1,0.3,1,3;nys=0.03,0.1,0.3,1,3"
timeout 900 python scripts/toy/lora_teacher_ce_batched.py --out /tmp/stepcompile_populate_$$.jsonl $GRID --lrs "$LRS" --N 1280 > $W/grid_populate.log 2>&1
rm -f $D/stepcompile_warm_m32_runs.jsonl
s=$(date +%s)
timeout 1200 python scripts/toy/lora_teacher_ce_batched.py --out $D/stepcompile_warm_m32_runs.jsonl $GRID --lrs "$LRS" --N 64000 > $W/grid_warm.log 2>&1
echo "{\"arm\": \"step_compile_warm_cache\", \"rc\": $?, \"wall_sec\": $(( $(date +%s) - s )), \"runner_summary\": $(grep '"cells_per_sec"' $W/grid_warm.log | tail -1)}" >> /mnt/home/nghosh/lora/results/step_compile/grid_wall.jsonl
rm -rf $TORCHINDUCTOR_CACHE_DIR /tmp/stepcompile_populate_$$.jsonl
echo FINAL_DONE
