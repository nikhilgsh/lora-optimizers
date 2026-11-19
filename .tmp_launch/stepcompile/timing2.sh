source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora/.tmp_launch/stepcompile
export PYTHONPATH=/mnt/home/nghosh/lora OMP_NUM_THREADS=4
OUT=/mnt/home/nghosh/lora/results/step_compile/step_timing_v2.jsonl
for C in 1 45; do for o in polora nys dimuon; do for m in eager default reduce-overhead; do
  export TORCHINDUCTOR_CACHE_DIR=/tmp/stepcompile_cache_${o}_${C}_${m}_$$
  timeout 900 python time_step.py $o $C $m $OUT > time2_${o}_${C}_${m}.log 2>&1 || echo "FAILED $o $C $m"
  grep -i "skipping cudagraph" time2_${o}_${C}_${m}.log | head -2
  rm -rf $TORCHINDUCTOR_CACHE_DIR
done; done; done
echo DONE
