source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONPATH=/mnt/home/nghosh/lora
for arm in eager step_compile; do
  export TORCHINDUCTOR_CACHE_DIR=/tmp/stepcompile_llm_cache_$$_${arm}
  timeout 900 python /mnt/home/nghosh/lora/.tmp_launch/stepcompile/llm_time.py $arm /mnt/home/nghosh/lora/results/step_compile/llm_timing.jsonl
  rm -rf $TORCHINDUCTOR_CACHE_DIR
done
