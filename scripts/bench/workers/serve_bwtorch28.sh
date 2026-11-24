#!/bin/bash
# Warm optimizer-timing worker (bw-torch28): one process, Inductor cache on ceph (survives allocations). Started by the
# allocation's WORKER line; exits and cancels its allocation after 60 min idle. Requests: scripts/bench/optq.sh.
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate bw-torch28
export PYTHONPATH=/mnt/home/nghosh/lora PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export TORCHINDUCTOR_CACHE_DIR=/mnt/ceph/users/nghosh/inductor_cache/bw-torch28 TORCHINDUCTOR_FX_GRAPH_CACHE=1 TORCHINDUCTOR_AUTOGRAD_CACHE=1
exec timeout 7000 mu-worker serve --dir /mnt/home/nghosh/lora/.optworker_bwtorch28 --target scripts.bench.optim_step_fast:handle \
  --chdir /mnt/home/nghosh/lora --idle-exit 3600 --cancel-parent-job-on-exit
