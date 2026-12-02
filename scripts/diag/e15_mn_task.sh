#!/bin/bash
# e15 m/N probe: one assumption-probe pass (lora_playground assumption probe, EMA mode) on one e15 grid run, at the
# step-2000 optimizer state (<group>/task_<i>_p1ckpt/ckpt_step2000) and the 0.99 weight average at step 2000.
# Writes results/assumption_tests/e15/<group>_t<i>_ema.json (m, N, m_over_N, S, omega, ...). Same probe mode as
# results/assumption_tests/r256_lr0.0022_ema.json. Args: group task_index. Env: DRAWS (128).
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # one task per GPU, --cpus-per-task=8; unset, r256 probes ran ~6x slower on shared nodes
g=$1; i=$2; DRAWS=${DRAWS:-128}
C=/mnt/ceph/users/nghosh/lora_ckpt/$g/task_$i; K=${C}_p1ckpt/ckpt_step2000; EMA=${C}_ema_b0.99.safetensors
O=results/assumption_tests/e15; OUT=$O/${g}_t${i}_ema.json; CMDLOG=$O/${g}_t${i}.cmdlog
mkdir -p $O
[ -f "$OUT" ] && { echo "E15_MN_OK $g t$i (exists)"; exit 0; }
[ -d "$K" ] || { echo "MISSING_CKPT $K"; exit 1; }
[ -f "$EMA" ] || { echo "MISSING_EMA $EMA"; exit 1; }
python - logs/$g/run_info/logs/log_$i.out $CMDLOG <<'PY'
import json, shlex, sys
src, dst = sys.argv[1:]
d = next(json.loads(l) for l in open(src) if '"event": "config"' in l)   # first config = phase 1 (training lr)
t = shlex.split(d["command"])
i = t.index("--save_final_adapter")   # takes a path value
t = t[:i] + t[i + 2:]
assert "--max_steps" in t and t[t.index("--max_steps") + 1] == "2000", "first config is not phase 1"
json.dump({"event": "config", "command": shlex.join(t), "source_log": src}, open(dst, "w")); open(dst, "a").write("\n")
PY
nvidia-smi --query-gpu=name --format=csv,noheader
/usr/bin/time -f "e15 mn $g t$i wall %e s" python -u scripts/diag/assumption_probe_run.py $CMDLOG $K $OUT $DRAWS \
  --accum 4 --horizon 2000 --ema $EMA > $O/${g}_t${i}.log 2> $O/${g}_t${i}.err
rc=$?; tail -1 $O/${g}_t${i}.err
[ $rc = 0 ] && [ -f "$OUT" ] && echo "E15_MN_OK $g t$i" || { echo "E15_MN_FAIL $g t$i rc=$rc"; exit 1; }
