#!/bin/bash
# Premise check before the kl-diag PoLoRA identity-r-side B128 sweep. Two arms, same node, one GPU each, through the
# production wrapper with the reference config of bsz_kldiag_lin0_llama32_openmath_r256_b128 task 1 (lr 0.1, linear
# over 1125 steps, B128 = bs4 x ga32, standard magnitude rule):
#   prod: precond=product   (must reproduce the reference's 10-step window losses at 10/20)
#   os  : precond=one-sided (step-1 loss must equal prod's: same init, same batch, loss taken before any update)
# Smoke-only changes: a python shim appends --train_loss_every 1; no CHECKPOINT_DIR; arms killed after step 25.
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
D=.tmp_launch/rside_kldiag; O=$D/sanity_out; rm -rf $O; mkdir -p $O/shim
REALPY=$(which python)
printf '#!/bin/bash\nexec %s "$@" --train_loss_every 1\n' "$REALPY" > $O/shim/python; chmod +x $O/shim/python
nvidia-smi --query-gpu=index,name,memory.used --format=csv > $O/gpu.txt
W=scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh
COMMON="1e-1 kl-diag-polar-lora 0 1e-4 0.9 meta-llama/Llama-3.2-1B data/openmath_instruct_2_2m_packed_seq2048_llama32 256 gram_ns 1e-12 0 256 64 200 0 1 off compact linear 1125 0 0 32 125 0.99 10 0 0"
for arm in prod os; do
  case $arm in prod) gpu=0; P=product;; os) gpu=1; P=one-sided;; esac
  PATH=$PWD/$O/shim:$PATH CUDA_VISIBLE_DEVICES=$gpu setsid bash $W $COMMON $P > $O/$arm.out 2> $O/$arm.err &
  echo $! > $O/$arm.pid
done
python - $O <<'EOF'
import json, os, signal, sys, time
O = sys.argv[1]; arms = ("prod", "os"); seen = {a: {} for a in arms}; t0 = time.time()
while time.time() - t0 < 2400:
    for a in arms:
        for l in open(f"{O}/{a}.out", errors="ignore"):
            if l.startswith('{"event": "train_step"'):
                seen[a].setdefault(json.loads(l)["step"], time.time())
    if all(25 in v for v in seen.values()):
        break
    if not [a for a in arms if os.path.exists(f"/proc/{open(f'{O}/{a}.pid').read().strip()}")]:
        break
    time.sleep(2)
for a in arms:
    try: os.killpg(int(open(f"{O}/{a}.pid").read()), signal.SIGTERM)
    except ProcessLookupError: pass
json.dump({a: {str(k): v for k, v in d.items()} for a, d in seen.items()}, open(f"{O}/walltimes.json", "w"))
EOF
sleep 5
python $D/sanity_verdict.py $O > $O/verdict.txt 2>&1
echo SANITY_DONE >> $O/verdict.txt
