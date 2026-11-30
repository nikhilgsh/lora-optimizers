#!/bin/bash
# level_cont.sh: finite difference in the level at the candidate's step-250 checkpoint (lin_cand_lr0.12). 40-step
# continuation with the run's own command line plus --lowrank_track_level_one (same resumed data order as the plain
# continuation iter250), then grad-only shares (38 sides, seed 1 = the same 50 batches as bar250_s1 / at251_s1 /
# at290_s1) at w̄ of the new iterates, at its first iterate and at its last. The ACCUM_OK loss of each pass gives
# L(w_1), L(w̄), L(w_40) on those batches.
set -o pipefail
R=/mnt/home/nghosh/lora; O=$R/results/t_vs_gn; F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12; ST=250
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export LORA_CHECKPOINT_IDENTITY="polon_clean/lin_cand_lr0.12" TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_redo_lin_cand_lr0.12
args=$(python - "$F/ckpt$ST/meta.json" <<'PY'
import json, shlex, sys
cmd = shlex.split(json.load(open(sys.argv[1]))["cfg_snapshot"]["command"])[1:]
drop = {"--checkpoint_dir", "--resume_from", "--checkpoint_keep_last", "--checkpoint_every", "--checkpoint_keep_fracs",
        "--halt_after_step"}
out, i = [], 0
while i < len(cmd):
    if cmd[i] in drop:
        i += 2; continue
    out.append(cmd[i]); i += 1
print(" ".join(shlex.quote(x) for x in out))
PY
)
cd $R
D=$F/iter${ST}_l1; L=$O/level_cont_$ST
n=$(ls $D/adapter_step*.safetensors 2>/dev/null | wc -l)
if [ "$n" -ne 40 ]; then
  eval timeout 1500 python -u train_lora.py $args --lowrank_track_level_one --resume_from $F/ckpt$ST --halt_after_step $((ST + 40)) \
      --save_adapter_steps $(seq -s, $((ST + 1)) $((ST + 40))) --save_adapter_dir $D > $L.cont.out 2> $L.cont.err
  n=$(ls $D/adapter_step*.safetensors 2>/dev/null | wc -l)
fi
echo "iterates $n of 40"; [ "$n" -eq 40 ] || exit 3
export TGN_ALL_Q=1 JF_GRAD_ONLY=1
[ -f $F/l1bar${ST}_s1/accum_meta.json ] || timeout 1200 python -u $O/jfun_accum.py --ckpt $F/ckpt$ST --tdir $F/l1bar${ST}_s1 \
    --n_batches 50 --seed 1 --iter_dir $D > $L.bar.log 2>&1
for k in $((ST + 1)) $((ST + 40)); do
  [ -f $F/l1at${k}_s1/accum_meta.json ] || JF_AT=$D/adapter_step$k.safetensors timeout 1200 python -u $O/jfun_accum.py \
      --ckpt $F/ckpt$ST --tdir $F/l1at${k}_s1 --n_batches 50 --seed 1 > $L.at$k.log 2>&1
done
for f in $L.bar.log $L.at$((ST + 1)).log $L.at$((ST + 40)).log; do echo "$f $(grep ACCUM_OK $f | tail -1)"; done
echo LEVEL_CONT_DONE
