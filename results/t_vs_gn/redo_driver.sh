#!/bin/bash
# redo_driver.sh <tag> <step>: the mechanism reads on one run of results/long_pair/<tag> (e.g. lin_phi_lr0.12) at one
# kept checkpoint step: pin the checkpoint, 40-step continuation with the run's own command line, losses at the
# iterates and w̄ (lag_loss.py), w̄ gradient + curvature on the 38 sampled sides (2 x 50 batches, serial), the mean
# gradient on all 224 factors (gradient-only, 2 x 50 batches), then lag_an.py, stale_span.py, prog_noise.py (38 and 224).
set -o pipefail
tag=$1; ST=$2
R=/mnt/home/nghosh/lora; O=$R/results/t_vs_gn; F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/$tag; mkdir -p $F
rule=$(echo $tag | sed -E 's/^lin_([a-z]+)_.*/\1/')
[ -d $F/ckpt$ST ] || cp -r /mnt/ceph/users/nghosh/lora_ckpt/long_pair/$tag/ckpt_step$ST $F/ckpt$ST
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export LORA_CHECKPOINT_IDENTITY="polon_clean/$tag" TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_redo_$tag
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
L=$O/redo_${tag}_$ST
n=$(ls $F/iter$ST/adapter_step*.safetensors 2>/dev/null | wc -l)
if [ "$n" -ne 40 ]; then
  eval timeout 1500 python -u train_lora.py $args --resume_from $F/ckpt$ST --halt_after_step $((ST + 40)) \
      --save_adapter_steps $(seq -s, $((ST + 1)) $((ST + 40))) --save_adapter_dir $F/iter$ST > $L.cont.out 2> $L.cont.err
  n=$(ls $F/iter$ST/adapter_step*.safetensors 2>/dev/null | wc -l)
fi
echo "iterates $n of 40"; [ "$n" -eq 40 ] || exit 3
timeout 900 python -u $O/lag_loss.py $F/iter$ST $L.lag_loss.json > $L.lag_loss.log 2>&1; grep LAG_LOSS_OK $L.lag_loss.log
for s in 1 2; do
  [ -f $F/bar${ST}_s$s/accum_meta.json ] || TGN_ALL_Q=1 JF_FISH=1 timeout 1800 python -u $O/jfun_accum.py --ckpt $F/ckpt$ST \
      --tdir $F/bar${ST}_s$s --n_batches 50 --seed $s --iter_dir $F/iter$ST > $L.accum_s$s.log 2>&1
  [ -f $F/all${ST}_s$s/accum_meta.json ] || JF_ALL=1 JF_GRAD_ONLY=1 timeout 1800 python -u $O/jfun_accum.py --ckpt $F/ckpt$ST \
      --tdir $F/all${ST}_s$s --n_batches 50 --seed $s --iter_dir $F/iter$ST > $L.all_s$s.log 2>&1
done
for d in bar${ST}_s1 bar${ST}_s2 all${ST}_s1 all${ST}_s2; do echo "$d $(ls $F/$d/L*.pt 2>/dev/null | wc -l)"; done
SH=$F/bar${ST}_s1,$F/bar${ST}_s2; SA=$F/all${ST}_s1,$F/all${ST}_s2
export TGN_ALL_Q=1 JF_FISH=1
timeout 900 python -u $O/lag_an.py $rule $F/ckpt$ST $SH $L.lag_an.json > $L.lag_an.log 2>&1; grep LAG_AN_OK $L.lag_an.log
timeout 2400 python -u $O/stale_span.py $rule $F/ckpt$ST $SH $L.stale_span.json > $L.stale_span.log 2>&1; grep STALE_SPAN_OK $L.stale_span.log
timeout 2400 python -u $O/prog_noise.py $rule $F/iter$ST $SH $L.prog38.json > $L.prog38.log 2>&1; grep PROG_NOISE_OK $L.prog38.log
timeout 1800 python -u $O/prog_noise.py $rule $F/iter$ST $SA $L.prog224.json > $L.prog224.log 2>&1; grep PROG_NOISE_OK $L.prog224.log
echo REDO_DONE $tag $ST
