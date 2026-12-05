#!/bin/bash
# run_unit_v.sh <arm> <step> <gpu> [tag] (env EXTRA: extra train_lora flags, e.g. --sharpness_damping 1e-2; outputs <arm>_s<step><tag>.*); otherwise as run_unit.sh: 30-step continuation from the arm's checkpoint at <step> with its own command line
# (meta.json), read-only probes: --sharpness_every 10 (precond_sharpness: step-scaled preconditioned GN sharpness vs
# the momentum threshold, critical multiplier along the applied step) and --lowrank_track_dsharp 5 (directional
# sharpness of the applied update). Checkpoints go to a scratch dir under lora_ckpt/eos_probe, never the source.
set -o pipefail
ARM=$1; ST=$2; GPU=$3; TAG=${4:-}; EXTRA=${EXTRA:-}
R=/mnt/home/nghosh/lora; O=$R/results/eos_probe; C=/mnt/ceph/users/nghosh/lora_ckpt
if [ "$ST" -le 2000 ]; then SRC=$C/long_pair/$ARM/ckpt_step$ST; else SRC=$C/sharpen_decay/$ARM/keep/ckpt_step$ST; fi
[ -f $SRC/_COMPLETE.json ] || { echo "no complete ckpt $SRC"; exit 2; }
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false \
       HF_HOME=/mnt/home/nghosh/ceph/hf_cache TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_eos_g$GPU \
       OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export LORA_CHECKPOINT_IDENTITY=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['checkpoint_identity'])" $SRC/meta.json)
args=$(python - "$SRC/meta.json" <<'PY'
import json, shlex, sys
cmd = shlex.split(json.load(open(sys.argv[1]))["cfg_snapshot"]["command"])[1:]
drop2 = {"--checkpoint_dir", "--resume_from", "--checkpoint_keep_last", "--checkpoint_every", "--checkpoint_keep_fracs",
         "--halt_after_step", "--save_adapter_steps", "--save_adapter_dir", "--sharpness_every", "--lowrank_track_dsharp"}
drop1 = {"--resume_replay_original_dataloader", "--resume_replay_fast"}
out, i = [], 0
while i < len(cmd):
    if cmd[i] in drop2: i += 2; continue
    if cmd[i] in drop1: i += 1; continue
    out.append(cmd[i]); i += 1
print(" ".join(shlex.quote(x) for x in out))
PY
)
cd $R
L=$O/${ARM}_s$ST$TAG
echo "SRC=$SRC identity=$LORA_CHECKPOINT_IDENTITY gpu=$GPU" > $L.cmd
echo "python -u train_lora.py $args --resume_from $SRC --checkpoint_dir $C/eos_probe/${ARM}_s$ST$TAG --checkpoint_every 100000 --resume_replay_original_dataloader --resume_replay_fast --halt_after_step $((ST + 30)) --sharpness_every 10 --lowrank_track_dsharp 5 $EXTRA" >> $L.cmd
eval timeout 4200 python -u train_lora.py $args --resume_from $SRC --checkpoint_dir $C/eos_probe/${ARM}_s$ST$TAG \
    --checkpoint_every 100000 --resume_replay_original_dataloader --resume_replay_fast --halt_after_step $((ST + 30)) \
    --sharpness_every 10 --lowrank_track_dsharp 5 $EXTRA > $L.out 2> $L.err
rc=$?
n=$(grep -c '"event": "precond_sharpness"' $L.out); m=$(grep -c '"event": "dsharp"' $L.out)
echo "UNIT $ARM $ST rc=$rc precond_sharpness=$n/3 dsharp=$m/6"
[ "$n" -eq 3 ] && [ "$m" -eq 6 ]
