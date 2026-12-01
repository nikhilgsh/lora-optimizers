#!/bin/bash
# run_unit.sh <variant> <step> <gpu>: one theta_edge unit (results/theta_edge/edge_probe.py) on one GPU: resumes the
# ema_polon lr0.19 checkpoint at <step> with its own command line (minus --compile and checkpoint flags), probes the
# first step with precond_sharpness's mean map (edge_probe replaces _measure_mean), writes <variant>_s<step>.json, exits.
set -o pipefail
VAR=$1; ST=$2; GPU=$3; ROOT=${4:-/mnt/ceph/users/nghosh/lora_ckpt/ema_polon_lin0_k256_llama32_openmath_r256_b16/task_2}; TAG=${5:-}
R=/mnt/home/nghosh/lora; O=$R/results/theta_edge
SRC=$ROOT/ckpt_step$ST
[ -f $SRC/_COMPLETE.json ] || { echo "no complete ckpt $SRC"; exit 2; }
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false \
       HF_HOME=/mnt/home/nghosh/ceph/hf_cache OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
       LORA_SHARP_MEAN=1 LORA_SHARP_GN_CTX=32 LORA_SHARP_NOISE_N=128 LORA_SHARP_BSEQ=61.6 LORA_SHARP_REALIZED=0 \
       LORA_SHARP_MEAN_HUTCH=0 THETA_EDGE_VARIANT=$VAR THETA_EDGE_OUT=$O/${TAG}${VAR}_s${ST}.json
export LORA_CHECKPOINT_IDENTITY=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['checkpoint_identity'])" $SRC/meta.json)
args=$(python - "$SRC/meta.json" <<'PY'
import json, shlex, sys
cmd = shlex.split(json.load(open(sys.argv[1]))["cfg_snapshot"]["command"])[1:]
drop2 = {"--checkpoint_dir", "--resume_from", "--checkpoint_keep_last", "--checkpoint_every", "--checkpoint_keep_fracs",
         "--halt_after_step", "--save_adapter_steps", "--save_adapter_dir", "--sharpness_every"}
drop1 = {"--resume_replay_original_dataloader", "--resume_replay_fast", "--compile"}
out, i = [], 0
while i < len(cmd):
    if cmd[i] in drop2: i += 2; continue
    if cmd[i] in drop1: i += 1; continue
    out.append(cmd[i]); i += 1
print(" ".join(shlex.quote(x) for x in out))
PY
)
cd $R
L=$O/${TAG}${VAR}_s${ST}
EXTRA="--sharpness_ctx 128 --sharpness_lanczos 12 --sharpness_topk 4 --sharpness_every 1"
CMD="python -u results/theta_edge/edge_probe.py $args --resume_from $SRC --checkpoint_dir /mnt/ceph/users/nghosh/lora_ckpt/theta_edge/${TAG}${VAR}_s${ST} --checkpoint_every 100000 --resume_replay_original_dataloader --resume_replay_fast --halt_after_step $((ST + 2)) $EXTRA"
echo "SRC=$SRC gpu=$GPU" > $L.cmd; echo "$CMD" >> $L.cmd
eval timeout 5400 $CMD > $L.out 2> $L.err
echo "UNIT $VAR $ST rc=$? json=$([ -f $O/${TAG}${VAR}_s${ST}.json ] && echo yes || echo no)"
