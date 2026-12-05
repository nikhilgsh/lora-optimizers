#!/bin/bash
# run_unit.sh <arm> <step> <gpu>: results/eos_probe/run_unit_v.sh with outputs here (results/gap_model/eos_h/) — a
# 30-step continuation from the arm's checkpoint with its own command line and the read-only precond_sharpness probe
# (mean map, top 20, Hutchinson tr(G P_eff) and c; env from the calling worker). Flags as units_mean_c.txt (_h units).
# Purpose: the mean-map trace and noise scale c at steps 500 and 2000, which the eos_probe waves did not measure, so
# the gap model's two estimators of c (floor_test 5.32e-5 vs mean map 2.1e-4) can be compared at one state.
set -o pipefail
ARM=$1; ST=$2; GPU=$3
R=/mnt/home/nghosh/lora; O=$R/results/gap_model/eos_h; C=/mnt/ceph/users/nghosh/lora_ckpt
SRC=$C/long_pair/$ARM/ckpt_step$ST
[ -f $SRC/_COMPLETE.json ] || { echo "no complete ckpt $SRC"; exit 2; }
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false \
       HF_HOME=/mnt/home/nghosh/ceph/hf_cache TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_gapm_g$GPU \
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
L=$O/${ARM}_s${ST}_h
EXTRA="--sharpness_ctx 128 --sharpness_lanczos 12 --sharpness_topk 4 --sharpness_every 15"
echo "SRC=$SRC identity=$LORA_CHECKPOINT_IDENTITY gpu=$GPU" > $L.cmd
echo "python -u train_lora.py $args --resume_from $SRC --checkpoint_dir $C/gap_model/${ARM}_s${ST}_h --checkpoint_every 100000 --resume_replay_original_dataloader --resume_replay_fast --halt_after_step $((ST + 30)) --lowrank_track_dsharp 5 $EXTRA" >> $L.cmd
eval timeout 4500 python -u train_lora.py $args --resume_from $SRC --checkpoint_dir $C/gap_model/${ARM}_s${ST}_h \
    --checkpoint_every 100000 --resume_replay_original_dataloader --resume_replay_fast --halt_after_step $((ST + 30)) \
    --lowrank_track_dsharp 5 $EXTRA > $L.out 2> $L.err
rc=$?
n=$(grep -c '"trHP_mean_n128"' $L.out)
echo "UNIT $ARM $ST rc=$rc traced_reads=$n"
