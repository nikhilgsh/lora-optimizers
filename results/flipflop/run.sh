#!/bin/bash
# run.sh <arm> <gpu>: flip-flop test at step 2000 of <arm> (lin_cand_lr0.12 / lin_cand_l1_lr0.12), on one GPU in order:
# (1) 40-step continuation from long_pair/<arm>/ckpt_step2000 with the checkpoint's own resolved command (meta.json;
#     rebuilt as results/decay_split/run.sh `cont` does, so --lowrank_track_level_one stays on the l=1 arm) and its data
#     replay (--resume_replay_original_dataloader --resume_replay_fast), adapters saved at 2001..2040;
# (2) modes_wrap.py: the same command halted after step 2001 with the precond_sharpness mean map at step 2001 (capture
#     before the step, so the state is theta_2000), top-20 eigenvectors, and the mode coordinates of the 40 saved steps.
# Run inside the allocation:  srun --jobid <id> --overlap bash results/flipflop/run.sh <arm> <gpu>
set -o pipefail
ARM=$1; G=$2; ST=2000; E=$((ST + 40))
R=/mnt/home/nghosh/lora; O=$R/results/flipflop; C=/mnt/ceph/users/nghosh/lora_ckpt/flipflop
K=/mnt/ceph/users/nghosh/lora_ckpt/long_pair/$ARM/ckpt_step$ST; D=$C/$ARM; L=$O/logs/$ARM
[ -f $K/_COMPLETE.json ] || { echo "no complete ckpt $K"; exit 2; }
mkdir -p $O/logs $D $C/scratch_$ARM $C/scratch_modes_$ARM
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$G TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_ff_$ARM
export LORA_CHECKPOINT_IDENTITY=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['checkpoint_identity'])" $K/meta.json)
args=$(python - "$K/meta.json" <<'PY'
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
n=$(ls $D/adapter_step*.safetensors 2>/dev/null | wc -l)
if [ "$n" -ne 40 ]; then
  echo "$ARM gpu $G identity $LORA_CHECKPOINT_IDENTITY args: $args" > $L.cont.cmd
  eval timeout 2700 python -u train_lora.py $args --resume_from $K --resume_replay_original_dataloader \
    --resume_replay_fast --checkpoint_dir $C/scratch_$ARM --checkpoint_every 100000 --checkpoint_keep_last 1 \
    --halt_after_step $E --save_adapter_steps $(seq -s, $((ST + 1)) $E) --save_adapter_dir $D \
    > $L.cont.out 2> $L.cont.err
  n=$(ls $D/adapter_step*.safetensors 2>/dev/null | wc -l)
fi
echo "$ARM continuation iterates $n of 40 $(date +%H:%M)"; [ "$n" -eq 40 ] || exit 3
export LORA_SHARP_MEAN=1 LORA_SHARP_GN_CTX=32 LORA_SHARP_NOISE_N=128 LORA_SHARP_BSEQ=16 LORA_SHARP_MEAN_ITERS=40 \
       LORA_SHARP_MEAN_TOPK=20 LORA_SHARP_MEAN_HOST_BASIS=1 LORA_SHARP_REALIZED=0
export FF_ITER_DIR=$D FF_STEP0=$ST FF_NSTEPS=40 FF_OUT=$O/$ARM FF_VEC_OUT=$C/$ARM/ritz_vectors.pt
echo "$ARM gpu $G args: $args" > $L.modes.cmd
eval timeout 4800 python -u $O/modes_wrap.py $args --resume_from $K --resume_replay_original_dataloader \
  --resume_replay_fast --checkpoint_dir $C/scratch_modes_$ARM --checkpoint_every 100000 --halt_after_step $((ST + 1)) \
  --sharpness_every $((ST + 1)) --sharpness_ctx 128 --sharpness_lanczos 12 --sharpness_topk 4 \
  > $L.modes.out 2> $L.modes.err
rc=$?; echo "$ARM modes rc=$rc $(date +%H:%M)"; [ -f $O/${ARM}_modes.json ]
