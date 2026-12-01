#!/bin/bash
# run.sh: multiplicative noise (mult_noise.py) at steps 2000 and 4500 of the cand B16 lr-0.12 arm, one unit per GPU,
# in parallel (derived from results/gap_model/modenoise/run.sh; same operator, same continuation).
# Each unit: the checkpoint's own command (as results/eos_probe/run_unit_v.sh) continued for 20 steps with one
# precond_sharpness read (step 2010 / 4515) whose mean-map measurement is replaced by mode_noise.measure_mode_noise.
R=/mnt/home/nghosh/lora; O=$R/results/mult_noise; C=/mnt/ceph/users/nghosh/lora_ckpt
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
unit() {  # arm step gpu
  local ARM=$1 ST=$2 GPU=$3 SRC
  if [ "$ST" -le 2000 ]; then SRC=$C/long_pair/$ARM/ckpt_step$ST; else SRC=$C/sharpen_decay/$ARM/keep/ckpt_step$ST; fi
  [ -f $SRC/_COMPLETE.json ] || { echo "no complete ckpt $SRC" >> $O/driver.log; return 2; }
  local args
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
  local L=$O/${ARM}_s$ST
  (
    cd $R
    export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false \
           HF_HOME=/mnt/home/nghosh/ceph/hf_cache TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_mult_g$GPU \
           OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 MULT_NOISE_OUT=$L.pt \
           LORA_SHARP_MEAN=1 LORA_SHARP_GN_CTX=32 LORA_SHARP_NOISE_N=128 LORA_SHARP_BSEQ=16 LORA_SHARP_REALIZED=0
    export LORA_CHECKPOINT_IDENTITY=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['checkpoint_identity'])" $SRC/meta.json)
    echo "python -u results/mult_noise/mult_noise.py $args --resume_from $SRC ..." > $L.cmd
    eval timeout 4200 python -u results/mult_noise/mult_noise.py $args --resume_from $SRC \
      --checkpoint_dir $C/mult_noise/mn_${ARM}_s$ST --checkpoint_every 100000 --resume_replay_original_dataloader \
      --resume_replay_fast --halt_after_step $((ST + 20)) --sharpness_ctx 128 --sharpness_lanczos 12 \
      --sharpness_topk 4 --sharpness_every 15 > $L.out 2> $L.err
    echo "UNIT $ARM $ST rc=$? saved=$([ -f $L.pt ] && echo yes || echo no)" >> $O/driver.log
  )
}
i=0
for st in 2000 4500; do
  for arm in lin_cand_lr0.12; do
    unit $arm $st $i &
    i=$((i + 1))
  done
done
wait
n=$(ls $O/*.pt 2>/dev/null | wc -l); echo "DRIVER_DONE saved $n of 2" >> $O/driver.log
[ "$n" -eq 2 ]
