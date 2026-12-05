#!/bin/bash
# coupling_dump.sh: replay the 40-step continuations of the tuned B16 runs (lin_{phi,cand}_lr0.12) from the pinned
# step-250 and step-500 checkpoints with their own command lines plus the read-only --lowrank_track_descent hook, and
# dump per step, on the 38 lag-test sides: the main rule's state (Dinv, U, K, l, kp), the applied momentum m, the raw
# gradient g and the applied direction (results/t_vs_gn/pn_main_wrap.py). Output: lora_ckpt/t_vs_gn/coupling/<tag>_<step>.
set -o pipefail
R=/mnt/home/nghosh/lora; F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
cd $R
for tag in lin_phi_lr0.12 lin_cand_lr0.12; do for ST in 250 500; do
  CK=$F/redo/$tag/ckpt$ST
  args=$(python - "$CK/meta.json" <<'PY'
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
  export PN_LO=$((ST + 1)) PN_HI=$((ST + 40)) PN_TEVERY=100000 PN_DIR=$F/coupling/${tag}_$ST
  export LORA_CHECKPOINT_IDENTITY="polon_clean/$tag" TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_cpl_$tag
  eval timeout 1800 python -u results/t_vs_gn/pn_main_wrap.py $args --lowrank_track_descent --resume_from $CK \
      --halt_after_step $((ST + 40)) > results/t_vs_gn/coupling_${tag}_$ST.out 2> results/t_vs_gn/coupling_${tag}_$ST.err
  echo "$tag $ST rc=$? dumps $(ls $PN_DIR/step*.pt 2>/dev/null | wc -l) (expect 40 x 38 = 1520)"
done; done
echo COUPLING_DUMP_DONE
