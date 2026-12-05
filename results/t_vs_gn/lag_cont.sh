#!/bin/bash
# lag_cont.sh <cand|phi> [step, default 1000]: continue results/long_pair long_<rule> from the pinned copy of its step-1000 checkpoint for 40
# steps with the run's OWN command line (from the checkpoint meta, minus its checkpoint / resume / halt flags), saving
# the adapter factors after each step 1001..1040 to lag/<rule>_iter/. The live run's checkpoint dir is never written.
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
rule=$1; ST=${2:-1000}; SUF=$([ "$ST" = 1000 ] || echo $ST)
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export LORA_CHECKPOINT_IDENTITY="polon_clean/long_$rule" TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_lag_$rule
R=/mnt/home/nghosh/lora; F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/lag; O=$R/results/t_vs_gn
CK=$F/${rule}_ckpt$ST
args=$(python - "$CK/meta.json" <<'EOF'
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
EOF
)
cd $R
eval timeout 1500 python -u train_lora.py $args --resume_from $CK --halt_after_step $((ST + 40)) \
    --save_adapter_steps $(seq -s, $((ST + 1)) $((ST + 40))) --save_adapter_dir $F/${rule}_iter$SUF > $O/lag_cont_$rule$SUF.out 2> $O/lag_cont_$rule$SUF.err
echo LAG_CONT_EXIT $rule $?
