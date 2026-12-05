#!/bin/bash
# real_step.sh <rule cand|phi> <step t> : one resumed step t -> t+1 of long_cand from the pinned checkpoint copy, with the
# run's own command line (from the checkpoint's meta) minus its checkpoint / resume / halt flags; factors after step t+1
# are saved to fut/real_<rule>_<t>/. The live run's checkpoint dir is never written.
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
rule=$1; t=$2
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export REAL_RULE=$rule LORA_CHECKPOINT_IDENTITY="polon_clean/long_cand"
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_real_${rule}
R=/mnt/home/nghosh/lora; F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/fut; O=$R/results/t_vs_gn
CK=$F/ckpt_step$t.copy
args=$(python - "$CK/meta.json" <<'EOF'
import json, shlex, sys
cmd = shlex.split(json.load(open(sys.argv[1]))["cfg_snapshot"]["command"])[1:]
drop = {"--checkpoint_dir": 1, "--resume_from": 1, "--checkpoint_keep_last": 1, "--checkpoint_every": 1,
        "--checkpoint_keep_fracs": 1, "--halt_after_step": 1}
out, i = [], 0
while i < len(cmd):
    if cmd[i] in drop:
        i += 1 + drop[cmd[i]]; continue
    out.append(cmd[i]); i += 1
print(" ".join(shlex.quote(x) for x in out))
EOF
)
cd $R
eval timeout 1200 python -u $O/real_wrap.py $args --resume_from $CK --halt_after_step $((t + 1)) \
    --save_adapter_steps $((t + 1)) --save_adapter_dir $F/real_${rule}_$t > $O/real_${rule}_$t.out 2> $O/real_${rule}_$t.err
echo REAL_STEP_EXIT $rule $t $?
