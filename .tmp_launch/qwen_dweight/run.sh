#!/bin/bash
# mlp_dweight candidates on the qwen_robustness two-fold dside protocol (TABLE D), step 562.
# Usage: run.sh <qwen|llama> <b0|b2>   gathers the dweight block, waits for the partner block, scores its fold.
set -eo pipefail
M=$1; B=$2
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
X=.tmp_launch/qwen_dweight
n=0; while [ ! -f $X/smoke.ok ]; do n=$((n+1)); [ $n -gt 60 ] && { echo "no smoke.ok"; exit 3; }; sleep 20; done
if [ "$M" = qwen ]; then
  CK=/mnt/ceph/users/nghosh/lora_ckpt/qwenrob_lowrank_wsd50_onesided_k256_qwen15_openmath_r256_b128/task_0/ckpt_step562
  C=/mnt/ceph/users/nghosh/qwen_robustness/step562; LAYERS=3,23
else
  CK=/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1/ckpt_step562
  C=/mnt/ceph/users/nghosh/qwen_robustness/llama_step562; LAYERS=3,11
fi
off=300000; FOLD=0; P=b2; [ "$B" = b2 ] && { off=304096; FOLD=1; P=b0; }
LOG=results/qwen_robustness/logs
[ -f $C/dweight_$B.done ] || { python -u scripts/diag/mlp_dweight.py gather --ckpt $CK --layers $LAYERS --uu --n_draws 16 \
    --data_offset $off --out $C/dweight_$B.pt > $LOG/${M}_dweight_gather_$B.log 2>&1 && touch $C/dweight_$B.done; }
n=0; while [ ! -f $C/dweight_$P.done ]; do n=$((n+1)); [ $n -gt 120 ] && { echo "partner timeout"; exit 3; }; sleep 20; done
python -u scripts/diag/mlp_dweight.py score_ho --acc $C/dside_a.pt,$C/dside_b.pt --parts $C/dweight_b0.pt,$C/dweight_b2.pt \
    --ws_gather $C/gather_b0.pt,$C/gather_b2.pt --layers $LAYERS --fold $FOLD \
    --out results/qwen_robustness/_mlp_dweight_${M}_fold$FOLD.json > $LOG/${M}_dweight_score_fold$FOLD.log 2>&1
echo "DONE $M $B"
