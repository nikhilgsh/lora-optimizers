#!/bin/bash
# Llama ckpt-562 tables rescored with the Nystrom metric in applied form (metric_vs_truth.applied_form), the same
# definition the Qwen battery must use (its int8 U with K at the 1e-8 clamp is not PD in used_dense's form).
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
CK=/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1/ckpt_step562
C=/mnt/ceph/users/nghosh/qwen_robustness/llama_step562
R=results/qwen_robustness; LOG=$R/logs; D=scripts/diag
[ -f $C/dside_a.pt ] || cp /mnt/ceph/users/nghosh/dside_kl_fit/_step562.pt $C/dside_a.pt
[ -f $C/dside_b.pt ] || cp /mnt/ceph/users/nghosh/dside_kl_fit/b2__step562.pt $C/dside_b.pt
ACC=$C/dside_a.pt,$C/dside_b.pt
run() {
    local tag=$1 rc; shift; echo "[$(date +%T)] start $tag"
    set +e; python -u "$@" > "$LOG/llama_${tag}_step562.log" 2>&1; rc=$?; set -e
    echo "EXIT $rc" >> "$LOG/llama_${tag}_step562.log"; echo "[$(date +%T)] done $tag rc=$rc"; return $rc
}
run applied $D/used_applied_form.py --ckpt "$CK" $C/dside_a.pt $C/dside_b.pt
run dside_score $D/dside_kl_fit.py --acc_in "$ACC" --out $R/llama_dside_step562.json
run heads $D/cross_block_fit.py --heads "562=$ACC" --out $R/llama_heads_step562.json
run mlp_up_ho $D/mlp_wide_structure.py score --acc "$ACC" --gather "$C/gather_b0.pt,$C/gather_b2.pt" \
    --kl_json $R/llama_dside_step562.json --layers 3,11 --only 3up,11up --part ho --out $R/llama_mlp_up_ho_step562.json
echo "LLAMA562_APPLIED_DONE"
