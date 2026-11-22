#!/bin/bash
# Step-matched Llama reference for the Qwen robustness table: the Llama recipe ckpt 562 (task_1, lr 0.20) up_B held-out
# structure (mlp_wide_structure gather b0/b2 + score --part ho) and head-block table (cross_block_fit --heads), both from
# the existing dside_kl_fit step-562 accumulators (the Llama runs of these two only exist at step 1125).
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
CK=/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1/ckpt_step562
ACC=/mnt/ceph/users/nghosh/dside_kl_fit/_step562.pt,/mnt/ceph/users/nghosh/dside_kl_fit/b2__step562.pt
C=/mnt/ceph/users/nghosh/qwen_robustness/llama_step562
R=results/qwen_robustness
LOG=$R/logs
mkdir -p "$C" "$LOG"
D=scripts/diag
run() {
    local tag=$1 rc; shift; echo "[$(date +%T)] start $tag"
    set +e; python -u "$@" > "$LOG/llama_${tag}_step562.log" 2>&1; rc=$?; set -e
    echo "EXIT $rc" >> "$LOG/llama_${tag}_step562.log"; echo "[$(date +%T)] done $tag rc=$rc"; return $rc
}
run heads $D/cross_block_fit.py --heads "562=$ACC" --out $R/llama_heads_step562.json
[ -f "$C/gather_b0.done" ] || { run gather_b0 $D/mlp_wide_structure.py gather --ckpt "$CK" --layers 3,11 --n_draws 16 \
    --data_offset 300000 --out "$C/gather_b0.pt" && touch "$C/gather_b0.done"; }
[ -f "$C/gather_b2.done" ] || { run gather_b2 $D/mlp_wide_structure.py gather --ckpt "$CK" --layers 3,11 --n_draws 16 \
    --data_offset 304096 --out "$C/gather_b2.pt" && touch "$C/gather_b2.done"; }
run mlp_up_ho $D/mlp_wide_structure.py score --acc "$ACC" --gather "$C/gather_b0.pt,$C/gather_b2.pt" \
    --kl_json results/dside_kl_fit/step562.json --layers 3,11 --only 3up,11up --part ho --out $R/llama_mlp_up_ho_step562.json
run rank $D/mlp_wide_structure.py rank --acc "$ACC" --kl_json results/dside_kl_fit/step562.json --out $R/llama_rank_step562.json
echo "LLAMA562_DONE"
