#!/bin/bash
# Qwen2.5-1.5B structure-robustness battery on the recipe checkpoint(s), layers 3 and 23 (= L-5, L = 28).
# Mirrors the Llama runs: dside_kl_fit two 24-draw blocks at rows 300000 / 303072 (M = 1536), mlp_wide_structure
# gather blocks b0 (300000) / b2 (304096) of 16 draws (held-out folds), two_layer_likelihood 24 draws at 300000.
# Usage: battery.sh <role> <step>   role in: a | b | tl | score | dside_only
set -eo pipefail
role=$1; S=$2
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
G=qwenrob_lowrank_wsd50_onesided_k256_qwen15_openmath_r256_b128
CK=/mnt/ceph/users/nghosh/lora_ckpt/$G/task_0/ckpt_step$S
C=/mnt/ceph/users/nghosh/qwen_robustness/step$S
R=results/qwen_robustness
LOG=$R/logs
LAYERS=3,23
mkdir -p "$C" "$LOG"
test -f "$CK/_COMPLETE.json" || { echo "missing checkpoint $CK"; exit 1; }
D=scripts/diag

run() {
    local tag=$1 rc; shift; echo "[$(date +%T)] start $tag"
    set +e; python -u "$@" > "$LOG/${tag}_step$S.log" 2>&1; rc=$?; set -e
    echo "EXIT $rc" >> "$LOG/${tag}_step$S.log"; echo "[$(date +%T)] done $tag rc=$rc"; return $rc
}

dside_block() {   # $1 = a | b
    local off=300000; [ "$1" = b ] && off=303072
    [ -f "$C/dside_$1.done" ] || { run dside_$1 $D/dside_kl_fit.py --ckpt "$CK" --layers $LAYERS --n_draws 24 \
        --data_offset $off --acc_out "$C/dside_$1.pt" --no_score && touch "$C/dside_$1.done"; }
}
gather_block() {  # $1 = b0 | b2
    local off=300000; [ "$1" = b2 ] && off=304096
    [ -f "$C/gather_$1.done" ] || { run gather_$1 $D/mlp_wide_structure.py gather --ckpt "$CK" --layers $LAYERS \
        --n_draws 16 --data_offset $off --out "$C/gather_$1.pt" && touch "$C/gather_$1.done"; }
}
wait_for() {     # give up after 75 min per file so a failed partner pass cannot hold the GPU to the wall
    for f in "$@"; do local n=0; while [ ! -f "$f" ]; do n=$((n+1)); [ $n -gt 150 ] && { echo "timeout waiting for $f"; exit 3; }; sleep 30; done; done
}

score_dside() {
    run applied $D/used_applied_form.py --ckpt "$CK" "$C/dside_a.pt" "$C/dside_b.pt"   # metric the step realizes (PD)
    run dside_score $D/dside_kl_fit.py --acc_in "$C/dside_a.pt,$C/dside_b.pt" --out $R/dside_step$S.json
    run heads $D/cross_block_fit.py --heads "$S=$C/dside_a.pt,$C/dside_b.pt" --out $R/heads_step$S.json
    run rank $D/mlp_wide_structure.py rank --acc "$C/dside_a.pt,$C/dside_b.pt" --kl_json $R/dside_step$S.json \
        --out $R/rank_step$S.json
}

case "$role" in
    a) dside_block a; gather_block b0 ;;
    b) dside_block b; gather_block b2 ;;
    tl) run two_layer $D/two_layer_likelihood.py --ckpt "$CK" --pairs 3-4,23-24 --n_draws 24 --data_offset 300000 \
            --out $R/two_layer_step$S.json ;;
    score)
        wait_for "$C/dside_a.done" "$C/dside_b.done"
        score_dside
        wait_for "$C/gather_b0.done" "$C/gather_b2.done"
        run mlp_up_ho $D/mlp_wide_structure.py score --acc "$C/dside_a.pt,$C/dside_b.pt" \
            --gather "$C/gather_b0.pt,$C/gather_b2.pt" --kl_json $R/dside_step$S.json --layers $LAYERS \
            --only 3up,23up --part ho --out $R/mlp_up_ho_step$S.json ;;
    dside_only) dside_block a; dside_block b; score_dside ;;
    smoke)      # Qwen code paths of the 562 battery on this checkpoint, 2 draws each (outputs discarded)
        run smoke_gather $D/mlp_wide_structure.py gather --ckpt "$CK" --layers $LAYERS --n_draws 2 --data_offset 300000 \
            --out "$C/smoke_gather.pt"
        run smoke_two_layer $D/two_layer_likelihood.py --ckpt "$CK" --pairs 3-4,23-24 --n_draws 2 --data_offset 300000 \
            --no_vertical --out "$C/smoke_two_layer.json"
        rm -f "$C/smoke_gather.pt" ;;
    *) echo "unknown role $role"; exit 2 ;;
esac
echo "BATTERY_DONE $role $S"
