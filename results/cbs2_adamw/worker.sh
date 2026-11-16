#!/bin/bash
# AdamW copy of cbs2_worker.sh (DiMuon lr-tuned critical batch, Merrill et al. arXiv 2505.23971), r256 only.
#   base  : 1000 steps at 16 sequences per batch (4 x accum 4) at BASE_LR (constant), step-1000 checkpoint kept.
#   branch: resume step 1000 with batch 16k sequences, lr = BASE_LR * sqrt(k) * MULT, for ceil(400/k) steps (6400
#           sequences in every branch), eval at the end. B* uses the best MULT per k.
# COMMON flags are those of cbs2_worker.sh with --optimizer adamw; AdamW's betas (0.9, 0.999), weight decay 0,
# max_grad_norm 1, lora_init_b zero are the train.py defaults, as in the constant-lr e3_adamw_llama32_openmath_r256 runs.
# Roles:
#   base                 the base run
#   branch K MULT        one branch, claim-guarded (mkdir $O/claims/kK_mMULT), so several routes can drain one list
#   drain                one claim-guarded loop per visible GPU over $O/tasks.txt ("K MULT" lines); stops claiming
#                        new branches after DRAIN_MAX_SEC (default 5400 s) so the allocation's wall is not hit
#   smoke                4-step base + 2-step k=2 branch through the same commands, into $O/smoke
# Env: BASE_LR (required). Output: results/cbs2_adamw/.
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1
r=256; role=$1; k=${2:-1}; mult=${3:-1}
[ -n "$BASE_LR" ] || { echo "BASE_LR unset"; exit 1; }
O=results/cbs2_adamw; CR=/mnt/ceph/users/nghosh/lora_ckpt/e15_cbs2_adamw; NB=1000; BR=""
if [ "$role" = smoke ]; then O=results/cbs2_adamw/smoke; CR=$CR/smoke; NB=4; BR=2; fi
C=$CR/r${r}_lr$BASE_LR; mkdir -p $O $O/claims $C
COMMON="--model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 \
 --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 --compile \
 --batch_size 4 --optimizer adamw --seed 0 --lora_r $r --lora_alpha $r --no-log_basic_diagnostics"

run_base() {
  python -u train_lora.py $COMMON --grad_accum_steps 4 --max_steps $NB --eval_every $NB --lr $BASE_LR \
    --checkpoint_dir $C --checkpoint_every $NB --checkpoint_keep_last 0 --keep_checkpoints \
    > $O/base_r${r}_lr$BASE_LR.log 2> $O/base_r${r}_lr$BASE_LR.err
  echo "base r$r lr $BASE_LR exit $?"; ls $C
}

run_branch() {  # k mult
  local k=$1 mult=$2 n=br_r${r}_lr${BASE_LR}_k$1_m$2
  [ -d $C/ckpt_step$NB ] || { echo "no base checkpoint $C/ckpt_step$NB; not claiming $n"; return 1; }
  local cl=$O/claims/k${k}_m$mult
  if ! mkdir $cl 2>/dev/null; then
    # a claim whose job is gone without an eval (preempted / killed) is stale: take it over
    local owner=$(cat $cl/job 2>/dev/null)
    if [ -n "$owner" ] && ! squeue -h -j $owner 2>/dev/null | grep -q . && ! grep -q '"event": "eval"' $O/$n.log 2>/dev/null; then
      echo "$n: stale claim of dead job $owner, taking over"; echo ${SLURM_JOB_ID:-local} > $cl/job
    else echo "$n already claimed"; return 0; fi
  else echo ${SLURM_JOB_ID:-local} > $cl/job; fi
  nvidia-smi --query-gpu=name --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} > $O/$n.gpu
  local steps=$((NB + (400 + k - 1) / k)); [ -n "$BR" ] && steps=$((NB + BR))
  local lr=$(python -c "print($BASE_LR*$k**0.5*$mult)")
  local B=$CR/br_r${r}_lr${BASE_LR}_k${k}_m$mult; mkdir -p $B
  python -u train_lora.py $COMMON --grad_accum_steps $((4 * k)) --max_steps $steps --eval_every 100000 --lr $lr \
    --resume_from $C/ckpt_step$NB --resume_override_lr --checkpoint_dir $B --checkpoint_every 100000 --allow_multi_epoch \
    > $O/$n.log 2> $O/$n.err
  local rc=$?; echo "branch r$r k$k mult $mult exit $rc ($(cat $O/$n.gpu))"; rm -rf $B
  grep -q '"event": "eval"' $O/$n.log || { echo "$n produced no eval; releasing claim"; rm -rf $O/claims/k${k}_m$mult; }
}

nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
case $role in
  base) run_base ;;
  branch) run_branch $k $mult ;;
  smoke) run_base; run_branch 2 1
         grep -h '"resume_lr_override"\|"event": "eval"' $O/br_*_k2_m1.log | cut -c1-300 ;;
  drain)
    t0=$(date +%s); max=${DRAIN_MAX_SEC:-5400}
    ngpu=$(nvidia-smi -L | wc -l)
    for g in $(seq 0 $((ngpu - 1))); do
      (
        export CUDA_VISIBLE_DEVICES=$g
        while read -r kk mm; do
          [ $(( $(date +%s) - t0 )) -gt $max ] && { echo "gpu $g: drain time cap reached"; break; }
          [ -d $O/claims/k${kk}_m$mm ] && grep -q "\"event\": \"eval\"" $O/br_r${r}_lr${BASE_LR}_k${kk}_m$mm.log 2>/dev/null && continue
          run_branch $kk $mm
        done < $O/tasks.txt
      ) &
      sleep 20  # stagger model loads
    done
    wait; echo "drain done" ;;
esac
