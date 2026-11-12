#!/bin/bash
# Matched-loss test of (F3'): retrain Llama-3.2-1B PoLoRA rank r at S = 0.036 to step STEPS (default 1000) with the
# recorded command (results/assumption_tests/llama_S0.036/train_r<r>.cmdlog), keep the 0.99 weight average, and measure
# SNR_W and SNR_f there with scripts/analysis/mean_path_snr.py (1024 draws, 8 groups), as for the step-2000 points.
# Args: rank. Output: results/assumption_tests/llama_S0.036/r<r>_step<STEPS>_ema1024.json
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
r=$1; STEPS=${STEPS:-1000}
O=results/assumption_tests/llama_S0.036; C=/mnt/ceph/users/nghosh/lora_ckpt/e14_omega_llama/step$STEPS/r$r
mkdir -p $C
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
BASE=$(python -c "import json;print(json.loads(open('$O/train_r$r.cmdlog').readline())['command'])")
EMA=$C/ema_b0.99.safetensors
if [ ! -f $EMA ]; then
  python -u $BASE --max_steps $STEPS --eval_every $STEPS --weight_ema_betas 0.99 --save_ema_adapter $C/ema.safetensors \
    > $O/matched_train_r${r}_step$STEPS.log 2> $O/matched_train_r${r}_step$STEPS.err
  echo "train r$r exit $?"
fi
[ -f $EMA ] || { echo "MISSING_EMA $EMA"; exit 1; }
grep '"event": "eval"' $O/matched_train_r${r}_step$STEPS.log | tail -1 | cut -c1-200
OUT=$O/r${r}_step${STEPS}_ema1024.json
python -u scripts/analysis/mean_path_snr.py --adapter $EMA --n_draws 1024 --n_groups 8 --out $OUT \
  > $O/r${r}_step${STEPS}_ema1024.log 2> $O/r${r}_step${STEPS}_ema1024.err
echo "probe r$r exit $?"; tail -2 $O/r${r}_step${STEPS}_ema1024.log
[ -f $OUT ] && echo "MATCHED_LOSS_OK r$r" && rm -rf $C
[ -n "$SLURM_JOB_ID" ] && printf "# matched-loss worker finished\njob: %s\n" "$SLURM_JOB_ID" > /mnt/home/nghosh/lora/slurm_cancel_pending/mlw_done_$SLURM_JOB_ID.txt
exit 0
