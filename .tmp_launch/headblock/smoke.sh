#!/bin/bash
# head_block_base smoke: production wrapper, B128 recipe positionals with grad_accum 4 (B16), 40 steps,
# Nystrom refresh every 15, eager optimizer step; arm = on | off.
# Failure-mode checklist (production -> smoke -> verification):
#  - branch ran: production silent -> "[head_block_base]" marker lines (step + each refresh, offdiag share > 0)
#  - finite: eval_loss / train loss finite at every logged step (no NaN abort)
#  - comparable: on vs off train-loss traces within a few % at matched steps
#  - cost: optimizer step time on vs off (eigh every 10 steps)
set -eo pipefail
arm=$1
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export STEP_COMPILE_MODE=off TRAIN_LOSS_EVERY=1 OPTIM_DIAGNOSTICS_EVERY=1000
unset CHECKPOINT_DIR
pos=(2e-1 kl-lowrank-polar-lora 0 1e-4 0.9 meta-llama/Llama-3.2-1B data/openmath_instruct_2_2m_packed_seq2048_llama32 256
     gram_ns 1e-12 0 256 64 15 0 1 off compact hold_power 40 0 0 4 20 0.99 10 0 1 one-sided 0.5 1 none
     none none both 0 none none none none 0 off off "$arm")
bash scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh "${pos[@]}"
