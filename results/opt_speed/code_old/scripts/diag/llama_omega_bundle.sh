#!/bin/bash
# Run several scripts/diag/llama_omega_worker.sh calls in parallel inside one multi-GPU allocation, one per GPU, so a
# stage needs one job slot instead of one per rank. Args: role rank [rank ...]; GPU i runs the i-th rank.
cd /mnt/home/nghosh/lora
role=$1; shift
i=0
for r in "$@"; do
  CUDA_VISIBLE_DEVICES=$i SLURM_JOB_ID= bash scripts/diag/llama_omega_worker.sh $r $role \
    > results/assumption_tests/llama_S0.036/bundle_${role}_r$r.out 2>&1 &
  i=$((i + 1))
done
wait
grep -h "LLAMA_OMEGA\|CONT_CHECK\|exit\|MISSING\|INCOMPLETE" results/assumption_tests/llama_S0.036/bundle_${role}_r*.out
[ -n "$SLURM_JOB_ID" ] && printf "# llama omega bundle finished\njob: %s\n" "$SLURM_JOB_ID" > /mnt/home/nghosh/lora/slurm_cancel_pending/lomb_done_$SLURM_JOB_ID.txt
exit 0
