#!/bin/bash
# run.sh: candidate-rule counterpart of results/t_vs_gn (tgn ckpt_step400 + cont.sh + cf_dir.py), one GPU, one pass.
#   1. train 0 -> 440 under the CANDIDATE d-side rule: flags = tgn's (arm.sh + phi_short.sh + tracker flags) with
#      --lowrank_track_diag -> --lowrank_track_rebase and --lowrank_track_u_dtype bf16 dropped (fp32 U, as
#      pq_cand / lr05_cand / set_cand); no checkpoint; factors saved after every step 401..440 to node-local /tmp.
#   2. cf_dir.py (unchanged, results/t_vs_gn) on those 40 iterates: same seed 21, 40 B16 batches, as Phi's cf_dir.
#   3. cf_dir_analyze.py on the output.
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
R=/mnt/home/nghosh/lora; O=$R/results/cf_split; T=/tmp/cf_split_${USER}_iter
mkdir -p $T; df -h /tmp > $O/tmp_df.txt; nvidia-smi > $O/nvidia_smi.txt
STEPS=$(seq -s, 401 440)
rc=0
timeout 2700 bash $R/.tmp_launch/polon_clean/arm.sh cfc $R none \
    --data_dir $R/data/openmath_instruct_2_2m_packed_seq2048_llama32 \
    --halt_after_step 440 --eval_every 100 \
    --lowrank_track oi --lowrank_track_start first --lowrank_track_floor --lowrank_track_rebase \
    --precond_delta 1e-8 --lowrank_sketch_stride 1 \
    --save_adapter_steps "$STEPS" --save_adapter_dir $T \
    > $O/train_cand.out 2> $O/train_cand.err || rc=$?
echo "TRAIN_EXIT $rc" | tee $O/status.txt
n=$(ls $T/adapter_step*.safetensors | wc -l); echo "ITERATES $n" | tee -a $O/status.txt
[ "$n" -eq 40 ] || exit 3
cd $R
timeout 1500 python -u $R/results/t_vs_gn/cf_dir.py --iter_dir $T --out $O/cf_dir_cand.pt --n_batches 40 \
    > $O/cf_dir_cand.log 2>&1
python $R/results/t_vs_gn/cf_dir_analyze.py $O/cf_dir_cand.pt $O/cf_dir_cand.json > $O/cf_dir_cand_analyze.log 2>&1
echo "CF_DONE" | tee -a $O/status.txt
rm -rf $T
