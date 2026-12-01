#!/bin/bash
# Cross-fit units: noise documents 32..127 (RN_DOC_START=32), disjoint from the GN contexts 0..31.
# GPU 0 starts now; GPUs 1 and 2 start once their in-sample unit (l1_250, cand_4500) exits.
# Each unit is capped by `timeout 3000` inside run_inj.sh.
export RN_DOC_START=32
O=/mnt/home/nghosh/lora/results/pinched_total; C=/mnt/ceph/users/nghosh/lora_ckpt
R250=$C/t_vs_gn/redo/lin_cand_lr0.12/ckpt250; SD=$C/sharpen_decay
(bash $O/run_inj.sh cand_250_xf $R250 250 0;
 bash $O/run_inj.sh l1_4500_xf $SD/lin_cand_l1_lr0.12/keep/ckpt_step4500 4500 0;
 bash $O/run_inj.sh l1_250_longpair_xf $C/long_pair/lin_cand_l1_lr0.12/ckpt_step250 250 0) > $O/logs/xf_g0.log 2>&1 &
(while pgrep -f "run_inj.sh l1_250 " >/dev/null; do sleep 10; done
 bash $O/run_inj.sh l1_250_xf $R250 250 1 --lowrank_track_level_one;
 bash $O/run_inj.sh cand_7500_xf $SD/lin_cand_lr0.12/keep/ckpt_step7500 7500 1) > $O/logs/xf_g1.log 2>&1 &
(while pgrep -f "run_inj.sh cand_4500 " >/dev/null; do sleep 10; done
 bash $O/run_inj.sh cand_4500_xf $SD/lin_cand_lr0.12/keep/ckpt_step4500 4500 2;
 bash $O/run_inj.sh l1_7500_xf $SD/lin_cand_l1_lr0.12/keep/ckpt_step7500 7500 2) > $O/logs/xf_g2.log 2>&1 &
wait
echo XF_DONE $(ls $O/*_xf_inj.json | wc -l) of 7
