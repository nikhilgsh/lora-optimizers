#!/bin/bash
# run_all.sh: wave 1 = cand_250 on GPU 0 alone (timing unit) plus 4500 pair; later waves via queue per GPU.
# Each GPU runs its list serially; three GPUs in parallel.
O=/mnt/home/nghosh/lora/results/pinched_total
C=/mnt/ceph/users/nghosh/lora_ckpt
R250=$C/t_vs_gn/redo/lin_cand_lr0.12/ckpt250
SD=$C/sharpen_decay
(bash $O/run_inj.sh cand_250 $R250 250 0;
 bash $O/run_inj.sh cand_7500 $SD/lin_cand_lr0.12/keep/ckpt_step7500 7500 0;
 bash $O/run_inj.sh l1_250_longpair $C/long_pair/lin_cand_l1_lr0.12/ckpt_step250 250 0) > $O/logs/driver_g0.log 2>&1 &
(bash $O/run_inj.sh l1_250 $R250 250 1 --lowrank_track_level_one;
 bash $O/run_inj.sh l1_7500 $SD/lin_cand_l1_lr0.12/keep/ckpt_step7500 7500 1) > $O/logs/driver_g1.log 2>&1 &
(bash $O/run_inj.sh cand_4500 $SD/lin_cand_lr0.12/keep/ckpt_step4500 4500 2;
 bash $O/run_inj.sh l1_4500 $SD/lin_cand_l1_lr0.12/keep/ckpt_step4500 4500 2) > $O/logs/driver_g2.log 2>&1 &
wait
echo ALL_DONE $(ls $O/*_inj.json | wc -l) of 7
