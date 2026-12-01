#!/bin/bash
# discriminator (i): training microbatches of steps 2002..2041 as the noise source, both arms on GPUs 0 and 1
O=/mnt/home/nghosh/lora/results/repair_noise
RN_MODE=train RN_SUFFIX=_train bash $O/run_b.sh lin_cand_lr0.12 0 > $O/logs/train_driver_cand.log 2>&1 &
RN_MODE=train RN_SUFFIX=_train bash $O/run_b.sh lin_cand_l1_lr0.12 1 > $O/logs/train_driver_l1.log 2>&1 &
wait
