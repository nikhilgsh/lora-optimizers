#!/bin/bash
# GPU 5: after its current SLQ unit (th1, seed 1000, s4500) writes its json, redo both fx extractions with polon4 (the
# NEW_RULES trigger that fills side_stats), then rejoin the queue.
D=/mnt/home/nghosh/lora/results/matched_states
until [ -f $D/k64_polon_s4500_th1_p1000.json ]; do sleep 15; done
sleep 30
echo "gpu 5 start fx2 4500,7000 $(date +%H:%M)" >> $D/logs/queue_gpu5.log
bash $D/run_fx.sh 5 4500 >> $D/logs/queue_gpu5.log 2>&1
bash $D/run_fx.sh 5 7000 >> $D/logs/queue_gpu5.log 2>&1
exec bash $D/queue.sh 5
