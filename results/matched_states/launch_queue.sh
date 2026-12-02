#!/bin/bash
# launch_queue.sh <gpu>...: one queue worker per listed GPU (each unit capped by run_slq.sh / run_fx.sh timeouts)
D=/mnt/home/nghosh/lora/results/matched_states
for g in "$@"; do nohup setsid timeout 16000 bash $D/queue.sh $g > /dev/null 2>&1 < /dev/null & done
