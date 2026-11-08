#!/bin/bash
# Run h3_noise_toy.py on one GPU of the shared allocation; args after the first (output stem) are passed through.
# usage: H3_GPU=<idx> [H3_TIMEOUT=s] h3_launch.sh <stem> [h3_noise_toy args...]   -> results/toy/valid_h3/<stem>.{json,log}
# (--overlap steps all get GPU index 0 from Slurm, so the step requests the node's GPUs and pins one explicitly.)
stem=$1; shift
out=/mnt/home/nghosh/lora/results/toy/valid_h3
timeout ${H3_TIMEOUT:-3600} srun --jobid=${H3_JOB:-7427418} --overlap -n 1 --gres=gpu:4 -c 8 bash -lc "export CUDA_VISIBLE_DEVICES=${H3_GPU:?set H3_GPU}; source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl && OMP_NUM_THREADS=8 /usr/bin/time -f '%e s' python /mnt/home/nghosh/lora/scripts/toy/h3_noise_toy.py --out $out/$stem.json $*" > $out/$stem.log 2>&1
