#!/bin/bash
# Reproduces every file in this directory. Run from the repo root inside the ffcv-pl env:  bash results/eigvec_justification/run.sh
# r = 256 is the nominal block; the second r of each side is the measured effective rows per block (block_noise.txt, median after
# dividing each block by its trace): 10 for q_proj.B, 84 for q_proj.A, 16 for up_proj.B.
export OMP_NUM_THREADS=4
PY=${PY:-python}
R=results/eigvec_justification
S=scripts/diag/eigvec_justification.py
rm -f $R/sim_2048.txt $R/sim_8192.txt $R/fit_256.txt $R/block_noise.txt
timeout 900 $PY $S check --out $R/check.txt
timeout 900 $PY $S spiked --side 3.q_proj.B --bulk flat  --r 256 --n 100 --full --out $R/sim_2048.txt
timeout 900 $PY $S spiked --side 3.q_proj.B --bulk power --r 256 --n 25,50,100,200,400 --weights uniform,ema --seeds 2 --full --out $R/sim_2048.txt
timeout 900 $PY $S spiked --side 3.q_proj.B --bulk power --r 10  --n 25,50,100,200,400 --seeds 2 --out $R/sim_2048.txt
timeout 900 $PY $S spiked --side 3.q_proj.A --bulk power --r 256 --n 100 --seeds 2 --out $R/sim_2048.txt
timeout 900 $PY $S spiked --side 3.q_proj.A --bulk power --r 84  --n 25,50,100,200,400 --seeds 2 --out $R/sim_2048.txt
timeout 900 $PY $S fit --side 3.q_proj.B --d 256 --r 32 --n 25,50,100,200 --seeds 2 --iters 300 --modes cross,plug --out $R/fit_256.txt
timeout 900 $PY $S fit --side 3.q_proj.B --d 256 --r 2  --n 50,100,200,400 --seeds 2 --iters 300 --modes cross,plug --out $R/fit_256.txt
timeout 900 $PY $S fit --side 3.q_proj.B --d 256 --r 2  --n 50,100,200,400 --seeds 2 --iters 300 --modes cross,plug --noise blockscale --sigma 0.75 --out $R/fit_256.txt
timeout 900 $PY $S spiked --side 3.up_proj.B --bulk power --r 256 --n 100 --out $R/sim_8192.txt
timeout 900 $PY $S spiked --side 3.up_proj.B --bulk power --r 16  --n 100 --out $R/sim_8192.txt
for s in 3.q_proj.B 3.q_proj.A 3.v_proj.B 3.up_proj.B 3.gate_proj.B 3.down_proj.A; do
  timeout 300 $PY scripts/diag/eigvec_block_noise.py --side $s --out $R/block_noise.txt
done
echo ALL_DONE
