"""Run one slice of results/step_decomp/decomp.py's gradient passes, so one unit's 42 passes split across GPUs.

decomp.run(a) builds the eval list [w_0..w_40, wbar] (+ smooth points, none here) and keeps evals[:a.max_points].
This script executes decomp.py's own run() with that one line changed to evals[a.max_points], a slice(lo, hi)
(asserted to match exactly once), so every pass is computed by decomp.py's code. A slice is truthy, so run() also
skips its resume-from-out branch. Each part writes its own .pt; split.py concatenates the parts.

usage: python results/decay_split/decomp_part.py --ckpt <ckpt> --iter_dir <dir> --out <out.pt> --lo 0 --hi 21
"""
import argparse
import os
import sys

SRC = "/mnt/home/nghosh/lora/results/step_decomp/decomp.py"
sys.path.insert(0, os.path.dirname(SRC))     # decomp.py imports its own sibling result scripts; not a package
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--iter_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--lo", type=int, required=True); ap.add_argument("--hi", type=int, required=True)
c = ap.parse_args()
src = open(SRC).read()
old = "evals = evals[:a.max_points]"
assert src.count(old) == 1, "decomp.py changed: slicing line not found exactly once"
ns = {"__name__": "decomp_part", "__file__": SRC}
exec(compile(src.replace(old, "evals = evals[a.max_points]"), SRC, "exec"), ns)
a = argparse.Namespace(ckpt=c.ckpt, iter_dir=c.iter_dir, out=c.out, model="meta-llama/Llama-3.2-1B",
                       data_dir="data/openmath_instruct_2_2m_packed_seq2048_llama32", seq=2048, batch=4, accum=4,
                       n_batches=50, seed=1, smooth_exact=[], max_points=slice(c.lo, c.hi), analyze=None)
os.chdir("/mnt/home/nghosh/lora")
ns["run"](a)
