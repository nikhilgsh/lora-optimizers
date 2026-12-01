"""Step 250: the bf16 GN run (s250_cand) against the fp32 GN run (s250_cand_fp32) on the same noise samples b = 0..3
and the same 8 probe indices. Prints per-rule N, N_in, F in each precision, their fp32/bf16 ratio, and the l1/cand
ratios in each precision.  python results/metric_score/bf16_vs_fp32_s250.py"""
import glob
import os

import torch

from lora_playground.metric_score import summarize

D = os.path.dirname(os.path.abspath(__file__))
load = lambda d: [torch.load(p, weights_only=False) for p in sorted(glob.glob(os.path.join(D, d, "shard*.pt")))]
bf, fp = load("s250_cand"), load("s250_cand_fp32")
sub = {0, 1, 2, 3}
rb, rf = summarize(bf, sample_subset=sub), summarize(fp, sample_subset=sub)
print("rule        field  bf16        fp32        fp32/bf16 | ratio vs cand: bf16  fp32")
for key in rf:
    for f in ("N", "N_in", "F"):
        if f in rb[key] and f in rf[key]:
            b, x = rb[key][f][0], rf[key][f][0]
            rbr = rb[key].get(f + "_ratio", (float("nan"),))[0]
            rfr = rf[key].get(f + "_ratio", (float("nan"),))[0]
            print(f"{key[0]:10s}  {f:5s}  {b:.4e}  {x:.4e}  {x / b:9.4f} | {rbr:.4f}  {rfr:.4f}")
