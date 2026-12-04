"""Post-msign gate table: per arm, mean over pairs of the per-pair medians of dist (lower better) and −dec (dec higher
better); Kendall τ of each score order vs the trained order; flipped pairs. usage: python summarize_msign.py <dir>"""
import glob
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import kendalltau

ARMS = ("dense_0.1125", "dense_0.45", "pow½_0.45", "polon", "dense_1.8")      # trained order, best first
R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(sys.argv[1], "model.*.json")))]
print(f"{len(R)} pairs, {R[0]['nb']} B128 batches each")
for key, sgn in (("dist", 1), ("dec", -1)):
    v = np.array([[sgn * r["median"][a][key] for a in ARMS] for r in R])
    m = v.mean(0)
    tau = kendalltau(range(5), m)[0]
    flips = [f"{ARMS[i]}≥{ARMS[j]}" for i, j in itertools.combinations(range(5), 2) if m[i] >= m[j]]
    per = [kendalltau(range(5), row)[0] for row in v]
    print(f"{key}: " + ", ".join(f"{a} {sgn * x:.4f}" for a, x in zip(ARMS, m))
          + f" | τ {tau:.2f} | flips {flips} | per-pair τ median {np.median(per):.2f}")
