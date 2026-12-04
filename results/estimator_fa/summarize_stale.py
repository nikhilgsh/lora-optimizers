"""Stale-metric gate tables (score_stale.py rows). usage: summarize_stale.py <dir>
1. Gate per family (stale / live / fresh) and score: arm values = mean over sides (KLf, KLr, s) or pairs (msign dists)
   of the 5 trained arms; Kendall τ vs the trained order; flipped pairs.
2. Gap recovered by live eigenvalues, per arm (5 trained arms + dense_0.03): (stale − live) / (stale − fresh) of the
   mean score; 1 = live eigenvalues recover the whole staleness gap, 0 = none.
3. Dense argmins (KLf, KLr): median [q25, q75] over sides per family."""
import glob
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import kendalltau

ARMS = ("dense_0.1125", "dense_0.45", "pow½_0.45", "polon", "dense_1.8")
EXTRA = ("dense_0.03",)
FAMS = ("stale", "live", "fresh")
R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(sys.argv[1], "model.*.json")))]
sides = [v for r in R for v in r["sides"].values()]
print(f"{len(R)} pairs, {len(sides)} sides")


def mean_score(key, fam, a):
    if key.startswith("dist"):
        return float(np.mean([r["msign_median"][f"{fam}:{a}"][key] for r in R]))
    return float(np.mean([v["scores"][f"{fam}:{a}"][key] for v in sides]))


KEYS = ("KLf", "KLr", "s", "dist_fresh", "dist_stale")
print("\n| score | family | " + " | ".join(ARMS) + " | τ | flips |\n|---|---|" + "---|" * 7)
for key in KEYS:
    for fam in FAMS:
        m = np.array([mean_score(key, fam, a) for a in ARMS])
        flips = [f"{ARMS[i]}≥{ARMS[j]}" for i, j in itertools.combinations(range(5), 2) if m[i] >= m[j]]
        print(f"| {key} | {fam} | " + " | ".join(f"{x:.4g}" for x in m)
              + f" | {kendalltau(range(5), m)[0]:.2f} | {'; '.join(flips) or '-'} |")

print("\n### gap recovered by live eigenvalues: (stale − live) / (stale − fresh); stale − fresh in brackets")
print("| score | " + " | ".join(EXTRA + ARMS) + " |\n|---|" + "---|" * (len(ARMS) + 1))
for key in KEYS:
    cells = []
    for a in EXTRA + ARMS:
        s, l, f = (mean_score(key, fam, a) for fam in FAMS)
        cells.append(f"{(s - l) / (s - f):.2f} [{s - f:+.3g}]" if abs(s - f) > 1e-12 else "n/a")
    print(f"| {key} | " + " | ".join(cells) + " |")

print("\n### dense argmin c, median [q25, q75] over sides")
for key in ("KLf", "KLr"):
    print(f"{key}: " + "; ".join(
        f"{fam} {np.median([v['argmin'][fam][key] for v in sides]):.3f} "
        f"[{np.quantile([v['argmin'][fam][key] for v in sides], .25):.3f}, "
        f"{np.quantile([v['argmin'][fam][key] for v in sides], .75):.3f}]" for fam in FAMS))
print("polon α IQR/median: " + ", ".join(f"{(v['alpha_iqr'][1] - v['alpha_iqr'][0]) / v['alpha']:.2f}" for v in sides[:6]))
print("K_live/K_281 median per side: " + ", ".join(f"{v['K_live_over_K281_median']:.2f}" for v in sides))
