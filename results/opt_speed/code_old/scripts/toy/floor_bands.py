"""Floor law per curvature band for rank_noise --drain_steps --mode_split runs (results/toy/rank_floor/T<T>/).

At a fixed S shared by all ranks (grid point nearest the geometric mean of the per-rank S_F*, per seed), per
Sigma_x-eigenmode octave j (mean eigenvalue lam_j):
  F_j  = L_T,j - L_drain,j                 floor carried by band j
  N_j  = E<xi q_j, (u - u_bar) q_j>         noise-following in band j (drained state)
  R3_j = F_j / ((S/4) N_j)                  eq. (3) of sstar_rank_invariance.md band by band
Prints, per (noise rank k, batch): lam_j, R3_j by rank (seed mean), the share of N in each band by rank, and the rank
exponents of the overall R3 and of the low-curvature share of N (bands with lam_j below the median band).
Usage: python scripts/toy/floor_bands.py results/toy/rank_floor/T1000 [more dirs]"""
import json
import math
import sys

import numpy as np

ranks = [4, 8, 16, 32, 64]
for root in sys.argv[1:]:
    for k in (4, 0):
        for b in ("16", "1024"):
            try:
                runs = [json.load(open(f"{root}/k{k}_seed{s}.json")) for s in range(3)]
            except FileNotFoundError:
                continue
            R3b, shareb, R3tot, low = [], [], [], []
            for d in runs:
                Sg = np.array(d["S_grid"]); rows = d["batches"][b]["rows"]
                i = int(np.argmin(np.abs(np.log(Sg) - np.mean([math.log(rows[str(r)]["SF_star"]) for r in ranks]))))
                S = Sg[i]
                mb = [rows[str(r)]["per_S"]["mode_bins"] for r in ranks]
                lam = np.array(mb[0]["lam_bin"])
                F = np.array([np.array(m["LT"][i]) - np.array(m["Ldrain"][i]) for m in mb])      # ranks x bands
                N = np.array([np.array(m["N"][i]) for m in mb])
                R3b.append(F / (S / 4 * N)); shareb.append(N / N.sum(1, keepdims=True))
                R3tot.append(F.sum(1) / (S / 4 * N.sum(1)))
                lowmask = lam < np.median(lam); low.append((N[:, lowmask].sum(1) / N.sum(1)))
            R3b, shareb, R3tot, low = map(np.array, (R3b, shareb, R3tot, low))
            ex = lambda v: np.array([np.polyfit(np.log(ranks), np.log(np.abs(x)), 1)[0] for x in v])
            e3, el = ex(R3tot), ex(low)
            print(f"\n=== {root.split('/')[-1]}  k={'iso' if k == 0 else k}  batch {b}")
            print(f"  overall R3 by rank {np.round(R3tot.mean(0), 2)}  exponent {e3.mean():+.2f} +- {e3.std(ddof=1) / np.sqrt(3):.2f}")
            print(f"  low-curvature share of N by rank {np.round(low.mean(0), 2)}  exponent {el.mean():+.2f} +- {el.std(ddof=1) / np.sqrt(3):.2f}")
            print("  band lam_j:      " + " ".join(f"{x:7.2f}" for x in lam))
            for ri, r in enumerate(ranks):
                print(f"  r{r:<3} R3_j:      " + " ".join(f"{x:7.2f}" for x in R3b[:, ri].mean(0))
                      + "   N share: " + " ".join(f"{x:.2f}" for x in shareb[:, ri].mean(0)))
