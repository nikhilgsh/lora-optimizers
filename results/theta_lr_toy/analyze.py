"""Post-hoc from theta_lr.log: theta*_s measured from the per-side-tuned offset theta*_pt,s (the family's own bias),
sign agreement of {Delta theta_s, ln m*_s, lambda_s}, Spearman(|Delta theta|, |ln m*|). Edge values kept as-is."""
import re
import sys

import numpy as np
from scipy.stats import spearmanr

txt = open(sys.argv[1] if len(sys.argv) > 1 else "theta_lr.log").read()
blocks = txt.split("######## ")[1:]
num = lambda s: float(re.sub(r"\(edge\)", "", s))
for b in blocks:
    head = b.splitlines()[0]
    rows = [l for l in b.splitlines() if re.match(r"^  \d \|", l)]
    pt = [l for l in b.splitlines() if re.match(r"^    \d \|", l)][:len(rows)]  # first table = per-side-tuned theta*
    m = np.array([num(r.split("|")[2]) for r in rows]); lam = np.array([num(r.split("|")[3]) for r in rows])
    th = np.array([num(r.split("|")[5]) for r in rows]); thpt = np.array([num(p.split("|")[1]) for p in pt])
    dth = th - thpt
    agree = (np.sign(dth) == np.sign(np.log(m))) & (np.sign(m - 1) == np.sign(lam))
    print(head[:60])
    print("  side | ln m* | lam rho^2 | theta*/tmin | theta*_pt/tmin | Dtheta/tmin | agree")
    for i in range(len(m)):
        print(f"  {i} | {np.log(m[i]):+.3f} | {lam[i]:+.2e} | {th[i]:+.3e} | {thpt[i]:+.3e} | {dth[i]:+.3e} | {'Y' if agree[i] else 'N'}")
    print(f"  centered sign agree {agree.sum()}/{len(m)};  Spearman(|Dtheta|,|ln m*|)={spearmanr(np.abs(dth), np.abs(np.log(m)))[0]:+.3f}"
          f"  Spearman(Dtheta, ln m*)={spearmanr(dth, np.log(m))[0]:+.3f}")
