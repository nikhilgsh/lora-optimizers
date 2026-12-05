"""Test of B1' (docs/notes/sstar_rank_invariance.md Appendix B): the ratio of the mean-path loss slopes in ln T and in
ln S must not depend on rank. Mean-path loss = eval loss at the 0.99-averaged weights (ema_eval events) on the Llama
step-size grid results/frob_ema{_l40s}/r<r>_S<S>.log. Usage: python scripts/analysis/b1prime_slopes.py
"""
import glob
import json
import re

import numpy as np

D = {}
for d in ("results/frob_ema_l40s", "results/frob_ema"):   # r16 at S=0.036 exists on both; the L40S series is kept
    for p in glob.glob(d + "/r*_S*.log"):
        r, S = re.search(r"r(\d+)_S([\d.]+)\.log", p).groups()
        if (int(r), float(S)) in D:
            continue
        D[(int(r), float(S))] = {e["step"]: e["eval_loss_ema"] for e in map(json.loads, (l for l in open(p) if '"ema_eval"' in l))
                                 if e["beta"] == 0.99}
ranks = sorted({r for r, _ in D})
for T, (t0, t1) in {1000: (500, 1500), 2000: (1500, 2000)}.items():
    rat = {}
    for r in ranks:
        a = -(D[(r, 0.051)][T] - D[(r, 0.0255)][T]) / np.log(0.051 / 0.0255)
        b = -(D[(r, 0.036)][t1] - D[(r, 0.036)][t0]) / np.log(t1 / t0)
        rat[r] = b / a
    e = np.polyfit(np.log(list(rat)), np.log(list(rat.values())), 1)[0]
    print(f"T{T} slope ratio (ln T / ln S): " + "  ".join(f"r{r} {v:.2f}" for r, v in rat.items()) + f"   rank exponent {e:+.3f}")
