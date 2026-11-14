"""Rank exponents of eta*, S̄*/eta* and S̄* from the shared_sstar toy outputs
(scripts/toy/toy.py shared / shared_nl / shared_ce / shared_cenorm / shared_deep).

For each json and horizon T: per-rank (S̄*, eta*) from the 3-point quadratic (in log S̄ and in log lr) around the
grid-best lr, then least-squares slopes in log r, and the spread max/min of S̄* across ranks.
Usage: python scripts/toy/toy_exponents.py results/toy/ladder2_*.json
"""
import json
import math
import sys

import numpy as np

from lora_playground.toy.shared import sstar


def main():
    for path in sys.argv[1:]:
        d = json.load(open(path))
        a, lrs = d["args"], d["lrs"]
        print(f"== {path.split('/')[-1]}  opt={a.get('opt', 'adam')} alpha={a['alpha']} d={a['d']} batch={a.get('batch')} noise={a.get('noise')}")
        ranks = sorted(int(r) for r in d["res"])
        for T in a["evals"]:
            rows = []
            for r in ranks:
                s, e, st = sstar(lrs, d["res"][str(r)][str(T)])
                if s is None:
                    rows.append((r, None, None))
                else:
                    rows.append((r, s, e))
            ok = [(r, s, e) for r, s, e in rows if s]
            if len(ok) < 2:
                print(f"  T={T}: too few interior optima")
                continue
            lr_ = np.log([x[0] for x in ok])
            fit = lambda y: np.polyfit(lr_, np.log(y), 1)[0]
            S = [x[1] for x in ok]
            E = [x[2] for x in ok]
            if T == a["evals"][-1]:
                # regime gate: dL/dlog t per rank at its grid-best lr (for this T), over successive eval windows
                ev = a["evals"]
                slopes = {}
                for r in ranks:
                    R = d["res"][str(r)]
                    i = min(range(len(lrs)), key=lambda j: R[str(T)]["loss"][j] if math.isfinite(R[str(T)]["loss"][j]) else 1e9)
                    Ls = [R[str(t)]["loss"][i] for t in ev]
                    slopes[r] = [(Ls[k + 1] - Ls[k]) / math.log(ev[k + 1] / ev[k]) for k in range(len(ev) - 1)]
                lo, hi = ranks[0], ranks[-1]
                ratios = [slopes[lo][k] / slopes[hi][k] for k in range(len(ev) - 1)]
                print("  gate dL/dlog t: " + "  ".join(f"r{r}=" + "/".join(f"{x:.4f}" for x in slopes[r]) for r in ranks)
                      + f"   r{lo}/r{hi} ratio per window: " + " ".join(f"{x:.2f}" for x in ratios)
                      + f"   (real r16/r256: 0.7-0.9, constant)")
            print(f"  T={T}: eta* r^{fit(E):+.2f}  S/eta r^{fit([s / e for s, e in zip(S, E)]):+.2f}  S* r^{fit(S):+.2f}  "
                  f"spread {max(S) / min(S):.2f}  S*: " + " ".join(f"r{r}={s:.4g}" if s else f"r{r}=edge" for r, s, _ in rows))


if __name__ == "__main__":
    main()
