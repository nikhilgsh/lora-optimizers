"""Loss of the direct block optimum against the number of time blocks K, c = 30 and c = 3 (tv.py model)."""
import sys

import numpy as np

import tv


def main():
    for tag, kw in (("u30", dict(c=30.0)), ("u3", dict(c=3.0))):
        cfg = tv.config(tag, **kw)
        n = cfg["n"]
        Y = np.tile(tv.normalize(1 / n, n), (cfg["T"], 1))
        out = []
        for K in (1, 2, 5, 20, 100):
            Y, _, th, _, res = tv.direct_opt(cfg, K, Y)          # warm start from the previous K
            out.append((K, tv.loss_sgd(Y, cfg), tv.loss_mom(Y, cfg), res, th[0], th[-1]))
        L1 = out[0][1]
        print(f"== {tag}")
        for K, Ls, Lm, res, th0, th1 in out:
            print(f"   K={K:4d}  L_sgd {Ls:.6e}  gain vs K=1 {(L1 - Ls) / L1:7.3%}  L_mom {Lm:.6e}  "
                  f"KKT resid {res:.1e}  θ first block {th0:.2e}  last block {th1:.2e}")
    print("KTREND_OK")


if __name__ == "__main__":
    sys.exit(main())
