"""Retrospective test of learning-rate transfer across rank on the Llama-3.2-1B grid (sstar_collapse.load_grid()).

For every (source rank, target rank): the source's best learning rate eta*_src and its run-mean step size S*_src
come from a quadratic fit of final eval loss against log learning rate on the source grid. Two transfers are scored
by the fitted target loss minus the fitted target minimum, in units of SIGMA (AdamW seed std, packed_v1):
  zero-shot    train the target at eta*_src
  calibrated   read S_tgt, the target's run-mean step size at eta*_src, and use eta*_src * S*_src / S_tgt
Usage: python scripts/analysis/lr_transfer_retro.py [--step 9000]"""
import argparse
import json
import math

import numpy as np

from lora_playground import sstar_collapse as sc

SIGMA = 0.0017


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=9000)
    ap.add_argument("--out", default="results/shared_step_size/lr_transfer_retro.json")
    a = ap.parse_args()
    G = sc.load_grid()
    R = sorted({r for r, _ in G})
    tab = {r: sorted((lr, G[(r, lr)]["eval"][a.step], sc.s_bar(G[(r, lr)], a.step)) for (rr, lr) in G if rr == r) for r in R}
    fit = {}
    for r in R:
        le, L, lS = np.log([x[0] for x in tab[r]]), np.array([x[1] for x in tab[r]]), np.log([x[2] for x in tab[r]])
        c = np.polyfit(le, L, 2)
        e = min(max(-c[1] / (2 * c[0]), le[0]), le[-1])
        fit[r] = dict(le=le, lS=lS, c=c, eta=math.exp(e), L=float(np.polyval(c, e)), S=float(np.exp(np.interp(e, le, lS))),
                      dlnS_dlneta=float(np.polyfit(le, lS, 1)[0]))
        print(f"r{r:<4d} eta* {fit[r]['eta']:.4f}  S* {fit[r]['S']:.4f}  L* {fit[r]['L']:.4f}  dlnS/dlneta {fit[r]['dlnS_dlneta']:.2f}")

    def at(r, eta):
        f = fit[r]
        e = min(max(math.log(eta), f["le"][0]), f["le"][-1])
        return float(np.polyval(f["c"], e)), float(np.exp(np.interp(e, f["le"], f["lS"])))

    rows = []
    print("\nregret in sigma, source (rows) -> target (columns): zero-shot | calibrated")
    for s in R:
        cells = []
        for t in R:
            if s == t:
                cells.append("    -    "); continue
            L0, S0 = at(t, fit[s]["eta"])
            eta1 = fit[s]["eta"] * fit[s]["S"] / S0
            L1, _ = at(t, eta1)
            rows.append(dict(source=s, target=t, eta0=fit[s]["eta"], S_tgt_at_eta0=S0, S_ratio=S0 / fit[s]["S"], eta1=eta1,
                             regret0=(L0 - fit[t]["L"]) / SIGMA, regret1=(L1 - fit[t]["L"]) / SIGMA))
            cells.append(f"{rows[-1]['regret0']:.1f} | {rows[-1]['regret1']:.1f}")
        print(f"r{s:<4d} " + "   ".join(cells))
    json.dump(dict(step=a.step, fits={r: {k: v for k, v in f.items() if k in ("eta", "S", "L", "dlnS_dlneta")} for r, f in fit.items()},
                   rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
