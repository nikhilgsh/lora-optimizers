"""Cross-layer coupling readout for xp_D4_s* runs: at each probe step, r256/r16 ratio of cross (relative change of the
other layers' gradient from one layer's step) and of self, compared at equal per-layer step size S (median over layers),
at S = 0.5x, 1x, 2x the r16 run's S̄*; plus cross/self per rank at the best lr."""
import json, sys, numpy as np
for n in sys.argv[1:]:
    R = json.load(open(f"results/toy/fan/{n}.json"))["res"]; s0 = R["16"]["S_star"]
    for t in R["16"]["xprobe"]:
        out = {}
        for q in ("cross", "self"):
            g = np.log(np.array([0.5, 1, 2]) * s0)
            I = lambda r: np.interp(g, *zip(*sorted(zip(np.log(R[r]["xprobe"][t]["S"]), np.log(R[r]["xprobe"][t][q])))), left=np.nan, right=np.nan)
            out[q] = np.exp(I("256") - I("16"))
        cs = {r: R[r]["xprobe"][t]["cross"][R[r]["i_best"]] / R[r]["xprobe"][t]["self"][R[r]["i_best"]] for r in ("16", "256")}
        print(f"{n} t={t:>4s}  cross r256/r16 @S {np.round(out['cross'], 2)}  self {np.round(out['self'], 2)}  cross/self @eta*: r16 {cs['16']:.2f} r256 {cs['256']:.2f}")
