"""Floor geometry at the optimum: F = L(T) - L(drained) = F_first + F_quad along D = BA_T - BA_drained.
q = F/S^2 decomposes as q_quad = 0.5 kD (|D|/S)^2 plus q_first. Prints r256/r16 ratios of each (window of +-2 rates
around each rank's best rate, median)."""
import json, sys, numpy as np
print(f"{'setting':18s} {'q':>5s} {'q_quad':>6s} {'q_first':>7s} {'kD':>5s} {'(|D|/S)^2':>9s} {'quad share r16/r256':>19s}")
for n in sys.argv[1:]:
    Q = {}
    for r in ("16", "256"):
        x = json.load(open(f"results/toy/fan/{n}_r{r}.json"))["res"][r]; fl = x["fluct"]
        S = np.array(x["Sbar"]); i = x["i_best"]; w = slice(max(0, i - 2), i + 3)
        F = np.array(x["loss"]) - np.array(x["drained"]); Fq = np.array(fl["F_quad"]); Ff = np.array(fl["F_first"])
        kD = np.array(fl["kD_h0.5"]); amp = (np.array(fl["D_norm"]) / S) ** 2
        Q[r] = dict(q=np.median(F[w] / S[w] ** 2), qq=np.median(Fq[w] / S[w] ** 2), qf=np.median(Ff[w] / S[w] ** 2),
                    kD=np.median(kD[w]), amp=np.median(amp[w]), share=np.median(Fq[w] / F[w]))
    R = {k: Q["256"][k] / Q["16"][k] for k in ("q", "qq", "qf", "kD", "amp")}
    print(f"{n[3:]:18s} {R['q']:5.2f} {R['qq']:6.2f} {R['qf']:7.2f} {R['kD']:5.2f} {R['amp']:9.2f} {Q['16']['share']:9.2f}/{Q['256']['share']:.2f}")
