"""State-frozen test for the toy ladders (results/toy/mech/pq*.json): if the per-step expected loss change f1(S) barely
changes over the run, L(T) ~ L0 + T f1(S) and the ladder optimum S* is the vertex of f1 versus S within ANY time bin.
Per rank and per time bin (tenths of the run): S*_bin = loss-change vertex in log S (quadratic through the 3 rates around
the most negative bin-mean f1), and its ratio to the ladder S*. Also the across-ladder fit of the bin-0..9 mean
f1 = -p S + q S^2 over rates <= eta* (p = first-order gain per unit S, q = cost per unit S^2), with p/(2q).
Usage: python mech_frozen.py <pq.json>"""
import json, sys
import numpy as np

j = json.load(open(sys.argv[1])); T = j["args"]["steps"]; lrs = np.array(j["lrs"])
for r, rr in j["res"].items():
    v = rr[str(T)]; pq = v["pq"]; K = pq["keys"]; s = np.array(pq["sum"]); n = s[:, :, K.index("n")]
    f1 = s[:, :, K.index("f1")] / n; S = s[:, :, K.index("S")] / n; P = s[:, :, K.index("P")] / n; Q = s[:, :, K.index("Q")] / n
    row = []
    for b in range(s.shape[1]):
        y = f1[:, b]; ok = np.isfinite(y) & np.isfinite(S[:, b]) & (S[:, b] > 0); i = int(np.nanargmin(np.where(ok, y, np.inf)))
        if 0 < i < len(y) - 1 and ok[i - 1:i + 2].all():
            c = np.polyfit(np.log(S[i - 1:i + 2, b]), y[i - 1:i + 2], 2); Sv = np.exp(-c[1] / (2 * c[0])) if c[0] > 0 else S[i, b]
        else:
            Sv = S[i, b]
        row.append(Sv / v["S_star"])
    # whole-run P and Q versus S across rates <= 2 eta*: P = p S^e_p, Q = q S^e_q
    sel = (lrs <= 2 * v["eta_star"]) & np.isfinite(P).all(1); Pm, Qm, Sm = (x[sel].mean(1) for x in (P, Q, S))
    ep = np.polyfit(np.log(Sm), np.log(np.abs(Pm)), 1)[0]; eq = np.polyfit(np.log(Sm), np.log(Qm), 1)[0]
    print(f"r{r:>4} S*={v['S_star']:.4g}  S*_bin/S* per tenth: " + " ".join(f"{x:.2f}" for x in row)
          + f" | P~S^{ep:.2f} Q~S^{eq:.2f} (rates<=2eta*)")
