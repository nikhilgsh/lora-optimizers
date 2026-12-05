"""Deep-toy floor split at each rank's optimum (window +-2 rates, median), r256/r16 ratios:
S* (5-pt vertex), predicted sqrt(beta/2q), beta, q = F/S^2, q_quad, q_first, kD, amp = |D|^2/(n_layers S^2), e_in_D."""
import json, sys, numpy as np
def v5(S, L, i, k=2):
    lo, hi = max(0, i - k), min(len(L), i + k + 1); c = np.polyfit(np.log(S[lo:hi]), L[lo:hi], 2)
    return float(np.exp(-c[1] / (2 * c[0]))) if c[0] > 0 else np.nan
hdr = ["S*", "pred", "beta", "q", "q_quad", "q_first", "kD", "amp", "e_in"]
print(f"{'setting':16s} " + " ".join(f"{h:>7s}" for h in hdr))
for n in sys.argv[1:]:
    Q = {}
    for r in ("16", "256"):
        x = json.load(open(f"results/toy/fan/{n}_r{r}.json")); a = x["args"]; x = x["res"][r]; f = x["fluct"]
        S, L, P = np.array(x["Sbar"]), np.array(x["loss"]), np.array(x["drained"]); F = L - P
        i = x["i_best"]; w = slice(max(0, i - 2), i + 3)
        beta = -np.polyfit(np.log(S[w]), P[w], 1)[0]; q = np.median(F[w] / S[w] ** 2)
        Q[r] = {"S*": v5(S, L, i), "pred": np.sqrt(beta / (2 * q)) if beta > 0 else np.nan, "beta": beta, "q": q,
                "q_quad": np.median(np.array(f["F_quad"])[w] / S[w] ** 2), "q_first": np.median(np.array(f["F_first"])[w] / S[w] ** 2),
                "kD": np.median(np.array(f["kD"])[w]), "amp": np.median(np.array(f["D_norm"])[w] ** 2 / (a["depth"] * S[w] ** 2)),
                "e_in": np.median(np.array(f["e_in_D"])[w])}
    print(f"{n[4:]:16s} " + " ".join(f"{Q['256'][h] / Q['16'][h]:7.2f}" for h in hdr))
