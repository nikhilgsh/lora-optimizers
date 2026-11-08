"""Readout for --pq_probe runs (results/toy/mech/pq*.json): per rank and rate, window means over a late window of
P, Q (train.py loss_delta convention on the factor path, exact population loss), t* = P/(2Q), a+b = f(1) vs the
loss slope, kappa, cos, gnorm, and the exponent of Q in S across the ladder.
Usage: python mech_pq_readout.py <file.json> [bin_lo=5] [bin_hi=10]   (bins are tenths of the run; 5..10 = 2nd half)"""
import json, sys
import numpy as np


def window(res_r, T, lo, hi):
    pq = res_r[str(T)]["pq"]; K = pq["keys"]; s = np.array(pq["sum"])[:, lo:hi].sum(1)   # L x keys
    m = {k: s[:, i] / s[:, K.index("n")] for i, k in enumerate(K)}
    le = np.array(pq["loss_end"]); n_per = s[:, K.index("n")] / (hi - lo)
    m["slope"] = (le[:, hi - 1] - le[:, lo - 1]) / (n_per * (hi - lo)) if lo > 0 else np.nan
    return m


def main(f, lo=5, hi=10):
    j = json.load(open(f)); lrs = np.array(j["lrs"]); T = j["args"]["steps"]; out = {}
    for r, rr in j["res"].items():
        v = rr[str(T)]; m = window(rr, T, lo, hi)
        L = np.array(v["loss"]); ok = np.isfinite(L) & (L < 10 * np.nanmin(L)); i = int(np.nanargmin(np.where(ok, L, np.inf)))
        Sb = np.array(v["Sbar"]); tstar = m["P"] / (2 * m["Q"])
        # exponent of Q in S (late-window mean S) over the stable part of the ladder, and over 7 rates around eta*
        sel = ok & (m["Q"] > 0)
        e_all = np.polyfit(np.log(m["S"][sel]), np.log(m["Q"][sel]), 1)[0]
        w = np.arange(max(i - 3, 0), min(i + 4, len(L))); w = w[sel[w]]
        e_loc = np.polyfit(np.log(m["S"][w]), np.log(m["Q"][w]), 1)[0]
        out[r] = dict(i=i, eta_star=v["eta_star"], S_star=v["S_star"], Sbar=Sb.tolist(), tstar=tstar.tolist(),
                      Svert=(tstar * m["S"]).tolist(), S_late=m["S"].tolist(), e_all=e_all, e_loc=e_loc,
                      **{k: m[k].tolist() for k in ("P", "Q", "f1", "slope", "kappa", "cos", "gnorm", "lin", "c2u", "c2v", "c3", "c4")})
        print(f"r{r:>4} eta*={v['eta_star']:.3g} S*={v['S_star']:.4g} | Q~S^{e_all:.2f} (all) S^{e_loc:.2f} (7 around eta*)"
              f" | at eta*: t*={tstar[i]:.3f} Svert={tstar[i] * m['S'][i]:.4g} Svert/S*={tstar[i] * m['S'][i] / v['S_star']:.3f}")
        print("   eta      Sbar     S_late   t*     (a+b)/b  slope/b  kappa   cos     gnorm   c2v/c2u")
        for k in range(len(lrs)):
            if not ok[k]:
                continue
            print(f"  {lrs[k]:.2e} {Sb[k]:.3e} {m['S'][k]:.3e} {tstar[k]:.3f} {m['f1'][k] / m['Q'][k]:+.4f} {m['slope'][k] / m['Q'][k]:+.4f}"
                  f" {m['kappa'][k]:.3f} {m['cos'][k]:.4f} {m['gnorm'][k]:.4f} {m['c2v'][k] / m['c2u'][k]:+.3f}{'  <- best' if k == i else ''}")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], *(int(x) for x in a[1:]))
