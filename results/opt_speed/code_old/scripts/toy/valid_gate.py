"""Regime gate for --pq_probe toy runs against the Qwen2.5-0.5B PoLoRA targets (results/e4d_probe_variance.txt).
Per rank: eta*, S* (vertex of final loss in log Sbar), t*(eta) = P/(2Q) from 2nd-half means (bins 5..9, as
e4d_probe_variance.py uses steps 1000..2000), t* at eta* (interpolated in log eta), t* at eta*/4 and 8 eta*, monotone flag,
p = slope of log Q vs log Sbar over rates in [eta*/2, 8 eta*], learned fraction 1 - L(T)/L0 at eta* (L0 = loss of BA = 0,
from the run's own L0 field when present, else the smallest rate's loss as a lower bound).
Gate: R1 = 0.5 < t*(eta*) <= 0.75 at every rank and t* non-increasing (tolerance 0.03) over [eta*/4, 8 eta*];
R2 = 1.0 <= p <= 1.6. Ratios (last rank / first rank): S*, BA*, g = (S*/eta*), Lmin.
Usage: python valid_gate.py <file.json> [...]"""
import json, sys
import numpy as np


def late(rr, T, lo=5, hi=10):
    pq = rr[str(T)]["pq"]; K = pq["keys"]; s = np.array(pq["sum"])[:, lo:hi].sum(1)
    return {k: s[:, i] / s[:, K.index("n")] for i, k in enumerate(K)}


def gate(f, quiet=False):
    j = json.load(open(f)); lrs = np.array(j["lrs"]); T = j["args"]["steps"]; rows = {}
    for r, rr in j["res"].items():
        v = rr[str(T)]; m = late(rr, T)
        L = np.array(v["loss"]); ok = np.isfinite(L) & (L < 10 * np.nanmin(L))
        Sb = np.array(v["Sbar"]); ts = m["P"] / (2 * m["Q"]); le = np.log(lrs); es = v["eta_star"]
        tI = lambda e: float(np.interp(np.log(e), le[ok], ts[ok]))
        w = ok & (lrs >= es / 2 * 0.999) & (lrs <= 8 * es * 1.001) & (m["Q"] > 0)
        p = np.polyfit(np.log(Sb[w]), np.log(m["Q"][w]), 1)[0] if w.sum() >= 3 else np.nan
        lad = ok & (lrs >= es / 4) & (lrs <= 8 * es); tl = ts[lad]
        mono = bool(np.all(np.diff(tl) <= 0.03))
        L0 = v.get("L0", float(np.nanmax(L[ok])))
        rows[int(r)] = dict(eta=es, S=v["S_star"], BA=v["BA_star"], L=v["Lmin"], t=tI(es), t_lo=tI(es / 4), t_hi=tI(8 * es),
                            mono=mono, p=p, learn=1 - v["Lmin"] / L0, edge=v["edge"], kappa=float(np.interp(np.log(es), le[ok], m["kappa"][ok])))
    rk = sorted(rows); a, b = rows[rk[0]], rows[rk[-1]]
    R1 = all(0.5 < x["t"] <= 0.75 and x["mono"] for x in rows.values()); R2 = all(1.0 <= x["p"] <= 1.6 for x in rows.values())
    rat = dict(S=b["S"] / a["S"], BA=b["BA"] / a["BA"], g=(b["S"] / b["eta"]) / (a["S"] / a["eta"]), L=b["L"] / a["L"])
    if not quiet:
        print(f"== {f}")
        for r in rk:
            x = rows[r]
            print(f"  r{r:<4} eta*={x['eta']:.3g} S*={x['S']:.4g} t*(eta*)={x['t']:.2f} t*(eta*/4)={x['t_lo']:.2f} t*(8eta*)={x['t_hi']:.2f}"
                  f" mono={'Y' if x['mono'] else 'N'} p={x['p']:.2f} kappa*={x['kappa']:.2f} learned={x['learn']:.2f}{' EDGE' if x['edge'] else ''}")
        print(f"  R1={'PASS' if R1 else 'fail'} R2={'PASS' if R2 else 'fail'} | ratios r{rk[-1]}/r{rk[0]}: S*={rat['S']:.2f} BA*={rat['BA']:.2f}"
              f" g={rat['g']:.2f} L={rat['L']:.3f}")
    return rows, R1, R2, rat


if __name__ == "__main__":
    for f in sys.argv[1:]:
        gate(f)
