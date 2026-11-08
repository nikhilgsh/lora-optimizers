"""Random search over fixed-spectrum per-mode quadratics (permode_cf.run) for an interior loss-optimal ell* with
t*(ell*) near 0.6 and p (b ~ S^p over [ell*, ~8 ell*]) near 1.3. Tests whether a fixed quadratic can show the real regime."""
import json, sys, numpy as np
from types import SimpleNamespace as NS
from permode_cf import run, spectrum, summarize
rng = np.random.default_rng(0); rows = []
for k in range(int(sys.argv[1]) if len(sys.argv) > 1 else 150):
    beta = float(rng.choice([0.0, 0.9]))
    a = NS(beta=beta, T=2000, n=300, lam_min=10**rng.uniform(-8, -4), lam_max=1.0, gc=rng.uniform(-0.5, 2.5),
           ge=rng.uniform(-1.5, 0.5), sig_hi=None, noise_lo=None, trC=10**rng.uniform(-6, 1), E0=1.0)
    lam, e0, c = spectrum(a)
    hi = 1.9 if beta == 0 else 30.0
    ells = np.logspace(-6, np.log10(hi), 61)
    with np.errstate(all="ignore"):
        o = run(lam, e0, c, ells, beta, a.T)
        res, i = summarize(a, lam, c, ells, o)
    if res["edge"] or not np.isfinite(res["p"]):
        continue
    rows.append(dict(beta=beta, lam_min=a.lam_min, gc=a.gc, ge=a.ge, trC=a.trC, tstar=res["tstar"], p=res["p"],
                     ell_star=res["ell_star"], tauN=res["tauN"], tau_cl=res["tau_closure"]))
rows.sort(key=lambda r: abs(r["tstar"] - 0.6) + abs(r["p"] - 1.3))
for r in rows[:12]:
    print(" ".join(f"{k}={v:.3g}" for k, v in r.items()))
print("n interior", len(rows), "| min p among t*<0.8:", min([r["p"] for r in rows if r["tstar"] < 0.8], default=None),
      "| min t* among p<1.6:", min([r["tstar"] for r in rows if r["p"] < 1.6], default=None))
json.dump(rows, open("search_regime.json", "w"))
