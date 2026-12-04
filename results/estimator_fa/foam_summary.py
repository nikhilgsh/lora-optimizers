"""Summary of foam_theta.py. usage: python foam_summary.py <dense_dir> [<struct_dir> <ksweep_dir>]
Dense: τ_N = median over sides of h_N(c = 0.1) (N ∈ {F, 2}; h interpolated in log c), so median θ_τ/τ̄ = 0.1; per side
θ_τ/τ̄ at that τ; spread q10, q90; Spearman of θ_τ/τ̄ with d and with the normalised effective rank
(tr T)²/(d tr T²). Struct: per (width, k, estimator, norm) median c_est = θ_τ/τ̄ over sides, and the ratio
c_est / c_e* to the step-error sweep's optimum c_e* (estep_ksweep.py, target c_t = 0.1, same side, k, estimator):
median and [q25, q75]."""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package (results/ dir)

D = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(sys.argv[1], "model.*.json")))]


def h_at(r, key, c):
    return float(np.exp(np.interp(np.log(c), np.log(r["c"]), np.log(r[key]))))


def theta_at(r, key, tau):
    h = np.array(r[key])
    ok = np.where(h <= tau)[0]
    if len(ok) == 0:
        return float("nan")
    i = ok[0]
    if i == 0:
        return r["c"][0]
    lc = np.log(r["c"])
    return float(np.exp(np.interp(np.log(tau), [np.log(h[i]), np.log(h[i - 1])], [lc[i], lc[i - 1]])))


tau = {}
for key in ("hF", "h2"):
    tau[key] = float(np.median([h_at(r, key, 0.1) for r in D]))
    th = np.array([theta_at(r, key, tau[key]) for r in D])
    dd = np.array([r["d"] for r in D])
    er = np.array([r["eff_rank"] for r in D])
    print(f"\n### dense, norm {key}: τ = {tau[key]:.4g}; θ_τ/τ̄ median {np.nanmedian(th):.3f}, q10 {np.nanquantile(th, .1):.3f}, "
          f"q90 {np.nanquantile(th, .9):.3f}; Spearman with d {spearmanr(th, dd)[0]:.2f}, with eff. rank {spearmanr(th, er)[0]:.2f}")
    for w in sorted(set(dd)):
        print(f"  d={w}: median θ_τ/τ̄ {np.nanmedian(th[dd == w]):.3f} ({(dd == w).sum()} sides)")
print("TAU", tau["hF"], tau["h2"])

def sweep_cstar(ks_dir, ct="0.1"):
    """c_e* per (side, est, k) from estep_ksweep rows: grid argmin of err, parabola-refined in log c_e."""
    out = {}
    for f in glob.glob(os.path.join(ks_dir, "model.*.json")):
        r = json.load(open(f))
        for est in ("emu", "fa20"):
            for k in {x["k"] for x in r["rows"]}:
                X = sorted([x for x in r["rows"] if x["est"] == est and x["k"] == k], key=lambda x: x["c_e"])
                ce = np.array([x["c_e"] for x in X])
                e = np.array([x["scores"][ct]["err"] if x["pd"] else np.nan for x in X])
                if np.all(np.isnan(e)):
                    continue
                i = int(np.nanargmin(e))
                c = ce[i]
                if 0 < i < len(ce) - 1 and not np.isnan(e[i - 1]) and not np.isnan(e[i + 1]):
                    xs = np.log(ce[i - 1:i + 2])
                    a, b, _ = np.polyfit(xs, e[i - 1:i + 2], 2)
                    if a > 0:
                        c = float(np.exp(np.clip(-b / (2 * a), xs[0], xs[-1])))
                out[(r["side"], est, k)] = c
    return out


if len(sys.argv) > 3:
    S = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(sys.argv[2], "model.*.json")))]
    cs = sweep_cstar(sys.argv[3])
    for norm in ("F", "2"):
        print(f"\n### structured θ_τ/τ̄ (norm {norm}, τ from the dense calibration) vs the step-error sweep's c_e* (c_t = 0.1)")
        print("| d | k | est | c_est median [q25, q75] | at edge (low/high) | c_e* median | c_est/c_e* median [q25, q75] | n |")
        print("|---|---|---|---|---|---|---|---|")
        for w in sorted({r["d"] for r in S}):
            for k in sorted({x["k"] for r in S for x in r["rows"]}):
                for est in ("emu", "fa20"):
                    R = [(r["side"], x) for r in S if r["d"] == w for x in r["rows"]
                         if x["k"] == k and x["est"] == est and x["norm"] == norm]
                    if not R:
                        continue
                    c = np.array([x["c"] for _, x in R])
                    lo = sum(x["edge"] == "low" for _, x in R)
                    hi = sum(x["edge"] == "high" for _, x in R)
                    ref = np.array([cs.get((s, est, k), np.nan) for s, _ in R])
                    rat = c / ref
                    ok = ~np.isnan(rat)
                    rs = (f"{np.median(rat[ok]):.2f} [{np.quantile(rat[ok], .25):.2f}, {np.quantile(rat[ok], .75):.2f}]"
                          if ok.any() else "n/a")
                    print(f"| {w} | {k} | {est} | {np.median(c):.3g} [{np.quantile(c, .25):.3g}, {np.quantile(c, .75):.3g}] | "
                          f"{lo}/{hi} | {np.nanmedian(ref) if ok.any() else float('nan'):.3g} | {rs} | {len(R)} |")
