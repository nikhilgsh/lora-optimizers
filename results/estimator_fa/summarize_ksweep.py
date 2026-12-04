"""k × c_e sweep tables (estep_ksweep.py rows).

Per (side, estimator, k, c_t): c_e* = argmin over c_e of the step error err (PD fits only), refined by a parabola in
log c_e through the grid minimum and its two neighbours (kept on the grid at an edge); err* = err at the grid
minimum; err(c_t) = err at c_e = c_t. Tables: per width, median over sides. Collapse: pooled over (side, k) with c_e*
inside the grid, least-squares fit of log(c_e*/c_t) on log f_k (f_k = tr(T − T_k)/tr T) and on log(k/d); R² of each.
usage: python summarize_ksweep.py <rows_dir>
"""
import glob
import json
import os
import sys

import numpy as np

rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(sys.argv[1], "model.*.json")))]
CT = ("0.03", "0.1")
recs = []
for r in rows:
    for est in ("emu", "fa20"):
        for k in sorted({x["k"] for x in r["rows"]}):
            X = sorted([x for x in r["rows"] if x["est"] == est and x["k"] == k], key=lambda x: x["c_e"])
            ce = np.array([x["c_e"] for x in X])
            for ct in CT:
                e = np.array([x["scores"][ct]["err"] if x["pd"] else np.nan for x in X])
                if np.all(np.isnan(e)):
                    continue
                i = int(np.nanargmin(e))
                edge = i in (0, len(ce) - 1) or np.isnan(e[max(i - 1, 0)]) or np.isnan(e[min(i + 1, len(ce) - 1)])
                cstar = ce[i]
                if not edge:
                    xs, ys = np.log(ce[i - 1:i + 2]), e[i - 1:i + 2]
                    a, b, _ = np.polyfit(xs, ys, 2)
                    if a > 0:
                        cstar = float(np.exp(np.clip(-b / (2 * a), xs[0], xs[-1])))
                j = int(np.argmin(np.abs(ce - float(ct))))
                recs.append(dict(side=r["side"], d=r["d"], est=est, k=k, ct=float(ct), cstar=cstar, edge=bool(edge),
                                 err_star=float(e[i]), err_ct=float(e[j]), f=r["tail_frac"][str(k)],
                                 pd_fail=int(sum(not x["pd"] for x in X)),
                                 floor=[x.get("frac_floor", np.nan) for x in X]))

for est in ("emu", "fa20"):
    for ct in (0.03, 0.1):
        print(f"\n### {est}, c_t = {ct}: per width, median over sides")
        print("| d | k | f_k | c_e* | c_e*/c_t | err(c_e*) | err(c_e = c_t) | c_e* at grid edge | PD failures (of 5 c_e × sides) |")
        print("|---|---|---|---|---|---|---|---|---|")
        for d in sorted({x["d"] for x in recs}):
            for k in sorted({x["k"] for x in recs if x["d"] == d}):
                R = [x for x in recs if x["est"] == est and x["ct"] == ct and x["d"] == d and x["k"] == k]
                if not R:
                    continue
                cs = np.array([x["cstar"] for x in R])
                print(f"| {d} | {k} | {np.median([x['f'] for x in R]):.3f} | {np.median(cs):.3g} | "
                      f"{np.median(cs) / ct:.2f} | {np.median([x['err_star'] for x in R]):.3f} | "
                      f"{np.median([x['err_ct'] for x in R]):.3f} | {sum(x['edge'] for x in R)}/{len(R)} | "
                      f"{sum(x['pd_fail'] for x in R)} |")
    print(f"\n### {est}: floor-bound fraction at refresh 20 vs c_e (median over sides and k)" if est == "fa20" else "")
    if est == "fa20":
        ces = (0.01, 0.03, 0.1, 0.3, 1.0)
        print("| d | " + " | ".join(f"c_e={c}" for c in ces) + " |\n|---|" + "---|" * len(ces))
        for d in sorted({x["d"] for x in recs}):
            R = [x for x in recs if x["est"] == est and x["d"] == d and x["ct"] == 0.1]
            print(f"| {d} | " + " | ".join(f"{np.nanmedian([x['floor'][i] for x in R]):.3f}" for i in range(len(ces))) + " |")

print("\n### Collapse of log(c_e*/c_t): pooled over sides, k and widths (c_e* inside the grid only)")
print("| est | c_t | n | slope on log f_k | R² (f_k) | slope on log(k/d) | R² (k/d) |\n|---|---|---|---|---|---|---|")
dk = {x["side"]: x["d"] for x in recs}
for est in ("emu", "fa20"):
    for ct in (0.03, 0.1):
        R = [x for x in recs if x["est"] == est and x["ct"] == ct and not x["edge"]]
        if len(R) < 4:
            print(f"| {est} | {ct} | {len(R)} | n/a | | | |")
            continue
        y = np.log([x["cstar"] / ct for x in R])
        out = []
        for xv in (np.log([x["f"] for x in R]), np.log([x["k"] / x["d"] for x in R])):
            A = np.vstack([xv, np.ones_like(xv)]).T
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            pred = A @ coef
            r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            out += [coef[0], r2]
        print(f"| {est} | {ct} | {len(R)} | {out[0]:.2f} | {out[1]:.2f} | {out[2]:.2f} | {out[3]:.2f} |")
