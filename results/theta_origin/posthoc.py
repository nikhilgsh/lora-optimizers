"""P5 (post hoc): does the switch location τ_(k) set θ_fit? Reads gpu_pass.pt and gpu_pass_rows.pt (analyze.py).
τ_(k): k-th largest eigenvalue of T1. All quantities in units of τ̄ = tr T1/d.
# SPLIT: no direction selection; per-side scalars only (θ_fit from analyze.py on T1, τ_(k) from T1).
usage: python posthoc.py <gpu_pass.pt>
"""
import sys

import numpy as np
import torch

o = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
rows = torch.load(sys.argv[1].replace(".pt", "_rows.pt"), weights_only=False)
qq = lambda a: f"{np.nanmedian(a):.3g} [{np.nanquantile(a, .1):.3g}, {np.nanquantile(a, .9):.3g}]"
X = []
for r in rows:
    s = o["sides"][r["key"]]
    tk = np.sort(s["tau"])[::-1][r["k"] - 1]
    dT = s["diagT1"]
    hm_T = 1 / np.mean(1 / np.maximum(dT, 1e-300)) / dT.mean()
    hm_q = 1 / np.mean(1 / s["qt"]) / s["q"].mean()
    X.append((r["th_fit"] / r["tbar"], r["hm"] / r["tbar"], tk / r["tbar"], r["d"], hm_T, hm_q,
              np.corrcoef(np.log(s["q"]), np.log(np.maximum(dT, 1e-300)))[0, 1]))
X = np.array(X)
lt, lh, lk = np.log(X[:, 0]), np.log(X[:, 1]), np.log(X[:, 2])
def r2(cols):
    A = np.column_stack([np.ones_like(lt)] + cols)
    c, *_ = np.linalg.lstsq(A, lt, rcond=None)
    res = lt - A @ c
    return 1 - res.var() / lt.var(), c
for nm, cols in (("log HM", [lh]), ("log τ_(k)", [lk]), ("log HM + log τ_(k)", [lh, lk])):
    v, c = r2(cols)
    print(f"  log θ_fit/τ̄ ~ {nm:20s}: R² {v:.2f}  coefficients {np.round(c, 2).tolist()}")
lo, hi = np.minimum(X[:, 1], X[:, 2]), np.maximum(X[:, 1], X[:, 2])
btw = (X[:, 0] >= lo) & (X[:, 0] <= hi)
print(f"  θ_fit between HM and τ_(k): {btw.mean():.2f} of {len(X)} sides")
print(f"  geometric mean √(HM τ_(k)) as θ: median θ_fit/√(HM τ_(k)) {qq(X[:, 0] / np.sqrt(X[:, 1] * X[:, 2]))}; "
      f"θ_fit/HM {qq(X[:, 0] / X[:, 1])}")
print("Per d: median [q10, q90] of θ_fit/τ̄, HM/τ̄, τ_(k)/τ̄")
for dd in sorted(set(X[:, 3])):
    m = X[:, 3] == dd
    print(f"  d={int(dd)}: {qq(X[m, 0])} | {qq(X[m, 1])} | {qq(X[m, 2])}")
print(f"Premise q ∝ diag T1: HM/AM from diag T1 {qq(X[:, 4])}; from q̃ {qq(X[:, 5])}; "
      f"ratio {qq(X[:, 4] / X[:, 5])}; corr(log q, log diag T1) {qq(X[:, 6])}")
print("POSTHOC_OK")
