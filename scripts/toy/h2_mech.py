"""Mechanism split of the b exponent for `toy.py nonlinear_h2 --spec` runs.
p = 2 + dln(kappa)/dln(Sbar), kappa = b/Sbar^2 (probe curvature along the step, readout-consistent). Two splits.
Split 1, kappa = kRf * (kappa/kRf):
  kRf  = curvature of the eval loss along a FIXED full-rank random unit direction at the run's end state
         (~ tr(H)/d^2, the state's isotropic curvature level; direction held fixed, only the state varies with eta)
  kappa/kRf = how much sharper than isotropic the step's own directions are (direction composition)
Split 2, kappa ~ kU = kU_base * (kU/kU_base): kU = curvature along the final step direction at the end state,
  kU_base = the same direction at BA = 0 (state fixed, so only the direction varies with eta), kU/kU_base = the state
  effect along the directions the step actually occupies.
Also: dln(lmax)/dln(Sbar) (W-space top Hessian eigenvalue; edge pinning in the Euclidean metric predicts lmax ~ 1/eta,
i.e. slope -dln(eta)/dln(Sbar) ~ -1) and dln(||BA||_F)/dln(Sbar). All slopes are least-squares over grid rates in
[eta*/2, 8 eta*] (the readout window of h2_readout.py). Usage: h2_mech.py <json> [...]"""
import json, sys
import numpy as np


def sl(x, y):
    m = np.isfinite(x) & np.isfinite(y) & (y > 0)
    return np.polyfit(np.log(x[m]), np.log(y[m]), 1)[0] if m.sum() >= 3 else np.nan


for f in sys.argv[1:]:
    j = json.load(open(f)); lrs = np.array(j["lrs"])
    for r, v in j["res"].items():
        es = v["eta_star"]; w = (lrs >= es / 2 * 0.999) & (lrs <= 8 * es * 1.001) & np.isfinite(np.array(v["loss"], float))
        S = np.array(v["Sbar"])[w]; sp = v["spec"]
        if "kRf_h0.01" not in sp or "lmax" not in sp:
            print(f"{f.split('/')[-1]:34s} r{r:>3}  (no kRf/lmax in spec: older run)"); continue
        b = np.array(v["b"])[w]; k = b / S ** 2; kR = np.array(sp["kRf_h0.01"])[w]; lm = np.array(sp["lmax"])[w]
        kU = np.array(sp["kU_h0.01"])[w]; kB = np.array(sp["kU_base_h0.01"])[w]; BA = np.array(v["BA_norm"])[w]
        print(f"{f.split('/')[-1]:34s} r{r:>3}  p={2 + sl(S, k):.2f} | dln kRf={sl(S, kR):+.2f} "
              f"dln(kappa/kRf)={sl(S, k / kR):+.2f} | dln kU={sl(S, kU):+.2f} = base {sl(S, kB):+.2f} + state {sl(S, kU / kB):+.2f} | dln lmax={sl(S, lm):+.2f} dln eta={sl(S, lrs[w]):+.2f} "
              f"dln||BA||={sl(S, BA):+.2f} | n={w.sum()}")
