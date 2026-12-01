"""Stability-edge test on cached spectra (cand state; stand-in for polon/B128): per-step top-mode relaxation at peak lr,
r_s = s_p,peak * y_1 * kappa_1 with y normalized by (N), kappa = tau / c_T (own-side Fisher). For a metric family
member theta, y_j = a/(tau_j+theta). Reports max over sides for: recipe-like (theta = 1e-4 max T_jj), delta removed
(1e-8), identity (theta -> inf), and the predicted ratio of edge-limited peak lrs (identity over recipe).
usage: python edge.py <state>"""
import math, sys
import numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")   # bootstrap: NM helpers, not a package
import nm  # noqa: E402
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True)
dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NTOK, ZC = 23456, 13.575
st = sys.argv[1]
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith(st + "|")})
out = {"recipe": [], "delta_removed": [], "identity": []}
for sd in sides:
    tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
    spec = tau[tau > 0].astype(np.float64); cT = r / NTOK; sp_peak = s_p / eta
    for name, th in (("recipe", 1e-4 * dmax[sd]), ("delta_removed", 1e-8 * dmax[sd]), ("identity", None)):
        if th is None:
            y1 = 1 / math.sqrt(nm.NU * spec.sum())
        else:
            a = 1 / math.sqrt(nm.NU * float((spec / (spec + th) ** 2).sum())); y1 = a / (spec[0] + th)
        out[name].append(sp_peak * y1 * spec[0] / cT)
for k, v in out.items():
    v = np.array(v)
    print(f"{st} {k:14s}: top relax per step at peak lr, own-side: max over sides {v.max():.3g}, median {np.median(v):.3g}, /z_c max {v.max()/ZC:.3g}")
print(f"predicted edge-limited peak-lr ratio recipe/identity (max over sides): {max(out['identity'])/max(out['recipe']):.2f}; delta_removed/recipe edge lr ratio {max(out['recipe'])/max(out['delta_removed']):.2f}")
