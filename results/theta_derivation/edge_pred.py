"""Analytic edge prediction (theta_derivation.md §2.8), recorded before results/theta_edge reports.
Per side s: own top per-step relaxation at the run's peak lr, alpha_s(theta) = s_p,peak * a_s(theta) * w_s1(theta) / c_T
(own-side Fisher, per row). Coherent whole-network top: P(theta) = rho * sum_s alpha_s + (1 - rho) * max_s alpha_s
(one coherent direction per side, equicorrelated with coefficient rho), rho calibrated at polon's metric from the
measured marginal-to-own ratio chi_n at the median side: chi = 1 + rho^2 (sum_{s'!=s} alpha_s')/alpha_s.
Bounds: max_s alpha_s <= mu_max <= sum_s alpha_s (pinching / subadditivity of the top eigenvalue).
Spectra: cand s4500 (stand-in for polon s4500, link State). usage: python edge_pred.py"""
import math, sys
import numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")        # bootstrap: NM helpers, not a package
sys.path.insert(0, "/mnt/home/nghosh/lora/results/theta_derivation")
import fam, nm  # noqa: E402
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True)
dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NTOK, T, ZC, B = 23456, 9000, 13.575, 1.8e-4
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith("s4500_cand|")})
rows = []
for sd in sides:
    tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
    spec = tau[tau > 0].astype(np.float64); cT = r / NTOK; S = s_p * T / (2 * eta)
    K = 2 * S / (cT * math.sqrt(nm.NU))
    thf, _ = fam.theta_fam(spec, K, 1.5 * T * B)
    rows.append((spec, s_p / eta, cT, dmax[sd], thf))
def alpha(spec, spk, cT, th):
    if th is None:
        return spk * spec[0] / math.sqrt(nm.NU * spec.sum()) / cT
    a = 1 / math.sqrt(nm.NU * float((spec / (spec + th) ** 2).sum()))
    return spk * a * (spec[0] / (spec[0] + th)) / cT
metrics = {"polon (delta 1e-4)": lambda sp, dm, tf: 1e-4 * dm, "theta_fam": lambda sp, dm, tf: tf,
           "10 theta_fam": lambda sp, dm, tf: 10 * tf, "identity": lambda sp, dm, tf: None,
           "delta 1e-8": lambda sp, dm, tf: 1e-8 * dm}
A = {m: np.array([alpha(sp, spk, cT, f(sp, dm, tf)) for sp, spk, cT, dm, tf in rows]) for m, f in metrics.items()}
ap = A["polon (delta 1e-4)"]; med = np.median(ap); tot = ap.sum()
print(f"own tops at polon: median {med:.3g}, max {ap.max():.3g}, sum {tot:.3g}, n {len(ap)}")
for chi in (58.0, 71.0):
    rho = math.sqrt((chi - 1) * med / (tot - med)); rho = min(rho, 1.0)
    # network-level cross share implied by this rho (top directions only)
    cross = rho ** 2 * (tot ** 2 - (ap ** 2).sum()); share = cross / (cross + (ap ** 2).sum())
    print(f"chi_n={chi:.0f}: rho={rho:.3f}; implied cross-side share of the top-direction cost {share:.2f} (measured 0.89)")
    P = {m: rho * a.sum() + (1 - rho) * a.max() for m, a in A.items()}
    for m, a in A.items():
        print(f"   {m:20s} eps*mu_max: predicted {P[m]:.3g} (bounds [{a.max():.3g}, {a.sum():.3g}]); /z_c {P[m]/ZC:.3g}; "
              f"edge lr / run lr {ZC/P[m]:.3g}; lr ratio polon/this {P[m]/P['polon (delta 1e-4)']:.3g}")
print("EDGE_PRED_OK")
