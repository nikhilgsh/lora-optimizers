"""theta_fam(pi)/theta_fam(pi=0) at sigma = 4e-4, every 4th side, chi = 1 and 56 (g_pi of fam_pers.py).
usage: python pi_scan.py <state>"""
import math, sys
import numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/link_L2")
from fam_pers_lib import C, NTOK, T, nm, theta_pi
st = sys.argv[1]
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith(st + "|")})[::4]
PIS = (0.0, 0.03, 0.1, 0.2, 0.3, 0.5)
for chi in (1.0, 56.0):
    th = np.zeros((len(sides), len(PIS)))
    for i, sd in enumerate(sides):
        tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
        spec = tau[tau > 0].astype(np.float64)
        K = 2 * chi * (s_p * T / (2 * eta)) / ((r / NTOK) * math.sqrt(nm.NU))
        for j, p in enumerate(PIS):
            th[i, j] = theta_pi(spec, K, 1.5 * T * 4e-4, p)
    b = th[:, 0]
    out = []
    for j, p in enumerate(PIS[1:], 1):
        x = th[:, j]; ok = (b > 0) & np.isfinite(x)
        med = np.median(x[ok] / b[ok]) if ok.any() else float("nan")
        out.append(f"pi={p}: ratio med {med:.2f} (n={ok.sum()}), inf {np.mean(~np.isfinite(x)):.2f}, zero {np.mean(x == 0):.2f}")
    print(f"{st} chi={chi:.0f} base zero {np.mean(b == 0):.2f} | " + " | ".join(out), flush=True)
print("PISCAN_OK")
