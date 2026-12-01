"""Component checks of the revised model (theta_derivation.md §6): model final-loss change, summed over 224 sides of
cand s4500, for (i) polon floor delta 1e-4 -> 1e-8 (measured +1.03e-3) and (ii) identity metric minus delta = 1e-4
(measured sign: identity worse). Per-side pinched noise term (chi = 1), signal law g_pi; theta = delta * max T_jj.
usage: python component_checks.py"""
import math, sys
import numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")   # bootstrap: NM's phi/psi, not a package
import nm  # noqa: E402
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True)
dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NTOK, T = 23456, 9000
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith("s4500_cand|")})
def g(z, Z, pi):
    return (1 - pi) * np.exp(-z) - pi * z + z ** 2 * nm.phi(z) / (2 * Z)
cases = [("Init, sigma 4e-4", 0.0, 4e-4), ("Init, sigma 1.8e-4", 0.0, 1.8e-4), ("Pers, sigma 1.8e-4 (b)", 1.0, 1.8e-4)]
for name, pi, sg in cases:
    Z = 1.5 * T * sg; d_floor = d_id = 0.0; nw = ni = 0; base = 0.0
    for sd in sides:
        tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
        spec = tau[tau > 0].astype(np.float64); cT = r / NTOK; S = s_p * T / (2 * eta)
        K = 2 * S / (cT * math.sqrt(nm.NU))
        def F(th):
            w = spec / (spec + th); zeta = K / math.sqrt(float((spec / (spec + th) ** 2).sum()))
            return float(g(zeta * w, Z, pi).sum())
        pre = cT * sg / 2
        f4 = F(1e-4 * dmax[sd]); f8 = F(1e-8 * dmax[sd]); fid = F(1e6 * spec.max())
        d_floor += pre * (f8 - f4); nw += f8 > f4
        d_id += pre * (fid - f4); ni += fid > f4
    print(f"{name:26s}: delta removal dL {d_floor:+.2e} (sides worse {nw/len(sides):.2f});  identity minus floor dL {d_id:+.2e} (sides worse {ni/len(sides):.2f})", flush=True)
print("COMPONENT_CHECKS_OK")
