"""delta-ablation (1e-4 -> 1e-8) model dL on cand s4500 (component_checks.py inputs) with the noise term scaled per
direction by the measured c_k/c_rand of gap_model Table A3, banded by the direction's per-step relaxation at peak lr
theta_j = m z_j/T at the delta = 1e-4 metric (m = 1 own-side Fisher, m = 56 gate). Pers and Init, b = 1.8e-4.
usage: python ck_ablation.py"""
import math, sys
import numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")   # bootstrap: NM's phi, not a package
import nm  # noqa: E402
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True)
dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NTOK, T, B = 23456, 9000, 1.8e-4
ROWS = {"2000row": [(6, .13), (2, .82), (.6, 2.7), (0, 2.7)], "4500row": [(6, .065), (2, .32), (.6, 1.5), (0, 7.9)]}
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith("s4500_cand|")})
def rmap(th, rows):
    return np.select([th >= rows[0][0], th >= rows[1][0], th >= rows[2][0]], [rows[0][1], rows[1][1], rows[2][1]], rows[3][1])
for pi in (1.0, 0.0):
    for label, rows, m in [("single c", None, 1.0)] + [(f"c_k {k}, m={m:g}", v, m) for k, v in ROWS.items() for m in (1.0, 56.0)]:
        dL = 0.0; band_share = []
        for sd in sides:
            tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
            spec = tau[tau > 0].astype(np.float64); cT = r / NTOK; S = s_p * T / (2 * eta)
            K = 2 * S / (cT * math.sqrt(nm.NU)); Z = 1.5 * T * B
            def zs(th):
                return K / math.sqrt(float((spec / (spec + th) ** 2).sum())) * spec / (spec + th)
            z4 = zs(1e-4 * dmax[sd])
            ns = np.ones_like(spec) if rows is None else rmap(m * z4 / T, rows)
            band_share.append(np.mean(ns == (rows[3][1] if rows else 1)))
            def F(z):
                return float(((1 - pi) * np.exp(-z) - pi * z + ns * z ** 2 * nm.phi(z) / (2 * Z)).sum())
            dL += cT * B / 2 * (F(zs(1e-8 * dmax[sd])) - F(z4))
        print(f"{'Pers' if pi else 'Init'} {label:22s}: delta-removal dL {dL:+.3e} (measured +1.03e-3; ratio {dL / 1.03e-3:.0f}x); share of dirs in lowest-theta band {np.mean(band_share):.3f}", flush=True)
print("CK_ABL_OK")
