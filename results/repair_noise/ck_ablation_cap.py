"""delta-ablation (1e-4 -> 1e-8) model dL on cand s4500 with results/theta_pers_attrib/ck_ablation.py's harness and the
noise term re-weighted per direction by rho_j = var_law_j / var_lin_j, where var_lin_j / s_p^2 = nu tau_j y_j^2
(y_j = 1/(tau_j + th), normalized by nu sum tau y^2 = 1) and the alternative laws are
  pinched : var = var_lin (rho = 1; own-side Fisher, the m = 1 baseline)
  cap_top : var = s_p^2 / r on the r largest-tau directions, 0 elsewhere (matches T3/40 at 4500/7500; contradicts
            link_L4 chi ~ 1, see README)
  x56     : rho = 56 uniform (the coordinator's per-direction price)
Drain z_j is unchanged (mean-map gain, own-side Fisher kappa). Pers and Init, b = 1.8e-4.
usage: python results/repair_noise/ck_ablation_cap.py"""
import math, sys
import numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")   # bootstrap: NM's phi, not a package
import nm  # noqa: E402
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True)
dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NTOK, T, B = 23456, 9000, 1.8e-4
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith("s4500_cand|")})
for pi in (1.0, 0.0):
    for law in ("pinched", "cap_top", "x56"):
        dL = 0.0
        for sd in sides:
            tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
            spec = tau[tau > 0].astype(np.float64); cT = r / NTOK; S = s_p * T / (2 * eta)
            K = 2 * S / (cT * math.sqrt(nm.NU)); Z = 1.5 * T * B
            order = np.argsort(spec)[::-1]; top = np.zeros(len(spec), bool); top[order[:int(r)]] = True

            def zs(th):
                return K / math.sqrt(float((spec / (spec + th) ** 2).sum())) * spec / (spec + th)

            def rho(th):
                vlin = nm.NU * spec / (spec + th) ** 2 / float(nm.NU * (spec / (spec + th) ** 2).sum())
                if law == "pinched":
                    return np.ones_like(spec)
                if law == "x56":
                    return np.full_like(spec, 56.0)
                return np.where(top, 1.0 / r, 0.0) / vlin

            def F(th):
                z = zs(th)
                return float(((1 - pi) * np.exp(-z) - pi * z + rho(th) * z ** 2 * nm.phi(z) / (2 * Z)).sum())
            dL += cT * B / 2 * (F(1e-8 * dmax[sd]) - F(1e-4 * dmax[sd]))
        print(f"{'Pers' if pi else 'Init'} {law:8s}: delta-removal dL {dL:+.3e} (measured +1.03e-3; ratio {dL / 1.03e-3:+.1f}x)", flush=True)
print("CK_ABL_CAP_OK")
