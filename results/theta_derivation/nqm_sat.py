"""Variant V2 of model_checks.py: saturating head signal with the price/drain split.
Per direction j of one side (cand spectra, time-varying NQM H(t) = s(t) H0 as nqm_theta.py):
  noise : drain r = s_p(t) y kappa_d, kappa_d = tau s~/c_T (m_drain = 1); price 1/2 kappa_p V(T), kappa_p = 56 kappa_d
  signal: head (tau >= 9 theta0) only, P_j = R_j (1 - e^{-z_j}), z_j = sum_t 2 s_p(t) y_j kappa_d(t),
          reservoir R_j = b c_T / (2 m_s): the measured head gradient energy b n over the curvature m_s kappa_d.
          m_s = 56 (the marginal curvature); the realized-drop bound (head_bound.log) requires m_s >= 8.6.
  L(theta) = sum_j [R_j e^{-z_j} + 1/2 kappa_p V_j(T)]  (band and tail: no signal)
usage: python nqm_sat.py <state> [stride] [omega]"""
import math, sys
import numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")   # bootstrap: NM helpers, not a package
import nm  # noqa: E402
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True)
dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NT, T, MP, MS, GAM, BL, BH = 32768, 9000, 56.0, 56.0, 0.5772156649, 30, 2.5e-2
S_T = np.array([0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 4500, 6000, 7500, 8500, 9000])
S_LN = np.array([0, 0, .196, .280, .342, .390, .432, .451, .477, .580, .593, .604, .586, .586])
st = sys.argv[1]; stride = int(sys.argv[2]) if len(sys.argv) > 2 else 3
OMEGA = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0   # results/repair_z: drain gain factor omega_s (median 0.79)
t_state = int(st[1:5]); tb = np.arange(0, T, BL) + BL / 2; eta = 1 - tb / T
s_rel = np.exp(np.interp(tb, S_T, S_LN) - np.interp(t_state, S_T, S_LN))
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith(st + "|")})[::stride]
LG = np.linspace(-8, 8, 49)
dfl, did, arg = [], [], []
for sd in sides:
    tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, et = C[sd + "|sc"]
    tau = tau[tau > 0].astype(np.float64); cT = r / NT; sp_peak = s_p / et
    th0 = cT / (s_p * T / (2 * et)) * math.sqrt(nm.NU * trT / (math.log(int(d)) + GAM))
    R = np.where(tau >= 9 * th0, BH * cT / (2 * MS), 0.0)
    ths = np.concatenate([th0 * 10.0 ** (LG / 2), [1e-4 * dmax[sd], 1e-8 * dmax[sd], np.inf]])
    Y = np.empty((len(ths), len(tau)))
    for i, th in enumerate(ths):
        y = np.ones_like(tau) if not np.isfinite(th) else 1 / (tau + th)
        Y[i] = y / math.sqrt(nm.NU * float((tau * y ** 2).sum()))
    V = np.zeros_like(Y); Z = np.zeros_like(Y)
    for k in range(len(tb)):
        g = sp_peak * eta[k] * Y; n = tau * s_rel[k]; rd = OMEGA * g * n / cT
        e2 = np.exp(-2 * np.minimum(rd, 50.0))
        geo = np.where(rd > 1e-12, (1 - e2 ** BL) / np.maximum(1 - e2, 1e-300), BL)
        V = V * e2 ** BL + g ** 2 * n * geo
        Z += 2 * BL * rd
    L = (R * np.exp(-Z) + 0.5 * MP * tau * s_rel[-1] / cT * V).sum(1)
    ng = len(LG); i = int(np.argmin(L[:ng]))
    arg.append(0 if i == 0 else (2 if i == ng - 1 else 1))
    dfl.append(L[ng + 1] - L[ng]); did.append(L[ng + 2] - L[ng])
k = 224 / len(sides); a = np.array(arg)
print(f"{st} V2 omega={OMEGA} n={len(sides)} (x{k:.2f} to 224 sides): delta 1e-4 -> 1e-8: sum dL {np.sum(dfl) * k:+.3e} "
      f"(sides worse {np.mean(np.array(dfl) > 0):.2f}); identity minus delta 1e-4: sum dL {np.sum(did) * k:+.3e} "
      f"(sides worse {np.mean(np.array(did) > 0):.2f}); grid argmin lower/interior/upper {np.mean(a==0):.2f}/{np.mean(a==1):.2f}/{np.mean(a==2):.2f}")
print("NQM_SAT_OK")
