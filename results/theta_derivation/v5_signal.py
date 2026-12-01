"""Variant V5 signal side on POLON's spectra (results/polon_spectra/fx_s<step>_polon.pt): saturating head signal
L_sig = sum_head R e^{-z}, R = b c_T/(2*56), b = 2.5e-2 above 9 theta0, z = sum_t 2 omega s_p(t) y kappa(t),
kappa = tau s~/c_T (own-side Fisher), omega = 0.79 (results/repair_z/). Rules polon, polon_d8, I with their stored gains,
normalized by nu_run sum tau y^2 = 1 (nu_run = 0.0526). The noise side of V5 is the whole-network cross-fit L_noise of
results/m_spectrum/ (added in model_checks.py).
# SPLIT: tau, eigenbasis and b are in-sample (same 48 noise gradients; per-batch gradients not on disk).
usage: python v5_signal.py <step>"""
import math, sys
import numpy as np
import torch
NT, T, GAM, BL, OMEGA, BH, NU_RUN, NU = 32768, 9000, 0.5772156649, 30, 0.79, 2.5e-2, 0.0526, 0.0706
S_T = np.array([0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 4500, 6000, 7500, 8500, 9000])
S_LN = np.array([0, 0, .196, .280, .342, .390, .432, .451, .477, .580, .593, .604, .586, .586])
step = int(sys.argv[1])
d = torch.load(f"/mnt/home/nghosh/lora/results/polon_spectra/fx_s{step}_polon.pt", map_location="cpu", weights_only=False)
eta_s = 1 - step / T; tb = np.arange(0, T, BL) + BL / 2; eta = 1 - tb / T
s_rel = np.exp(np.interp(tb, S_T, S_LN) - np.interp(step, S_T, S_LN))
rules = ["polon", "polon_d8", "I"]; tot = {R: 0.0 for R in rules}; res = 0.0
for key, s in d["side_stats"]["raw"].items():
    tau = s["tau"].double().numpy(); ok = tau > 0; tau = tau[ok]
    cT = s["r"] / NT; sp_peak = s["s_p"] / eta_s; S = s["s_p"] * T / (2 * eta_s)
    th0 = cT / S * math.sqrt(NU * s["trace"] / (math.log(s["d"]) + GAM))
    R0 = np.where(tau >= 9 * th0, BH * cT / (2 * 56.0), 0.0); res += R0.sum()
    for R in rules:
        y = np.abs(np.asarray(s["y"][R], dtype=np.float64)[:-1][ok]); y /= math.sqrt(NU_RUN * float((tau * y ** 2).sum()))
        Z = sum(2 * BL * OMEGA * sp_peak * eta[k] * y * tau * s_rel[k] / cT for k in range(len(tb)))
        tot[R] += float((R0 * np.exp(-Z)).sum())
print(f"s{step} V5 signal: reservoir {res:.4g} nats; remaining signal loss polon {tot['polon']:.4g}, polon_d8 {tot['polon_d8']:.4g}, identity {tot['I']:.4g}")
print(f"   signal dL(d8 - polon) {tot['polon_d8'] - tot['polon']:+.3e}; signal dL(identity - polon) {tot['I'] - tot['polon']:+.3e}")
print("V5_SIGNAL_OK")
