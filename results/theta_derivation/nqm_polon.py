"""Variant V4 of model_checks.py on POLON's own spectra and applied metrics (results/polon_spectra/fx_s<step>_polon.pt).
Rules scored with their stored applied gains y[R] (polon: delta 1e-4; polon_d8: delta 1e-8; I: identity), each
normalized by the run's merged-Frobenius noise norm nu_run * sum tau y^2 = 1 (nu_run = 0.0526, polon ran without
Nesterov), step norm s_p from the file, eta = 1 - t/9000.
  drain : r = omega s_p(t) y kappa, kappa = tau s~/c_T (own-side Fisher, per row), omega = 0.79 (results/repair_z/)
  price : 1/2 * 56 * kappa * V(T)  (coherent law; its total injection is 1.24-1.45x T3/40 cross-fit,
          results/pinched_total/*_xf_inj.json)
  signal: head tau >= 9 theta0 only, saturating P = R (1 - e^{-z}), R = b c_T/(2*56), b = 2.5e-2 (link_L2 head band)
# SPLIT: tau, n and the eigenbasis come from the same 48 B16 noise gradients (fx pass 0); per-batch gradients are not
#   on disk, so they are NOT cross-fit here. b (head SNR) is in-sample in the same sense (link_L2 cache). The noise
#   price (56x, matched to the cross-fit coherent injection) and omega (repair_z, against link_L4's realized gains) are
#   held-out quantities.
usage: python nqm_polon.py <step>"""
import math, sys
import numpy as np
import torch
NT, T, GAM, BL, MP, OMEGA, BH, NU_RUN, NU = 32768, 9000, 0.5772156649, 30, 56.0, 0.79, 2.5e-2, 0.0526, 0.0706
S_T = np.array([0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 4500, 6000, 7500, 8500, 9000])
S_LN = np.array([0, 0, .196, .280, .342, .390, .432, .451, .477, .580, .593, .604, .586, .586])
step = int(sys.argv[1])
d = torch.load(f"/mnt/home/nghosh/lora/results/polon_spectra/fx_s{step}_polon.pt", map_location="cpu", weights_only=False)
eta_s = 1 - step / T
tb = np.arange(0, T, BL) + BL / 2; eta = 1 - tb / T
s_rel = np.exp(np.interp(tb, S_T, S_LN) - np.interp(step, S_T, S_LN))
rules = ["polon", "polon_d8", "I"]
tot = {R: 0.0 for R in rules}; per = {R: [] for R in rules}
for key, s in d["side_stats"]["raw"].items():
    tau = s["tau"].double().numpy(); ok = tau > 0; tau = tau[ok]
    cT = s["r"] / NT; sp_peak = s["s_p"] / eta_s; S = s["s_p"] * T / (2 * eta_s)
    th0 = cT / S * math.sqrt(NU * s["trace"] / (math.log(s["d"]) + GAM))
    R0 = np.where(tau >= 9 * th0, BH * cT / (2 * MP), 0.0)
    for R in rules:
        y = s["y"][R].double().numpy()[:-1][ok] if hasattr(s["y"][R], "numpy") else np.asarray(s["y"][R])[:-1][ok]
        y = np.abs(y); y = y / math.sqrt(NU_RUN * float((tau * y ** 2).sum()))
        V = np.zeros_like(tau); Z = np.zeros_like(tau)
        for k in range(len(tb)):
            g = sp_peak * eta[k] * y; n = tau * s_rel[k]; rd = OMEGA * g * n / cT
            e2 = np.exp(-2 * np.minimum(rd, 50.0))
            geo = np.where(rd > 1e-12, (1 - e2 ** BL) / np.maximum(1 - e2, 1e-300), BL)
            V = V * e2 ** BL + g ** 2 * n * geo; Z += 2 * BL * rd
        L = float((R0 * np.exp(-Z) + 0.5 * MP * tau * s_rel[-1] / cT * V).sum())
        tot[R] += L; per[R].append(L)
dfl = tot["polon_d8"] - tot["polon"]; did = tot["I"] - tot["polon"]
pd = np.array(per["polon_d8"]) - np.array(per["polon"]); pi = np.array(per["I"]) - np.array(per["polon"])
print(f"s{step} polon spectra, {len(pd)} sides: model loss polon {tot['polon']:.4g}, polon_d8 {tot['polon_d8']:.4g}, identity {tot['I']:.4g}")
print(f"   delta 1e-4 -> 1e-8: sum dL {dfl:+.3e} (sides worse {np.mean(pd > 0):.2f}); identity minus delta 1e-4: sum dL {did:+.3e} (sides worse {np.mean(pi > 0):.2f})")
print("NQM_POLON_OK")
