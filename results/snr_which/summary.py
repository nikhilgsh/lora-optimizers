"""Compact per-regime table: mean over the 3 sides of rms log error vs the oracle's diagonal gains, for SNR measured
on three measuring runs (oracle, y~tau^-0.5, y~tau^-1) at two checkpoints (t = T/10, T/2), plus the run-independent
initial-signal SNR_0 = a_j^T Sig0 a_j / tau_j. Uses snr_which.py (same directory). Usage: python summary.py '<cases json>'
"""
import json
import sys

import numpy as np
import torch

import snr_which as W

cases = json.loads(sys.argv[1])
for c in cases:
    P = W.make(**c["kw"])
    Ys, lr, cap, L0, Lo, gn = W.oracle(P)
    K = W.Kof(P, Ys); zmax = 2 * lr * P["eta"].sum().item() * torch.linalg.eigvalsh(K)[-1].item()
    yo = [torch.einsum("ij,jk,ki->i", V.T, Y, V) for Y, (tau, V) in zip(Ys, P["eig"])]
    slopes = [W.slope(tau, y) for y, (tau, _) in zip(yo, P["eig"])]
    s0 = []
    for s, Js in enumerate(P["J"]):
        tau, V = P["eig"][s]; a = Js @ V
        snr0 = torch.einsum("ij,jk,ki->i", a.T, P["Sig0"], a) / tau
        s0.append((W.best_theta(yo[s], snr0, tau)[0], W.rmslog(yo[s], snr0 / tau), W.slope(tau, snr0)))
    print(f"\n== {c['name']} ==  oracle z_max={zmax:.3g} lr/cap={lr / cap:.3f}  oracle slope (per side) "
          + " ".join(f"{x:+.2f}" for x in slopes)
          + f"  | SNR_0: beta {np.mean([x[2] for x in s0]):+.2f}, rmslog SNR0/(tau+th) {np.mean([x[0] for x in s0]):.3f},"
          f" SNR0/tau {np.mean([x[1] for x in s0]):.3f}")
    print("  run | t/T | z_max(run) | floor share | beta_raw | beta_free | raw/(tau+th) | free/(tau+th) | raw/tau | free/tau")
    for rname, p in (("oracle", None), ("y~tau^-0.5", -0.5), ("y~tau^-1", -1.0)):
        if p is None:
            Yr, lrr = Ys, lr
        else:
            Yr = W.shape_Ys(P, p); lrr, _ = W.tune_lr_fixed(P, Yr)
        for frac in (0.1, 0.5):
            tm = int(frac * P["T_run"])
            me, _, zr = W.measure(P, Yr, lrr, tm)
            agg = []
            for s, (free, flo) in enumerate(me):
                tau = P["eig"][s][0]; y = yo[s]; raw = free + flo
                agg.append([(flo.sum() / raw.sum()).item(), W.slope(tau, raw / tau), W.slope(tau, free / tau),
                            W.best_theta(y, raw / tau, tau)[0], W.best_theta(y, free / tau, tau)[0],
                            W.rmslog(y, raw / tau ** 2), W.rmslog(y, free / tau ** 2)])
            m = np.mean(agg, 0)
            print(f"  {rname} | {frac} | {zr:.3g} | {m[0]:.2f} | {m[1]:+.2f} | {m[2]:+.2f} | {m[3]:.3f} | {m[4]:.3f} | "
                  f"{m[5]:.3f} | {m[6]:.3f}")
