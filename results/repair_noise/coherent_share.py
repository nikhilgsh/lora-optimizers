"""Coherent (mean) share of the realized whitened step over the 40 steps 2001..2040, from the random-direction coordinates
y_w (results/flipflop/*_modes.pt; 20 Gaussian directions in Z space). share = (mean_t y)^2 / E_t[y^2], pooled over
directions. Noise-only bias of (mean_t y)^2: Var(mean) = (s2/n)[1 + 2 sum_{k<n} (1 - k/n) rho_k], rho_k from the pooled
centered ACF. The pooled ACF is itself biased low by about -1/n per lag at this n, so lags are summed to K_max with
the Bartlett-style taper and the result is reported for K_max = 5, 10, 20, and for an AR(1) fit rho_k = rho_1^k.
usage: python results/repair_noise/coherent_share.py"""
import numpy as np
import torch

for run in ("lin_cand_lr0.12", "lin_cand_l1_lr0.12"):
    r = torch.load(f"/mnt/home/nghosh/lora/results/flipflop/{run}_modes.pt", weights_only=False)
    for lab, Y in (("random", r["y_random"].numpy()), ("top20 Ritz", r["x_direct"].numpy())):
        n = Y.shape[1]
        m = Y.mean(1); c = Y - m[:, None]; s2 = (c ** 2).mean(1)            # per direction, biased var
        ey2 = (Y ** 2).mean(1)
        acf = np.array([(c[:, k:] * c[:, :n - k]).sum(1).sum() / (c * c).sum(1).sum() for k in range(n)])
        raw = float((m ** 2).sum() / ey2.sum())
        line = f"{run:20s} {lab:10s} n={n} raw share {raw:.3f}; rho1 {acf[1]:+.2f} rho2 {acf[2]:+.2f} rho5 {acf[5]:+.2f}"
        for K in (5, 10, 20):
            f = 1 + 2 * sum((1 - k / n) * acf[k] for k in range(1, K + 1))
            s2u = s2 * n / (n - f)                                          # var debiased for the same correlation
            bias = (s2u / n * f).sum()
            line += f" | K{K}: f {f:.2f} corrected {(float((m ** 2).sum()) - bias) / ey2.sum():+.3f}"
        r1 = acf[1]; f = 1 + 2 * sum((1 - k / n) * r1 ** k for k in range(1, n))
        bias = (s2 * n / (n - f) / n * f).sum()
        line += f" | AR1: f {f:.2f} corrected {(float((m ** 2).sum()) - bias) / ey2.sum():+.3f}"
        print(line)
