"""Real-model premise of the toy result: is per-direction persistent signal s2_j structured beyond what tau_j predicts?
Data: results/link_L2/cache.npz (per side, T-eigendirections: tau, noise n, debiased signal s2 = sig - n/nb; sc holds nb).
Per side and tau-band (quantiles of log tau): excess variance of SNR_j = s2_j/n_j over its sampling variance 2/nb
(chi-square of a mean of nb draws), and the share of side signal Sum s2_j carried by the top 1% / 5% of directions.
Excess variance >> 0 within bands = signal concentrated in directions tau does not single out (the toy's mechanism)."""
import numpy as np
C = np.load("results/link_L2/cache.npz")
states = sorted({k.split("|")[0] for k in C.keys()})
for st in states:
    keys = sorted({"|".join(k.split("|")[:3]) for k in C.keys() if k.startswith(st + "|")})
    ex, top1, top5, nsd, ov = [], [], [], [], []
    for k in keys:
        tau, n, s2, sc = C[k + "|tau"], C[k + "|n"], C[k + "|s2"], C[k + "|sc"]
        nb, r = sc[6], sc[5]; ok = n > 0; tau, n, s2 = tau[ok], n[ok], s2[ok]
        snr = s2 / n; samp = 2.0 / (nb * nb * r)   # var of s2/n under zero signal: sum over r rows of (row mean)^2, each var n_row/nb
        k1 = max(1, len(s2) // 100); top_s = set(np.argsort(-s2)[:k1]); top_t = set(np.argsort(-tau)[:k1]); ov.append(len(top_s & top_t) / k1)
        q = np.quantile(np.log(tau), np.linspace(0, 1, 9))
        for i in range(8):
            m = (np.log(tau) >= q[i]) & (np.log(tau) <= q[i + 1])
            if m.sum() < 30: continue
            ex.append(np.var(snr[m]) / samp)
        s = np.clip(s2, 0, None); srt = np.sort(s)[::-1]; tot = srt.sum()
        if tot > 0:
            top1.append(srt[: max(1, len(s) // 100)].sum() / tot); top5.append(srt[: max(1, len(s) // 20)].sum() / tot)
    ex = np.array(ex)
    print(f"{st}: sides {len(keys)}  within-band var(SNR)/sampling var: median {np.median(ex):.2f} [q10 {np.quantile(ex,.1):.2f}, q90 {np.quantile(ex,.9):.2f}]"
          f"  | signal share top1% {np.median(top1):.2f}, top5% {np.median(top5):.2f} | top1% signal dirs that are top1% tau: {np.median(ov):.2f}")
print("REAL_SIGNAL_STRUCTURE_DONE")
