"""Null check of the s2_j estimator (metric_score_full.side_basis, Dinv = 1): Gaussian rows with zero mean, spectrum
tau_j ~ j^-1, r = 256 rows, d = 2048, N = 48 batches. Reports band-pooled sum s2 / sum n in tau-rank bands, so any
eigenvector-selection bias of the estimator shows up as a nonzero null.  usage: python null_sim.py"""
import numpy as np
import torch

torch.manual_seed(0)
r, d, N = 256, 2048, 48
tau_true = 1.0 / np.arange(1, d + 1)
sd = torch.tensor(np.sqrt(tau_true / r))
res = []
for rep in range(4):
    M = torch.zeros(d, d, dtype=torch.float64)
    S1 = torch.zeros(r, d, dtype=torch.float64)
    for b in range(N):
        x = torch.randn(r, d, dtype=torch.float64) * sd
        M += x.T @ x
        S1 += x
    M /= N
    ev, V = torch.linalg.eigh(M)
    ev, V = ev.flip(0), V.flip(1)
    gt = S1 / N
    sig_raw = ((gt @ V) ** 2).sum(0)
    nj = (ev - sig_raw) * N / (N - 1)
    s2 = sig_raw - nj / N
    q = np.arange(d) / d
    out = []
    for lo, hi in [(0, .07), (.07, .25), (.25, .78), (.78, 1.0)]:
        m = torch.tensor((q >= lo) & (q < hi))
        out.append(float(s2[m].sum() / nj[m].sum()))
    res.append(out)
    print(rep, ["%+.2e" % o for o in out], "total", "%+.2e" % float(s2.sum() / nj.sum()), flush=True)
print("bands = tau-rank fractions [0,.07) [.07,.25) [.25,.78) [.78,1)")
print("mean", ["%+.2e" % o for o in np.mean(res, 0)], "rep spread (one side)", ["%.1e" % o for o in np.std(res, 0)])
