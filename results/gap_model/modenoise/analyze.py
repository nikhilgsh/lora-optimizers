"""Per-mode noise against curvature (mode_noise.py outputs): c_k = n_k / theta_k per Ritz pair and for random vectors,
and the per-step injection 1/2 nu sum_k n_k theta_k of the measured modes against the measured T3/40.
n_k = Var(v_k^T P^1/2 zeta) for one optimizer step's gradient (Cov_seq / 16); theta_k = v_k^T M v_k (Ritz value).
usage: python results/gap_model/modenoise/analyze.py
"""
import json
import os

import numpy as np
import torch

O = os.path.dirname(os.path.abspath(__file__))
D = json.load(open("/mnt/home/nghosh/lora/results/trace_reconcile/doc_count_check.json"))["D_docs"]
SQ = float(np.sqrt(D))
RUNS = {"cand": "lin_cand_lr0.12", "l1": "lin_cand_l1_lr0.12"}
INJ = {("cand", 4500): 3.59e-5, ("l1", 4500): 4.44e-5}       # T3/40, results/decay_split (floor_model.py Table A0)
out = {}
print("Table M1. Per-mode noise ratio c_k = n_k / theta_k (per optimizer step). theta = Ritz value of M = "
      "P^1/2 G P^1/2; resid = Lanczos residual bound / theta (converged if < 0.05); c_rand = mean n / mean Rayleigh over "
      "20 random vectors; c_P = tr(P Cov) / trace (the P-weighted c, full covariance)")
for arm, run in RUNS.items():
    for st in (2000, 4500):
        r = torch.load(f"{O}/{run}_s{st}.pt", weights_only=False)
        # document-count correction: the run used b_seq = 16 slots for 61.6 documents (D = 3.85); theta x sqrt(D),
        # n x sqrt(D) / D, so c_k = n/theta x 1/D and every ratio c_k / c_rand is unchanged
        th, n, res = (np.array(r["theta"]) * SQ, np.array(r["n_ritz"]) * SQ / D,
                      np.array(r["ritz_resid"]) / np.array(r["theta"]))
        r = dict(r, lam_rand=[x * SQ for x in r["lam_rand"]], n_rand=[x * SQ / D for x in r["n_rand"]],
                 trPCov_full=r["trPCov_full"] / SQ, trPCov_kron=r["trPCov_kron"] / SQ)
        c = n / th
        conv = res < 0.05
        c_rand = float(np.mean(r["n_rand"]) / np.mean(r["lam_rand"]))
        nu = r["nu"]
        inj_top20 = 0.5 * nu * float((n[:20] * th[:20]).sum())
        rec = dict(theta=th.tolist(), c=c.tolist(), rel_resid=res.tolist(), c_rand=c_rand, trPCov_full=r["trPCov_full"],
                   trPCov_kron=r["trPCov_kron"], inj_top20=inj_top20, n_converged=int(conv.sum()),
                   c_top20_median=float(np.median(c[:20])), c_top20_wmean=float((n[:20] * th[:20]).sum() / (th[:20] ** 2).sum()),
                   c_21_40_median=float(np.median(c[20:])))
        out[f"{arm}_{st}"] = rec
        print(f"\n{arm} step {st}: converged Ritz {conv.sum()} of {len(th)}; c_rand {c_rand:.3e}; c_top20 median "
              f"{rec['c_top20_median']:.2e}, theta^2-weighted {rec['c_top20_wmean']:.2e}; c_21-40 median "
              f"{rec['c_21_40_median']:.2e}; injection of top 20 = 1/2 nu sum n theta = {inj_top20:.2e}"
              + (f" (measured total T3/40 {INJ[(arm, st)]:.2e})" if (arm, st) in INJ else ""))
        print("  k  theta    resid   c_k/c_rand")
        for k in range(len(th)):
            print(f"  {k + 1:2d} {th[k]:7.3f} {res[k]:7.3f}  {c[k] / c_rand:8.4f}")
json.dump(out, open(f"{O}/summary.json", "w"), indent=1)
print("MODE_NOISE_ANALYZE_OK")
