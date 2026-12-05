"""Lag loss of the top modes (bending-valley test): per Ritz mode i of M at steps 2000 and 4500, both arms,
s_i = v_i^T P^1/2 g_bar (g_bar = mean of the 128 held-out per-sequence gradients; mode_noise.py's proj_mean), the
unbiased square s_i^2 - Var_seq,i / n (Var_seq,i = b_seq n_i from the same 128 projections; the per-sequence
projections were not saved, so no split-half estimate), and l_i = s_i^2 / (2 theta_i), the loss of sitting s_i/theta_i
away from mode i's minimum. Document-count correction: s^2 x sqrt(D) and theta x sqrt(D), so l_i is unchanged.
usage: python results/gap_model/modenoise/lag.py
"""
import json
import os

import numpy as np
import torch

O = os.path.dirname(os.path.abspath(__file__))
D = json.load(open("/mnt/home/nghosh/lora/results/trace_reconcile/doc_count_check.json"))["D_docs"]
SQ = float(np.sqrt(D))
RUNS = {"cand": "lin_cand_lr0.12", "l1": "lin_cand_l1_lr0.12"}
out = {}
print("Table L1. Lag loss of the measured modes (nats). conv = Ritz pairs with relative residual < 0.05 among the top K; "
      "sum_l = sum over those of l_i = s_i^2 / (2 theta_i) with s_i^2 noise-debiased; raw = without debiasing; "
      "z/s = |s_i| / SE(s_i) median over the converged top modes")
for st in (2000, 4500):
    for K in (10, 20):
        row = {}
        for arm, run in RUNS.items():
            r = torch.load(f"{O}/{run}_s{st}.pt", weights_only=False)
            th = np.array(r["theta"]) * SQ
            res = np.array(r["ritz_resid"]) / np.array(r["theta"])
            s2_raw = np.array(r["proj_mean"][:len(th)]) ** 2 * SQ
            var_mean = np.array(r["n_ritz"]) * r["b_seq"] / r["n_seq"] * SQ    # Var_seq / n, same correction as s^2
            s2 = s2_raw - var_mean
            sel = (np.arange(len(th)) < K) & (res < 0.05) & (th > 0)
            l = s2 / (2 * th)
            row[arm] = dict(n=int(sel.sum()), sum_l=float(l[sel].sum()), sum_l_raw=float((s2_raw / (2 * th))[sel].sum()),
                            snr=float(np.median(np.sqrt(s2_raw[sel] / var_mean[sel]))), l=l[sel].tolist())
        out[f"{st}_top{K}"] = row
        c, l1 = row["cand"], row["l1"]
        print(f"step {st} top {K}: cand n={c['n']} sum_l {c['sum_l']:.3e} (raw {c['sum_l_raw']:.3e}, z/s {c['snr']:.1f}) | "
              f"l1 n={l1['n']} sum_l {l1['sum_l']:.3e} (raw {l1['sum_l_raw']:.3e}, z/s {l1['snr']:.1f}) | "
              f"l1/cand {l1['sum_l'] / c['sum_l']:.2f}")
json.dump(out, open(f"{O}/lag.json", "w"), indent=1)
print("LAG_OK")
