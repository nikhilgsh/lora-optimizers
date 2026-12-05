"""Paired Phi-vs-candidate split of the loss gap over the SAME 40 B16 batches (cf_dir.py, seed 21, batch b <-> iterate b).
Per batch b: Lbar_b = L(w̄)_b, Lit_b = L(w_{b mod 40})_b, F_b = Lit_b - Lbar_b (fluctuation cost); attn/mlp parts too.
Reported: mean and SE over batches per side, and the paired difference cand - Phi with its paired SE.
usage: python pair.py <phi cf_dir.pt> <cand cf_dir.pt> <phi json> <cand json> <out json>"""
import json
import sys

import torch

P = torch.load(sys.argv[1], weights_only=False)["LV"]
C = torch.load(sys.argv[2], weights_only=False)["LV"]
qp, qc = json.load(open(sys.argv[3]))["quadratic"], json.load(open(sys.argv[4]))["quadratic"]
n = P["bar"].numel()


def stat(x):
    return {"mean": x.mean().item(), "se": (x.std() / n ** 0.5).item()}


Q = {"L_bar": lambda d: d["bar"], "L_iter": lambda d: d["iter"], "fluct": lambda d: d["iter"] - d["bar"],
     "fluct_attn": lambda d: d["attn"] - d["bar"], "fluct_mlp": lambda d: d["mlp"] - d["bar"]}
out = {"n_batches": n}
for k, f in Q.items():
    out[k] = {"phi": stat(f(P)), "cand": stat(f(C)), "cand_minus_phi": stat(f(C) - f(P))}
out["gn_half_q_osc"] = {k: {"phi": qp[k]["half_q_osc"], "cand": qc[k]["half_q_osc"]}
                        for k in ("all", "attn", "mlp", "A_only", "B_only", "AB_cross")}
out["gn_q_step"] = {k: {"phi": qp[k]["q_step"], "cand": qc[k]["q_step"]}
                    for k in ("all", "attn", "mlp", "A_only", "B_only", "AB_cross")}
json.dump(out, open(sys.argv[5], "w"), indent=1)
for k in Q:
    o = out[k]
    print(f"{k:11s} phi {o['phi']['mean']:.5f}±{o['phi']['se']:.5f}  cand {o['cand']['mean']:.5f}±{o['cand']['se']:.5f}"
          f"  cand-phi {o['cand_minus_phi']['mean']:+.5f}±{o['cand_minus_phi']['se']:.5f}")
for nm in ("gn_half_q_osc", "gn_q_step"):
    for k, v in out[nm].items():
        print(f"{nm:14s} {k:9s} phi {v['phi']:.3e}  cand {v['cand']:.3e}")
