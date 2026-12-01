"""Old (maxiter 1000) vs convergence rerun (tv_s4500_cand_{curv}_conv.json, maxiter 6000) of tv_real.py.
Definitions as tv_analyze.py: per side, ref = min(L_fixed, L_tv5, L_tv10) of the SAME run; excess = L_rule/ref - 1;
pooled = sum_sides L_rule / sum_sides ref - 1; median, q90 over the 42 sides. Extra columns:
  ref_best = min over BOTH runs of (fixed, tv5, tv10) per side (best known TV optimum); excess vs ref_best.
  abs224 = pooled excess fraction x sum_sides ref x 224/42 (loss units, scaled to all 224 sides).
Cap hit = nit >= maxiter of that run; unconverged = loss drop over the last 100 evals > 1e-6 (tv_real.py drop_last100).
usage: python tv_analyze_conv.py"""
import json
import os

import numpy as np

O = "/mnt/home/nghosh/lora/results/theta_realcheck"
R3 = ("fixed", "tv5", "tv10")
for curv in ("a3", "pl"):
    runs = {}
    for nm, f, cap in (("old", f"tv_s4500_cand_{curv}.json", 1000), ("new", f"tv_s4500_cand_{curv}_conv.json", 6000)):
        if os.path.exists(f"{O}/{f}"):
            r = json.load(open(f"{O}/{f}"))
            runs[nm] = ({s["key"]: s for s in r["sides"]}, r.get("maxiter", cap))
    if "new" not in runs:
        print(f"{curv}: conv run missing"); continue
    keys = sorted(runs["new"][0])
    best = np.array([min(runs[n][0][k][R]["L"] for n in runs for R in R3) for k in keys])
    print(f"== {curv}: {len(keys)} sides")
    for nm, (S, cap) in runs.items():
        ref = np.array([min(S[k][R]["L"] for R in R3) for k in keys])
        cnt = {R: (sum(S[k][R]["nit"] >= cap for k in keys), sum(S[k][R].get("drop_last100", 0) > 1e-6 for k in keys)) for R in R3}
        print(f"  [{nm} maxiter {cap}] sum ref {ref.sum():.5e}  (cap hit, unconverged): " + ", ".join(f"{R} {c}" for R, c in cnt.items()))
        print(f"   {'rule':6s} {'pooled':>8s} {'median':>8s} {'q90':>8s} | vs best-known ref: {'pooled':>8s} {'median':>8s} | abs224")
        for R in R3:
            L = np.array([S[k][R]["L"] for k in keys])
            e, eb = L / ref - 1, L / best - 1
            pe = L.sum() / ref.sum() - 1
            print(f"   {R:6s} {100*pe:7.3f}% {100*np.median(e):7.3f}% {100*np.quantile(e,.9):7.3f}% |"
                  f"                    {100*(L.sum()/best.sum()-1):7.3f}% {100*np.median(eb):7.3f}% | {pe*ref.sum()*224/42:.3e}")
    So, Sn = runs["old"][0], runs["new"][0]
    for R in R3:
        d = np.array([So[k][R]["L"] / Sn[k][R]["L"] - 1 for k in keys])
        print(f"  {R}: old/new - 1 median {100*np.median(d):.3f}%, max {100*d.max():.3f}%, min {100*d.min():.3f}%")
    secs = np.array([Sn[k]["secs"] for k in keys])
    print(f"  new run: side secs median {np.median(secs):.0f}, max {secs.max():.0f}")
print("TV_ANALYZE_CONV_OK")
