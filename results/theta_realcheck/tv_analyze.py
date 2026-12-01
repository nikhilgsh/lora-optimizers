"""Part 1 table from tv_s4500_cand_{a3,pl}.json (tv_real.py). Reference = best of the K-block optima per side (min over
K in {5, 10}, which also bounds the fixed shape since K = 1 is inside K = 5). Excess = L_rule / L_ref - 1.
Pooled = sum over sides of L_rule / sum of L_ref - 1 (the subsample's total final loss); median and q90 over sides.
usage: python tv_analyze.py"""
import json
import os

import numpy as np

O = "/mnt/home/nghosh/lora/results/theta_realcheck"
RULES = ["fixed", "tv5", "tv10", "myo_norm", "myo_fam", "myo_const", "cand"]
for curv in ("a3", "pl"):
    f = f"{O}/tv_s4500_cand_{curv}.json"
    if not os.path.exists(f):
        print(f"{curv}: missing"); continue
    r = json.load(open(f))
    S = r["sides"]
    ref = np.array([min(s["tv5"]["L"], s["tv10"]["L"], s["fixed"]["L"]) for s in S])
    print(f"== curvature {curv}: {len(S)} sides; total final loss of the subsample, best TV: {ref.sum():.4e}")
    print("   unconverged (loss drop over last 100 evals > 1e-6):",
          {R: sum(s[R].get("drop_last100", 0) > 1e-6 for s in S) for R in ("fixed", "tv5", "tv10")},
          " iteration cap hit:", {R: sum(s[R]["nit"] >= 1000 for s in S) for R in ("fixed", "tv5", "tv10")})
    print(f"   {'rule':10s} {'pooled':>9s} {'median':>9s} {'q90':>9s} {'max':>9s}")
    for R in RULES:
        L = np.array([s[R]["L"] for s in S])
        e = L / ref - 1
        print(f"   {R:10s} {100 * (L.sum() / ref.sum() - 1):8.3f}% {100 * np.median(e):8.3f}% "
              f"{100 * np.quantile(e, .9):8.3f}% {100 * e.max():8.3f}%")
    edge = sum(s[R]["edge"] for s in S for R in ("myo_fam", "myo_const"))
    print(f"   theta0 grid edge hits (myo_fam/myo_const): {edge}")
    ef = {}
    for s in S:
        ef.setdefault(f"{s['module']}.{s['side']}", []).append(s["fixed"]["L"] / min(s["tv5"]["L"], s["tv10"]["L"]) - 1)
    print("   fixed-shape excess by stratum (median %): " +
          ", ".join(f"{k} {100 * np.median(v):.2f}" for k, v in sorted(ef.items())))
    g = [(s["tv5"]["L"] - s["tv10"]["L"]) / s["tv10"]["L"] for s in S]
    print(f"   K=5 -> K=10 further gain: median {100 * np.median(g):.3f}%, max {100 * max(g):.3f}%")
    th = np.array([s["myo_norm"]["theta_eta"] for s in S])
    print("   myo_norm theta*eta/eta0 at t=0,2250,4500,6750,8500,8999 (median over sides, rel. to t=0): " +
          " ".join(f"{x:.2f}" for x in np.median(th / th[:, :1], 0)))
print("TV_ANALYZE_OK")
