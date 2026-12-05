"""Across sides: fit the derived per-side (myopic, R1) raw θ to θ ∝ (tr T)^x · d^(−y) (log-linear least squares, per
state). Spectral form predicts x = 1, y = 1/2; amplitude form predicts x = 1/2, y ≈ 0 (at fixed σ̄ c_T / ε̄).
Data: the s{2000,4500}_{cand,l1} units (the derived R1 θ is stored only there), meta.rule_info.R1, side_stats.raw. usage: python results/theta_form_test/fit.py"""
import numpy as np, torch
O = "/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full"
for t in ("s2000_cand", "s2000_l1", "s4500_cand", "s4500_l1"):
    try:
        u = torch.load(f"{O}/{t}.pt", weights_only=False)
    except FileNotFoundError:
        continue
    ri = u["meta"].get("rule_info", {}).get("R1")
    if not ri:
        print(t, "no R1 rule_info"); continue
    th, tr, d = [], [], []
    for key, inf in ri.items():
        if inf["theta"] <= 0: continue
        s = u["side_stats"]["raw"][key]
        th.append(inf["theta"]); tr.append(s["trace"]); d.append(s["d"])
    th, tr, d = map(lambda a: np.array(a, float), (th, tr, d))
    X = np.c_[np.ones_like(th), np.log(tr), -np.log(d)]
    coef, *_ = np.linalg.lstsq(X, np.log(th), rcond=None)
    res = np.log(th) - X @ coef
    def spread(pred):  # q90/q10 of derived/predicted after one free constant
        r = np.log(th) - pred; r -= r.mean(); e = np.exp(r); return np.quantile(e, .9) / np.quantile(e, .1)
    print(f"{t}: n {len(th)}  x {coef[1]:.2f}  y {coef[2]:.2f}  free-fit spread {np.exp(np.quantile(res,.9)-np.quantile(res,.1)):.1f}"
          f" | spectral (x=1,y=.5) spread {spread(np.log(tr)-.5*np.log(d)):.1f}  amplitude (x=.5,y=0) spread {spread(.5*np.log(tr)):.1f}")
