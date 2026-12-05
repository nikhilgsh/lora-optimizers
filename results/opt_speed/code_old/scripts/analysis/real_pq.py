"""Real-model counterpart of the toy's S* = P/(2Q): from the fp32 loss-probe runs at eta*, per step
a = 4 dl(1/2) - dl(1) (first-order loss change along the applied step), b = 2 (dl(1) - 2 dl(1/2)) (second order),
S = lr * median over pairs of merged_tangent_over_lr. P = -mean(a)/S̄ (gain per unit step), Q = mean(b)/S̄^2
(cost per unit step^2), over the whole run and over steps < / >= 1000.
Usage: python scripts/analysis/real_pq.py [group ...]"""
import glob, json, statistics, sys
import numpy as np
groups = sys.argv[1:] or ["e3_fp32probe_polora_full_r16", "e3_fp32probe_polora_full_r256",
                          "e3_fp32probe_polora_quarter_r16", "e3_fp32probe_polora_quarter_r256", "e3_fp32probe_adamw_full_r256"]
for g in groups:
    for f in glob.glob(f"logs/{g}/run_info/logs/log_*.out"):
        a, b, S, cfg = [], [], {}, None
        for line in open(f):
            if not line.startswith("{"):
                continue
            d = json.loads(line); e = d.get("event")
            if e == "config":
                c = d.get("_cli_args", d); cfg = (c["lora_r"], c["lr"], c["grad_accum_steps"])
            elif e == "loss_delta":
                h, o = d["delta_half_mean"], d["delta_mean"]; a.append((d["step"], 4 * h - o)); b.append((d["step"], 2 * (o - 2 * h)))
            elif e == "merged_step":
                S[d["step"]] = d["lr"] * statistics.median(d["merged_tangent_over_lr"])
        for lo, hi, name in [(0, 10 ** 9, "whole"), (0, 1000, "<1000"), (1000, 10 ** 9, ">=1000")]:
            aa = [x for s, x in a if lo <= s < hi and s in S]; bb = [x for s, x in b if lo <= s < hi and s in S]
            ss = [S[s] for s, _ in a if lo <= s < hi and s in S]
            if not aa:
                continue
            Sb = np.mean(ss); P = -np.mean(aa) / Sb; Q = np.mean(bb) / Sb ** 2
            print(f"{g:34s} r={cfg[0]:<4} lr={cfg[1]:<7} ga{cfg[2]} {name:7s} n={len(aa):3d} S̄={Sb:.4g} P={P:.4g} Q={Q:.4g} "
                  f"P/2Q={P / (2 * Q):.4g} (/S̄ {P / (2 * Q) / Sb:.2f}) gain/cost={P / (Q * Sb):.2f}")
