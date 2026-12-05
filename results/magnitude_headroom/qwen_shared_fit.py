"""Qwen2.5-1.5B / openmath: eta* per rank and horizon, and the joint fit L = g_r + c_r (log S - log S*)^2
(shared S* vs rank-specific), paper diag PoLoRA config (precond product). S̄(t) = mean of
lr * product_tangent_over_lr_median over logged steps <= t. Runs that have not reached t are skipped.
"""
import json, glob
import numpy as np
from scipy import stats
G = {16: ["e2_precond_qwen25_openmath_r16_postfix_h200", "e2_scollapse_qwen25_openmath_r16"],
     32: ["e2_scollapse_qwen25_openmath_r32r128"], 64: ["e2_scollapse_qwen25_openmath_r64"],
     128: ["e2_scollapse_qwen25_openmath_r32r128"],
     256: ["e1_kldiag_qwen_openmath_r256", "e1_kldiag_qwen_openmath_r256_lrext", "e2_precond_qwen25_openmath_r256_postfix_h200"]}
R = {}
for r, gs in G.items():
    for g in gs:
        for f in glob.glob(f"logs/{g}/run_info/logs/log_*.out"):
            cfg = None; a = {}; ev = {}
            for l in open(f):
                if cfg is None and '"event": "config"' in l: cfg = json.loads(l)
                elif '"event": "optim_step"' in l: e = json.loads(l); a[e["step"]] = e["product_tangent_over_lr_median"]
                elif '"event": "eval"' in l: e = json.loads(l); ev[e["step"]] = e["eval_loss"]
            if not cfg or cfg["lora_r"] != r or cfg.get("seed") != 0 or cfg.get("precond") not in (None, "product") or not a: continue
            if not (3e-3 <= cfg["lr"] <= 3e-2): continue
            R.setdefault((r, cfg["lr"]), (a, ev))
ranks = sorted(G)
for T in (1000, 4000, 9000):
    X = {}; eta = {}
    for r in ranks:
        pts = []
        for (rr, lr), (a, ev) in R.items():
            if rr != r or T not in ev: continue
            pts.append((lr, np.log(lr * np.mean([a[k] for k in a if k <= T])), ev[T]))
        pts.sort(); X[r] = np.array([(p[1], p[2]) for p in pts])
        lrs = np.array([p[0] for p in pts]); L = np.array([p[2] for p in pts]); i = int(np.argmin(L))
        lo, hi = max(0, i - 1), min(len(L), i + 2)
        if hi - lo == 3:
            c = np.polyfit(np.log10(lrs[lo:hi]), L[lo:hi], 2); eta[r] = 10 ** (-c[1] / (2 * c[0]))
        else: eta[r] = float("nan")
        eta[(r, "pts")] = [(f"{l:.0e}", round(x, 4)) for l, _, x in pts]
    print(f"T={T}: eta* " + "  ".join(f"r{r}={eta[r]:.2e}" for r in ranks) + "  | ratio to r16 " + " ".join(f"{eta[r]/eta[16]:.2f}" for r in ranks))
    # joint fit
    def shared(ls):
        rss = 0; P = {}
        for r in ranks:
            x, L = X[r][:, 0], X[r][:, 1]; M = np.stack([np.ones_like(x), (x - ls) ** 2], 1)
            coef, *_ = np.linalg.lstsq(M, L, rcond=None); rss += float(((M @ coef - L) ** 2).sum()); P[r] = coef
        return rss, P
    grid = np.linspace(-6, -2.5, 3501); vals = [shared(ls)[0] for ls in grid]; ls = grid[int(np.argmin(vals))]; rA, PA = shared(ls)
    rB = 0; optB = {}
    for r in ranks:
        x, L = X[r][:, 0], X[r][:, 1]; c = np.polyfit(x, L, 2); rB += float(((np.polyval(c, x) - L) ** 2).sum()); optB[r] = np.exp(-c[1] / (2 * c[0]))
    n = sum(len(X[r]) for r in ranks); kA, kB = 2 * len(ranks) + 1, 3 * len(ranks); s2 = rB / max(n - kB, 1)
    F = ((rA - rB) / (kB - kA)) / s2 if n > kB else float("nan"); p = 1 - stats.f.cdf(F, kB - kA, n - kB) if n > kB else float("nan")
    print(f"   n={n}: shared S*={np.exp(ls):.4f} RMS {np.sqrt(rA/n):.5f} | separate S*_r {[round(optB[r],4) for r in ranks]} RMS {np.sqrt(rB/n):.5f} | B vs A F={F:.2f} p={p:.3f}")
    print(f"   curvature c_r/c_16 (shared S*): {[round(PA[r][1]/PA[16][1],2) for r in ranks]}")
