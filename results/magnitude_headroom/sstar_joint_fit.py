"""Joint fit of L_r(t; S) = g_r(t) + c_r(t) (log S - log S*_t)^2 across the five Llama-3.2-1B /
openmath ranks, at t in {1000, 4000, 9000}.
S̄_run(t) = mean over logged steps <= t of eta * product_tangent_over_lr_median. Points: eta in
[3e-3, 3e-2]. Models (nested): C = shared S*, shared c; A = shared S*, c_r per rank; B = S*_r and
c_r per rank. Each rank always has its own baseline g_r. F-tests use model B's residual variance.
"""
import json, glob
import numpy as np
from scipy import stats
G = {16: ["e1_kldiag_llama32_openmath_r16r32_bw", "lrext_kldiag_openmath_r16_g017_bw"],
     32: ["e1_kldiag_llama32_openmath_r16r32_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath"],
     64: ["e1_kldiag_llama32_openmath_r64_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath"],
     128: ["e1_kldiag_llama32_openmath_r128_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath"],
     256: ["e1_kldiag_llama32_openmath_r256_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath"]}
R = {}
for r, gs in G.items():
    for g in gs:
        for f in glob.glob(f"logs/{g}/run_info/logs/log_*.out"):
            cfg = None; a = {}; ev = {}
            for l in open(f):
                if cfg is None and '"event": "config"' in l: cfg = json.loads(l)
                elif '"event": "optim_step"' in l: e = json.loads(l); a[e["step"]] = e["product_tangent_over_lr_median"]
                elif '"event": "eval"' in l: e = json.loads(l); ev[e["step"]] = e["eval_loss"]
            if cfg and cfg["lora_r"] == r and cfg.get("max_steps") == 9000 and cfg.get("seed") == 0 and a and 9000 in ev \
               and cfg.get("precond") in (None, "product") and not cfg.get("cw_rebalance_every") and 3e-3 <= cfg["lr"] <= 3e-2:
                R.setdefault((r, cfg["lr"]), (cfg["lr"], a, ev))
ranks = sorted(G)
def data(t):
    X = {}
    for r in ranks:
        pts = []
        for (rr, lr), (_, a, ev) in R.items():
            if rr != r: continue
            s = [a[k] for k in a if k <= t]
            pts.append((np.log(lr * np.mean(s)), ev[t]))
        X[r] = np.array(sorted(pts))
    return X
def fit_shared(X, shared_c):
    best = None
    for ls in np.linspace(-5.5, -2.5, 3001):
        if shared_c:
            cols = []; y = []
            for j, r in enumerate(ranks):
                x, L = X[r][:, 0], X[r][:, 1]
                for xi, Li in zip(x, L):
                    row = np.zeros(len(ranks) + 1); row[j] = 1; row[-1] = (xi - ls) ** 2; cols.append(row); y.append(Li)
            M = np.array(cols); y = np.array(y); coef, *_ = np.linalg.lstsq(M, y, rcond=None); rss = float(((M @ coef - y) ** 2).sum())
        else:
            rss = 0.0
            for r in ranks:
                x, L = X[r][:, 0], X[r][:, 1]
                M = np.stack([np.ones_like(x), (x - ls) ** 2], 1); coef, *_ = np.linalg.lstsq(M, L, rcond=None)
                rss += float(((M @ coef - L) ** 2).sum())
        if best is None or rss < best[0]: best = (rss, ls)
    return best
def fit_separate(X):
    rss = 0.0; opt = {}
    for r in ranks:
        x, L = X[r][:, 0], X[r][:, 1]
        c = np.polyfit(x, L, 2); rss += float(((np.polyval(c, x) - L) ** 2).sum()); opt[r] = float(np.exp(-c[1] / (2 * c[0])))
    return rss, opt
for t in (1000, 4000, 9000):
    X = data(t); n = sum(len(X[r]) for r in ranks)
    rC, sC = fit_shared(X, True); rA, sA = fit_shared(X, False); rB, optB = fit_separate(X)
    kC, kA, kB = len(ranks) + 2, 2 * len(ranks) + 1, 3 * len(ranks)
    s2 = rB / (n - kB)
    F_BA = ((rA - rB) / (kB - kA)) / s2; p_BA = 1 - stats.f.cdf(F_BA, kB - kA, n - kB)
    F_AC = ((rC - rA) / (kA - kC)) / s2; p_AC = 1 - stats.f.cdf(F_AC, kA - kC, n - kB)
    print(f"t={t:5d} n={n}  resid sd (model B) = {np.sqrt(s2):.5f}")
    print(f"   C shared S*,c : RMS {np.sqrt(rC/n):.5f}  S*={np.exp(sC):.4f}")
    print(f"   A shared S*   : RMS {np.sqrt(rA/n):.5f}  S*={np.exp(sA):.4f}")
    print(f"   B separate    : RMS {np.sqrt(rB/n):.5f}  S*_r={ {r: round(v,4) for r,v in optB.items()} }")
    print(f"   B vs A (rank-specific optimum): F={F_BA:.2f} p={p_BA:.3f} | A vs C (rank-specific curvature): F={F_AC:.2f} p={p_AC:.3f}")


# ── curvature ratios under the shared-S* model, and the doubly-normalized collapse ──
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
def fit_A_params(X, ls):
    out = {}
    for r in ranks:
        x, L = X[r][:, 0], X[r][:, 1]
        M = np.stack([np.ones_like(x), (x - ls) ** 2], 1); (g, c), *_ = np.linalg.lstsq(M, L, rcond=None)
        out[r] = (g, c)
    return out
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6)); cm = plt.get_cmap("viridis")
print("\ncurvature c_r under shared S* (model A), and ratio to r=16:")
for k, t in enumerate((1000, 4000, 9000)):
    X = data(t); _, ls = fit_shared(X, False); P = fit_A_params(X, ls)
    print(f"   t={t:5d}: " + "  ".join(f"r{r}: c={P[r][1]:.4f} ({P[r][1]/P[16][1]:.2f}x)" for r in ranks))
    xs = np.linspace(-1.3, 1.3, 50); axes[k].plot(xs, xs ** 2, "k--", lw=1, label="(log S − log S*)²")
    for j, r in enumerate(ranks):
        x, L = X[r][:, 0], X[r][:, 1]; g, c = P[r]
        axes[k].plot(x - ls, (L - g) / c, "-o", ms=4, color=cm(j / 4), label=f"r={r}")
    axes[k].set_title(f"step {t}: (L − g_r) / c_r, shared S* = {np.exp(ls):.4f}", fontsize=9)
    axes[k].set_xlabel("log S − log S*"); axes[k].set_ylabel("rescaled excess loss"); axes[k].set_ylim(-0.3, 2.2)
axes[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
fig.tight_layout(); fig.savefig("previews/sstar_normalized_collapse.png", dpi=130, bbox_inches="tight")
