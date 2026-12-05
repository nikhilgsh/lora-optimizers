"""Is cumulative merged movement C(t) = sum_{s<t} S(s) the natural training clock?

S(s) = eta * product_tangent_over_lr_median (median-layer ||B dA + dB A||_F per step), logged every
100 steps; C(t) integrates it (x100 per sample). Llama-3.2-1B / openmath paper-config runs.
Left: eval loss vs step; right: vs C(t). Top: each rank at the grid eta nearest its eta*; bottom:
all etas at r=64. Loss shown minus the best final loss at that rank.
"""
import json, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
            if cfg and cfg["lora_r"] == r and cfg.get("max_steps") == 9000 and cfg.get("seed") == 0 and a and 9000 in ev:
                R.setdefault((r, cfg["lr"]), (cfg["lr"], a, ev))
def clock(lr, a, steps):
    s = np.array(sorted(a)); S = lr * np.array([a[k] for k in s])
    C = np.concatenate([[0], np.cumsum(S * 100)])        # C at steps 0, 100, 200, ...
    grid = np.concatenate([[0], s])
    return np.interp(steps, grid, C)
best = {r: min(v[2][9000] for (rr, _), v in R.items() if rr == r) for r in G}
near = {16: 0.017, 32: 0.017, 64: 0.017, 128: 0.01, 256: 0.01}
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
cm = plt.get_cmap("viridis")
for j, r in enumerate(sorted(G)):
    lr, a, ev = R[(r, near[r])]
    st = np.array(sorted(k for k in ev if k >= 250)); L = np.array([ev[k] for k in st]) - best[r]
    axes[0, 0].plot(st, L, color=cm(j / 4), label=f"r={r}, η={lr:g}")
    axes[0, 1].plot(clock(lr, a, st), L, color=cm(j / 4), label=f"r={r}, η={lr:g}")
lrs = sorted(lr for (rr, lr) in R if rr == 64 and 3e-3 <= lr <= 1e-1)
for j, lr in enumerate(lrs):
    _, a, ev = R[(64, lr)]
    st = np.array(sorted(k for k in ev if k >= 250)); L = np.array([ev[k] for k in st]) - best[64]
    col = plt.get_cmap("plasma")(j / max(len(lrs) - 1, 1))
    axes[1, 0].plot(st, L, color=col, label=f"η={lr:g}")
    axes[1, 1].plot(clock(lr, a, st), L, color=col, label=f"η={lr:g}")
for i in range(2):
    for k in range(2):
        ax = axes[i, k]; ax.set_yscale("log"); ax.set_ylim(3e-4, 0.2)
        ax.set_ylabel("eval loss − best final at that rank")
        ax.set_xlabel("training step" if k == 0 else "cumulative merged movement C(t) = Σ S")
    axes[i, 1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
axes[0, 0].set_title("each rank at η nearest η*", fontsize=10); axes[0, 1].set_title("same, against C(t)", fontsize=10)
axes[1, 0].set_title("r = 64, all η", fontsize=10); axes[1, 1].set_title("same, against C(t)", fontsize=10)
fig.tight_layout(); fig.savefig("previews/c_clock.png", dpi=130, bbox_inches="tight")
# quantitative: C at which each trajectory first reaches (best + 0.01) and (best + 0.003)
for thr in (0.03, 0.01, 0.003):
    rows = []
    for r in sorted(G):
        lr, a, ev = R[(r, near[r])]; st = sorted(k for k in ev if k >= 250)
        hit = next((k for k in st if ev[k] - best[r] <= thr), None)
        rows.append((r, hit, None if hit is None else float(clock(lr, a, [hit])[0])))
    print(f"ranks, first step / C with loss <= best+{thr}:", [(r, h, None if c is None else round(c, 1)) for r, h, c in rows])
    rows = []
    for lr in lrs:
        _, a, ev = R[(64, lr)]; st = sorted(k for k in ev if k >= 250)
        hit = next((k for k in st if ev[k] - best[64] <= thr), None)
        rows.append((lr, hit, None if hit is None else float(clock(lr, a, [hit])[0])))
    print(f"   r=64 etas, first step / C with loss <= best+{thr}:", [(lr, h, None if c is None else round(c, 1)) for lr, h, c in rows])
