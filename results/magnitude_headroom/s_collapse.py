"""Does final loss collapse across rank when plotted against the realized merged step S instead of eta?

S per run = time average over logged steps of eta * product_tangent_over_lr_median, i.e. the
median-layer ||B dA + dB A||_F per step. Loss is shifted by each rank's best grid loss.
For each (workload, rank) a parabola in log x is fit to the 3 points around the minimum (x = eta
or S); reported: vertex and curvature in each coordinate, and their spread across ranks.
"""
import json, glob, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SETS = {
 "Llama-3.2-1B / openmath": {16: ["e1_kldiag_llama32_openmath_r16r32_bw", "lrext_kldiag_openmath_r16_g017_bw", "e1_kldiag_llama32_openmath_r16_lrext_bw"],
                             32: ["e1_kldiag_llama32_openmath_r16r32_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath", "lrext_kldiag_openmath_r32to256_1e-1_bw"],
                             64: ["e1_kldiag_llama32_openmath_r64_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath", "lrext_kldiag_openmath_r32to256_1e-1_bw"],
                             128: ["e1_kldiag_llama32_openmath_r128_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath", "lrext_kldiag_openmath_r32to256_1e-1_bw"],
                             256: ["e1_kldiag_llama32_openmath_r256_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath", "lrext_kldiag_openmath_r32to256_1e-1_bw"]},
 "Qwen2.5-1.5B / openmath": {16: ["e2_precond_qwen25_openmath_r16_postfix_h200"],
                             256: ["e1_kldiag_qwen_openmath_r256", "e1_kldiag_qwen_openmath_r256_lrext", "e2_precond_qwen25_openmath_r256_postfix_h200"]},
 "OLMo-2-1B / opc": {64: ["e1_sanity_kldiag_olmo_opc_r64_blackwell"], 256: ["e1_kldiag_olmo_opc_r256_bw"]},
}

def load(groups, r):
    pts = {}
    for g in groups:
        for f in glob.glob(f"logs/{g}/run_info/logs/log_*.out"):
            cfg = None; fin = None; S = []
            for l in open(f):
                if cfg is None and '"event": "config"' in l: cfg = json.loads(l)
                elif '"event": "optim_step"' in l: S.append(json.loads(l)["product_tangent_over_lr_median"])
                elif '"event": "eval"' in l and '"step": 9000' in l: fin = json.loads(l)["eval_loss"]
            if not cfg or fin is None or not S or cfg["lora_r"] != r: continue
            if cfg.get("precond") not in (None, "product") or cfg.get("beta1") != 0.9 or cfg.get("curvature_beta") != 0.99 \
               or cfg.get("seed") != 0 or not cfg.get("cw_nesterov") or cfg.get("cw_rebalance_every") or cfg.get("max_steps") != 9000:
                continue
            pts.setdefault(cfg["lr"], (fin, cfg["lr"] * float(np.mean(S))))
    return sorted((lr, L, S) for lr, (L, S) in pts.items())

def vertex(x, y):
    i = int(np.argmin(y))
    if i in (0, len(y) - 1): return float("nan"), float("nan")
    c = np.polyfit(np.log10(x[i-1:i+2]), y[i-1:i+2], 2)
    return 10 ** (-c[1] / (2 * c[0])), c[0]

fig, axes = plt.subplots(len(SETS), 2, figsize=(10, 3.2 * len(SETS)), squeeze=False)
summary = {}
for row, (name, rs) in enumerate(SETS.items()):
    cmap = plt.get_cmap("viridis")
    summary[name] = {}
    for j, (r, groups) in enumerate(sorted(rs.items())):
        P = load(groups, r)
        lr = np.array([p[0] for p in P]); L = np.array([p[1] for p in P]); S = np.array([p[2] for p in P])
        dL = L - L.min(); col = cmap(j / max(len(rs) - 1, 1))
        for ax, x in ((axes[row, 0], lr), (axes[row, 1], S)):
            ax.plot(x, dL, "-o", color=col, ms=4, label=f"r={r}")
            b = int(np.argmin(dL)); ax.plot([x[b]], [0], "*", ms=12, color=col, mec="white", mew=0.5, zorder=5)
        summary[name][r] = dict(eta_star=vertex(lr, L)[0], S_star=vertex(S, L)[0],
                                curv_eta=vertex(lr, L)[1], curv_S=vertex(S, L)[1],
                                points=[(float(a), round(float(b), 4), round(float(c), 4)) for a, b, c in P])
    for k, lab in ((0, "learning rate η"), (1, "realized step S (median-layer ‖ΔW‖_F, time-avg)")):
        ax = axes[row, k]; ax.set_xscale("log"); ax.set_ylim(-0.002, 0.03); ax.set_xlabel(lab)
        ax.set_ylabel("final loss − best at that rank"); ax.set_title(name, fontsize=9)
    axes[row, 1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
fig.tight_layout()
fig.savefig("previews/s_collapse.png", dpi=130, bbox_inches="tight")
for name, d in summary.items():
    es = [v["eta_star"] for v in d.values()]; ss = [v["S_star"] for v in d.values()]
    ce = [v["curv_eta"] for v in d.values()]; cs = [v["curv_S"] for v in d.values()]
    print(f"{name}: eta* {['%.2e'%x for x in es]} spread {max(es)/min(es):.2f} | S* {['%.4f'%x for x in ss]} spread {max(ss)/min(ss):.2f}")
    print(f"      curvature in log10 eta {['%.3f'%x for x in ce]} | in log10 S {['%.3f'%x for x in cs]}")
json.dump(summary, open("results/magnitude_headroom/s_collapse.json", "w"), indent=1)
