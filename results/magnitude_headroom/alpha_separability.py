"""Is PoLoRA's merged response separable, alpha_r(t) = a_r b(t)?

alpha_r(t) = median-layer ||B dA + dB A||_F / eta (logged product_tangent_over_lr_median, every
100 steps), Llama-3.2-1B / openmath paper-config runs. Plotted: alpha_r(t) / alpha_16(t) at a
fixed eta = 1e-2, and at each rank's grid point nearest its eta* (r16: 1.7e-2, else 1e-2 / 1.7e-2).
Flat ratios mean one static rank correction transfers the whole realized-step schedule.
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
A = {}
for r, gs in G.items():
    for g in gs:
        for f in glob.glob(f"logs/{g}/run_info/logs/log_*.out"):
            cfg = None; a = {}
            for l in open(f):
                if cfg is None and '"event": "config"' in l: cfg = json.loads(l)
                elif '"event": "optim_step"' in l: e = json.loads(l); a[e["step"]] = e["product_tangent_over_lr_median"]
            if cfg and cfg["lora_r"] == r and cfg.get("max_steps") == 9000 and cfg.get("seed") == 0 and a:
                A.setdefault((r, cfg["lr"]), a)
near = {16: 0.017, 32: 0.017, 64: 0.017, 128: 0.01, 256: 0.01}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
cmap = plt.get_cmap("viridis")
for k, (title, pick) in enumerate((("fixed η = 1e-2", lambda r: 0.01), ("η nearest each rank's η*", lambda r: near[r]))):
    ref = A[(16, pick(16))]
    for j, r in enumerate(sorted(G)):
        a = A[(r, pick(r))]
        steps = sorted(s for s in a if s in ref and s >= 100)
        ratio = np.array([a[s] / ref[s] for s in steps])
        axes[k].plot(steps, ratio, color=cmap(j / 4), label=f"r={r}")
        late = ratio[np.array(steps) >= 1000]
        print(f"{title:28s} r={r:4d}: ratio @100={ratio[0]:.2f} @1000={ratio[steps.index(1000)]:.2f} "
              f"@4000={ratio[steps.index(4000)]:.2f} @8900={ratio[steps.index(8900)]:.2f}  "
              f"steps>=1000: max/min={late.max()/late.min():.3f}")
    axes[k].set_title(title, fontsize=10); axes[k].set_xlabel("training step")
    axes[k].set_ylabel("α_r(t) / α_16(t)"); axes[k].set_ylim(0.9, 2.1)
axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
fig.tight_layout(); fig.savefig("previews/alpha_separability.png", dpi=130, bbox_inches="tight")
