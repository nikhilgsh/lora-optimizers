"""(1) Is the across-layer spread of the merged step rank-stable (so global S ∝ median S)?
(2) At matched time-averaged realized step S̄, do eval-loss trajectories vs STEP collapse across rank?

S̄ per run = time average of eta * product_tangent_over_lr_median. For a target S̄, each rank's
trajectory is interpolated (linear in log S̄) between its two runs bracketing the target, eval by eval.
Llama-3.2-1B / openmath, paper-config runs. Loss shown raw (not rank-shifted) and rank-shifted.
"""
import json, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
G = {16: ["e1_kldiag_llama32_openmath_r16r32_bw", "lrext_kldiag_openmath_r16_g017_bw", "e1_kldiag_llama32_openmath_r16_lrext_bw"],
     32: ["e1_kldiag_llama32_openmath_r16r32_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath", "lrext_kldiag_openmath_r32to256_1e-1_bw"],
     64: ["e1_kldiag_llama32_openmath_r64_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath", "lrext_kldiag_openmath_r32to256_1e-1_bw"],
     128: ["e1_kldiag_llama32_openmath_r128_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath", "lrext_kldiag_openmath_r32to256_1e-1_bw"],
     256: ["e1_kldiag_llama32_openmath_r256_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath", "lrext_kldiag_openmath_r32to256_1e-1_bw"]}
R = {}
for r, gs in G.items():
    for g in gs:
        for f in glob.glob(f"logs/{g}/run_info/logs/log_*.out"):
            cfg = None; med = []; mx = []; mn = []; ev = {}
            for l in open(f):
                if cfg is None and '"event": "config"' in l: cfg = json.loads(l)
                elif '"event": "optim_step"' in l:
                    e = json.loads(l); med.append(e["product_tangent_over_lr_median"]); mx.append(e["product_tangent_over_lr_max"]); mn.append(e["product_tangent_over_lr_min"])
                elif '"event": "eval"' in l: e = json.loads(l); ev[e["step"]] = e["eval_loss"]
            if cfg and cfg["lora_r"] == r and cfg.get("max_steps") == 9000 and cfg.get("seed") == 0 and med and 9000 in ev \
               and cfg.get("precond") in (None, "product") and not cfg.get("cw_rebalance_every"):
                R.setdefault((r, cfg["lr"]), dict(S=cfg["lr"] * np.mean(med), spread_hi=np.mean(np.array(mx) / np.array(med)),
                                                  spread_lo=np.mean(np.array(mn) / np.array(med)), ev=ev))
print("(1) layer spread of S (time-avg), at eta = 1e-2:  max/median, min/median")
for r in sorted(G):
    d = R[(r, 0.01)]; print(f"   r={r:4d}: {d['spread_hi']:.2f}  {d['spread_lo']:.3f}")
steps = [250 * k for k in range(1, 37)]
def traj_at(r, S_target):
    runs = sorted((v["S"], lr, v["ev"]) for (rr, lr), v in R.items() if rr == r)
    for (s0, l0, e0), (s1, l1, e1) in zip(runs, runs[1:]):
        if s0 <= S_target <= s1:
            w = (np.log(S_target) - np.log(s0)) / (np.log(s1) - np.log(s0))
            return np.array([(1 - w) * e0[t] + w * e1[t] for t in steps]), (l0, l1, w)
    return None, None
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
cm = plt.get_cmap("viridis")
print("(2) matched-S trajectories: spread across ranks of eval loss at steps 1000/4000/9000")
for k, St in enumerate((0.015, 0.029, 0.06)):
    ax = axes[k]; finals = []
    L = {}
    for j, r in enumerate(sorted(G)):
        tr, info = traj_at(r, St)
        if tr is None: print(f"   S={St}: r={r} outside grid"); continue
        L[r] = tr; ax.plot(steps, tr, color=cm(j / 4), label=f"r={r}")
    ax.set_title(f"matched S̄ = {St}", fontsize=10); ax.set_xlabel("training step"); ax.set_ylabel("eval loss")
    ax.set_ylim(0.35, 0.62)
    idx = {s: steps.index(s) for s in (1000, 4000, 9000)}
    print(f"   S̄={St}: " + "  ".join(f"step {s}: [{', '.join(f'{L[r][i]:.4f}' for r in sorted(L))}]" for s, i in idx.items()))
axes[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
fig.tight_layout(); fig.savefig("previews/matched_s.png", dpi=130, bbox_inches="tight")
