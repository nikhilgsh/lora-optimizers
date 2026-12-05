"""Merged step size S(t) under a linearly decaying learning rate (PoLoRA, Llama-3.2-1B / OpenMathInstruct-2).

S(t) = eta(t) g(t), with g(t) = product_tangent_over_lr_median (event optim_step): the median over the 112
LoRA pairs of ||B dA + dB A||_F per unit learning rate. Linear decay in eta equals linear decay in S exactly
when g is constant.
Runs: rebuttal_lin0_polora_llama32_openmath_r256 (linear decay to 0, no warmup, 9000 steps, three peak lrs);
for contrast the constant-lr runs at the shared-S optimum, r256 lr 1e-2 and r16 lr 1.7e-2 (sstar_collapse grid).
Output: previews/s_of_t_linear.png
"""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def series(f):
    lr, g = {}, {}
    for line in open(f):
        if '"event": "train_step"' in line:
            e = json.loads(line); lr[e["step"]] = e["lr"]
        elif '"event": "optim_step"' in line:
            e = json.loads(line); g[e["step"]] = e["product_tangent_over_lr_median"]
    steps = [s for s in sorted(g) if s in lr]
    return steps, [lr[s] for s in steps], [g[s] for s in steps]


def peak(f):
    for line in open(f):
        if '"event": "config"' in line:
            return json.loads(line)["lr"]


lin = sorted(glob.glob("logs/rebuttal_lin0_polora_llama32_openmath_r256/run_info/logs/log_*.out"), key=peak)
const = {"r256, constant lr 1e-2": "logs/e1_kldiag_llama32_openmath_r256_bw/run_info/logs/log_1.out",
         "r16, constant lr 1.7e-2": "logs/lrext_kldiag_openmath_r16_g017_bw/run_info/logs/log_0.out"}
cols = ["#1b9e77", "#d95f02", "#7570b3"]

plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12.5, "legend.fontsize": 11})
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)

# (a) g(t): flat => linear eta is linear S
for f, c in zip(lin, cols):
    st, lr, g = series(f)
    ax[0].plot(st, g, color=c, lw=2, label=f"r256, linear decay, peak lr {peak(f):g}")
for (lab, f), ls in zip(const.items(), ["--", ":"]):
    st, lr, g = series(f)
    ax[0].plot(st, g, color="0.35", ls=ls, lw=2, label=lab)
ax[0].set_xlabel("step"); ax[0].set_ylabel("merged step per unit lr, $g$")
ax[0].set_title("Is $g = S/\\eta$ constant?  flat => linear $\\eta$ = linear $S$")
ax[0].set_ylim(0, None)
ax[0].legend(loc="upper right")

# (b) S(t) against the linear-in-S schedule matched on steps >= 2000
for f, c in zip(lin, cols):
    st, lr, g = series(f)
    S = [a * b for a, b in zip(lr, g)]
    late = [(s, v) for s, v in zip(st, S) if s >= 2000]
    T = 9000
    k = sum(v * (1 - s / T) for s, v in late) / sum((1 - s / T) ** 2 for s, _ in late)   # S = k (1 - t/T), LSQ
    ax[1].plot(st, S, color=c, lw=2)
    ax[1].plot([0, T], [k, 0], color=c, ls="--", lw=1.3)
ax[1].set_xlabel("step"); ax[1].set_ylabel("merged step size $S$")
ax[1].set_title("$S(t)$ (solid) vs linear-in-$S$ fit to steps ≥ 2000 (dashed)")
ax[1].set_ylim(0, None); ax[1].set_xlim(0, 9000)

# (c) ratio S / linear fit: 1 => linear in S
for f, c in zip(lin, cols):
    st, lr, g = series(f)
    S = [a * b for a, b in zip(lr, g)]
    late = [(s, v) for s, v in zip(st, S) if s >= 2000]
    k = sum(v * (1 - s / 9000) for s, v in late) / sum((1 - s / 9000) ** 2 for s, _ in late)
    ax[2].plot([s for s in st if s < 8800], [v / (k * (1 - s / 9000)) for s, v in zip(st, S) if s < 8800],
               color=c, lw=2, label=f"peak lr {peak(f):g}")
ax[2].axhline(1, color="k", ls="--", lw=1)
ax[2].set_xlabel("step"); ax[2].set_ylabel("$S$ / linear fit")
ax[2].set_title("Early boost above linear-in-$S$  (1 => linear)")
ax[2].set_ylim(0, None); ax[2].legend(loc="upper right")
fig.savefig("previews/s_of_t_linear.png", dpi=110)
print("saved previews/s_of_t_linear.png")
