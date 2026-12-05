"""Learning rate that realizes a prescribed merged-step schedule S(t) (PoLoRA, Llama-3.2-1B / OpenMathInstruct-2).

Under --cw_step_schedule the optimizer rescales every pair's step by one multiplier m_t so that the median merged step
equals S(t); the effective learning rate is eta(t) = base_lr * m_t (event step_schedule). Panel (a): eta per unit S
for the 20k-step constant-S runs (three S per rank). Panel (b): S(t) and the realized eta(t) of the round-1
stable-then-decay runs r1_d3a_r16 (c=0.4, p=0.75, S0=0.083) and r1_d4a_r256 (c=0.5, p=0.75, S0=0.117).
Output: previews/eta_for_S.png
"""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def sched(f):
    base, out = None, {}
    for line in open(f):
        if base is None and '"event": "config"' in line:
            base = json.loads(line)["lr"]
        elif '"event": "step_schedule"' in line:
            e = json.loads(line)
            if e.get("target"):
                out[e["step"]] = (e["target"], e["multiplier"])
    st = sorted(out)
    return st, [out[s][0] for s in st], [base * out[s][1] for s in st]


col = {16: "#1b9e77", 256: "#7570b3", 64: "#d95f02"}
ls = {"0.0255": ":", "0.036": "-", "0.051": "--"}
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12.5, "legend.fontsize": 10.5})
fig, ax = plt.subplots(1, 3, figsize=(17, 5.0), constrained_layout=True)

for f in sorted(glob.glob("results/assumption_tests/long_run/train_r*_S0.0*[0-9].log")):
    tag = f.split("train_")[1][:-4]
    r = int(tag.split("_")[0][1:]); S = tag.split("_S")[1]
    st, tgt, eta = sched(f)
    ax[0].plot(st, [e / t for e, t in zip(eta, tgt)], color=col[r], ls=ls[S], lw=1.8, label=f"r{r}, S = {S}")
ax[0].set_xlabel("step"); ax[0].set_ylabel(r"learning rate per unit $S$,  $\eta/S$")
ax[0].set_title(r"$\eta$ needed to hold $S$ fixed  (flat => $\eta \propto S$)")
ax[0].set_ylim(0, None); ax[0].legend(loc="lower right", ncol=2)

runs = {16: glob.glob("results/s_sched/r1_d3a_r16_*.out"), 256: glob.glob("results/s_sched/r1_d4a_r256_*.out")}
for r, fs in runs.items():
    if not fs:
        continue
    st, tgt, eta = sched(fs[0])
    ax[1].plot(st, tgt, color=col[r], lw=2, label=f"r{r}")
    ax[2].plot(st, eta, color=col[r], lw=2, label=f"r{r}")
ax[1].set_xlabel("step"); ax[1].set_ylabel("merged step size $S$")
ax[1].set_title("Prescribed $S(t)$: stable, then decay (round-1 runs)")
ax[1].set_ylim(0, None); ax[1].legend(loc="upper right")
ax[2].set_xlabel("step"); ax[2].set_ylabel(r"realized learning rate $\eta$")
ax[2].set_title(r"Realized $\eta(t)$ for that $S(t)$")
ax[2].set_ylim(0, None); ax[2].legend(loc="upper right")
fig.savefig("previews/eta_for_S.png", dpi=110)
print("saved previews/eta_for_S.png")
