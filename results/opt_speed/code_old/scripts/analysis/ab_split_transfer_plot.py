"""Rank transfer of DiMuon's step-size knob: S0 vs effective learning rate.

Llama-3.2-1B / OpenMathInstruct-2, DiMuon (per-factor split), linear-in-S schedule,
4000 steps, MI300X. r256 runs: results/ab_split/pf_{lo,mid,hi,xhi}.out;
r16 runs: results/ab_split/xfer_r16_*.out.

Rows r256, r16. Left: final eval loss at step 4000 against S0.
Right: the same against the mean effective learning rate lr * multiplier
(multiplier from the first `step_schedule` event, step 100: the peak).
Dashed line: r256's tuned value. Usage: python scripts/analysis/ab_split_transfer_plot.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
RES = ROOT / "results/ab_split"
SIGMA = 0.0017

RUNS = {
    256: {"lo": 0.0382, "mid": 0.054, "hi": 0.0764, "xhi": 0.108},
    16: {"lo": 0.0382, "mid": 0.054, "hi": 0.0764, "q1": 0.0909, "xhi": 0.108,
         "q3": 0.1284, "x2hi": 0.1527},
}


def read(path):
    loss, mult, lr = None, [], None
    for line in open(path):
        if '"event": "eval"' in line:
            e = json.loads(line)
            if e["step"] == 4000:
                loss = e["eval_loss"]
        elif '"step_schedule"' in line:
            e = json.loads(line)
            if "multiplier" in e:
                mult.append((e["step"], e["multiplier"]))
        elif lr is None and '"event": "train_step"' in line:
            lr = json.loads(line)["lr"]
    # peak effective lr: lr * multiplier at the first logged step (100); the multiplier
    # falls monotonically after it in every run
    first_step, first_mult = min(mult)
    assert first_step == 100, first_step
    return loss, lr * first_mult


def main():
    data = {}
    for r, runs in RUNS.items():
        rows = []
        for name, s0 in runs.items():
            f = RES / (f"pf_{name}.out" if r == 256 else f"xfer_r16_{name}.out")
            loss, eta = read(f)
            rows.append((s0, eta, loss))
        rows.sort()
        a = np.array(rows)
        data[r] = {"S0": a[:, 0], "eta": a[:, 1], "loss": a[:, 2]}

    colors = {256: "#1f77b4", 16: "#d62728"}
    # Two panels (x = S0, x = eta), one y scale. The ranks differ in loss level by ~0.05
    # against ~0.005 of variation each, so the y axis is broken: r16 above, r256 below,
    # both segments with the same loss-per-inch.
    fig = plt.figure(figsize=(9.0, 4.2))
    gs = fig.add_gridspec(2, 2, hspace=0.06, wspace=0.28)
    cols = [("S0", r"$S_0$ (merged step norm at $t=0$)", [0.04, 0.06, 0.08, 0.1, 0.15]),
            ("eta", r"peak $\eta$ (DiMuon lr $\times$ schedule multiplier at step 100)",
             [0.005, 0.01, 0.02, 0.03])]
    span = max(d["loss"].max() - d["loss"].min() for d in data.values()) * 1.15
    for j, (key, xlabel, ticks) in enumerate(cols):
        top = fig.add_subplot(gs[0, j])
        bot = fig.add_subplot(gs[1, j], sharex=top)
        tuned = data[256][key][list(RUNS[256].values()).index(0.0764)]
        for ax, r in ((top, 16), (bot, 256)):
            d = data[r]
            ax.plot(d[key], d["loss"], "-o", ms=4, color=colors[r], label=f"r{r}")
            b = int(np.argmin(d["loss"]))
            ax.plot([d[key][b]], [d["loss"][b]], "*", ms=12, color=colors[r],
                    mec="white", mew=0.5, zorder=5)
            lo = d["loss"].min() - 0.05 * span
            ax.set_ylim(lo, lo + span)
            ax.axvline(tuned, ls="--", lw=1, color="0.4")
            ax.tick_params(axis="y", labelsize=8)
            ax.legend(loc="upper right", frameon=False, fontsize=8)
        top.spines["bottom"].set_visible(False)
        bot.spines["top"].set_visible(False)
        top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        k = dict(transform=top.transAxes, color="k", clip_on=False, lw=1)
        for x in (0, 1):
            top.plot([x - 0.012, x + 0.012], [-0.02, 0.02], **k)
            bot.plot([x - 0.012, x + 0.012], [0.98, 1.02], **dict(k, transform=bot.transAxes))
        bot.set_xscale("log")
        bot.set_xticks(ticks, [f"{t:g}" for t in ticks])
        bot.xaxis.set_minor_formatter(plt.NullFormatter())
        bot.set_xlabel(xlabel, fontsize=9)
        if j == 0:
            fig.text(0.04, 0.5, "final eval loss (step 4000)", rotation=90, va="center")
        top.set_title(r"dashed: r256's tuned $S_0$" if key == "S0" else
                      r"dashed: r256's tuned $\eta$", fontsize=9)
    out = ROOT / "previews/ab_split_rank_transfer.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main()
