"""Rank transfer of the learning rate, DiMuon vs PoLoRA, matched setting.

Llama-3.2-1B / OpenMathInstruct-2, cosine lr schedule, no warmup, 9000 steps, seed 0,
alpha = r, packed_v1.1. Optimizers: dimuon-lora, kl-diag-polar-lora (PoLoRA).
Loaded with lora_playground.loader.load_runs. One panel per optimizer; x = peak lr
(the cosine schedule's starting lr); y = final eval loss at step 9000 on one broken
axis (r16 above, r256 below, same loss per inch). Dashed: r256's best lr.
Usage: python scripts/analysis/dimuon_polora_transfer_plot.py
"""
import collections

import matplotlib.pyplot as plt
import numpy as np
from ml_utils.rootdir import setup_root

from lora_playground.loader import load_runs

ROOT = setup_root(__file__)
OPTS = {"dimuon-lora": "DiMuon", "kl-diag-polar-lora": "PoLoRA"}


def load():
    res = collections.defaultdict(dict)
    where = {"model_name": "meta-llama/Llama-3.2-1B", "lora_r": [16, 256],
             "lr_scheduler_type": "cosine", "max_steps": 9000, "optimizer": list(OPTS),
             "warmup_steps": 0, "seed": 0}
    for cfg, ev in load_runs(where=where):
        if "openmath" not in str(cfg.get("data_dir")):
            continue
        assert cfg["lora_alpha"] == cfg["lora_r"], cfg["lora_alpha"]
        fin = [e for e in ev if e.get("step") == 9000 and "eval_loss" in e
               and e.get("event", "eval") == "eval"]
        if fin:
            res[(cfg["optimizer"], cfg["lora_r"])].setdefault(cfg["lr"], fin[-1]["eval_loss"])
    return {k: (np.array(sorted(v)), np.array([v[x] for x in sorted(v)])) for k, v in res.items()}


def main():
    data = load()
    colors = {256: "#1f77b4", 16: "#d62728"}
    span = 0.0
    for opt in OPTS:
        for r in (16, 256):
            lr, L = data[(opt, r)]
            span = max(span, np.sort(L)[min(4, len(L) - 1)] - L.min())
    span *= 1.2
    fig = plt.figure(figsize=(9.0, 4.2))
    gs = fig.add_gridspec(2, 2, hspace=0.06, wspace=0.28)
    for j, (opt, name) in enumerate(OPTS.items()):
        top = fig.add_subplot(gs[0, j])
        bot = fig.add_subplot(gs[1, j], sharex=top)
        lr256, L256 = data[(opt, 256)]
        tuned = lr256[np.argmin(L256)]
        for ax, r in ((top, 16), (bot, 256)):
            lr, L = data[(opt, r)]
            ax.plot(lr, L, "-o", ms=4, color=colors[r], label=f"r{r}")
            b = int(np.argmin(L))
            ax.plot([lr[b]], [L[b]], "*", ms=12, color=colors[r], mec="white", mew=0.5,
                    zorder=5)
            lo = L.min() - 0.05 * span
            ax.set_ylim(lo, lo + span)
            ax.axvline(tuned, ls="--", lw=1, color="0.4")
            ax.tick_params(axis="y", labelsize=8)
            ax.legend(loc="upper left", frameon=False, fontsize=8)
        top.spines["bottom"].set_visible(False)
        bot.spines["top"].set_visible(False)
        top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        k = dict(color="k", clip_on=False, lw=1)
        for x in (0, 1):
            top.plot([x - 0.012, x + 0.012], [-0.02, 0.02], transform=top.transAxes, **k)
            bot.plot([x - 0.012, x + 0.012], [0.98, 1.02], transform=bot.transAxes, **k)
        bot.set_xscale("log")
        ticks = [0.001, 0.003, 0.01, 0.03, 0.1]
        bot.set_xticks(ticks, [f"{t:g}" for t in ticks])
        bot.xaxis.set_minor_formatter(plt.NullFormatter())
        bot.set_xlabel(r"peak lr $\eta$ (cosine, 9000 steps)", fontsize=9)
        top.set_title(f"{name}; dashed: r256's best lr", fontsize=9)
    fig.text(0.04, 0.5, "final eval loss (step 9000)", rotation=90, va="center")
    out = ROOT / "previews/dimuon_polora_rank_transfer.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
