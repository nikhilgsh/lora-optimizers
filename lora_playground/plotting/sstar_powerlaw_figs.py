"""Figures for the power-law account of the rank dependence of the best merged step size
(docs/notes/sstar_rank_invariance.md; notebooks/sstar_collapse.ipynb, Figures 1-4).

Reads results/real_river/sstar_powerlaw_fit.json (scripts/analysis/sstar_powerlaw_fit.py) and the constant-S grid
logs through lora_playground.sstar_powerlaw. Each panel title states the test and what a pass looks like.
"""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np

from lora_playground import sstar_powerlaw as sp
from lora_playground.plotting.sstar_mechanism_figs import RC, RCOL

MODELS = {"llama": "Llama-3.2-1B", "qwen": "Qwen2.5-0.5B"}


class Data:
    def __init__(self, root=".."):
        self.root = root
        self.fit = json.load(open(os.path.join(root, "results/real_river/sstar_powerlaw_fit.json")))
        self.grid = sp.observed_grid(root)
        self.observed = {int(r): s for r, s in self.fit["observed_sstar"].items()}


def _rank_axis(ax, ranks):
    ax.set_xscale("log", base=2); ax.set_xticks(ranks, [f"r{r}" for r in ranks]); ax.minorticks_off(); ax.set_xlabel("rank")


def _rank_legend(fig, ranks):
    h = [plt.Line2D([], [], color=RCOL[r], marker="o", ls="-", label=f"r{r}") for r in ranks]
    fig.legend(handles=h, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)


def _curves(ax, points):
    """Loss against S per rank with a parabola in ln S, star at its minimum. Returns {rank: S*}."""
    sstar = {}
    for r, (S, L) in points.items():
        s0, (c2, c1, c0) = sp.parabola_sstar(S, L); sstar[r] = s0
        xs = np.exp(np.linspace(np.log(S.min()), np.log(S.max()), 100))
        q = lambda x: c0 + c1 * np.log(x) + c2 * np.log(x) ** 2
        ax.plot(S, L, "o", color=RCOL[r]); ax.plot(xs, q(xs), "-", color=RCOL[r])
        ax.plot([s0], [q(s0)], "*", ms=14, color=RCOL[r], mec="white", mew=0.5, zorder=5)
    ax.set_xscale("log"); ax.set_ylabel("eval loss")
    return sstar


def fixed_lr_points(t):
    """Fixed learning-rate grid (sstar_collapse.load_grid, 9000-step runs) read at step t: S-bar = mean merged step
    over steps <= t, loss = eval loss at t."""
    from lora_playground import sstar_collapse as sc
    X = sc.collapse_points(sc.load_grid(), t)
    return {r: (np.exp(v[:, 0]), v[:, 1]) for r, v in X.items()}


def fig_observation(D, num=1):
    """(a) fixed learning rate, 9000 steps; (b) S held constant, 2000 steps; (c) S* relative to its r16 value against
    rank for both, and for the fixed learning-rate runs read at step 2000, which separates the horizon from the way
    S is set. Legend labels carry the fitted exponent of S* in rank."""
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(13, 9.5), constrained_layout=True)
        gs = fig.add_gridspec(2, 2)
        ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
        s9 = _curves(ax[0], fixed_lr_points(9000))
        ax[0].set_xlabel(r"mean step size $\bar S$"); ax[0].set_title("(a) fixed learning rate, step 9000")
        s2c = _curves(ax[1], D.grid)
        ax[1].set_xlabel("step size $S$"); ax[1].set_title("(b) $S$ held constant, step 2000")
        s2f = {r: sp.parabola_sstar(S, L)[0] for r, (S, L) in fixed_lr_points(2000).items()}
        ranks = sorted(s9); lr_ = np.log(ranks)
        for sv, lab, st, c in ((s9, "fixed learning rate, step 9000 (a)", "o-", "tab:blue"),
                               (s2f, "fixed learning rate, step 2000 (same runs as a)", "s-", "tab:orange"),
                               (s2c, "$S$ held constant, step 2000 (b)", "^-", "tab:red")):
            v = np.array([sv[r] for r in ranks]); e = np.polyfit(lr_, np.log(v), 1)[0]
            ax[2].plot(ranks, v / v[0], st, color=c, lw=2, ms=8, label=f"{lab}:  $S^* \\propto r^{{{e:+.3f}}}$")
        ax[2].axhline(1, ls="--", color="gray", lw=1)
        _rank_axis(ax[2], ranks); ax[2].set_ylim(0, 1.4); ax[2].set_ylabel("$S^*$ / $S^*$ at r16")
        ax[2].legend(loc="lower center", frameon=False, fontsize=12)
        ax[2].set_title("(c) Is $S^*$ independent of rank? yes => on the dashed line")
        _rank_legend(fig, ranks)
        fig.suptitle(f"Figure {num}. Llama-3.2-1B: eval loss against step size, and its minimum $S^*$ against rank")
    return fig


LOSS_RESOLUTION = 0.0002   # |Lbar| difference between two repeats of one configuration (Llama r16, S=0.036) on two GPU types


def fig_parts(D, delta=LOSS_RESOLUTION, num=2):
    """Test of the power-law model (1). Rows: floor collapse, mean-path collapse, measured / model.

    Collapse: under (1), F / r^alpha = cF S^nu and (Lbar - L0(r)) / r^beta = cL S^-kappa for every rank, so all ranks
    fall on one line. Ratio row: each measured part divided by its model value; error bars are +-delta in loss
    (sqrt(2) delta for F, a difference of two losses).
    """
    with plt.rc_context(RC):
        fig, ax = plt.subplots(3, 2, figsize=(12, 12), constrained_layout=True)
        ranks_all = set()
        for j, k in enumerate(MODELS):
            f = D.fit[k]; rows = np.array(f["rows"]); L0 = {int(r): v for r, v in f["L0"].items()}
            xs = np.exp(np.linspace(np.log(rows[:, 1].min()) - 0.1, np.log(rows[:, 1].max()) + 0.1, 50))
            ax[0, j].plot(xs, np.exp(f["lncF"] + f["nu"] * np.log(xs)), "-", color="gray", lw=1.5, zorder=1)
            ax[1, j].plot(xs, np.exp(f["lncL"] - f["kappa"] * np.log(xs)), "-", color="gray", lw=1.5, zorder=1)
            for r in sorted({int(x) for x in rows[:, 0]}):
                ranks_all.add(r); m = rows[:, 0] == r; S = rows[m, 1]; Lb = rows[m, 2]; F = rows[m, 3]
                exc = Lb - L0[r]
                mF = np.exp(f["lncF"] + f["alpha"] * np.log(r) + f["nu"] * np.log(S))
                mL = np.exp(f["lncL"] + f["beta"] * np.log(r) - f["kappa"] * np.log(S))
                ax[0, j].plot(S, F / r ** f["alpha"], "o-", color=RCOL[r], lw=0.8)
                ax[1, j].plot(S, exc / r ** f["beta"], "o-", color=RCOL[r], lw=0.8)
                ax[2, j].errorbar(S * 0.985, F / mF, yerr=np.sqrt(2) * delta / mF, fmt="o", color=RCOL[r], capsize=2)
                ax[2, j].errorbar(S * 1.015, exc / mL, yerr=delta / mL, fmt="s", color=RCOL[r], mfc="white", capsize=2)
            for i in range(3):
                ax[i, j].set_xscale("log"); ax[i, j].set_xlabel("step size $S$")
            for i in range(2):
                ax[i, j].set_yscale("log")
            ax[2, j].axhline(1, ls="--", color="gray", lw=1); ax[2, j].set_ylim(0, 2)
            ax[0, j].set_ylabel(r"$F\,/\,r^{\alpha}$"); ax[1, j].set_ylabel(r"$(\bar L - L_0(r))\,/\,r^{\beta}$")
            ax[2, j].set_ylabel("measured / model")
            ax[0, j].set_title(f"{MODELS[k]}: floor, $\\alpha$ = {f['alpha']:+.2f}, $\\nu$ = {f['nu']:.2f}")
            ax[1, j].set_title(f"{MODELS[k]}: mean path, $\\beta$ = {f['beta']:+.2f}, $\\kappa$ = {f['kappa']:.2f}")
            ax[2, j].set_title(f"{MODELS[k]}: circles floor, squares mean path")
        _rank_legend(fig, sorted(ranks_all))
        fig.suptitle(f"Figure {num}. Does model (1) hold? yes => rows 1-2: all ranks on the gray line; row 3: on the dashed line")
    return fig


def fig_exponents(D, num=3):
    """nu and kappa fitted per rank, against the shared values."""
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
        for j, (key, sym) in enumerate((("nu", r"$\nu$"), ("kappa", r"$\kappa$"))):
            for k, ls, c in (("llama", "-", "k"), ("qwen", "--", "gray")):
                pr = {int(r): v[key] for r, v in D.fit[k]["per_rank"].items()}
                ax[j].plot(list(pr), list(pr.values()), "o" + ls, color=c, label=MODELS[k])
                ax[j].axhline(D.fit[k][key], ls=":", color=c, lw=1)
            _rank_axis(ax[j], sorted(D.observed)); ax[j].set_ylim(0, None)
            ax[j].set_ylabel(sym + " fitted at one rank")
            ax[j].set_title(f"Is {sym} the same at every rank? yes => on the dotted line")
        ax[1].legend(loc="lower right", frameon=False)
        fig.suptitle(f"Figure {num}. Exponents in $S$ fitted per rank; dotted: the shared fit of Figure 2")
    return fig


def fig_prediction(D, num=4):
    """S* from the model against the observed S*."""
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
        ranks = sorted(D.observed); obs = np.array([D.observed[r] for r in ranks])
        mod = np.array([D.fit["llama"]["sstar"][str(r)] for r in ranks])
        ax[0].plot(ranks, obs, "o-", color="k", label="observed (Figure 1b)")
        ax[0].plot(ranks, mod, "s--", color="gray", label="model (3)")
        ax[0].set_ylim(0, 1.25 * obs.max()); ax[0].set_ylabel("$S^*$"); ax[0].legend(loc="lower left", frameon=False)
        ax[0].set_title("(a) $S^*$ against rank")
        ax[1].plot(ranks, mod / obs, "o-", color="k"); ax[1].axhline(1, ls="--", color="gray", lw=1)
        ax[1].set_ylim(0, 1.5); ax[1].set_ylabel("model / observed")
        ax[1].set_title("(b) Does the model give $S^*$? yes => on the dashed line")
        for a in ax:
            _rank_axis(a, ranks)
        fig.suptitle(f"Figure {num}. Llama-3.2-1B, 2000 steps: $S^*$ predicted from the fitted parts")
    return fig
