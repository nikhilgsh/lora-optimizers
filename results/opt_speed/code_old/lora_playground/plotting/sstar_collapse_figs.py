"""Figures for the shared-S* collapse analysis (data and fit: lora_playground.sstar_collapse).

``ptl`` below is ``product_tangent_over_lr`` = ||B dA + dB A||_F / lr, per adapted layer.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from lora_playground import sstar_collapse as sc

RANKS = [16, 32, 64, 128, 256]
TYPES = list(sc.LLAMA32_1B_SHAPES)
RCOL = {r: plt.get_cmap("viridis")(j / 4) for j, r in enumerate(RANKS)}
TCOL = {m: plt.get_cmap("tab10")(i) for i, m in enumerate(TYPES)}
SHOW = (1000, 4000, 9000)


class Data:
    """Per-layer ptl in type-major order (q×16 layers, k×16, …, down×16), plus the lr-grid fit."""

    def __init__(self):
        names = sc.record_layer_names()
        self.order = [(l, m) for m in TYPES for l in range(16)]
        perm = np.array([names.index(lm) for lm in self.order])
        self.pl = sc.load_perlayer()
        self.psteps = sorted(self.pl[RANKS[0]]["pairs"])
        self.ptl = {r: np.stack([self.pl[r]["pairs"][s]["product_tangent_over_lr"][perm] for s in self.psteps])
                    for r in RANKS}  # (steps, 112)
        self.grid = sc.load_grid()
        self.esteps = sorted(set.intersection(*[set(run["eval"]) for run in self.grid.values()]))
        self.fit = {t: sc.fit_shared_sstar(sc.collapse_points(self.grid, t)) for t in self.esteps}

    def type_cols(self, m):
        return [i for i, (_, mm) in enumerate(self.order) if mm == m]


def _type_ticks(ax, axis="y"):
    pos, lab = [16 * k + 7.5 for k in range(7)], [m.replace("_proj", "") for m in TYPES]
    (ax.set_yticks if axis == "y" else ax.set_xticks)(pos)
    (ax.set_yticklabels if axis == "y" else ax.set_xticklabels)(lab, fontsize=7)


def fig_heatmap(D):
    lg = {r: np.log10(D.ptl[r]) for r in RANKS}
    vmin, vmax = min(v.min() for v in lg.values()), max(v.max() for v in lg.values())
    fig, axes = plt.subplots(1, 5, figsize=(17, 6), sharey=True)
    for ax, r in zip(axes, RANKS):
        im = ax.imshow(lg[r].T, aspect="auto", cmap="magma", vmin=vmin, vmax=vmax,
                       extent=[D.psteps[0] - 250, D.psteps[-1] + 250, 111.5, -0.5])
        for k in range(1, 7):
            ax.axhline(16 * k - 0.5, color="w", lw=0.6)
        ax.set_title(f"r={r}", fontsize=10); ax.set_xlabel("step")
    _type_ticks(axes[0])
    fig.colorbar(im, ax=axes, label="log10 ptl", fraction=0.015)
    return fig


def fig_stats_over_time(D):
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8))
    for ax, r in zip(axes, RANKS):
        a, S = D.ptl[r], D.psteps
        ax.fill_between(S, np.percentile(a, 10, 1), np.percentile(a, 90, 1), color="0.85", label="10–90% over layers")
        ax.plot(S, np.median(a, 1), color="C0", label="median over layers")
        ax.plot(S, a.mean(1), color="C3", label="mean over layers")
        ax.plot(S, np.sqrt((a ** 2).mean(1)), "--", color="C2", label="RMS over layers")
        med = D.pl[r]["med"]; ks = sorted(med)
        ax.plot(ks, [med[s] for s in ks], ".", ms=2, color="C0", alpha=0.6, label="median (logged every 100)")
        ax.set_title(f"r={r}", fontsize=10); ax.set_xlabel("step")
    axes[0].set_ylabel("ptl")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.tight_layout()
    return fig


def fig_by_type(D):
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.6), sharey=True)
    for ax, r in zip(axes, RANKS):
        for m in TYPES:
            ax.plot(D.psteps, np.median(D.ptl[r][:, D.type_cols(m)], 1), color=TCOL[m], label=m)
        ax.plot(D.psteps, np.median(D.ptl[r], 1), "k-", lw=2, label="all layers")
        ax.set_title(f"r={r}", fontsize=10); ax.set_xlabel("step"); ax.set_yscale("log")
    axes[0].set_ylabel("median ptl")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.tight_layout()
    return fig


def fig_layer_snapshots(D, steps=SHOW):
    fig, axes = plt.subplots(len(steps), 5, figsize=(18, 2.6 * len(steps)), sharex=True)
    colors = [TCOL[m] for (_, m) in D.order]
    for i, t in enumerate(steps):
        k = D.psteps.index(t)
        for j, r in enumerate(RANKS):
            ax, v = axes[i, j], D.ptl[r][k]
            ax.scatter(np.arange(112), v, s=8, c=colors)
            ax.axhline(np.median(v), color="k", lw=1); ax.axhline(v.mean(), color="k", lw=1, ls="--")
            ax.set_yscale("log")
            if i == 0: ax.set_title(f"r={r}", fontsize=10)
            if j == 0: ax.set_ylabel(f"step {t}\nptl")
    for ax in axes[-1]:
        _type_ticks(ax, "x")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", ms=4, color=TCOL[m], label=m) for m in TYPES]
    h += [Line2D([], [], color="k", label="median over layers"),
          Line2D([], [], color="k", ls="--", label="mean over layers")]
    axes[len(steps) // 2, -1].legend(handles=h, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8,
                                     title="dot = one layer;\nx: depth 0→15 within type", title_fontsize=8)
    fig.tight_layout()
    return fig


def fig_raw_fit(D, steps=SHOW):
    fig, axes = plt.subplots(1, len(steps), figsize=(15, 4))
    for ax, t in zip(axes, steps):
        X = sc.collapse_points(D.grid, t); ls, P, _ = D.fit[t]
        for r in RANKS:
            x, L = X[r][:, 0], X[r][:, 1]; g, c = P[r]
            xs = np.linspace(x.min() - 0.1, x.max() + 0.1, 100)
            ax.plot(x, L, "o", ms=4, color=RCOL[r])
            ax.plot(xs, g + c * (xs - ls) ** 2, color=RCOL[r], label=f"r={r}")
            ax.plot([ls], [g], "_", ms=14, mew=2, color=RCOL[r])
        ax.axvline(ls, color="k", ls="--", lw=0.8)
        ax.set_title(f"step {t}: S* = {np.exp(ls):.4f}", fontsize=10)
        ax.set_xlabel("log S̄"); ax.set_ylabel("eval loss")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.suptitle("Llama-3.2-1B.  Fit per rank r:  L = g_r + c_r · (log S̄ − log S*)²  with one S* for all ranks;   "
                 "g_r = vertex height (dash),  c_r = curvature", fontsize=10)
    fig.tight_layout()
    return fig


def fig_fit_params(D):
    T, F = D.esteps, D.fit
    fig, axes = plt.subplots(1, 4, figsize=(19, 3.8))
    axes[0].plot(T, [np.exp(F[t][0]) for t in T], "k-o", ms=3)
    for r in RANKS:
        axes[1].plot(T, [F[t][1][r][0] for t in T], color=RCOL[r], label=f"r={r}")
        axes[2].plot(T, [F[t][1][r][1] for t in T], color=RCOL[r])
        axes[3].plot(T, [F[t][1][r][1] / F[t][1][16][1] for t in T], color=RCOL[r])
    for ax, s in zip(axes, ["(a) S*: vertex location, one for all ranks", "(b) g_r = L at S̄ = S*",
                         "(c) c_r: curvature of L in log S̄", "(d) c_r / c_16"]):
        ax.set_title(s, fontsize=10); ax.set_xlabel("step")
    axes[-1].legend(*axes[1].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.tight_layout()
    return fig
