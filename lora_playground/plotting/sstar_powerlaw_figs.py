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
    """Test of the power-law model (1). Under (1), F / r^alpha = cF S^nu and (Lbar - L0(r)) / r^beta = cL S^-kappa at
    every rank, so after dividing out the rank factor all ranks fall on one gray line. Error bars: +-delta in loss
    (sqrt(2) delta for F, a difference of two losses), divided by the same rank factor."""
    with plt.rc_context(RC):
        fig, ax = plt.subplots(2, 2, figsize=(12, 8.8), constrained_layout=True)
        ranks_all = set()
        for j, k in enumerate(MODELS):
            f = D.fit[k]; rows = np.array(f["rows"]); L0 = {int(r): v for r, v in f["L0"].items()}
            xs = np.exp(np.linspace(np.log(rows[:, 1].min()) - 0.1, np.log(rows[:, 1].max()) + 0.1, 50))
            ax[0, j].plot(xs, np.exp(f["lncF"] + f["nu"] * np.log(xs)), "-", color="gray", lw=2, zorder=1)
            ax[1, j].plot(xs, np.exp(f["lncL"] - f["kappa"] * np.log(xs)), "-", color="gray", lw=2, zorder=1)
            for r in sorted({int(x) for x in rows[:, 0]}):
                ranks_all.add(r); m = rows[:, 0] == r; S = rows[m, 1]; Lb = rows[m, 2]; F = rows[m, 3]
                ax[0, j].errorbar(S, F / r ** f["alpha"], yerr=np.sqrt(2) * delta / r ** f["alpha"], fmt="o-",
                                  color=RCOL[r], lw=0.8, capsize=2)
                ax[1, j].errorbar(S, (Lb - L0[r]) / r ** f["beta"], yerr=delta / r ** f["beta"], fmt="o-",
                                  color=RCOL[r], lw=0.8, capsize=2)
            for i in range(2):
                ax[i, j].set_xscale("log"); ax[i, j].set_yscale("log"); ax[i, j].set_xlabel("step size $S$")
            ax[0, j].set_ylabel(r"$F\,/\,r^{\alpha}$"); ax[1, j].set_ylabel(r"$(\bar{\mathcal{L}} - \mathcal{L}_0(r))\,/\,r^{\beta}$")
            ax[0, j].set_title(f"{MODELS[k]}: floor, $\\alpha$ = {f['alpha']:+.2f}, $\\nu$ = {f['nu']:.2f}")
            ax[1, j].set_title(f"{MODELS[k]}: mean path, $\\beta$ = {f['beta']:+.2f}, $\\kappa$ = {f['kappa']:.2f}")
        _rank_legend(fig, sorted(ranks_all))
        fig.suptitle(f"Figure {num}. Does model (1) hold? yes => every rank on the gray line, within its error bars")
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
        ax[0].plot(ranks, mod, "s--", color="gray", label="model, eq. (2) of the note")
        ax[0].set_ylim(0, 1.25 * obs.max()); ax[0].set_ylabel("$S^*$"); ax[0].legend(loc="lower left", frameon=False)
        ax[0].set_title("(a) $S^*$ against rank")
        ax[1].plot(ranks, mod / obs, "o-", color="k"); ax[1].axhline(1, ls="--", color="gray", lw=1)
        ax[1].set_ylim(0, 1.5); ax[1].set_ylabel("model / observed")
        ax[1].set_title("(b) Does the model give $S^*$? yes => on the dashed line")
        for a in ax:
            _rank_axis(a, ranks)
        fig.suptitle(f"Figure {num}. Llama-3.2-1B, 2000 steps: $S^*$ predicted from the fitted parts")
    return fig


def noise_per_direction(root=".."):
    """{(model, rank): [(S, sigma_rms, trC, D), ...]} from the noise-only tangent scans.

    sigma_rms = sqrt(tr C / D): root-mean-square gradient noise per direction of the adapter's tangent space,
    tr C from 16 step gradients (4x4 sequences each) at a saved step-2000 adapter, D = tangent dimension.
    Qwen: results/tangent_noise/r{r}_{lo,hi,s3}.json at the three learning rates of each rank (S from the drain
    logs); Llama: results/llama_noise/r{r}_S{S}.json with S held constant."""
    import glob
    import re
    import sys
    sys.path.insert(0, os.path.join(root, "scripts/analysis"))
    from tangent_noise_table import drain_runs   # sibling analysis script, not an installed package
    cwd = os.getcwd(); os.chdir(root)
    try:
        runs = drain_runs()
    finally:
        os.chdir(cwd)
    out = {}
    for r in (16, 32, 64, 128, 256):
        S = sorted(v["S"] for k, v in runs.items() if k[0] == r)
        for suf, s_ in zip(("lo", "hi", "s3"), S):
            f = os.path.join(root, f"results/tangent_noise/r{r}_{suf}.json")
            if os.path.exists(f):
                d = json.load(open(f))
                out.setdefault(("qwen", r), []).append((s_, np.sqrt(d["sigma2"] / d["tangent_dim"]), d["sigma2"], d["tangent_dim"]))
    for f in glob.glob(os.path.join(root, "results/llama_noise/r*_S*.json")):
        m = re.match(r"r(\d+)_S([0-9.]+)\.json", os.path.basename(f)); d = json.load(open(f))
        out.setdefault(("llama", int(m.group(1))), []).append((float(m.group(2)), np.sqrt(d["sigma2"] / d["tangent_dim"]), d["sigma2"], d["tangent_dim"]))
    return {k: sorted(v) for k, v in out.items()}


def fig_noise(D, num=4):
    """(a) noise per direction sigma_rms = sqrt(tr C / D) against rank, one run per (model, rank): Qwen at its middle
    learning rate (the run of the step-response probe), Llama at S = 0.036. Flat means tr C grows in proportion to the
    tangent dimension D, as it would for randomly oriented directions. (b) Qwen: sigma_rms against the step size S of
    the three runs of each rank."""
    X = noise_per_direction(D.root)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
        for model, mk, c, pick in (("qwen", "o-", "k", 1), ("llama", "s--", "gray", 0)):
            ranks = sorted(r for (m, r) in X if m == model and len(X[(m, r)]) > pick)
            if len(ranks) < 2:
                continue
            dims = np.array([X[(model, r)][pick][3] for r in ranks], float)
            per = np.array([X[(model, r)][pick][2] for r in ranks]) / dims
            e = np.polyfit(np.log(dims), np.log(per * dims), 1)[0]
            ax[0].plot(dims, per, mk, color=c, lw=2, ms=8, label=f"{MODELS[model]}: tr $C \\propto D^{{{e:.2f}}}$")
        ax[0].set_xscale("log"); ax[0].set_ylim(0, 1.3e-8)
        ax[0].set_xlabel("tangent dimension $D$"); ax[0].set_ylabel("noise per direction tr $C\\,/\\,D$")
        ax[0].legend(loc="lower left", frameon=False)
        ax[0].set_title("(a) Is tr $C \\propto D$? yes => each line flat")
        for (model, r), rows in sorted(X.items()):
            if model != "qwen" or len(rows) < 2:
                continue
            S_ = np.array([x[0] for x in rows]); sg = np.array([x[1] for x in rows])
            e = np.polyfit(np.log(S_), np.log(sg), 1)[0]
            ax[1].plot(S_, sg ** 2, "o-", color=RCOL[r], label=f"r{r}: $\\propto S^{{{2 * e:+.2f}}}$")
        ax[1].set_xscale("log"); ax[1].set_ylim(0, 1.3e-8)
        ax[1].set_xlabel("step size $S$ of the run"); ax[1].set_ylabel("noise per direction tr $C\\,/\\,D$")
        ax[1].legend(loc="lower left", frameon=False, title="Qwen2.5-0.5B, three runs per rank")
        ax[1].set_title("(b) Does the noise per direction depend on $S$? flat => no")
        fig.suptitle(f"Figure {num}. Gradient noise in the adapter's tangent space at the step-2000 weights")
    return fig


def mean_gradient_rank(root="..", arm="iterate"):
    """Per rank, from results/assumption_tests/r<r>_<arm>.json (scripts/diag/assumption_probe_run.py, test T1): the
    stable rank sum_i tr / sum_i lambda_max of the bias-corrected Gram of the mean factor gradient x-bar, summed over
    the adapted matrices, and its top eigenvalue over the noise energy per direction, for the A side (B^T g) and the
    B side (g A^T). Returns {rank: dict}."""
    out = {}
    for r in (16, 32, 64, 128, 256):
        p = os.path.join(root, f"results/assumption_tests/r{r}_{arm}.json")
        if os.path.exists(p):
            s = json.load(open(p))["summary"]
            out[r] = {
                "sr_A": s["stable_rank_mean_A_summed"], "sr_B": s["stable_rank_mean_B_summed"],
                "spk_A": s["spike_over_noise_A_summed"], "spk_B": s["spike_over_noise_B_summed"]}
    return out


def fig_mean_gradient_rank(D, num=5, arm="iterate"):
    """(a) stable rank of the mean factor gradient against rank, with the two outcomes of note Appendix D drawn:
    proportional to r (omega rank-free) and constant (fixed-rank mean gradient, omega ~ r^-1/2). (b) its top
    eigenvalue over the noise energy per direction, divided by the r16 value: flat if omega is rank-free, ~ r if the
    mean gradient has fixed rank."""
    X = mean_gradient_rank(D.root, arm)
    ranks = sorted(X); rr = np.array(ranks, float)
    sides = (("A", "$B^\\top \\bar g$ (gradient of $A$)", "k", "o-"), ("B", "$\\bar g A^\\top$ (gradient of $B$)", "gray", "s-"))
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
        for k, lab, c, mk in sides:
            y = np.array([X[r][f"sr_{k}"] for r in ranks])
            e = np.polyfit(np.log(rr), np.log(y), 1)[0]
            ax[0].plot(rr, y, mk, color=c, lw=2, ms=8, label=f"{lab}: $\\propto r^{{{e:+.2f}}}$")
            z = np.array([X[r][f"spk_{k}"] for r in ranks]); z = z / z[0]
            e = np.polyfit(np.log(rr), np.log(z), 1)[0]
            ax[1].plot(rr, z, mk, color=c, lw=2, ms=8, label=f"{lab}: $\\propto r^{{{e:+.2f}}}$")
        y0 = X[ranks[0]]["sr_B"]
        ax[0].plot(rr, y0 * rr / rr[0], "--", color="tab:blue", lw=1.5, label="prediction: $\\propto r$")
        ax[0].plot(rr, np.full_like(rr, y0), ":", color="tab:red", lw=1.5, label="fixed rank: constant")
        ax[1].plot(rr, np.ones_like(rr), "--", color="tab:blue", lw=1.5, label="prediction: constant")
        ax[1].plot(rr, rr / rr[0], ":", color="tab:red", lw=1.5, label="fixed rank: $\\propto r$")
        for a in ax:
            _rank_axis(a, ranks); a.set_yscale("log")
        ax[0].set_ylim(0.5, 60); ax[1].set_ylim(0.5, 60)
        ax[0].set_ylabel("stable rank of $\\bar x$, summed over matrices")
        ax[1].set_ylabel("top-direction SNR ÷ its r16 value")
        ax[0].set_title("(a) Does the stable rank grow $\\propto r$? yes => dashed")
        ax[1].set_title("(b) Is the top direction's SNR rank-free? yes => dashed")
        ax[0].legend(loc="upper left", frameon=False); ax[1].legend(loc="upper left", frameon=False)
        fig.suptitle(f"Figure {num}. Qwen2.5-0.5B: rank of the mean factor gradient $\\bar x$ at the iterate weights, step 2500")
    return fig
