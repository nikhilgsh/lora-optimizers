"""Figures for the central-flow account of the shared step size (docs/notes/shared_step_size_central_flow.md).

Everything is read from result files written by scripts/analysis/{tangent_noise_table,real_river_valley,
tangent_noise_spectrum,rho_collapse,rho_collapse_llama,projected_snr}.py and by the step-response probe
(lora_playground/update_noise.py). Used by the sstar_collapse notebook, Figures 2-7. Qwen2.5-0.5B runs:
OpenMathInstruct-2, kl-diag PoLoRA, seed 0, 2000 steps. Each panel title names the test and what a pass looks like.
"""
from __future__ import annotations

import json
import math

import matplotlib.pyplot as plt
import numpy as np

RANKS = [16, 32, 64, 128, 256]
RCOL = {r: plt.get_cmap("viridis")(j / 4 * 0.9) for j, r in enumerate(RANKS)}
BETA1, T, T_DRAIN = 0.9, 2000, 500
S_M = (1 - BETA1) / (1 + BETA1)
KAPPA = (1 - BETA1) * (1 + BETA1)          # weight of the fresh gradient in the Nesterov momentum
# Best run-mean step size on the Qwen2.5-0.5B learning-rate grids: (value, lower, upper neighbour on the grid),
# docs/notes/shared_step_size.md section 1.4, row "pretrained".
SSTAR_QWEN05 = {16: (0.0101, 0.0083, 0.0127), 256: (0.0080, 0.0063, 0.0097)}
RC = {"font.size": 13, "axes.titlesize": 13, "axes.labelsize": 14, "legend.fontsize": 11,
      "xtick.labelsize": 12, "ytick.labelsize": 12, "mathtext.fontset": "cm"}


def _drain_share(theta, weight, ell):
    """Share of a noise sample's energy (Gauss weights over Ritz values theta) released by the drain."""
    th = np.clip(np.asarray(theta), 0, None)
    eq = 1 - np.exp(-2 * ell * th * T)
    return float((np.asarray(weight) * np.where(th > 0, (eq - 0.1) * (1 - np.exp(-0.2 * ell * th * T_DRAIN)), 0)).sum())


class MechData:
    def __init__(self, root="results"):
        ld = lambda p: json.load(open(f"{root}/{p}"))
        self.hi = {r["rank"]: r for r in ld("tangent_noise/table_hi.json")}      # drain-log table, upper lr run
        self.river = {int(k): v for k, v in ld("real_river/river_valley_5rank.json").items()}
        self.ch = {r: ld(f"tangent_noise/ch_r{r}_hi.json") for r in RANKS}        # deep Lanczos runs
        self.resp = {}
        for r in RANKS:
            rec = next(x for x in ld(f"step_response/resp_r{r}.json")
                       if x["momentum"] == "checkpointed" and x["grad_accum"] == 4)
            self.resp[r] = dict(trJC=-rec["cross_cov"] / KAPPA, sigma_f=math.sqrt(rec["grad_noise2"]),
                                S_all=rec["total_rms_step"])
        self.rho = ld("tangent_noise/rho_collapse.json")
        self.proj = ld("projected_snr/five_rank.json")["centers"]
        # Llama-3.2-1B lr grid (scripts/analysis/rho_collapse_llama.py), eval pairs 1000 steps apart
        self.rho_llama = [d for d in ld("shared_step_size/rho_collapse_llama.json") if d["stride"] == 4 and d["rho2"] > 0]
        # tangent-space noise and curvature: trained subspace (p2) and random subspace of the same size (rs)
        self.tan = {}
        for tag in ("p2", "rs"):
            for r in RANKS:
                try:
                    d = ld(f"tangent_noise/{tag}_r{r}_hi.json")
                except FileNotFoundError:
                    continue
                L = d["lanczos"]
                nz = [L[k] for k in L if k.startswith("noise")]
                if not nz:
                    continue
                self.tan[(tag, r)] = dict(sigma2=d["sigma2"], signal2=d["signal2"], noise=nz,
                                          lamC=float(np.mean([x["alpha"][0] for x in nz])),
                                          lam_max=max(max(x["ritz"]) for x in L.values()))
        # every unit (normalised column of B, row of A) of every layer: noise and mean-gradient energy relative to a
        # random direction of the same layer, base-model gradients (projected_snr.py --profile_units)
        self.units = {}
        for r in RANKS:
            try:
                U = ld(f"projected_snr/units_r{r}.json")["centers"]["base"]["profile"]["units"]
            except FileNotFoundError:
                continue
            for side, dk in (("B", "d_out"), ("A", "d_in")):
                x = np.concatenate([np.array(L["noi" + side]) / (L["c2"] / L[dk]) for L in U])
                y = np.concatenate([np.array(L["sig" + side]) / (L["g2"] / L[dk]) for L in U])
                self.units[(r, side)] = dict(noise=x, q=y / x)
        self.prof_own = {}                                         # per-direction energies along each rank's own factors
        for r in RANKS:
            try:
                self.prof_own[r] = ld(f"projected_snr/profile_own_r{r}.json")
            except FileNotFoundError:
                pass
        self.share = {r: _drain_share(self.ch[r]["ritz_proj"]["noise0"]["theta"],
                                      self.ch[r]["ritz_proj"]["noise0"]["weight"], self.hi[r]["ell"]) for r in RANKS}
        self.phi_meas = {r: self.hi[r]["F_meas"] / self.hi[r]["S_hi"] for r in RANKS}
        self.phi_pred = {r: self.resp[r]["trJC"] * self.share[r] / (4 * self.hi[r]["S_hi"]) for r in RANKS}
        self.beta_land = {r: -self.river[r]["P"]["L_full"] / math.log(self.hi[r]["S_hi"] / self.hi[r]["S_lo"])
                          for r in RANKS}


def _rank_axis(ax, label="rank $r$"):
    ax.set_xscale("log", base=2); ax.set_xticks(RANKS); ax.set_xticklabels([str(r) for r in RANKS])
    ax.minorticks_off(); ax.set_xlabel(label)


def _rank_legend(ax, marker="o", **kw):
    h = [plt.Line2D([], [], color=RCOL[r], marker=marker, ls="-", lw=2, ms=6) for r in RANKS]
    kw = {**dict(loc="center left", bbox_to_anchor=(1.02, 0.5)), **kw}
    ax.legend(h, [f"$r={r}$" for r in RANKS], frameon=False, **kw)


def fig_floor_progress(M):
    """(a) floor linear in S; (b) two measurements of beta; (c) beta/phi against the measured S*."""
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))
        ax = axes[0]
        for r in RANKS:
            h = M.hi[r]
            ax.plot([h["S_lo"], h["S_hi"]], [h["F_lo"] / h["S_lo"], h["F_hi"] / h["S_hi"]], "-o", color=RCOL[r], ms=8, lw=2)
        ax.set_ylim(0, 0.75); ax.set_xlabel("step size $S$"); ax.set_ylabel(r"$F\,/\,S$")
        ax.set_title("(a) Is the floor $F$ linear in $S$?\nlinear $\\Rightarrow$ each rank's line is flat")
        _rank_legend(ax, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=5, columnspacing=1.0, handlelength=1.5)
        ax = axes[1]
        for r in RANKS:
            ax.plot(M.hi[r]["beta"], M.beta_land[r], "o", color=RCOL[r], ms=11)
        ax.plot([0, 0.009], [0, 0.009], color="0.4", ls="--", lw=1.2)
        ax.set_xlim(0, 0.009); ax.set_ylim(0, 0.009)
        ax.set_xlabel(r"$\beta$ from training losses"); ax.set_ylabel(r"$\beta$ from the loss along $P$")
        ax.set_title("(b) Do two measurements of $\\beta$ agree?\nagree $\\Rightarrow$ points on the dashed diagonal")
        ax = axes[2]
        ax.plot(RANKS, [M.hi[r]["S_star_nu1"] for r in RANKS], "-o", color="k", ms=8, lw=2, label=r"$\beta/\varphi$")
        rk = sorted(SSTAR_QWEN05)
        v = np.array([SSTAR_QWEN05[r] for r in rk])
        ax.errorbar(rk, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="s", color="C3", ms=9, capsize=5,
                    label=r"measured $S^*$ (bar: neighbouring grid points)")
        _rank_axis(ax); ax.set_ylim(0, 0.022); ax.set_ylabel("step size")
        ax.set_title("(c) Does $\\beta/\\varphi$ give the best step size $S^*$?\nyes $\\Rightarrow$ line passes through the squares")
        ax.legend(frameon=False, loc="lower left")
        fig.tight_layout()
    return fig


def fig_central_flow_checks(M):
    """(a) predicted / measured phi per rank; (b) step response against noise norm."""
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
        m = np.array([M.phi_meas[r] for r in RANKS]); p = np.array([M.phi_pred[r] for r in RANKS])
        ax = axes[0]
        ax.plot(RANKS, p / m, "-o", color="C3", ms=9, lw=2)
        ax.axhline(1, color="0.4", ls="--", lw=1.2)
        _rank_axis(ax); ax.set_ylim(0, 2.5)
        ax.set_ylabel(r"predicted $\varphi$ / measured $\varphi$")
        ax.set_title("(a) Does $\\mathrm{tr}(JC)\\cdot\\mathrm{share}/4S$ predict $\\varphi$?\n"
                     "right value $\\Rightarrow$ points at 1;  right rank trend $\\Rightarrow$ flat")
        ax = axes[1]
        x = np.array([M.resp[r]["sigma_f"] for r in RANKS]); y = np.array([M.resp[r]["trJC"] / M.resp[r]["S_all"] for r in RANKS])
        for r, xi, yi in zip(RANKS, x, y):
            ax.plot(xi, yi, "o", color=RCOL[r], ms=11)
        c = (x * y).sum() / (x * x).sum()
        xs = np.linspace(0, x.max() * 1.1, 20)
        ax.plot(xs, c * xs, color="0.4", ls="--", lw=1.2)
        ax.set_xlim(0, None); ax.set_ylim(0, None)
        ax.set_xlabel(r"gradient-noise norm $\sigma_f$"); ax.set_ylabel(r"$\mathrm{tr}(JC)\,/\,S_{\rm all}$")
        ax.set_title("(b) Is the step's response to noise $\\propto \\sigma_f$?\nyes $\\Rightarrow$ points on a line through 0")
        _rank_legend(ax)
        fig.tight_layout()
    return fig


def fig_noise_vs_curvature(M):
    """(a) noise variance against curvature per Ritz direction; (b) curvature distribution seen by a noise sample."""
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
        ax = axes[0]
        for r in RANKS:
            p = M.ch[r]["ritz_proj"]["rand"]
            th, nv = np.array(p["theta"]), np.array(p["noise_var"])
            m = th > 0.5
            ax.plot(th[m], nv[m], "o", ms=5, color=RCOL[r])
        xs = np.array([0.6, 150.0])
        ax.plot(xs, 2e-5 * xs, color="0.4", ls="--", lw=1.2, label="slope 1")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"curvature $\theta$ of the direction"); ax.set_ylabel("gradient-noise variance along it")
        ax.set_title("(a) Is noise $\\propto$ curvature, direction by direction?\nyes $\\Rightarrow$ all ranks on one slope-1 line")
        ax.legend(frameon=False, loc="upper left")
        ax = axes[1]
        grid = np.logspace(-2, 0, 60)
        for r in RANKS:
            p = M.ch[r]["ritz_proj"]["noise0"]
            x, w = np.array(p["theta"]) / max(p["theta"]), np.array(p["weight"])
            ax.plot(grid, [w[x > g].sum() for g in grid], color=RCOL[r], lw=2)
        ax.set_xscale("log"); ax.set_ylim(0, 0.5)
        ax.set_xlabel(r"$u = \theta/\lambda_{\max}$"); ax.set_ylabel(r"share of noise energy at curvature $> u\,\lambda_{\max}$")
        ax.set_title("(b) Same spread of noise over curvature at every rank?\nyes $\\Rightarrow$ curves coincide")
        _rank_legend(ax)
        fig.tight_layout()
    return fig


def _powerlaw(rows, r):
    """Least squares log rho2 = a - p log x over the rows of rank r; returns (a, p)."""
    q = [d for d in rows if d["rank"] == r]
    lx, ly = np.log([d["x"] for d in q]), np.log([d["rho2"] for d in q])
    A = np.stack([np.ones_like(lx), -lx], 1)
    return np.linalg.lstsq(A, ly, rcond=None)[0]


def fig_rho_collapse(M, rows=None, model="Qwen2.5-0.5B", n_bins=7):
    """(a) rho^2 against distance, all ranks; (b) every point divided by the r=16 fitted curve at the same distance."""
    rows = M.rho if rows is None else rows
    a16, p16 = _powerlaw(rows, 16)
    ref = lambda x: np.exp(a16) * np.asarray(x) ** -p16
    many = len(rows) > 100
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.6))
        for r in RANKS:
            q = sorted((d for d in rows if d["rank"] == r), key=lambda d: d["x"])
            x, y = np.array([d["x"] for d in q]), np.array([d["rho2"] for d in q])
            kw = dict(ms=3.5, alpha=0.45, mew=0) if many else dict(ms=7, alpha=0.9, mew=0)
            axes[0].plot(x, y, "o", color=RCOL[r], **kw)
            axes[1].plot(x, y / ref(x), "o", color=RCOL[r], **kw)
            edges = np.exp(np.linspace(math.log(x.min()), math.log(x.max()), n_bins + 1))
            xm, ym = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                sel = (x >= lo) & (x <= hi)
                if sel.sum() >= 2:
                    xm.append(math.sqrt(lo * hi)); ym.append(np.median((y / ref(x))[sel]))
            axes[1].plot(xm, ym, "-", color=RCOL[r], lw=2.5)
        xs = np.array([min(d["x"] for d in rows), max(d["x"] for d in rows)])
        axes[0].plot(xs, ref(xs), color=RCOL[16], lw=1.5, ls="--")
        axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[1].set_xscale("log")
        axes[1].axhline(1, color="0.4", ls="--", lw=1.2); axes[1].set_ylim(0, 2)
        for ax in axes:
            ax.set_xlabel(r"distance travelled $x = S\,t$")
        axes[0].set_ylabel(r"$\rho^2 = \|\bar g\|^2/\sigma_f^2$")
        axes[1].set_ylabel(r"$\rho^2\ /\ $(fit to $r=16$ at the same $x$)")
        axes[0].set_title(f"(a) {model}: $\\rho^2$ against distance, every run\ndashed: power-law fit to $r=16$")
        axes[1].set_title("(b) Do the ranks share one curve?\nyes $\\Rightarrow$ all ranks at 1 (lines: binned medians)")
        _rank_legend(axes[1])
        fig.tight_layout()
    return fig


def fig_projected_snr(M):
    """Mean-gradient energy, noise energy and their ratio through the factors of each rank, at common weight points."""
    centers = list(M.proj)
    mk = dict(zip(centers, ("o", "s", "^", "D", "v")))
    xl = "rank $r$ of the factors used for the projection"
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))
        for c in centers:
            A = M.proj[c]["adapters"]
            lab = "base model" if c == "base" else f"$r={c[1:]}$ adapter, step 2000"
            kw = dict(marker=mk[c], ms=8, lw=2, label=lab)
            axes[0].plot(RANKS, [A[f"r{r}"]["signal2"] / A["r16"]["signal2"] for r in RANKS], **kw)
            axes[1].plot(RANKS, [A[f"r{r}"]["sigma2"] / A["r16"]["sigma2"] for r in RANKS], **kw)
            y = np.array([A[f"r{r}"]["rho2"] for r in RANKS])
            e = np.array([A[f"r{r}"]["signal2_se"] / A[f"r{r}"]["sigma2"] for r in RANKS])
            axes[2].errorbar(RANKS, y / y[0], yerr=e / y[0], capsize=4, **kw)
        ttl = ("(a) mean-gradient energy $\\|\\Pi_r \\bar G\\|^2$\nrelative to the $r=16$ factors",
               "(b) noise energy $\\mathrm{tr}(\\Pi_r C_W \\Pi_r^{\\top})$\nrelative to the $r=16$ factors",
               "(c) Do they grow in the same proportion?\nyes $\\Rightarrow$ ratio (a)/(b) stays at 1")
        for ax, t in zip(axes, ttl):
            ax.set_title(t)
        for ax in axes[:2]:
            ax.set_yscale("log"); ax.set_ylim(0.9, 7); ax.set_yticks([1, 2, 4, 6]); ax.set_yticklabels(["1", "2", "4", "6"])
        for ax in axes:
            _rank_axis(ax, xl)
        axes[2].set_ylim(0, 1.3); axes[2].axhline(1, color="0.4", ls="--", lw=1.2)
        axes[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, title="weight point")
        fig.tight_layout()
    return fig


def _q_profile(prof, side, edges):
    """q_k = (signal / noise along singular direction k) / (same for a random direction), per bin of k."""
    P, b = prof["by_k"], prof["random_direction"]
    sg, no = np.array(P["sig" + side]), np.array(P["noi" + side])
    base = b["sig" + side] / b["noi" + side]
    xb, qb = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= len(sg):
            hi = min(hi, len(sg) + 1)
            xb.append(math.sqrt(lo * (hi - 1))); qb.append(sg[lo - 1:hi - 1].sum() / no[lo - 1:hi - 1].sum() / base)
    return xb, qb


def fig_selectivity(M):
    """s(r) = ratio through the trained rank-r factors / ratio through random factors, at two weight points."""
    rk = sorted(M.prof_own)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.4))
        for where, lab, col, mk in (("base", "gradients at the base model", "C0", "o"),
                                    ("own", "gradients at the rank's own step-2000 weights", "C3", "s")):
            y, e = [], []
            for r in rk:
                A = M.prof_own[r]["centers"]["base" if where == "base" else f"r{r}"]["adapters"]
                y.append(A[f"r{r}"]["rho2"] / A[f"r{r}_rand"]["rho2"])
                e.append(y[-1] * A[f"r{r}"]["signal2_se"] / A[f"r{r}"]["signal2"])
            ax.errorbar(rk, y, yerr=e, marker=mk, color=col, ms=9, lw=2.2, capsize=4, label=lab)
        ax.axhline(1, color="0.4", ls="--", lw=1.2)
        _rank_axis(ax); ax.set_ylim(0, 2.0); ax.set_ylabel(r"selectivity $s(r)$")
        ax.set_title("Do trained factors of every rank see mean gradient and noise\n"
                     "in the same proportion?  yes $\\Rightarrow$ flat  (dashed: random factors)")
        ax.legend(frameon=False, loc="lower left")
        fig.tight_layout()
    return fig


def fig_direction_profile(M):
    """q_k along the singular directions of each rank's own factors; rows: weight point, columns: side."""
    edges = [1, 2, 3, 5, 9, 17, 33, 65, 129, 257]
    rk = sorted(M.prof_own)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), sharex=True, sharey=True)
        for i, (where, wlab) in enumerate((("base", "gradients at the base model"),
                                           ("own", "gradients at the rank's own step-2000 weights"))):
            for j, (side, slab) in enumerate((("B", "output side: singular directions of $B$"),
                                              ("A", "input side: singular directions of $A$"))):
                ax = axes[i, j]
                for r in rk:
                    prof = M.prof_own[r]["centers"]["base" if where == "base" else f"r{r}"]["profile"]
                    xb, qb = _q_profile(prof, side, edges)
                    ax.plot(xb, qb, "-o", color=RCOL[r], lw=2, ms=6)
                ax.axhline(1, color="0.4", ls="--", lw=1.2)
                ax.set_xscale("log"); ax.set_xlim(0.8, 300); ax.set_ylim(0, 4.0)
                ax.set_title(f"{slab}\n{wlab}")
                if i == 1:
                    ax.set_xlabel("singular direction $k$ (1 = largest singular value)")
                if j == 0:
                    ax.set_ylabel(r"signal-to-noise quotient $q_k$")
        h = [plt.Line2D([], [], color=RCOL[r], marker="o", ls="-", lw=2, ms=6) for r in rk]
        fig.legend(h, [f"$r={r}$" for r in rk], loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
        fig.suptitle("Which directions of the trained factors carry more mean gradient than a random direction?   "
                     "$q_k = 1$ (dashed): same as random", y=1.0)
        fig.tight_layout()
    return fig


def _share_above(runs, u):
    """Mean over Lanczos runs of the noise sample's Gauss weight on Ritz values above u * (largest Ritz value)."""
    out = []
    for x in runs:
        t, w = np.array(x["ritz"] if "ritz" in x else x["theta"]), np.array(x["weight"])
        out.append(w[t > u * t.max()].sum())
    return float(np.mean(out))


def fig_generic_slice(M):
    """Trained against random subspaces of the same size, at the same weights: (a) sizes, (b) spread of noise over curvature."""
    rk = [r for r in RANKS if ("rs", r) in M.tan and ("p2", r) in M.tan]
    qs = (("sigma2", r"noise energy $\sigma^2$", "C0", "o"), ("signal2", "mean-gradient energy", "C3", "D"),
          ("lamC", r"curvature along the noise $\bar\lambda_C$", "C1", "s"), ("lam_max", r"largest curvature $\lambda_{\max}$", "C2", "^"))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))
        ax = axes[0]
        edges = [1, 2, 3, 5, 9, 17, 33, 65, 129, 257]
        for r in sorted(M.prof_own):                       # single directions of the trained factors, base-model gradients
            prof = M.prof_own[r]["centers"]["base"]["profile"]
            P, bs = prof["by_k"], prof["random_direction"]
            n_layers = max(P["cnt"])
            for side, mk in (("B", "o"), ("A", "s")):
                sg, no, cnt = np.array(P["sig" + side]), np.array(P["noi" + side]), np.array(P["cnt"])
                for lo, hi in zip(edges[:-1], edges[1:]):
                    if lo <= len(sg):
                        sl = slice(lo - 1, min(hi, len(sg) + 1) - 1)
                        x = no[sl].sum() / cnt[sl].sum() / (bs["noi" + side] / n_layers)
                        y = sg[sl].sum() / cnt[sl].sum() / (bs["sig" + side] / n_layers)
                        ax.plot(x, y, mk, color=RCOL[r], ms=6, alpha=0.75, mew=0)
        for r in rk:                                       # the whole trained subspace against a random one
            ax.plot(M.tan[("p2", r)]["sigma2"] / M.tan[("rs", r)]["sigma2"],
                    M.tan[("p2", r)]["signal2"] / M.tan[("rs", r)]["signal2"], "*", color=RCOL[r], ms=17, mec="k", mew=0.8)
        lim = (0.25, 8)
        ax.plot(lim, lim, color="0.4", ls="--", lw=1.2)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*lim); ax.set_ylim(*lim)
        ax.set_xticks([0.5, 1, 2, 4]); ax.set_xticklabels(["0.5", "1", "2", "4"]); ax.set_yticks([0.5, 1, 2, 4]); ax.set_yticklabels(["0.5", "1", "2", "4"])
        ax.minorticks_off()
        ax.set_xlabel("noise energy, relative to random"); ax.set_ylabel("mean-gradient energy, relative to random")
        ax.set_title("(a) Do noise and mean gradient respond alike to the choice of directions?\n"
                     "yes $\\Rightarrow$ points on the diagonal")
        h = [plt.Line2D([], [], color="0.3", marker=m, ls="", ms=ms_, mec=ec, mew=0.8 if ec == "k" else 0)
             for m, ms_, ec in (("o", 7, "none"), ("s", 7, "none"), ("*", 15, "k"))]
        ax.legend(h, ["output directions of $B$ (bins of $k$)", "input directions of $A$ (bins of $k$)", "whole subspace"],
                  frameon=False, loc="lower right")
        ax = axes[1]
        for u, col in ((0.05, "C4"), (0.1, "C5"), (0.3, "C9")):
            tr = [_share_above([M.ch[r]["ritz_proj"]["noise0"]], u) for r in rk]
            rs = [_share_above(M.tan[("rs", r)]["noise"], u) for r in rk]
            ax.plot(rk, tr, "-o", color=col, lw=2.2, ms=8)
            ax.plot(rk, rs, "--s", color=col, lw=2, ms=7, mfc="none")
        ax.set_ylim(0, 0.45); _rank_axis(ax)
        ax.set_ylabel(r"share of noise energy at curvature $> u\,\lambda_{\max}$")
        ax.set_title("(b) Is the noise spread over curvature the same way?\n"
                     "same at every rank $\\Rightarrow$ flat;  landscape property $\\Rightarrow$ dashed on solid")
        h = [plt.Line2D([], [], color=c, lw=2.2) for c in ("C4", "C5", "C9")] + \
            [plt.Line2D([], [], color="k", lw=2, ls="-", marker="o"), plt.Line2D([], [], color="k", lw=2, ls="--", marker="s", mfc="none")]
        ax.legend(h, ["$u = 0.05$", "$u = 0.1$", "$u = 0.3$", "trained subspace", "random subspace"], frameon=False,
                  loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.tight_layout()
    return fig


def fig_units(M):
    """Distribution over the adapter's units of (a) noise energy and (b) mean-gradient / noise, against rank."""
    rk = sorted({r for r, _ in M.units})
    qs = ((10, ":"), (25, "--"), (50, "-"), (75, "--"), (90, ":"))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 3, figsize=(20, 5.6))
        for ax, key, lab in ((axes[0], "noise", "noise energy of a unit, relative to random"),
                             (axes[1], "q", "(mean-gradient / noise) of a unit, relative to random")):
            for side, col in (("B", "C0"), ("A", "C1")):
                for pc, ls in qs:
                    ax.plot(rk, [np.percentile(M.units[(r, side)][key], pc) for r in rk], ls, color=col,
                            lw=2.6 if pc == 50 else 1.4, marker="o" if pc == 50 else None, ms=7)
            ax.axhline(1, color="0.4", ls="--", lw=1.0)
            _rank_axis(ax); ax.set_ylabel(lab)
        axes[0].set_ylim(0, 2.6); axes[1].set_ylim(0, 6.5)
        axes[0].set_title("(a) Do units of every rank see the same noise?\nyes $\\Rightarrow$ every quantile line flat")
        axes[1].set_title("(b) Do they see mean gradient and noise in the same proportion?\nyes $\\Rightarrow$ every quantile line flat")
        h = [plt.Line2D([], [], color=c, lw=2.6) for c in ("C0", "C1")] + \
            [plt.Line2D([], [], color="0.3", lw=w, ls=l) for w, l in ((2.6, "-"), (1.4, "--"), (1.4, ":"))]
        axes[0].legend(h, ["output units (columns of $B$)", "input units (rows of $A$)", "median", "25% and 75%", "10% and 90%"],
                       frameon=False, loc="upper right", ncol=2, columnspacing=1.0)
        ax = axes[2]
        inv = 1.0 / np.array(rk)
        for side, col, lab in (("B", "C0", "output units"), ("A", "C1", "input units")):
            med = np.array([np.median(M.units[(r, side)]["q"]) for r in rk])
            ax.plot(inv, med, "o", color=col, ms=9, label=lab)
            c = np.polyfit(inv, med, 1)
            xs = np.array([0, inv.max() * 1.05])
            ax.plot(xs, np.polyval(c, xs), color=col, lw=1.6)
        ax.set_xlim(0, None); ax.set_ylim(0, 1.8)
        ax.set_xticks(inv); ax.set_xticklabels([f"1/{r}" if r <= 128 else "" for r in rk], fontsize=11)
        ax.set_xlabel("1 / rank"); ax.set_ylabel("median (mean-gradient / noise) of a unit")
        ax.set_title("(c) Is the low-rank excess a $1/r$ correction?\nyes $\\Rightarrow$ medians on a straight line in $1/r$")
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
    return fig
