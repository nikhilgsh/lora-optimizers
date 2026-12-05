"""Landscape geometry from saved data: where the clean drift lives relative to curvature, and how the two oi-tracker
rules (candidate = main, Φ = shadow) weight those directions.

Run: long_cand (Llama-3.2-1B, openmath packed, r=256, kl-lowrank-polar-lora), checkpoints 250/750/1000.
Per side (rows X: A, r x d_in; or Bᵀ, r x d_out):
  Ḡ_t       = mean of the 100 saved batch gradients at checkpoint t (two halves s1/s2 of 50 each; fut/step{t}_s{1,2}).
  C_d       = bias-corrected column noise covariance at t=250, C_d = (Σ GᵀG / n - Ḡᵀ Ḡ) n/(n-1)  (d x d).
  λ_j, q_j  = eigenpairs of C_d (ascending). Curvature basis: noise ∝ curvature per direction (measured), so λ_j is
              used as the curvature coordinate.
  s_j       = (Ḡ_250 q_j)·(Ḡ_1000 q_j): clean drift energy along q_j (cross-checkpoint: independent batches, the fast
              modes' restoring force decorrelates over 750 steps, so E[s_j] = drift²).  Split-half estimates
              s_j^(h) = (Ḡ_250^h q_j)·(Ḡ_1000^h q_j), h = 1, 2.
  w_j       = (Ḡ_250^1 q_j)·(Ḡ_250^2 q_j): within-checkpoint (raw iterate) version, contains the restoring force.
  Y         = applied d-side metric of a rule (results/common/states.py: Y = Dinv X² Dinv), at t=250 and t=750,
              always projected on the t=250 basis; y_j = q_jᵀ Y q_j.
  Progress  F(λ) = tr(Ḡ_250 Π_{≤λ} Y Π_{≤λ} Ḡ_1000ᵀ) / tr(Ḡ_250 Y Ḡ_1000ᵀ), Π_{≤λ} = projector on modes with λ_j ≤ λ.
usage: python results/landscape/plot_landscape.py [--recompute]
"""
import os
import sys

import numpy as np
import torch

from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
from results.common.states import Checkpoint, Y_of, pair_index, side  # noqa: E402

FUT = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/fut"
CK = "/mnt/ceph/users/nghosh/lora_ckpt/long_pair/long_cand/ckpt_step{}"
OUT = os.path.join(ROOT, "previews", "landscape")
CACHE = os.path.join(ROOT, "results", "landscape", "landscape_data.npz")
SIDES = [("L3_q_proj_A", "model.layers.3.self_attn.q_proj", "A"),
         ("L11_q_proj_B", "model.layers.11.self_attn.q_proj", "B"),
         ("L11_down_proj_A", "model.layers.11.mlp.down_proj", "A")]
MIN_PER_BIN = 64
COL = {"cand": "#D55E00", "phi": "#0072B2", "I": "#7f7f7f", "Tinv": "#000000"}
LAB = {"cand": "candidate", "phi": r"full-$\Phi$"}


def load_half(t, h, stem):
    o = torch.load(os.path.join(FUT, f"step{t}_s{h}", stem + ".pt"), weights_only=False, map_location="cpu")
    r, nh = o["zsum_emp"].shape[0], o["n_half"]
    return {"n": sum(nh), "sG": o["zsum_emp"].double() * r ** 0.5,
            "sGtG": (o["emp_h0"].double() * nh[0] + o["emp_h1"].double() * nh[1]) * r}


def compute():
    torch.set_num_threads(int(os.environ.get("NT", "32")))
    cks = {t: Checkpoint(CK.format(t)) for t in (250, 750)}
    assert cks[250].name_of("main") == "cand" and cks[250].name_of("shadow") == "phi"
    data = {}
    for stem, name, s in SIDES:
        H = {(t, h): load_half(t, h, stem) for t in (250, 1000) for h in (1, 2)}
        n = H[250, 1]["n"] + H[250, 2]["n"]
        Gm = {t: (H[t, 1]["sG"] + H[t, 2]["sG"]) / (H[t, 1]["n"] + H[t, 2]["n"]) for t in (250, 1000)}
        Gh = {k: v["sG"] / v["n"] for k, v in H.items()}
        Cd = ((H[250, 1]["sGtG"] + H[250, 2]["sGtG"]) / n - Gm[250].T @ Gm[250]) * n / (n - 1)
        lam, Q = torch.linalg.eigh(0.5 * (Cd + Cd.T))
        assert lam.min() > 0, f"{stem}: C_d not PD (min eig {lam.min():.3e})"
        p = lambda G: G @ Q                                           # r x d coordinates in the curvature basis
        A, B = p(Gm[250]), p(Gm[1000])
        rec = {"lam": lam.numpy(), "s": (A * B).sum(0).numpy(),
               "s1": (p(Gh[250, 1]) * p(Gh[1000, 1])).sum(0).numpy(),
               "s2": (p(Gh[250, 2]) * p(Gh[1000, 2])).sum(0).numpy(),
               "w": (p(Gh[250, 1]) * p(Gh[250, 2])).sum(0).numpy()}
        N = A.T @ B                                                   # N_ij = Σ_r A_ri B_rj
        idx = pair_index(name)
        for t in (250, 750):
            for rule in ("cand", "phi"):
                Yq = Q.T @ Y_of(side(cks[t], idx, s, rule)) @ Q
                rec[f"y_{rule}_{t}"] = torch.diagonal(Yq).numpy()
                if t == 250:
                    rec[f"F_{rule}"] = cumprog(Yq, N)
        rec["F_I"] = cumprog(torch.eye(len(lam), dtype=torch.float64), N)
        rec["F_Tinv"] = cumprog(torch.diag(1.0 / lam), N)
        for k, v in rec.items():
            data[f"{stem}:{k}"] = v
        print("computed", stem, "d =", len(lam), flush=True)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, **data)


def cumprog(Yq, N):
    """F(k) = Σ_{i,j<k} Y_ij N_ij / Σ_{i,j} Y_ij N_ij (2-D prefix sum of the elementwise product, read on the diagonal)."""
    E = (Yq * N).cumsum(0).cumsum(1)
    f = torch.diagonal(E)
    return (f / f[-1]).numpy()


def bins_of(lam):
    """Log-spaced edges (24 per span), merged top-down until each bin holds ≥ MIN_PER_BIN modes (so the sparse
    high-curvature tail is resolved as finely as the count floor allows); a short remainder joins the lowest bin."""
    k = np.searchsorted(lam, np.geomspace(lam.min(), lam.max() * (1 + 1e-12), 25))[::-1]
    out, end = [], len(lam)
    for e in k[1:]:
        if end - e >= MIN_PER_BIN:
            out.append((e, end)); end = e
    if end > 0:
        if out and end < MIN_PER_BIN:
            out[-1] = (0, out[-1][1])
        else:
            out.append((0, end))
    return out[::-1]


def binned(ax, lam, bins, v, ls, marker, color, label=None, yerr=None, lw=1.6, ms=4.5):
    """Bin values as a step over each bin's [λ_min, λ_max] extent, marker at the bin's geometric-mean λ."""
    E = np.array([lam[a] for a, _ in bins] + [lam[-1]])
    v = np.asarray(v, dtype=float)
    ax.step(E, np.append(v, v[-1]), where="post", ls=ls, color=color, lw=lw, label=label)
    x = [gmean(lam[a:b]) for a, b in bins]
    if yerr is None:
        if marker:
            ax.plot(x, v, ls="none", marker=marker, ms=ms, color=color)
    else:
        ax.errorbar(x, v, yerr=yerr, fmt=marker, ms=ms, color=color, capsize=2)


def edges(ax, lam, bins):
    """Thin vertical lines at the bin edges (bins are wide at the sparse top of the spectrum); x spans all modes."""
    for a, _ in bins[1:]:
        ax.axvline(lam[a], color="#dddddd", lw=0.8, zorder=0)
    ax.set_xlim(lam.min() / 1.3, lam.max() * 1.3)


def gmean(x):
    return float(np.exp(np.log(x).mean()))


def caption(fig, text):
    fig.text(0.01, 0.005, text, ha="left", va="bottom", fontsize=10, wrap=True)


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12.5, "xtick.labelsize": 11,
                         "ytick.labelsize": 11, "legend.fontsize": 11})
    return plt


def side_title(stem):
    L, mod, s = stem.split("_")[0], "_".join(stem.split("_")[1:-1]), stem.split("_")[-1]
    return f"{L} {mod} {s}"


def fig1(D, plt):
    fig, axs = plt.subplots(3, 1, figsize=(9, 10.5), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0.115, 1, 0.885))
    for ax, (stem, _, _) in zip(axs, SIDES):
        g = lambda k: D[f"{stem}:{k}"]
        lam = g("lam"); bins = bins_of(lam); x = [gmean(lam[a:b]) for a, b in bins]; edges(ax, lam, bins)
        sh = lambda v: np.array([v[a:b].sum() for a, b in bins]) / v.sum()
        e1, e2 = sh(g("s1")), sh(g("s2"))
        binned(ax, lam, bins, sh(lam), "-", "o", "#009E73", label="noise share")
        binned(ax, lam, bins, sh(g("s")), "-", "s", "#000000", yerr=np.abs(e1 - e2) / 2,
                    label="clean drift share")
        binned(ax, lam, bins, sh(np.ones_like(lam)), "--", "^", "#999999", label="dimension share")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xscale("log"); ax.set_ylabel("share per bin")
        ax.set_title(f"{side_title(stem)} ($d$={len(lam)}): noise, drift and dimension share per curvature bin")
    axs[-1].set_xlabel(r"curvature coordinate $\lambda_j$ (eigenvalue of $C_d$ at step 250)")
    axs[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=3, frameon=False)
    fig.get_layout_engine().set(rect=(0, 0.115, 1, 0.885))
    caption(fig, "Fig 1. $q_j,\\lambda_j$: eigenpairs of the bias-corrected column noise covariance $C_d$ at step 250 "
                 "(noise is proportional to curvature per direction, measured, so $\\lambda_j$ is the curvature axis). Per bin: noise share = $\\Sigma_{bin}\\lambda_j/\\Sigma_j\\lambda_j$, clean drift share = $\\Sigma_{bin}s_j/\\Sigma_j s_j$, dimension share = modes in bin / $d$. "
                 "$s_j=(\\bar G_{250}q_j)\\cdot(\\bar G_{1000}q_j)$: cross-checkpoint clean drift energy "
                 "(100 batches per checkpoint). Error bars: half the gap between the two split-half estimates "
                 "(halves of 50 batches). Bins log-spaced, merged to $\\geq$64 modes; grey verticals = bin edges, "
                 "each value drawn as a step across its bin, marker at the bin geometric-mean $\\lambda$. long_cand run.")
    return fig


def fig2(D, plt):
    fig, axs = plt.subplots(3, 1, figsize=(9, 10.5), constrained_layout=True)
    for ax, (stem, _, _) in zip(axs, SIDES):
        g = lambda k: D[f"{stem}:{k}"]
        lam = g("lam"); bins = bins_of(lam); x = [gmean(lam[a:b]) for a, b in bins]; edges(ax, lam, bins)
        rat = lambda v: np.array([v[a:b].sum() / lam[a:b].sum() for a, b in bins])
        e1, e2 = rat(g("s1")), rat(g("s2"))
        binned(ax, lam, bins, rat(g("s")), "-", "s", "#000000", yerr=np.abs(e1 - e2) / 2,
                    label=r"cross-checkpoint (clean): $\Sigma s_j/\Sigma\lambda_j$")
        binned(ax, lam, bins, rat(g("w")), "--", "D", "#CC79A7",
                label=r"within-checkpoint (raw iterate): $\Sigma w_j/\Sigma\lambda_j$")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xscale("log"); ax.set_ylabel("per-step SNR")
        ax.set_title(f"{side_title(stem)}: drift$^2$ / noise per curvature bin")
    axs[-1].set_xlabel(r"curvature coordinate $\lambda_j$ (eigenvalue of $C_d$ at step 250)")
    axs[0].legend(loc="upper left", bbox_to_anchor=(0.0, 1.42), ncol=1, frameon=False)
    fig.get_layout_engine().set(rect=(0, 0.08, 1, 0.92))
    caption(fig, "Fig 2. Per-step SNR of a bin = $\\Sigma_{bin}s_j/\\Sigma_{bin}\\lambda_j$ (drift energy over one batch's "
                 "noise variance along the bin's modes). $s_j$: cross-checkpoint 250$\\times$1000 drift energy "
                 "(error bars: split halves). $w_j=(\\bar G^{(1)}_{250}q_j)\\cdot(\\bar G^{(2)}_{250}q_j)$: two halves of "
                 "the same checkpoint, which keeps the iterate's restoring force $H\\delta_t$. Same basis as Fig 1.")
    return fig


def fig3(D, plt):
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(3, 1, figsize=(9, 10.5), constrained_layout=True)
    for ax, (stem, _, _) in zip(axs, SIDES):
        g = lambda k: D[f"{stem}:{k}"]
        lam = g("lam"); bins = bins_of(lam); x = [gmean(lam[a:b]) for a, b in bins]; edges(ax, lam, bins)
        for rule in ("cand", "phi"):
            for t, ls in ((250, "-"), (750, "--")):
                v = g(f"y_{rule}_{t}") * lam
                v = v / np.median(v)
                binned(ax, lam, bins, [v[a:b].mean() for a, b in bins], ls, "o", COL[rule], ms=3.5)
        ax.axhline(1, color=COL["Tinv"], lw=1.2, ls=":")
        binned(ax, lam, bins, [lam[a:b].mean() / np.median(lam) for a, b in bins], "-.", "", COL["I"], lw=1.2)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylabel(r"$y_j\lambda_j$ / median")
        ax.set_title(f"{side_title(stem)}: rule gain $\\times$ curvature per bin (flat = $T^{{-1}}$)")
    axs[-1].set_xlabel(r"curvature coordinate $\lambda_j$ (eigenvalue of $C_d$ at step 250)")
    hs = [Line2D([], [], color=COL["cand"], marker="o", label=LAB["cand"]),
          Line2D([], [], color=COL["phi"], marker="o", label=LAB["phi"]),
          Line2D([], [], color=COL["Tinv"], ls=":", label=r"$Y=T^{-1}$ (flat)"),
          Line2D([], [], color=COL["I"], ls="-.", label=r"$Y=I$ (slope 1)")]
    axs[0].legend(handles=hs, loc="upper left", bbox_to_anchor=(0.0, 1.45), ncol=2, frameon=False,
                  title="solid: metric at step 250, dashed: step 750", title_fontsize=11)
    fig.get_layout_engine().set(rect=(0, 0.08, 1, 0.92))
    caption(fig, "Fig 3. $y_j=q_j^\\top Yq_j$: gain of a rule's applied d-side metric $Y$ (results/common/states.py; "
                 "candidate = main rule, full-$\\Phi$ = shadow rule) along curvature mode $q_j$ of step 250 (the step-750 "
                 "metric is projected on the same step-250 basis). Bin mean of $y_j\\lambda_j$, normalised by its median "
                 "over all modes. Inverse-curvature preconditioning ($T^{-1}$, $T\\propto C_d$) is flat at 1; no "
                 "preconditioning is $\\lambda_j$/median. Binning and steps as in Fig 1.")
    return fig


def fig4(D, plt):
    fig, axs = plt.subplots(3, 1, figsize=(9, 10.5), constrained_layout=True)
    for ax, (stem, _, _) in zip(axs, SIDES):
        g = lambda k: D[f"{stem}:{k}"]
        lam = g("lam")
        for k, lab, c, ls in (("F_cand", LAB["cand"], COL["cand"], "-"), ("F_phi", LAB["phi"], COL["phi"], "-"),
                              ("F_I", r"$Y=I$", COL["I"], "-."), ("F_Tinv", r"$Y=T^{-1}$", COL["Tinv"], ":")):
            ax.plot(lam, g(k), ls, color=c, lw=1.6, label=lab)
        ax.axhline(0, color="k", lw=0.5); ax.axhline(1, color="k", lw=0.5)
        ax.set_xscale("log"); ax.set_ylabel(r"cumulative progress $F(\lambda)$")
        ax.set_title(f"{side_title(stem)}: share of drift progress from modes with curvature $\\leq\\lambda$")
    axs[-1].set_xlabel(r"curvature coordinate $\lambda$ (eigenvalue of $C_d$ at step 250)")
    axs[0].legend(loc="upper left", bbox_to_anchor=(0.0, 1.35), ncol=4, frameon=False)
    fig.get_layout_engine().set(rect=(0, 0.08, 1, 0.92))
    caption(fig, "Fig 4. $F(\\lambda)$ = tr$(\\bar G_{250}\\,\\Pi_\\lambda Y\\Pi_\\lambda\\,\\bar G_{1000}^T)$ / "
                 "tr$(\\bar G_{250}\\,Y\\,\\bar G_{1000}^T)$, $\\Pi_\\lambda$ = projector on the $C_d$ "
                 "modes with $\\lambda_j \\leq \\lambda$; $Y$ = each rule's metric at step 250. The curve's rise shows "
                 "which curvature range carries the rule's drift progress (scale of $Y$ cancels). Not monotone: "
                 "cross-checkpoint terms can be negative.")
    return fig


def main():
    if "--recompute" in sys.argv or not os.path.exists(CACHE):
        compute()
    D = dict(np.load(CACHE))
    plt = setup()
    os.makedirs(OUT, exist_ok=True)
    for i, f in enumerate((fig1, fig2, fig3, fig4), 1):
        fig = f(D, plt)
        name = ("spectrum_share", "snr", "gain_profile", "progress_cumulative")[i - 1]
        fig.savefig(os.path.join(OUT, f"fig{i}_{name}.png"), dpi=150)
        plt.close(fig)
    print("WROTE", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
