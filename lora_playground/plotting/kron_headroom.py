"""Dense vs diagonal P, Q (kl-rotdiag-polar-lora) figure.

Plan and evidence: docs/plans/kron_preconditioner_headroom.md. Notebook:
notebooks/kron_preconditioner_headroom.ipynb. Reuses the paper-plots library's
arm matching (canonical labels + recorded-field check) and sigma.
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt

from lora_playground.loader import load_runs
from lora_playground.plotting import arms as _arms
from lora_playground.plotting.labels import canonical_arm_label, canonical_colors
from lora_playground.plotting.paper_plots_lib import SIGMA, _canonical_variant_key, cell
# Dense-metric ceiling: does a better P, Q than the diagonal buy loss? Arms go
# through `arms.py` like every panel; labels are what the figure prints.
ROTDIAG_ARMS = {
    "AdamW": _arms.ADAMW,
    "PoLoRA (diagonal P, Q)": _arms.PROTO,
    "Dense P, Q (basis refresh 50)": _arms.ROTDIAG,
    "Dense P, Q, stale basis (refresh 500)": _arms.ROTDIAG_STALE,
}


def rotdiag_headroom_panel(model="meta-llama/Llama-3.2-1B", data_key="openmath",
                           rank=256, lr=1e-2, horizon=2000):
    """Dense P, Q (kl-rotdiag-polar-lora) against the diagonal protagonist.

    Not built on `_records_figure`: the dense arms run 2000 steps, and that
    primitive classifies anything short of the workload's 9000-step horizon as
    partial, so it cannot draw them. Constant LR, so every run's loss at a given
    step is comparable regardless of its own `max_steps` (CLAUDE.md).

    (a) eval loss vs step at `lr`: every PoLoRA run at that lr (the same-commit
        control solid, earlier repeats as a min-max band), each dense arm at
        every lr it has, and AdamW at its best final-loss lr for scale.
    (b) dense minus diagonal at matched steps, against the spread of the
        diagonal repeats and SIGMA.
    (c) speedup vs AdamW: for each AdamW eval step s, s divided by the step at
        which the arm first reaches AdamW's step-s loss (linear interpolation,
        only where reached within the arm's horizon).
    """
    import numpy as np

    common = cell(model, data_key, rank)
    # Historical runs omit flags added after they ran, so a raw `where` on the
    # full arm predicate drops them; the canonical labeler resolves absent
    # default-valued fields (as `_records_figure`'s path does). It has no label
    # for kl-rotdiag-polar-lora, whose runs all record every field, so those
    # arms match their predicate directly.
    canon = _canonical_variant_key(common, {k: v for k, v in ROTDIAG_ARMS.items()
                                            if canonical_arm_label(v) is not None})

    def recorded_fields_match(cfg, pred):
        # The canonical label ignores some pinned fields (global_batch_size),
        # so every arm field a run DOES record must also match.
        for k, v in pred.items():
            if k not in cfg:
                continue
            ok = cfg[k] in v if isinstance(v, (tuple, list, set, frozenset)) else cfg[k] == v
            if not ok:
                return False
        return True

    def runs(label):
        pred = ROTDIAG_ARMS[label]
        if canonical_arm_label(pred) is not None:
            src = [(c, e) for c, e in load_runs(
                where={**common, "optimizer": pred["optimizer"]}, warn_cross_commit=False)
                if canon(c) == label and recorded_fields_match(c, pred)]
        else:
            src = load_runs(where={**pred, **common}, warn_cross_commit=False)
        out = []
        for cfg, ev in src:
            pts = sorted((e["step"], e["eval_loss"]) for e in ev
                         if e.get("eval_loss") is not None and math.isfinite(e["eval_loss"]))
            if pts:
                out.append((cfg, np.array(pts, dtype=float)))
        return out

    def first_reach(curve, target):
        s, y = curve[:, 0], curve[:, 1]
        hit = np.nonzero(y <= target)[0]
        if not len(hit):
            return None
        k = hit[0]
        if k == 0:
            return s[0]
        return s[k - 1] + (target - y[k - 1]) * (s[k] - s[k - 1]) / (y[k] - y[k - 1])

    colors = canonical_colors(list(ROTDIAG_ARMS))
    proto = [r for r in runs("PoLoRA (diagonal P, Q)") if r[0]["lr"] == lr]
    dense_commits = {c.get("git_commit") for lab in ROTDIAG_ARMS if "Dense" in lab
                     for c, _ in runs(lab)}
    # Same-commit control: the diagonal run launched with the dense arms.
    control = [r for r in proto if r[0].get("max_steps") == horizon
               and r[0].get("git_commit") in dense_commits]
    repeats = [r for r in proto if r[0].get("max_steps", 0) > horizon]
    adamw = runs("AdamW")
    adamw_best = min(adamw, key=lambda r: r[1][-1, 1]) if adamw else None

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    ax, axd, axs = axes
    steps = np.arange(250, horizon + 1, 250)
    rep = np.array([[np.interp(t, c[:, 0], c[:, 1]) for t in steps] for _, c in repeats]) \
        if repeats else None
    pc = colors["PoLoRA (diagonal P, Q)"]
    if rep is not None:
        ax.fill_between(steps, rep.min(0), rep.max(0), color=pc, alpha=0.18, lw=0,
                        label=f"PoLoRA, {len(repeats)} earlier runs (min-max)")
    base = None
    for _, c in control[:1]:
        base = c
        ax.plot(c[:, 0], c[:, 1], "-", color=pc, lw=2, label="PoLoRA (diagonal), same commit")
    if adamw_best is not None:
        c = adamw_best[1]
        m = c[:, 0] <= horizon
        ax.plot(c[m, 0], c[m, 1], "-", color=colors["AdamW"], lw=1.5,
                label=f"AdamW (lr {adamw_best[0]['lr']:g})")
    ls = {lr: "-", 3e-3: ":", 3e-2: "--"}
    dense_curves = []
    for label in ("Dense P, Q (basis refresh 50)", "Dense P, Q, stale basis (refresh 500)"):
        for cfg, c in sorted(runs(label), key=lambda r: r[0]["lr"]):
            tag = f"{label}, lr {cfg['lr']:g}"
            ax.plot(c[:, 0], c[:, 1], ls.get(cfg["lr"], "-."), color=colors[label], lw=2,
                    alpha=1.0 if cfg["lr"] == lr else 0.6, label=tag)
            dense_curves.append((tag, cfg, c, colors[label]))
    ax.set_xlim(0, horizon + 50)
    lo = min([c[c[:, 0] <= horizon, 1].min() for *_, c, _ in dense_curves] + ([base[:, 1].min()] if base is not None else []))
    ax.set_ylim(lo - 0.005, lo + 0.1)
    ax.set_xlabel("step"); ax.set_ylabel("eval loss"); ax.set_title("(a) eval loss")

    if base is not None:
        if rep is not None:
            half = (rep.max(0) - rep.min(0)) / 2
            axd.fill_between(steps, -half, half, color=pc, alpha=0.18, lw=0,
                             label="half-range of earlier PoLoRA runs")
        axd.axhspan(-SIGMA, SIGMA, color="0.85", alpha=0.5, lw=0, label=f"±σ = {SIGMA}")
        axd.axhline(0, color=pc, lw=1)
        for tag, cfg, c, col in dense_curves:
            t = c[:, 0][np.isin(c[:, 0], base[:, 0])]
            d = [c[c[:, 0] == x, 1][0] - base[base[:, 0] == x, 1][0] for x in t]
            axd.plot(t, d, marker="o", ms=3, color=col, alpha=1.0 if cfg["lr"] == lr else 0.6,
                     ls=ls.get(cfg["lr"], "-."), label=tag)
    axd.set_xlim(0, horizon + 50)
    axd.set_xlabel("step"); axd.set_ylabel("loss − PoLoRA (same commit)")
    axd.set_title("(b) difference from diagonal at matched step")

    if adamw_best is not None:
        a = adamw_best[1]
        for tag, cfg, c, col in [("PoLoRA (diagonal), same commit", None, base, pc)] + \
                [(t, cf, c, col) for t, cf, c, col in dense_curves if cf["lr"] == lr]:
            if c is None:
                continue
            xs, ys = [], []
            for s_a, y_a in a:
                hit = first_reach(c, y_a)
                if hit is not None and hit > c[0, 0]:
                    xs.append(s_a); ys.append(s_a / hit)
            axs.plot(xs, ys, "o-", ms=3, color=col, label=tag)
        axs.axhline(1, color=colors["AdamW"], lw=1)
    axs.set_xlabel("AdamW step"); axs.set_ylabel("speedup vs AdamW (steps)")
    axs.set_title(f"(c) speedup vs AdamW, lr {lr:g}")

    handles, labels = [], []
    for a_ in axes:
        for h, l in zip(*a_.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02),
               ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"Dense vs diagonal P, Q — {model.split('/')[-1]} {data_key}, $r={rank}$", y=1.02)
    fig.tight_layout()
    return fig
