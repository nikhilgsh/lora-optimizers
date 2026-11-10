"""Mean-gradient-to-noise ratio rho^2 against distance travelled on the Llama-3.2-1B lr grid, from training logs.

Same definitions as scripts/analysis/rho_collapse.py (Qwen2.5-0.5B), on the 24 (rank, lr) runs of
lora_playground.sstar_collapse.load_grid() (Llama-3.2-1B, OpenMathInstruct-2, kl-diag PoLoRA, seed 0, 9000 steps):

    beta(t)  = -(L_j - L_i) / ln(t_j / t_i)     between evals i, j = i + stride, placed at t = sqrt(t_i t_j)
    S_med    = lr * mean over (t_i, t_j] of product_tangent_over_lr_median      (optim_step event, every 100 steps)
    sigma_f  = mean over (t_i, t_j] of the pre-clip gradient norm grad_l2        (train_norms event, every 10 steps)
    x        = S_med * t
    rho2     = sqrt(s_m) * beta / (t * sqrt(n_pairs) * S_med * sigma_f),   s_m = (1 - beta1) / (1 + beta1)

Outputs results/shared_step_size/rho_collapse_llama.json (rows for every stride in --strides) and
previews/rho_collapse_llama.png (one row of panels per stride).
Usage: python scripts/analysis/rho_collapse_llama.py [--strides 1,4] [--t_min 1000]"""
import argparse
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lora_playground import sstar_collapse as sc

S_M = (1 - 0.9) / (1 + 0.9)
RANKS = [16, 32, 64, 128, 256]
RCOL = {r: plt.get_cmap("viridis")(j / 4 * 0.92) for j, r in enumerate(RANKS)}


def grad_norms(path):
    """({step: grad_l2}, n_pairs) from the train_norms events of one log."""
    gn, npair = {}, None
    for line in open(path):
        if '"event": "train_norms"' in line:
            e = json.loads(line)
            if "grad_l2" in e:
                gn[e["step"]] = e["grad_l2"]
                npair = e["n_params_with_grad"] // 2
    return gn, npair


def rows_for(grid, stride, t_min):
    rows = []
    for (r, lr), run in sorted(grid.items()):
        gn, npair = grad_norms(run["path"])
        if not gn:
            print(f"excluded r{r} lr {lr:g}: no grad_l2 in {run['path']}")
            continue
        steps = sorted(run["eval"])
        for i, j in zip(steps[:-stride], steps[stride:]):
            t = math.sqrt(i * j)
            if t < t_min:
                continue
            beta = -(run["eval"][j] - run["eval"][i]) / math.log(j / i)
            Sm = lr * float(np.mean([v for k, v in run["med"].items() if i < k <= j]))
            sig = float(np.mean([v for k, v in gn.items() if i < k <= j]))
            rows.append(dict(stride=stride, rank=r, lr=lr, t=t, x=Sm * t, beta=beta, S_med=Sm, sigma_f=sig, n_pairs=npair,
                             rho2=math.sqrt(S_M) * beta / (t * math.sqrt(npair) * Sm * sig)))
    return rows


def fit(rows, r, x_ref, lr=None):
    """log rho2 = a - p log(x / x_ref) over rows with rho2 > 0; (p, rho2 at x_ref, se of log rho2 at x_ref, n, n_dropped)."""
    q = [d for d in rows if d["rank"] == r and (lr is None or d["lr"] == lr)]
    pos = [d for d in q if d["rho2"] > 0]
    lx, ly = np.log([d["x"] for d in pos]), np.log([d["rho2"] for d in pos])
    A = np.stack([np.ones_like(lx), lx - math.log(x_ref)], 1)
    coef, res, *_ = np.linalg.lstsq(A, ly, rcond=None)
    s2 = float(res[0]) / (len(lx) - 2)
    return -coef[1], math.exp(coef[0]), math.sqrt(s2 * np.linalg.inv(A.T @ A)[0, 0]), len(pos), len(q) - len(pos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strides", default="1,4", help="eval-pair spacings, in units of the eval cadence (250 steps)")
    ap.add_argument("--t_min", type=float, default=1000, help="drop intervals whose geometric-mean step is below this")
    ap.add_argument("--out", default="previews/rho_collapse_llama.png")
    a = ap.parse_args()
    grid = sc.load_grid()
    print(f"{len(grid)} runs: " + ", ".join(f"r{r}:{sum(1 for k in grid if k[0] == r)}" for r in RANKS))
    strides = [int(s) for s in a.strides.split(",")]
    allrows = []
    fig, axes = plt.subplots(len(strides), 3, figsize=(16, 4.4 * len(strides)), squeeze=False)
    for axr, stride in zip(axes, strides):
        rows = rows_for(grid, stride, a.t_min)
        allrows += rows
        lo = max(min(d["x"] for d in rows if d["rank"] == r) for r in RANKS)
        hi = min(max(d["x"] for d in rows if d["rank"] == r) for r in RANKS)
        x_ref = math.sqrt(lo * hi)                      # centre of the distance range every rank covers
        fits = {r: fit(rows, r, x_ref) for r in RANKS}
        for r in RANKS:
            q = [d for d in rows if d["rank"] == r and d["rho2"] > 0]
            x, y = np.array([d["x"] for d in q]), np.array([d["rho2"] for d in q])
            axr[0].plot(x, y, "o", ms=2.5, color=RCOL[r], alpha=0.45)
            axr[1].plot(x, y * x * 1e4, "o", ms=2.5, color=RCOL[r], alpha=0.45)
            p, y0, _, _, _ = fits[r]
            xs = np.array([x.min(), x.max()])
            axr[0].plot(xs, y0 * (xs / x_ref) ** -p, color=RCOL[r], lw=1.8, label=f"r={r}")
            axr[1].plot(xs, y0 * (xs / x_ref) ** -p * xs * 1e4, color=RCOL[r], lw=1.8)
        axr[0].set_xscale("log"); axr[0].set_yscale("log"); axr[1].set_xscale("log"); axr[1].set_ylim(0, None)
        for ax in axr[:2]:
            ax.set_xlabel(r"distance per layer $x = S\,t$"); ax.axvline(x_ref, color="0.8", lw=0.8)
            ax.grid(alpha=0.25, which="both")
        axr[0].set_ylabel(r"$\rho^2 = \|\bar g\|^2/\sigma_f^2$"); axr[1].set_ylabel(r"$\rho^2 x$  ($\times 10^{-4}$)")
        axr[0].set_title(f"(a) eval pairs {250 * stride} steps apart; lines: per-rank power-law fit", fontsize=10)
        axr[1].set_title("(b) same, multiplied by x", fontsize=10)
        y16 = fits[16][1]
        axr[2].errorbar(RANKS, [fits[r][1] / y16 for r in RANKS], yerr=[fits[r][1] / y16 * fits[r][2] for r in RANKS],
                        fmt="-o", color="k", capsize=3)
        axr[2].axhline(1, color="0.6", lw=0.8)
        axr[2].set_xscale("log", base=2); axr[2].set_xticks(RANKS); axr[2].set_xticklabels([str(r) for r in RANKS])
        axr[2].set_ylim(0, None); axr[2].set_xlabel("rank r")
        axr[2].set_ylabel(f"fitted $\\rho^2$ at x = {x_ref:.1f}, relative to r=16")
        axr[2].set_title("(c) offset between ranks at one distance", fontsize=10)
        axr[2].legend(*axr[0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8,
                      frameon=False)
        print(f"\nstride {stride} ({250 * stride} steps), t >= {a.t_min:g}, x_ref = {x_ref:.2f}")
        print("rank  exponent  rho2(x_ref)  rel_r16  se_log   n  n_nonpositive")
        for r in RANKS:
            p, y0, se, n, nd = fits[r]
            print(f"r{r:<4d} {p:7.2f}   {y0:.3e}   {y0 / y16:6.2f}  {se:6.3f} {n:4d} {nd:4d}")
        print("within-rank: fitted rho2(x_ref) per learning rate, relative to the pooled fit of that rank")
        for r in RANKS:
            parts = []
            for lr in sorted({d["lr"] for d in rows if d["rank"] == r}):
                q = [d for d in rows if d["rank"] == r and d["lr"] == lr and d["rho2"] > 0]
                if len(q) >= 4 and min(d["x"] for d in q) <= x_ref <= max(d["x"] for d in q):
                    parts.append(f"{lr:g}:{fit(rows, r, x_ref, lr)[1] / fits[r][1]:.2f}")
                else:
                    parts.append(f"{lr:g}:-")
            print(f"r{r:<4d} " + "  ".join(parts))
    fig.tight_layout()
    fig.savefig(a.out, dpi=130, bbox_inches="tight")
    json.dump(allrows, open("results/shared_step_size/rho_collapse_llama.json", "w"), indent=1)

    # per rank at its best learning rate: late-time slope and noise norm
    print("\nbest learning rate per rank (lowest eval loss at 9000): beta from eval 6000 -> 9000, sigma_f over 8000..9000")
    print("rank  lr       L(9000)   beta_t   sigma_f   S_med")
    sig = {}
    for r in RANKS:
        lr, run = min(((k[1], v) for k, v in grid.items() if k[0] == r), key=lambda kv: kv[1]["eval"][9000])
        gn, _ = grad_norms(run["path"])
        beta = -(run["eval"][9000] - run["eval"][6000]) / math.log(9000 / 6000)
        sig[r] = float(np.mean([v for k, v in gn.items() if 8000 < k <= 9000]))
        Sm = lr * float(np.mean([v for k, v in run["med"].items() if 8000 < k <= 9000]))
        print(f"r{r:<4d} {lr:<8g} {run['eval'][9000]:.4f}   {beta:.5f}  {sig[r]:.4f}   {Sm:.5f}")
    print("sigma_f rank exponent (best-lr runs): %.2f" % np.polyfit(np.log(RANKS), np.log([sig[r] for r in RANKS]), 1)[0])


if __name__ == "__main__":
    main()
