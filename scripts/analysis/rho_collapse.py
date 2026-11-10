"""Mean-gradient-to-noise ratio along each run as a function of distance travelled, from training logs.

Central-flow relations (docs/notes/shared_step_size_central_flow.md): with ell = S_tot / (sqrt(s_m) sigma_f) the
effective learning rate and beta(t) = -dL/dln t the progress per unit log time,

    beta(t) = t * ell * ||gbar||^2      =>      rho^2(t) = ||gbar||^2 / sigma_f^2 = sqrt(s_m) beta(t) / (t S_tot sigma_f)

Per run (logs/e9*_drained_adapters_qwen05*, phase 1 = steps 0..2000 at constant learning rate):
  beta(t)   -(L_j - L_i) / ln(t_j / t_i) between consecutive evals, placed at t = sqrt(t_i t_j)
  S_tot     sqrt(n_pairs) * mean over the interval of lr * merged_tangent_over_lr_median
  sigma_f   mean over the interval of the logged pre-clip gradient norm grad_l2 (noise-dominated)
  x         S_med * t, distance per layer
Usage: python scripts/analysis/rho_collapse.py [--out previews/rho_collapse.png]"""
import argparse
import glob
import json
import math
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S_M = (1 - 0.9) / (1 + 0.9)
N_PAIRS = 168
T, SHARE = 2000, 0.4


def runs():
    out = []
    for f in sorted(glob.glob("logs/e9*_drained_adapters_qwen05*/run_info/logs/log_*.out*")):
        ev, S, gn, cfg = {}, {}, {}, None
        for line in open(f):
            if not line.startswith("{"):
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = e.get("event")
            if t == "config" and cfg is None:
                cfg = e
            elif t == "eval" and "eval_loss" in e:
                ev[e["step"]] = e["eval_loss"]
            elif t == "merged_step":
                S[e["step"]] = e["lr"] * e["merged_tangent_over_lr_median"]
            elif t == "train_norms" and "grad_l2" in e:
                gn[e["step"]] = e["grad_l2"]
        ev = {k: v for k, v in ev.items() if k <= 2000}   # some logs continue into the drain (steps 2001..2500)
        if cfg is None or not ev or max(ev) != 2000 or min(ev) > 250:
            continue                                   # keep logs that cover phase 1 (evals 250..2000)
        out.append(dict(rank=cfg["lora_r"], lr=cfg["lr"], ev=ev, S=S, gn=gn))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="previews/rho_collapse.png")
    a = ap.parse_args()
    rs = runs()
    ranks = sorted({r["rank"] for r in rs})
    cmap = plt.get_cmap("viridis")
    col = {rk: cmap(i / max(len(ranks) - 1, 1) * 0.9) for i, rk in enumerate(ranks)}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    rows = []
    for r in sorted(rs, key=lambda r: (r["rank"], r["lr"])):
        hi = r["lr"] == max(q["lr"] for q in rs if q["rank"] == r["rank"])
        steps = sorted(r["ev"])
        xs, ts, rho2 = [], [], []
        for i, j in zip(steps[:-1], steps[1:]):
            beta = -(r["ev"][j] - r["ev"][i]) / math.log(j / i)
            Sm = st.mean(v for k, v in r["S"].items() if i < k <= j)
            sig = st.mean(v for k, v in r["gn"].items() if i < k <= j)
            t = math.sqrt(i * j)
            val = math.sqrt(S_M) * beta / (t * math.sqrt(N_PAIRS) * Sm * sig)
            xs.append(Sm * t); ts.append(t); rho2.append(val)
            rows.append(dict(rank=r["rank"], lr=r["lr"], t=t, x=Sm * t, beta=beta, S_med=Sm, sigma_f=sig, rho2=val))
        kw = dict(color=col[r["rank"]], ls="-" if hi else "--", marker="o" if hi else "s", ms=4, lw=1.4)
        axs[0].plot(xs, rho2, label=f"r{r['rank']}, lr {r['lr']:g}", **kw)
        axs[1].plot(ts, rho2, **kw)
    for ax, xl in zip(axs, (r"distance per layer $x = S\,t$", r"step $t$")):
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(xl); ax.set_ylabel(r"$\rho^2 = \|\bar g\|^2 / \sigma_f^2$")
        ax.axhline(SHARE / (4 * T), color="0.5", lw=0.8, ls=":")
        ax.grid(alpha=0.25, which="both")
    axs[0].set_title("against distance"); axs[1].set_title("against step")
    h, l = axs[0].get_legend_handles_labels()
    axs[1].legend(h, l, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(a.out, dpi=140, bbox_inches="tight")
    json.dump(rows, open("results/tangent_noise/rho_collapse.json", "w"), indent=1)
    for rk in ranks:
        for q in [x for x in rows if x["rank"] == rk]:
            print(f"r{rk:<4d} lr {q['lr']:<8g} t {q['t']:6.0f} x {q['x']:7.3f} beta {q['beta']:.5f} sigma_f {q['sigma_f']:.4f} rho2 {q['rho2']:.3e}")


if __name__ == "__main__":
    main()
