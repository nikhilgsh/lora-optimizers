"""What does the M2+M3p final-loss residual track? Run-level covariates of S(t) against the residual.

Inputs: results/s_loss_model/dataset.json (s_loss_dataset.py) and fits.json (s_loss_fit.py, variant
"M2+M3p joint", whose S_m is read from the fit). Residual e = predicted - actual final eval loss, complete runs.

Covariates, from S(t) on every step 1..N (s_loss_dataset.s_per_step), S_m = fitted drag scale,
S* = 0.036 (shared optimum step size, docs/notes/sstar_rank_invariance.md):
  peak            max_t S(t)
  n_above_Sm      #steps with S > S_m, as a fraction of N      (likewise n_above_Sstar)
  tau_above_Sm    sum of S over steps with S > S_m             (likewise tau_above_Sstar)
  excess2_Sm      sum_t max(S - S_m, 0)^2
  drop            peak - S(N)
  decay20/50      (S(t0) - S(N)) / (N - t0), t0 = start of the last 20% / 50% of the run
  frac_decay      (N - t90)/N, t90 = last step with S >= 0.9 peak
  N, tau_total    horizon and sum_t S(t) (added to test the horizon trend); drop_x_N = drop * N
Regressions (least squares, intercept): residual ~ covariate; ~ covariate + rank factor; ~ pair + rank factor.

Figure previews/s_loss_residual.png: per-eval residual and S(t) of the worst runs plus a constant-lr control.

    python scripts/analysis/s_loss_residual_diag.py
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import os

import numpy as np

from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
OUT = os.path.join(ROOT, "results/s_loss_model")
V = "M2+M3p joint"
S_STAR = 0.036
_spec = importlib.util.spec_from_file_location("s_loss_dataset", os.path.join(os.path.dirname(__file__), "s_loss_dataset.py"))
DS = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(DS)


def covariates(S, S_m):
    N = len(S)
    pk = float(S.max())
    t90 = int(np.flatnonzero(S >= 0.9 * pk)[-1]) + 1
    c = dict(peak=pk, drop=pk - float(S[-1]), frac_decay=(N - t90) / N,
             excess2_Sm=float(np.sum(np.clip(S - S_m, 0, None) ** 2)),
             N=float(N), tau_total=float(S.sum()), drop_x_N=(pk - float(S[-1])) * N)
    for name, thr in (("Sm", S_m), ("Sstar", S_STAR)):
        m = S > thr
        c[f"n_above_{name}"] = float(m.mean())
        c[f"tau_above_{name}"] = float(S[m].sum())
    for f in (20, 50):
        t0 = int(N * (1 - f / 100))
        c[f"decay{f}"] = float((S[t0 - 1] - S[-1]) / (N - t0))
    return c


def r2(X, y):
    X = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return 1 - np.sum((y - X @ b) ** 2) / np.sum((y - y.mean()) ** 2), b


def main():
    rows = {r["run_id"]: r for r in json.load(open(os.path.join(OUT, "dataset.json")))}
    fits = json.load(open(os.path.join(OUT, "fits.json")))
    S_m = fits["params"][V]["extras"]["S_m"]["value"]
    runs = [x for x in fits["runs"] if x["complete"]]
    cov, y, rank, keys = [], [], [], []
    for x in runs:
        r = rows[x["run_id"]]
        cov.append(covariates(DS.s_per_step(r), S_m)); y.append(x[V]["final_err"]); rank.append(r["rank"])
        keys.append(x)
    names = list(cov[0])
    C = {n: np.array([c[n] for c in cov]) for n in names}
    y = np.array(y)
    ranks = sorted(set(rank))
    R = np.array([[1.0 * (k == q) for q in ranks[1:]] for k in rank])
    base, _ = r2(R, y)
    print(f"n={len(y)} complete runs; S_m={S_m:.4f}; residual std {y.std():.4f}; rank factor alone R2 {base:.2f}")
    print(f"{'covariate':<16}{'R2':>6}{'sign':>6}{'R2 +rank':>10}{'sign':>6}")
    single = {}
    for n in names:
        z = (C[n] - C[n].mean()) / C[n].std()
        a, b = r2(z[:, None], y); a2, b2 = r2(np.column_stack([z, R]), y)
        single[n] = (a2, b2[1])
        print(f"{n:<16}{a:>6.2f}{'+' if b[1] > 0 else '-':>6}{a2:>10.2f}{'+' if b2[1] > 0 else '-':>6}")
    pairs = []
    for a, b in itertools.combinations(names, 2):
        Z = np.column_stack([(C[a] - C[a].mean()) / C[a].std(), (C[b] - C[b].mean()) / C[b].std(), R])
        q, coef = r2(Z, y)
        pairs.append((q, a, b, coef[1], coef[2]))
    pairs.sort(reverse=True)
    print("best pairs (+ rank factor):")
    for q, a, b, ca, cb in pairs[:5]:
        print(f"  {a} ({'+' if ca > 0 else '-'}) & {b} ({'+' if cb > 0 else '-'}): R2 {q:.2f}")
    best = max(single, key=lambda n: single[n][0])
    print(f"best single (+ rank): {best} R2 {single[best][0]:.2f}")

    # horizon trend at fixed peak: r256 cosine lr 0.1 at N = 6000/7000/9000
    for label, cols in ((best, [best]), (f"{pairs[0][1]}+{pairs[0][2]}", [pairs[0][1], pairs[0][2]])):
        Z = np.column_stack([C[c] for c in cols] + [R])
        _, coef = r2(Z, y)
        fitted = np.column_stack([np.ones(len(y)), Z]) @ coef
        sel = [i for i, x in enumerate(keys) if x["rank"] == 256 and x["family"] == "cosine" and x["lr"] == 0.1]
        sel.sort(key=lambda i: keys[i]["horizon"])
        print(f"horizon trend r256 cosine lr 0.1 under {label}: "
              + "; ".join(f"N={keys[i]['horizon']} resid {y[i]:+.4f} fitted {fitted[i]:+.4f}" for i in sel))
    figure(fits, rows, S_m)


def figure(fits, rows, S_m):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    want = [(256, "cosine", 0.17), (16, "cosine", 0.17), (16, "cosine", 0.1), (256, "cosine", 0.1), (256, "constant", 0.1)]
    sel = []
    for rk, fam, lr in want:
        xs = [x for x in fits["runs"] if x["rank"] == rk and x["family"] == fam and x["lr"] == lr
              and x["horizon"] == 9000 and x["complete"]]
        sel.append(xs[0])
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12, "legend.fontsize": 11})
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    colors = ["#c0392b", "#2471a3", "#5dade2", "#e59866", "#7f8c8d"]
    for x, c in zip(sel, colors):
        lab = f"r{x['rank']} {x['family']} lr {x['lr']:g}"
        st, pr = np.array(x[V]["eval_steps"]), np.array(x[V]["pred"])
        ev = dict(zip(rows[x["run_id"]]["eval_steps"], rows[x["run_id"]]["eval_loss"]))
        axs[0].plot(st, pr - np.array([ev[s] for s in st]), "-o", ms=3, color=c, label=lab)
        S = DS.s_per_step(rows[x["run_id"]])
        axs[1].plot(np.arange(1, len(S) + 1), S, color=c)
    axs[0].axhline(0, color="k", ls="--", lw=1)
    axs[0].set(xlabel="step", ylabel="predicted - actual eval loss",
               title="Where does the residual build up? (fit exact => on the dashed line)")
    axs[1].axhline(S_m, color="k", ls="--", lw=1)
    axs[1].axhline(S_STAR, color="k", ls=":", lw=1)
    axs[1].set(xlabel="step", ylabel="merged step size S", yscale="log",
               title="S(t) of the same runs (dashed: $S_m$; dotted: $S^*$)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=5, frameon=False)
    os.makedirs(os.path.join(ROOT, "previews"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "previews/s_loss_residual.png"), dpi=130)


if __name__ == "__main__":
    main()
