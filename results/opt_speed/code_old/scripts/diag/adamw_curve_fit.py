"""Schedule-aware loss-curve fit to every eval point of the tuned-lr AdamW batch-16 runs on Llama-3.2-1B / OpenMath
r=256 (lr 3e-4: linear decay to 0 at 9000 / 13500 / 18000 steps, constant, cosine, WSD with the last 50% decayed), and
a profile over the floor L* to say whether L* and the exponent are identified.

Model (per eval step t of a run with lr schedule η_τ, peak η0):
  L(t) = L* + A · S1(t)^(−γ) − C · S2(t),
  S1(t) = Σ_{τ≤t} η_τ/η0                              (cumulative lr, in peak-lr steps),
  S2(t) = Σ_{τ≤t} m_τ,  m_τ = λ m_{τ−1} + (η_{τ−1} − η_τ)/η0   (annealing area with memory λ).
For fixed (L*, γ, λ) the model is linear in (A, C) -> least squares; γ and λ are minimised on grids. Profile:
SSE(L*) = min over the rest; the 95% interval is {L*: n ln(SSE(L*)/SSE_min) ≤ 3.84} (Gaussian errors, σ unknown).
Fitted three times, on eval steps ≥ 0, ≥ 1000 and ≥ 2500. The schedule is reconstructed in closed form and checked against the `lr` logged at every eval.

    python scripts/diag/adamw_curve_fit.py      # writes results/alignment/adamw_curve_fit.json
"""
import glob
import json
import math
import os

import numpy as np

from ml_utils.rootdir import setup_root

ROOT = str(setup_root(__file__))
RUNS = [  # (group, max_steps, schedule)
    ("rebuttal_lin0_adamw_llama32_openmath_r256", 9000, "linear"),
    ("rebuttal_lin0_ms13500_adamw_llama32_openmath_r256", 13500, "linear"),
    ("rebuttal_lin0_ms18000_adamw_llama32_openmath_r256", 18000, "linear"),
    ("e3_adamw_llama32_openmath_r256", 9000, "constant"),
    ("e3_cosine_adamw_llama32_openmath_r256", 9000, "cosine"),
    ("rebuttal_wsd50_adamw_llama32_openmath_r256", 9000, "wsd50"),
]
LR = 3e-4


def sched(kind, T):
    t = np.arange(T + 1, dtype=np.float64)
    if kind == "linear":
        return 1 - t / T
    if kind == "constant":
        return np.ones_like(t)
    if kind == "cosine":
        return 0.5 * (1 + np.cos(math.pi * t / T))
    if kind == "wsd50":
        return np.where(t < T / 2, 1.0, 1 - (t - T / 2) / (T / 2))
    raise ValueError(kind)


def load():
    data = []
    for g, T, kind in RUNS:
        hit = 0
        for f in sorted(glob.glob(os.path.join(ROOT, "logs", g, "run_info/logs/log_*.out"))):
            cfg, ev = None, []
            for line in open(f):
                if not line.startswith("{"):
                    continue
                d = json.loads(line)
                if cfg is None and "_cli_args" in d:
                    cfg = d["_cli_args"]
                elif d.get("event") == "eval":
                    ev.append(d)
            if cfg["lr"] != LR or cfg["max_steps"] != T:
                continue
            assert cfg["optimizer"] == "adamw" and cfg["lora_r"] == 256 and cfg["warmup_steps"] == 0
            assert cfg["batch_size"] * cfg["grad_accum_steps"] == 16 and "openmath" in cfg["data_dir"]
            eta = sched(kind, T)
            for d in ev:   # logged lr is the lr after `step` scheduler steps (or the one used at that step)
                ok = min(abs(d["lr"] - LR * eta[d["step"]]), abs(d["lr"] - LR * eta[d["step"] - 1]))
                assert ok < 1e-3 * LR, (g, d["step"], d["lr"], LR * eta[d["step"]])
            steps = sorted({d["step"]: d["eval_loss"] for d in ev}.items())
            data.append(dict(group=g, kind=kind, T=T, eta=eta, steps=[s for s, _ in steps], L=[y for _, y in steps]))
            hit += 1
        assert hit == 1, (g, hit)
    return data


def features(data, lam, min_step=0):
    s1, s2, y = [], [], []
    for r in data:
        eta = r["eta"]
        m = np.zeros_like(eta)
        for i in range(1, len(eta)):
            m[i] = lam * m[i - 1] + (eta[i - 1] - eta[i])
        S1 = np.cumsum(eta[1:])            # S1(t) = Σ_{τ=1..t} η_τ
        S2 = np.cumsum(m[1:])
        for s, L in zip(r["steps"], r["L"]):
            if s < min_step:
                continue
            s1.append(S1[s - 1])
            s2.append(S2[s - 1])
            y.append(L)
    return np.array(s1), np.array(s2), np.array(y)


def fit(data, min_step):
    gammas = np.exp(np.linspace(math.log(0.02), math.log(3.0), 140))
    lams = [0.99, 0.995, 0.999, 0.9995]
    feats = {lam: features(data, lam, min_step) for lam in lams}
    n = len(feats[lams[0]][2])
    Ls = np.linspace(0.0, 0.33, 331)
    prof = []
    for Lstar in Ls:
        best = (math.inf, None)
        for lam in lams:
            s1, s2, y = feats[lam]
            for g in gammas:
                X = np.stack([s1 ** (-g), -s2], 1)
                coef, *_ = np.linalg.lstsq(X, y - Lstar, rcond=None)
                if coef[0] <= 0:
                    continue
                sse = float(((X @ coef - (y - Lstar)) ** 2).sum())
                if sse < best[0]:
                    best = (sse, dict(L_star=float(Lstar), gamma=float(g), lam=lam, A=float(coef[0]),
                                      C=float(coef[1]), sse=sse))
        if best[1]:
            prof.append(best[1])
    smin = min(p["sse"] for p in prof)
    ok = [p for p in prof if n * math.log(p["sse"] / smin) <= 3.84]
    return dict(min_step=min_step, n_points=n, best=min(prof, key=lambda p: p["sse"]), rmse=math.sqrt(smin / n),
                L_star_ci95=[min(p["L_star"] for p in ok), max(p["L_star"] for p in ok)],
                gamma_over_ci=[min(p["gamma"] for p in ok), max(p["gamma"] for p in ok)],
                profile_dNLL={f"{p['L_star']:.2f}": round(n / 2 * math.log(p["sse"] / smin), 2) for p in prof[::30]},
                grid=dict(L_star=[0.0, 0.33], gamma=[0.02, 3.0], lam=lams))


def main():
    data = load()
    out = dict(runs=[(r["group"], r["kind"], r["T"], len(r["steps"])) for r in data],
               fits=[fit(data, m) for m in (0, 1000, 2500)])
    os.makedirs(os.path.join(ROOT, "results/alignment"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results/alignment/adamw_curve_fit.json"), "w"), indent=1)
    for f_ in out["fits"]:
        print(json.dumps({k: v for k, v in f_.items() if k != "grid"}))


if __name__ == "__main__":
    main()
