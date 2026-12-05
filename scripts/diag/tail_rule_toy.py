"""Diagonal toy for the relative-tail magnitude rule vs PoLoRA's current rule.

Loss L = 1/2 Σ_i (a_i b_i - θ_i)^2, θ_i = i^-p (i = 1..r), P = Q = I, no momentum.
Product-Muon direction for diagonal factors (msign of a diagonal = sign), with PoLoRA's
relative damping of C_B = diag(b²): D_A,i = sign(g_A,i) / sqrt(b_i² + δ b_max²), symmetric for B.
Magnitude, as in PoLoRA: ΔA = -ρ D_A / ||D_A||_2, ΔB = -ρ D_B / ||D_B||_2 with
    current:  ρ = η / (max a + max b)
    tail:     ρ = η s_δ(BA) / (max a + max b),  s_δ = sqrt(min w² + δ² max w²),  w = a b.
Balanced nonzero init a = b = sqrt(w0) (the compensated-init regime both rules need here).
For each rank and rule, sweep η on a fine log grid, report η* = argmin of L at step T and the
loss there. `--w0_mode abs` uses the same w0 at every rank; `rel` sets w0 = q θ_r.
"""
import argparse
import json

import numpy as np


def run(r, eta, rule, T, p, w0, delta, window=0.1):
    """Final-window (last `window` of steps) means: loss, w_min/θ_r (arith + geometric),
    merged step λ = max|Δw| / θ_r, and the fraction of modes within 10% of target."""
    th = np.arange(1, r + 1, dtype=np.float64) ** (-p)
    a = np.full(r, np.sqrt(w0)); b = a.copy()
    t0 = int(T * (1 - window)); acc = {"L": [], "wmin": [], "lam": [], "solved": []}
    for t in range(T):
        w_prev = a * b
        res = w_prev - th
        gA, gB = b * res, a * res
        DA = np.sign(gA) / np.sqrt(b ** 2 + delta * b.max() ** 2)
        DB = np.sign(gB) / np.sqrt(a ** 2 + delta * a.max() ** 2)
        rho = eta / (a.max() + b.max())
        if rule == "tail":
            w = np.abs(a * b)
            rho *= np.sqrt(w.min() ** 2 + delta ** 2 * w.max() ** 2)
        nA, nB = np.abs(DA).max(), np.abs(DB).max()
        a = a - rho * DA / nA
        b = b - rho * DB / nB
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            return {k: float("nan") for k in ("L", "wmin_ratio", "wmin_ratio_geo", "lam", "solved")}
        if t >= t0:
            w = a * b
            acc["L"].append(0.5 * float(((w - th) ** 2).sum()))
            acc["wmin"].append(float(np.abs(w).min()) / th[-1])
            acc["lam"].append(float(np.abs(w - w_prev).max()) / th[-1])
            acc["solved"].append(float((np.abs(w - th) < 0.1 * th).mean()))
    return {"L": float(np.mean(acc["L"])), "wmin_ratio": float(np.mean(acc["wmin"])),
            "wmin_ratio_geo": float(np.exp(np.mean(np.log(np.maximum(acc["wmin"], 1e-300))))),
            "lam": float(np.mean(acc["lam"])), "solved": float(np.mean(acc["solved"]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", default="16,32,64,128,256")
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--w0_mode", choices=["abs", "rel"], default="rel")
    ap.add_argument("--w0", type=float, default=1e-3, help="abs mode: w0; rel mode: q = w0/θ_r")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ranks = [int(x) for x in a.ranks.split(",")]
    grids = {"current": np.logspace(-5, 0, 61), "tail": np.logspace(-3, 1, 61)}
    out = {"args": vars(a), "rows": []}
    for rule in ("current", "tail"):
        for r in ranks:
            th_r = r ** (-a.p)
            w0 = a.w0 * th_r if a.w0_mode == "rel" else a.w0
            res = [run(r, e, rule, a.T, a.p, w0, a.delta) for e in grids[rule]]
            losses = np.array([x["L"] for x in res])
            i = int(np.nanargmin(losses))
            out["rows"].append(dict(rule=rule, r=r, w0=w0, eta_star=float(grids[rule][i]),
                                    loss_star=float(losses[i]), edge=i in (0, len(losses) - 1),
                                    at_star={k: v for k, v in res[i].items() if k != "L"}))
            print(json.dumps(out["rows"][-1]), flush=True)
    for rule in ("current", "tail"):
        rs = [x for x in out["rows"] if x["rule"] == rule]
        sl = np.polyfit(np.log([x["r"] for x in rs]), np.log([x["eta_star"] for x in rs]), 1)[0]
        out[f"slope_{rule}"] = float(sl)
        print(f"{rule}: d log eta* / d log r = {sl:.3f}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
