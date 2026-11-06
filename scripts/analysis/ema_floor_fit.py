"""EMA floor test readout (results/ema_floor/<name>.out, event ema_eval from lora_playground/weight_ema.py).

floor_ema(n) = L(w_n) - L(w_bar_n), w_bar the bias-corrected EMA over the n steps since resume.
Single-timescale (Ornstein-Uhlenbeck) fit per beta:
    floor_ema(n) = F (1 - v(n)) - c * age(n)
    v(n)   = w^T C w,   C_jk = exp(-|j-k|/tau),   w = normalized EMA weights over the n steps   (variance of w_bar / variance of w)
    age(n) = sum_k w_k (n-1-k)                                                                  (lag of w_bar behind a mean drifting at rate c)
c = 0 or the eta* reference's own descent rate (upper - lower at the bracket step, results/floor_test/bracket.json).
Prints the matched lr/10 drop (bracket 'upper') at the same steps since resume.
"""
import json

import numpy as np
from scipy.optimize import curve_fit

RUNS = ("polora_full_r16", "polora_full_r256")


def model(n, F, tau, c, beta):
    out = []
    for m in n:
        k = np.arange(int(m))
        w = (1 - beta) * beta ** (m - 1 - k)
        w /= w.sum()
        v = w @ np.exp(-np.abs(k[:, None] - k[None, :]) / tau) @ w
        out.append(F * (1 - v) - c * (w * (m - 1 - k)).sum())
    return np.array(out)


def main():
    B = json.load(open("results/floor_test/bracket.json"))
    res = {}
    for name in RUNS:
        ev = [json.loads(l) for l in open(f"results/ema_floor/{name}.out") if l.startswith("{")]
        ev = [d for d in ev if d.get("event") == "ema_eval"]
        br = B[name]
        up = {r["step"] - br["t0"]: r["upper"] for r in br["rows"]}
        lo = [r for r in br["rows"] if r.get("lower") is not None][-1]
        rate = (lo["upper"] - lo["lower"]) / (lo["step"] - br["t0"])
        res[name] = {}
        for beta in sorted({d["beta"] for d in ev}):
            pts = sorted((d["n_avg"], d["floor_ema"]) for d in ev if d["beta"] == beta)
            n = np.array([p[0] for p in pts], float)
            y = np.array([p[1] for p in pts])
            print(f"{name} beta={beta}: " + ", ".join(f"n={int(a)} ema {b:.4f} drop {up.get(int(a), float('nan')):.4f}" for a, b in pts))
            for c in (0.0, rate):
                (F, tau), _ = curve_fit(lambda n, F, tau: model(n, F, tau, c, beta), n, y, p0=(0.007, 100),
                                        bounds=([0, 5], [0.05, 2000]))
                print(f"    OU fit, drift {c:.1e}/step: F={F:.4f} tau={tau:.0f}")
                res[name][f"beta{beta}_drift{c:.1e}"] = {"F": F, "tau": tau}
    json.dump(res, open("results/ema_floor/fit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
