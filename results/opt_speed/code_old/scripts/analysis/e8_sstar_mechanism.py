"""e8 read-out: S̄*(t) per rank along T=4000 ladders, and the rank collapse of the per-step curvature cost b in S.

S̄ = merged Frobenius step ||B dA + dB A||_F (per-pair median; rss = over all pairs), b = second_order_mean of the
loss_delta probe (held-out second-order loss change of one step), t = step. Per rank, fit log b = c0 + p log x + q log t
over 250-step windows, x = rss (merged step) or lr; apply the r16 fit to the r256 windows and report the mean offset.
Usage: python scripts/analysis/e8_sstar_mechanism.py  -> results/e8_sstar_mechanism.json"""
import glob, json, statistics as st
import numpy as np

LADDERS = {"free_T4000": (["e8_qwen05_horizon_T4000_r16", "e8_qwen05_horizon_r16_hi"], ["e8_qwen05_horizon_T4000_r256"], 4000),
           "free_T2000": (["e4d_qwen05_pretrained_r16"], ["e4d_qwen05_pretrained_r256"], 2000),
           "freezeA_T2000": (["e7a_qwen05_freezeA_r16"], ["e7a_qwen05_freezeA_r256", "e7a_qwen05_freezeA_r256_lo"], 2000)}


def load(f):
    r = {"ev": {}, "ms": {}, "sp": {}, "b": {}}
    for line in open(f):
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        e, s = d.get("event"), d.get("step")
        if e == "config":
            r["lr"] = float(d.get("_cli_args", d).get("lr"))
        elif e == "eval":
            r["ev"][s] = d["eval_loss"]
        elif e == "merged_step" and d.get("merged_tangent_over_lr"):
            r["ms"][s] = (d["lr"] * st.median(d["merged_tangent_over_lr"]), d["merged_tangent_rss"])
        elif e == "merged_spectrum":
            r["sp"][s] = (st.median(d["smax_over_lr"]), st.median(d["srank"]))
        elif e == "loss_delta":
            r["b"][s] = d["second_order_mean"]
    return r


def runs(groups, T):
    R = [load(f) for g in groups for f in glob.glob(f"logs/{g}/run_info/logs/log_*.out")]
    return sorted([r for r in R if r["ev"] and max(r["ev"]) == T], key=lambda r: r["lr"])


def vertex(x, y):
    i = int(np.argmin(y))
    if i in (0, len(y) - 1):
        return float("nan")
    c = np.polyfit(np.log(x[i - 1:i + 2]), y[i - 1:i + 2], 2)
    return float(np.exp(-c[1] / (2 * c[0]))) if c[0] > 0 else float("nan")


def windows(R):
    out = []
    for x in R:
        for lo in range(250, max(x["ev"]), 250):
            ss = [s for s in x["b"] if lo < s <= lo + 250 and s in x["ms"]]
            if ss:
                out.append((x["lr"], lo + 125, np.mean([x["ms"][s][1] for s in ss]), np.mean([x["b"][s] for s in ss])))
    return np.array(out)


res = {}
for name, (g16, g256, T) in LADDERS.items():
    R16, R256 = runs(g16, T), runs(g256, T)
    out = {"sstar_t": {}}
    for t in range(500, T + 1, 500):
        v = [vertex(np.array([np.mean([m[0] for s, m in x["ms"].items() if s <= t]) for x in R]),
                    np.array([x["ev"][t] for x in R])) for R in (R16, R256)]
        out["sstar_t"][t] = {"r16": v[0], "r256": v[1], "ratio": v[1] / v[0]}
    W16, W256 = windows(R16), windows(R256)
    for col, xname in ((2, "S"), (0, "lr")):
        M = lambda W: np.column_stack([np.ones(len(W)), np.log(W[:, col]), np.log(W[:, 1])])
        c, *_ = np.linalg.lstsq(M(W16), np.log(W16[:, 3]), rcond=None)
        d = np.log(W256[:, 3]) - M(W256) @ c
        out[f"b_fit_{xname}"] = {"p": c[1], "q": c[2], "cross_rank_offset": float(np.exp(d.mean())), "cross_rank_rms_log": float(np.sqrt((d ** 2).mean()))}
    out["chi_srank_at_T"] = {f"r{r}": {x["lr"]: x["sp"].get(T) for x in R} for r, R in ((16, R16), (256, R256))}
    res[name] = out
    print(name, {t: round(v["ratio"], 2) for t, v in out["sstar_t"].items()},
          "b offset in S %.2fx, in lr %.2fx" % (out["b_fit_S"]["cross_rank_offset"], out["b_fit_lr"]["cross_rank_offset"]))
json.dump(res, open("results/e8_sstar_mechanism.json", "w"), indent=1, default=float)
