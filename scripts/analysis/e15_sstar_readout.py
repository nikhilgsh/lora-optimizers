"""e15 read-out: Qwen2.5-0.5B PoLoRA S* per rank on dense 9-point ladders (r16, r256), 2000 steps + 500-step drain at lr/10.

S-bar = mean over phase-1 steps (<= 2000) of S(t) = lr * median_pairs(merged_tangent_over_lr) (event merged_step), as in
docs/notes/shared_step_size.md. Three end losses per run: L_pre (eval at 2000, the shared_step_size.md definition), L_ema
(0.99 weight average at 2000), L_drain (eval at 2500). S* per rank: vertex of a quadratic in log S-bar fit to the 5
points around the minimum; 16-84% range from 2000 parametric draws of loss jitter sigma (eval noise, shared_step_size.md).
Usage: python scripts/analysis/e15_sstar_readout.py -> results/e15/sstar_readout.json"""
import glob, json, statistics as st
import numpy as np
SIGMA = 0.0017  # eval-loss jitter, shared_step_size.md §1.3
GROUPS = {16: "e15a_qwen_sstar_r16", 256: "e15b_qwen_sstar_r256"}


def load(f):
    r = {"S": [], "ev": {}, "ema": {}}
    for line in open(f):
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        e, s = d.get("event"), d.get("step")
        if e == "config" and "lr" not in r:
            r["lr"] = float(d.get("_cli_args", d).get("lr"))
        elif e == "merged_step" and d.get("merged_tangent_over_lr") and s <= 2000:
            r["S"].append(d["lr"] * st.median(d["merged_tangent_over_lr"]))
        elif e == "eval":
            r["ev"][s] = d["eval_loss"]
        elif e == "ema_eval":
            r["ema"][s] = d["eval_loss_ema"]
    r["Sbar"] = float(np.mean(r["S"]))
    r["L_pre"], r["L_ema"], r["L_drain"] = r["ev"][2000], r["ema"][2000], r["ev"][2500]
    return r


def vertex(x, y, k=5):
    i = int(np.clip(np.argmin(y), k // 2, len(y) - 1 - k // 2))
    sl = slice(i - k // 2, i + k // 2 + 1)
    c = np.polyfit(np.log(x[sl]), y[sl], 2)
    v = -c[1] / (2 * c[0]) if c[0] > 0 else np.nan
    return float(np.exp(v)) if np.isfinite(v) and abs(v) < 50 else float("nan"), bool(0 < np.argmin(y) < len(y) - 1)


out, D = {}, {}
rng = np.random.default_rng(0)
for r, g in GROUPS.items():
    R = sorted([load(f) for f in glob.glob(f"logs/{g}/run_info/logs/log_*.out")], key=lambda x: x["lr"])
    x = np.array([q["Sbar"] for q in R])
    out[r] = {"lr": [q["lr"] for q in R], "Sbar": x.tolist()}
    for key in ("L_pre", "L_ema", "L_drain"):
        y = np.array([q[key] for q in R])
        s, inside = vertex(x, y)
        draws = [vertex(x, y + rng.normal(0, SIGMA, len(y)))[0] for _ in range(2000)]
        lo, hi = np.nanpercentile(draws, [16, 84])
        out[r][key] = {"loss": y.tolist(), "Sstar": s, "range16_84": [float(lo), float(hi)], "min_interior": inside}
        D[(r, key)] = np.array(draws)
for key in ("L_pre", "L_ema", "L_drain"):
    a, b = out[16][key], out[256][key]
    e = np.log(b["Sstar"] / a["Sstar"]) / np.log(16)
    ed = np.log(D[(256, key)] / D[(16, key)]) / np.log(16)
    se = float(np.diff(np.nanpercentile(ed, [16, 84]))[0] / 2)
    out[f"exponent_{key}"] = {"r_Sstar": float(e), "pm": float(se)}
json.dump(out, open("results/e15/sstar_readout.json", "w"), indent=1)
for r in (16, 256):
    print(f"r{r}"); [print(f"  lr {l:.5f}  S {s:.5f}  pre {a:.4f}  ema {b:.4f}  drain {c:.4f}") for l, s, a, b, c in
                     zip(out[r]["lr"], out[r]["Sbar"], out[r]["L_pre"]["loss"], out[r]["L_ema"]["loss"], out[r]["L_drain"]["loss"])]
for key in ("L_pre", "L_ema", "L_drain"):
    print(key, " ".join(f"r{r}: S*={out[r][key]['Sstar']:.5f} [{out[r][key]['range16_84'][0]:.5f},{out[r][key]['range16_84'][1]:.5f}] interior={out[r][key]['min_interior']}" for r in (16, 256)),
          f"| r[S*]={out['exponent_'+key]['r_Sstar']:+.3f} ± {out['exponent_'+key]['pm']:.3f}")
