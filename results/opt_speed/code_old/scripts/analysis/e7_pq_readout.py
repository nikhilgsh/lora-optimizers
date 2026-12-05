"""e7 read-out (Qwen2.5-0.5B pretrained PoLoRA, 2000 steps): curvature exponent p and t* per eta ladder, freeze-A (e7a) vs free (e4d, e7b).
Per run, steps >= 1000 (late window) and whole run:
  S̄ = mean of lr * median_pairs merged_tangent_over_lr (as e4d_ba_readout.py),
  a = mean first_order_mean, b = mean second_order_mean (loss_delta probe, 32 fixed eval examples; a + b = held-out loss change of one step),
  t* = -a / (2b), dBA = median over merged_step events of dBA_share_median (fraction of ||step||^2 in dB·A; e7 only).
p = least-squares slope of log b on log S̄ across the ladder (all runs, and the 3 runs around the best final eval loss).
Usage: python scripts/analysis/e7_pq_readout.py [group ...]"""
import glob, json, statistics, sys
import numpy as np

GROUPS = sys.argv[1:] or ["e4d_qwen05_pretrained_r16", "e7b_qwen05_adapters_r16", "e7a_qwen05_freezeA_r16",
                          "e4d_qwen05_pretrained_r256", "e7b_qwen05_adapters_r256", "e7a_qwen05_freezeA_r256",
                          "e7a_qwen05_freezeA_r256_lo"]


def load_run(f):
    segs = sorted(glob.glob(f + ".resume_*"), key=lambda p: int(p.rsplit("_", 1)[1])) + [f]
    lr, S, ab, ev, share = None, {}, {}, {}, []
    for line in (l for p in segs for l in open(p)):
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        e = d.get("event")
        if e == "config":
            lr = d.get("_cli_args", d).get("lr")
        elif e == "eval":
            ev[d["step"]] = d["eval_loss"]
        elif e == "loss_delta":
            ab[d["step"]] = (d["first_order_mean"], d["second_order_mean"])
        elif e == "merged_step":
            if d.get("merged_tangent_over_lr"):
                S[d["step"]] = d["lr"] * statistics.median(d["merged_tangent_over_lr"])
            if "dBA_share_median" in d:
                share.append(d["dBA_share_median"])
    if lr is None or not ev or not ab:
        return None
    r = {"lr": lr, "step": max(ev), "loss": ev[max(ev)], "dBA": float(np.median(share)) if share else float("nan")}
    for tag, lo in (("late", 1000), ("all", 0)):
        st = [s for s in ab if s >= lo]
        a = np.mean([ab[s][0] for s in st]); b = np.mean([ab[s][1] for s in st])
        r[tag] = {"Sbar": float(np.mean([S[s] for s in S if s >= lo])), "a": float(a), "b": float(b), "tstar": float(-a / (2 * b))}
    return r


def slope(rows, tag):
    x = np.log([r[tag]["Sbar"] for r in rows]); y = [r[tag]["b"] for r in rows]
    if min(y) <= 0:
        return float("nan")
    return float(np.polyfit(x, np.log(y), 1)[0])


out = {}
for g in GROUPS:
    rows = [r for f in sorted(glob.glob(f"logs/{g}/run_info/logs/log_*.out")) if (r := load_run(f))]
    if not rows:
        continue
    rows.sort(key=lambda r: r["lr"])
    i = min(range(len(rows)), key=lambda j: rows[j]["loss"])
    near = rows[max(0, i - 1): i + 2]
    res = {"rows": rows, "best_lr": rows[i]["lr"]}
    print(f"== {g}  ({sum(r['step'] == 2000 for r in rows)}/{len(rows)} at step 2000, best lr {rows[i]['lr']})")
    for r in rows:
        L = r["late"]
        print(f"   lr={r['lr']:<8g} loss={r['loss']:.4f} S̄={L['Sbar']:.4g} a={L['a']:.3e} b={L['b']:.3e} t*={L['tstar']:.2f} "
              f"(whole-run t*={r['all']['tstar']:.2f}) dBA={r['dBA']:.4f}")
    for tag in ("late", "all"):
        res[f"p_{tag}_all"] = slope(rows, tag); res[f"p_{tag}_near"] = slope(near, tag)
    print(f"   p (b ∝ S̄^p): late window all-runs {res['p_late_all']:.2f}, near-best {res['p_late_near']:.2f}; "
          f"whole run all-runs {res['p_all_all']:.2f}, near-best {res['p_all_near']:.2f}")
    out[g] = res
json.dump(out, open("results/e7_pq_readout.json", "w"), indent=1)
