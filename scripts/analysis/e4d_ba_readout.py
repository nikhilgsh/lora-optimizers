"""Read-out of e4d (Qwen2.5-0.5B pretrained, PoLoRA, 2000 steps): does the final adapter norm ||BA||* transfer across rank like S̄*?
Per run: final eval loss, S̄ (as e5_modsplit_readout.py: run mean of lr * median_pairs merged_tangent_over_lr),
BA = adapter_norm_median at the last merged_step event (median over pairs of ||B A||_F, raw factors, no alpha/r).
X* = vertex of a quadratic of loss in log X through the 3 runs around the lowest loss, for X in {S̄, BA}.
Usage: python scripts/analysis/e4d_ba_readout.py [group ...]"""
import glob, json, statistics, sys
import numpy as np
groups = sys.argv[1:] or ["e4d_qwen05_pretrained_r16", "e4d_qwen05_pretrained_r256"]
out = {}
for g in groups:
    rows = []
    for f in sorted(glob.glob(f"logs/{g}/run_info/logs/log_*.out")):
        segs = sorted(glob.glob(f + ".resume_*"), key=lambda p: int(p.rsplit("_", 1)[1])) + [f]
        lr, S, BA, ev = None, {}, {}, {}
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
            elif e == "merged_step":
                if d.get("merged_tangent_over_lr"):
                    S[d["step"]] = d["lr"] * statistics.median(d["merged_tangent_over_lr"])
                if "adapter_norm_median" in d:
                    BA[d["step"]] = d["adapter_norm_median"]
        if lr is None or not ev:
            continue
        last = max(ev)
        rows.append({"lr": lr, "step": last, "loss": ev[last], "Sbar": float(np.mean(list(S.values()))),
                     "BA": BA[max(BA)] if BA else float("nan"), "BA_step": max(BA) if BA else None})
    rows.sort(key=lambda r: r["lr"])
    print(f"== {g}: {sum(r['step'] == 2000 for r in rows)}/{len(rows)} runs at step 2000")
    for r in rows:
        print(f"   lr={r['lr']:<8g} loss={r['loss']:.4f} Sbar={r['Sbar']:.4g} BA={r['BA']:.4g} (step {r['BA_step']})")
    i = min(range(len(rows)), key=lambda j: rows[j]["loss"])
    res = {"best_lr": rows[i]["lr"], "rows": rows}
    if 0 < i < len(rows) - 1:
        y = [rows[j]["loss"] for j in (i - 1, i, i + 1)]
        for k in ("Sbar", "BA"):
            c = np.polyfit(np.log([rows[j][k] for j in (i - 1, i, i + 1)]), y, 2)
            res[k + "_star"] = float(np.exp(-c[1] / (2 * c[0]))) if c[0] > 0 else float("nan")
        print(f"   best lr={rows[i]['lr']}  S̄*={res['Sbar_star']:.4g}  ||BA||*={res['BA_star']:.4g}")
    else:
        print(f"   best lr={rows[i]['lr']} at grid EDGE")
    out[g] = res
if len(out) == 2:
    a, b = out.values()
    if "Sbar_star" in a and "Sbar_star" in b:
        print(f"ratio second/first: S̄* {b['Sbar_star'] / a['Sbar_star']:.3f}  ||BA||* {b['BA_star'] / a['BA_star']:.3f}")
json.dump(out, open("results/e4d_ba_readout.json", "w"), indent=1)
