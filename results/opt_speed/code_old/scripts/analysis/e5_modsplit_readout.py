"""Read-out of the e5 module-split sweeps (PoLoRA on Llama-3.2-1B / OpenMath, 2000 steps, attention-only or MLP-only LoRA).
Per group and lr: final eval loss (step 2000), S̄ = run mean of lr * median over pairs of merged_tangent_over_lr,
g = S̄/lr, and t* = -a/(2b) from loss_delta (a = first_order_mean, b = second_order_mean, means over steps >= 1000).
S̄* = vertex of a quadratic in log S̄ through the 3 runs around the lowest loss (same rule as shared_step_size_table.py).
Usage: python scripts/analysis/e5_modsplit_readout.py [group ...]"""
import glob, json, statistics, sys
import numpy as np
groups = sys.argv[1:] or ["e5_modsplit_attn_r16", "e5_modsplit_attn_r256", "e5_modsplit_mlp_r16", "e5_modsplit_mlp_r256"]
for g in groups:
    rows = []
    for f in sorted(glob.glob(f"logs/{g}/run_info/logs/log_*.out")):
        # a resumed task leaves its earlier segment(s) in <log>.resume_<k>; read them first, key events by step
        segs = sorted(glob.glob(f + ".resume_*"), key=lambda p: int(p.rsplit("_", 1)[1])) + [f]
        lines = (line for p in segs for line in open(p))
        lr, S, ev, a, b, fin = None, {}, {}, {}, {}, None
        for line in lines:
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
            elif e == "merged_step" and d.get("merged_tangent_over_lr"):
                S[d["step"]] = d["lr"] * statistics.median(d["merged_tangent_over_lr"])
            elif e == "loss_delta" and d["step"] >= 1000:
                a[d["step"]] = d["first_order_mean"]; b[d["step"]] = d["second_order_mean"]
        if lr is None or not ev:
            continue
        last = max(ev)
        rows.append({"lr": lr, "step": last, "loss": ev[last], "Sbar": float(np.mean(list(S.values()))) if S else float("nan"),
                     "t_star": -np.mean(list(a.values())) / (2 * np.mean(list(b.values()))) if a else float("nan")})
    rows.sort(key=lambda r: r["lr"])
    done = [r for r in rows if r["step"] == 2000]
    print(f"== {g}: {len(done)}/{len(rows)} runs at step 2000")
    for r in rows:
        print(f"   lr={r['lr']:<8g} step={r['step']:<5} loss={r['loss']:.4f} Sbar={r['Sbar']:.4g} g={r['Sbar'] / r['lr']:.3g} t*={r['t_star']:.3f}")
    if len(done) == len(rows) and len(done) >= 3:
        i = min(range(len(done)), key=lambda j: done[j]["loss"])
        if 0 < i < len(done) - 1:
            x = np.log([done[j]["Sbar"] for j in (i - 1, i, i + 1)]); y = [done[j]["loss"] for j in (i - 1, i, i + 1)]
            c = np.polyfit(x, y, 2)
            print(f"   best lr={done[i]['lr']}  S̄*={np.exp(-c[1] / (2 * c[0])) if c[0] > 0 else float('nan'):.4g}")
        else:
            print(f"   best lr={done[i]['lr']} at grid EDGE; S̄ there={done[i]['Sbar']:.4g}")
