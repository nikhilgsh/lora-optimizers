"""Real-run analogue of the toy's (t*, kappa_F, g): from loss_delta + merged_step events at steps >= START.
a = first_order_mean, b = second_order_mean (loss change along the applied step ~ a t + b t^2),
S^2 = sum over pairs of ||B0 dA + dB A0||_F^2 (merged_step), g = S/lr, kappa_F = 2 b / S^2, t* = -a/(2b)."""
import json, glob, sys, collections, numpy as np
START = 1000
for g in sys.argv[1:]:
    rows = collections.defaultdict(lambda: {"a": [], "b": [], "S2": {}, "ld_steps": []})
    for f in glob.glob(f"logs/{g}/run_info/logs/log_*.out"):
        r = None
        for line in open(f):
            if '"event": "config"' in line:
                try: r = json.loads(line).get("lora_r")
                except Exception: pass
            elif '"event": "loss_delta"' in line or '"event": "merged_step"' in line:
                e = json.loads(line)
                if e["step"] < START: continue
                k = (r, e["lr"])
                if e["event"] == "loss_delta":
                    rows[k]["a"].append(e["first_order_mean"]); rows[k]["b"].append(e["second_order_mean"]); rows[k]["ld_steps"].append(e["step"])
                else:
                    rows[k]["S2"][e["step"]] = sum((x * e["lr"]) ** 2 for x in e["merged_tangent_over_lr"])
    for (r, lr), d in sorted(rows.items(), key=lambda x: (x[0][0] or 0, x[0][1])):
        if not d["a"] or not d["S2"]: continue
        a, b = np.mean(d["a"]), np.mean(d["b"]); S2 = np.mean([d["S2"][s] for s in d["ld_steps"] if s in d["S2"]] or list(d["S2"].values()))
        S = np.sqrt(S2); gg = S / lr; kF = 2 * b / S2
        print(f"{g:45s} r={r:<4} lr={lr:<8g} n={len(d['a']):3d} S={S:.4g} g=S/lr={gg:.4g} kappa_F={kF:.4g} kappa_F*g={kF*gg:.4g} t*={-a/(2*b):.3f} -a/S={-a/S:.4g}")
