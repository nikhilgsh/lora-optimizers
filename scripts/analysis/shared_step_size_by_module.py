"""S̄* per module type: same fit as shared_step_size_table.py (S(t) = lr * median over pairs of
merged_tangent_over_lr; S̄ = run mean; S̄* = vertex of a quadratic in log S̄ through the 3 runs around the
lowest final loss at 9000 steps), with the median taken over all / attention (q,k,v,o) / MLP (gate,up,down)
pairs. Pair order per decoder layer is q,k,v,o,gate,up,down (named_modules order), so index mod 7 < 4 = attn.
Prints S̄*_r / S̄*_r16 per optimizer for each subset. -> results/shared_step_size/by_module.json"""
import collections, json, os, statistics, warnings
import numpy as np
warnings.filterwarnings("ignore")
from lora_playground.loader import load_runs
SUB = {"all": lambda i: True, "attn": lambda i: i % 7 < 4, "mlp": lambda i: i % 7 >= 4}
runs = load_runs(where={"model_name": "meta-llama/Llama-3.2-1B", "data_dir": lambda d: "openmath" in str(d)})
rows = []
for cfg, hist in runs:
    if cfg["max_steps"] != 9000:
        continue
    ev = [e for e in hist if e.get("event") == "eval" and e.get("step") == 9000]
    if not ev:
        continue
    S = {k: [] for k in SUB}
    for line in open(os.path.join("logs", cfg["log_group"], "run_info", "logs", cfg["_log_filename"])):
        if '"merged_step"' not in line:
            continue
        d = json.loads(line); v = d.get("merged_tangent_over_lr")
        if d.get("event") != "merged_step" or not v:
            continue
        for k, f in SUB.items():
            S[k].append(d["lr"] * statistics.median([x for i, x in enumerate(v) if f(i)]))
    if not S["all"] or len(v) != 112:
        continue
    rows.append({"optimizer": cfg["optimizer"], "r": cfg["lora_r"], "lr": cfg["lr"], "sched": cfg.get("lr_scheduler_type"),
                 "ga": cfg.get("grad_accum_steps"), "loss": ev[-1]["eval_loss"], **{f"S_{k}": float(np.mean(S[k])) for k in SUB}})
groups = collections.defaultdict(list)
for r in rows:
    groups[(r["optimizer"], r["r"], r["sched"], r["ga"])].append(r)
out = []
for key, v in sorted(groups.items(), key=lambda kv: str(kv[0])):
    v = sorted({r["lr"]: r for r in v}.values(), key=lambda r: r["lr"])
    i = min(range(len(v)), key=lambda j: v[j]["loss"])
    rec = {"optimizer": key[0], "r": key[1], "sched": key[2], "ga": key[3], "n_lr": len(v), "best_lr": v[i]["lr"], "interior": 0 < i < len(v) - 1}
    for k in SUB:
        fit = None
        if rec["interior"]:
            x = np.log([v[j][f"S_{k}"] for j in (i - 1, i, i + 1)]); y = [v[j]["loss"] for j in (i - 1, i, i + 1)]
            c = np.polyfit(x, y, 2)
            fit = float(np.exp(-c[1] / (2 * c[0]))) if c[0] > 0 else None
        rec[f"Sstar_{k}"] = fit; rec[f"S_at_best_{k}"] = v[i][f"S_{k}"]
    out.append(rec)
os.makedirs("results/shared_step_size", exist_ok=True)
json.dump(out, open("results/shared_step_size/by_module.json", "w"), indent=1)
by = collections.defaultdict(dict)
for o in out:
    if o["sched"] == "constant" and o["ga"] == 4:
        by[o["optimizer"]][o["r"]] = o
for opt, d in sorted(by.items()):
    if 16 not in d or len(d) < 2:
        continue
    for r in sorted(d):
        if r == 16: continue
        def rat(k):
            a, b = d[r][f"Sstar_{k}"], d[16][f"Sstar_{k}"]
            return f"{a / b:.2f}" if a and b else f"(@best {d[r][f'S_at_best_{k}'] / d[16][f'S_at_best_{k}']:.2f})"
        print(f"{opt:26s} r{r}/r16  S̄* ratio all={rat('all'):>12} attn={rat('attn'):>12} mlp={rat('mlp'):>12}  "
              f"eta* ratio={d[r]['best_lr'] / d[16]['best_lr']:.2f}  interior r16/r{r}={d[16]['interior']}/{d[r]['interior']}")
