"""S̄ and final loss for every Llama-3.2-1B / OpenMathInstruct-2 run that logged merged_step events,
grouped by (optimizer, lora_r, lr_scheduler_type, grad_accum_steps), plus the S̄* fit per group.

S(t) = lr(t) * median over LoRA pairs of merged_tangent_over_lr (event merged_step, train.py),
S̄ = mean of S(t) over the run, final loss = eval_loss at max_steps.
S̄* = argmin of a quadratic in log S̄ through the 3 runs around the lowest final loss.
Usage: python scripts/analysis/shared_step_size_table.py  -> results/shared_step_size/table.json
"""
import collections, json, os, statistics, warnings
import numpy as np
warnings.filterwarnings("ignore")
from lora_playground.loader import load_runs

runs = load_runs(where={"model_name": "meta-llama/Llama-3.2-1B", "data_dir": lambda d: "openmath" in str(d)})
rows = []
for cfg, hist in runs:
    path = os.path.join("logs", cfg["log_group"], "run_info", "logs", cfg["_log_filename"])
    S = []
    for line in open(path):
        if '"merged_step"' not in line:
            continue
        d = json.loads(line)
        if d.get("event") == "merged_step" and d.get("merged_tangent_over_lr"):
            S.append(d["lr"] * statistics.median(d["merged_tangent_over_lr"]))
    ev = [e for e in hist if e.get("event") == "eval" and e.get("step") == cfg["max_steps"]]
    if not S or not ev or cfg["max_steps"] != 9000:
        continue
    rows.append({"group": cfg["log_group"], "optimizer": cfg["optimizer"], "r": cfg["lora_r"], "lr": cfg["lr"],
                 "sched": cfg.get("lr_scheduler_type"), "ga": cfg.get("grad_accum_steps"),
                 "Sbar": float(np.mean(S)), "loss": ev[-1]["eval_loss"]})
groups = collections.defaultdict(list)
for r in rows:
    groups[(r["optimizer"], r["r"], r["sched"], r["ga"])].append(r)
fits = []
for k, v in sorted(groups.items(), key=lambda kv: str(kv[0])):
    v = sorted({r["lr"]: r for r in v}.values(), key=lambda r: r["Sbar"])     # one run per lr
    i = min(range(len(v)), key=lambda j: v[j]["loss"])
    fit = None
    if 0 < i < len(v) - 1:
        x = np.log([v[j]["Sbar"] for j in (i - 1, i, i + 1)]); y = [v[j]["loss"] for j in (i - 1, i, i + 1)]
        c = np.polyfit(x, y, 2)
        fit = float(np.exp(-c[1] / (2 * c[0]))) if c[0] > 0 else None
    fits.append({"optimizer": k[0], "r": k[1], "sched": k[2], "ga": k[3], "n_lr": len(v), "best_lr": v[i]["lr"],
                 "best_loss": v[i]["loss"], "Sbar_at_best": v[i]["Sbar"], "Sbar_star": fit,
                 "interior": 0 < i < len(v) - 1, "runs": v})
json.dump(fits, open("results/shared_step_size/table.json", "w"), indent=1)
for f in fits:
    print(f"{f['optimizer']:24s} r{f['r']:<4} {f['sched']:8s} ga{f['ga']} n={f['n_lr']} best_lr={f['best_lr']:<8} "
          f"loss={f['best_loss']:.4f} Sbar@best={f['Sbar_at_best']:.4f} Sbar*={f['Sbar_star']}")


# ---- per-step probes on the fp32 loss-delta probe runs (groups e3_fp32probe_*), steps >= 1000 ----
# t* = -a/(2b) with a = 4 dl(1/2) - dl(1), b = 2 (dl(1) - 2 dl(1/2)) from event loss_delta
# (delta_half_mean = dl(1/2), delta_mean = dl(1)); a, b averaged over steps before the ratio; 90% CI by
# bootstrap over steps. kappa_u = 2 mean(b) / S̄^2 is the loss curvature along the step per unit S^2. ||U||_2 = lr * median smax_over_lr, srank = median ||U||_F^2/||U||_2^2 (event merged_spectrum).
import glob
rng = np.random.default_rng(0)
probe = []
for f in sorted(glob.glob("logs/e3_fp32probe_*/run_info/logs/log_*.out")):
    cfg, a, b, sm, sr, ev, S = None, [], [], [], [], {}, []
    for line in open(f):
        if not line.startswith("{"):
            continue
        d = json.loads(line); e = d.get("event")
        if e == "config":
            cfg = d.get("_cli_args", d)
        elif e == "eval":
            ev[d["step"]] = d["eval_loss"]
        elif e == "loss_delta" and d["step"] >= 1000:
            h, o = d["delta_half_mean"], d["delta_mean"]
            a.append(4 * h - o); b.append(2 * (o - 2 * h))
        elif e == "merged_step" and d["step"] >= 1000:
            S.append(d["lr"] * statistics.median(d["merged_tangent_over_lr"]))
        elif e == "merged_spectrum" and d["step"] >= 1000:
            sm.append(d["lr"] * statistics.median(d["smax_over_lr"])); sr.append(statistics.median(d["srank"]))
    a, b = np.array(a), np.array(b)
    ts = -a.mean() / (2 * b.mean())
    boot = [(lambda i: -a[i].mean() / (2 * b[i].mean()))(rng.integers(0, len(a), len(a))) for _ in range(2000)]
    probe.append({"group": f.split("/")[1], "optimizer": cfg["optimizer"], "r": cfg["lora_r"], "lr": cfg["lr"],
                  "ga": cfg["grad_accum_steps"], "t_star": float(ts), "t_star_ci90": [float(np.percentile(boot, 5)), float(np.percentile(boot, 95))],
                  "U_spec": float(np.mean(sm)), "Sbar": float(np.mean(S)),
                  "kappa_u": float(2 * b.mean() / np.mean(S) ** 2), "srank": float(np.mean(sr)), "final_loss": ev.get(max(ev))})
json.dump(probe, open("results/shared_step_size/probe_runs.json", "w"), indent=1)
for p in probe:
    print(f"{p['group']:38s} r{p['r']:<4} ga{p['ga']} lr={p['lr']:<8} t*={p['t_star']:.2f} [{p['t_star_ci90'][0]:.2f},{p['t_star_ci90'][1]:.2f}] "
          f"||U||2={p['U_spec']:.5f} srank={p['srank']:.1f} loss={p['final_loss']:.4f}")

# slope of log kappa_u against log S̄ along each quarter-batch PoLoRA ladder (1/2 eta*, eta*, 2 eta*)
for r in (16, 256):
    L = sorted((p["Sbar"], p["kappa_u"]) for p in probe if p["r"] == r and p["ga"] == 1 and p["optimizer"] != "adamw")
    if len(L) >= 3:
        sl = np.polyfit(np.log([x for x, _ in L]), np.log([k for _, k in L]), 1)[0]
        print(f"quarter-batch PoLoRA r{r}: d log kappa_u / d log S = {sl:.2f}  (n={len(L)})")
