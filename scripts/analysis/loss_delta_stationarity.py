"""Stationarity reading of the one-step loss probe (event loss_delta, train.py: dl = post-step minus pre-step loss on the
probe batches, a = 4 f(1/2) - f(1), b = 2 (f(1) - 2 f(1/2)), so a + b = f(1) = the actual per-step held-out loss change).
Per run, probes at steps >= START:
  t*        = -mean(a) / (2 mean(b)), with a 90% bootstrap CI over probes
  drift     = (loss_before_mean at the last probe - at the first) / steps between them   (same probe sequences)
  z         = (mean(dl) - drift) / (std(dl) / sqrt(n))        does the probe's mean step change agree with its own drift?
  t*_stat   = 1/2 - drift / (2 mean(b))                        t* implied by the drift alone
  align     = -mean(a) / Sbar,  kappa_u = 2 mean(b) / Sbar^2,  Sbar = mean over merged_step events of lr * median(merged_tangent_over_lr)
Per ladder (>= 3 rates): log-slopes of align and kappa_u against Sbar.
Usage: python scripts/analysis/loss_delta_stationarity.py [--start 1000] <log_group> [<log_group> ...]"""
import argparse, glob, json, os, statistics
import numpy as np

def read_run(path, start):
    lr = None; a = []; b = []; dl = []; lb = {}; S = []
    for line in open(path):
        if '"config"' in line and lr is None:
            d = json.loads(line); lr = float(d.get("_cli_args", {}).get("lr", d.get("lr")))
        if '"loss_delta"' in line:
            d = json.loads(line)
            if d.get("event") == "loss_delta":
                lb[d["step"]] = d["loss_before_mean"]
                if d["step"] >= start:
                    a.append(d["first_order_mean"]); b.append(d["second_order_mean"]); dl.append(d["delta_mean"])
        if '"merged_step"' in line:
            d = json.loads(line); v = d.get("merged_tangent_over_lr")
            if d.get("event") == "merged_step" and v:
                S.append(d["lr"] * statistics.median(v))
    if len(a) < 3 or not S:
        return None
    a, b, dl = map(np.array, (a, b, dl)); steps = sorted(s for s in lb if s >= start)
    rng = np.random.default_rng(0); idx = rng.integers(0, len(a), size=(4000, len(a)))
    tb = -a[idx].mean(1) / (2 * b[idx].mean(1))
    drift = (lb[steps[-1]] - lb[steps[0]]) / (steps[-1] - steps[0])
    Sbar = float(np.mean(S))
    return {"lr": lr, "n": len(a), "Sbar": Sbar, "t": float(-a.mean() / (2 * b.mean())), "t_lo": float(np.percentile(tb, 5)),
            "t_hi": float(np.percentile(tb, 95)), "drift": float(drift), "mean_dl": float(dl.mean()),
            "z": float((dl.mean() - drift) / (dl.std(ddof=1) / np.sqrt(len(dl)))), "t_stat": float(0.5 - drift / (2 * b.mean())),
            "align": float(-a.mean() / Sbar), "kappa_u": float(2 * b.mean() / Sbar ** 2), "b": float(b.mean())}

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("groups", nargs="+"); p.add_argument("--start", type=int, default=1000)
    p.add_argument("--logs_root", default="logs"); p.add_argument("--json", default=None)
    args = p.parse_args(); out = {}
    print(f"{'group':40s} {'lr':>7s} {'n':>3s} {'Sbar':>7s} {'t*':>5s} {'90% CI':>14s} {'drift/step':>10s} {'mean dl':>9s} {'z':>5s} {'t*_stat':>7s} {'align':>8s} {'kappa_u':>8s}")
    for grp in args.groups:
        rows = [r for r in (read_run(f, args.start) for f in sorted(glob.glob(os.path.join(args.logs_root, grp, "run_info", "logs", "log_*.out")))) if r]
        rows.sort(key=lambda r: r["lr"]); out[grp] = rows
        for r in rows:
            print(f"{grp:40s} {r['lr']:7.4g} {r['n']:3d} {r['Sbar']:7.4f} {r['t']:5.2f} [{r['t_lo']:5.2f}, {r['t_hi']:5.2f}] {r['drift']:10.2e} {r['mean_dl']:9.2e} {r['z']:5.1f} {r['t_stat']:7.2f} {r['align']:8.2e} {r['kappa_u']:8.3f}")
        if len(rows) >= 3:
            x = np.log([r["Sbar"] for r in rows])
            sl = {k: float(np.polyfit(x, np.log([r[k] for r in rows]), 1)[0]) for k in ("align", "kappa_u")}
            out[grp + "/slopes"] = sl
            print(f"{'':40s} slope vs Sbar: align {sl['align']:+.2f}  kappa_u {sl['kappa_u']:+.2f}")
    z = np.array([r["z"] for rows in out.values() if isinstance(rows, list) for r in rows])
    print(f"z over {len(z)} runs: mean {z.mean():+.2f}, rms {np.sqrt((z ** 2).mean()):.2f}, |z|>2 in {int(np.sum(np.abs(z) > 2))}")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)
