"""Which per-side optimizer statistic equals the fitted per-side damping theta_s (theta_side_fit.pt)?
theta_abs_s = theta_s * mean_s(tau). For each candidate statistic X_s: spread of log(theta_abs / X) across sides (std,
natural log) and its median ratio. A candidate fixes theta when the spread is far below the spread of log theta_abs.
Sides at the fit's bounds are reported and excluded.
# SPLIT: n/a (cached statistics; selects nothing)
"""
import importlib.util, numpy as np, torch
spec = importlib.util.spec_from_file_location("co", "/mnt/home/nghosh/lora/results/fspace/coupled_opt.py")
co = importlib.util.module_from_spec(spec); spec.loader.exec_module(co)
f = torch.load("/mnt/home/nghosh/lora/results/fspace/theta_side_fit.pt", weights_only=False)
th, mt = np.asarray(f["theta"]), np.asarray(f["mean_tau"]); tabs = th * mt
ok = (th > 1.02e-4) & (th < 9.8); print(f"sides {len(th)}, interior {ok.sum()}; fit L {f['L']:.6f} alpha {f['alpha']:.3f}")
y_pol = torch.tensor(np.concatenate([s["y"]["polon"] for s in co.sides])); R = co.own_reservoir(y_pol).numpy()
sid = co.SID.numpy()
cand = {}
for i, s in enumerate(co.sides):
    t = s["tau"]; Ri = R[sid == i]
    for k, v in {"mean tau": t.mean(), "median tau": np.median(t), "tau q90": np.quantile(t, .9), "tau q99": np.quantile(t, .99),
                 "max tau": t.max(), "tr T / r": t.sum() / co.r, "mean s2": s["s2"].mean(), "s2-weighted tau": (s["s2"] * t).sum() / max(s["s2"].sum(), 1e-300),
                 "1/K": 1 / s["K"], "mean tau / K": t.mean() / s["K"], "reservoir-weighted tau": (Ri * t).sum() / max(Ri.sum(), 1e-300)}.items():
        cand.setdefault(k, []).append(v)
lt = np.log(tabs[ok]); print(f"log theta_abs: std {lt.std():.2f} (range {np.exp(lt.min()):.3g} .. {np.exp(lt.max()):.3g})")
print(f"log theta_rel (theta/mean tau): std {np.log(th[ok]).std():.2f}, median {np.median(th[ok]):.3g}")
for k, v in cand.items():
    lr_ = lt - np.log(np.asarray(v)[ok])
    print(f"  {k:24s}: std log ratio {lr_.std():.2f}  median ratio {np.exp(np.median(lr_)):.3g}  corr {np.corrcoef(lt, np.log(np.asarray(v)[ok]))[0,1]:+.2f}")
lay = np.array([s["key"][0] for s in co.sides]); ab = np.array([s["key"][1] for s in co.sides])
for g in ("A", "B"):
    m = ok & (ab == g); print(f"side {g}: median theta_rel {np.median(th[m]):.3g} (q10 {np.quantile(th[m], .1):.3g}, q90 {np.quantile(th[m], .9):.3g})")
print("THETA_STATS_DONE")
