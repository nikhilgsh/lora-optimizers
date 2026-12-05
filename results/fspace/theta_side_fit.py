"""Per-side optimal damping in the calibrated coupled model (own-channel signal): y_j = 1/(tau_j + theta_s * mean_s tau),
one theta_s per side (224) plus lr scale alpha, L-BFGS-B on log theta_s in [1e-4, 10], alpha in the ladder range
[0.15, 2.5]. Starts at theta_s = 1 (best scalar, eval_ytheta_1.json). Saves theta_side_fit.pt for the statistic test.
# SPLIT: n/a (cached statistics; selects nothing)
"""
import importlib.util, math, time
import numpy as np, torch
from scipy.optimize import minimize
spec = importlib.util.spec_from_file_location("co", "/mnt/home/nghosh/lora/results/fspace/coupled_opt.py")
co = importlib.util.module_from_spec(spec); spec.loader.exec_module(co)
y_pol = torch.tensor(np.concatenate([s["y"]["polon"] for s in co.sides]), device=co.DEV); R = co.own_reservoir(y_pol)
mt = torch.zeros(co.NS, dtype=co.f64, device=co.DEV).index_add_(0, co.SID, co.TAU) / torch.bincount(co.SID).to(co.f64)
t0 = time.time(); hist = []


def f(x):
    u = torch.tensor(x[:-1], device=co.DEV); al = math.exp(x[-1]); th = u.exp()
    y = 1.0 / (co.TAU + th[co.SID] * mt[co.SID])
    L, n_, s_, (gy, ga) = co.loss_grad_own(y, al, R)
    dy_du = -y * y * th[co.SID] * mt[co.SID]
    gu = torch.zeros(co.NS, dtype=co.f64, device=co.DEV).index_add_(0, co.SID, gy * dy_du)
    hist.append(L); print(f"eval {len(hist):3d} L {L:.6f} (noise {n_:.6f} signal {s_:.6f}) alpha {al:.3f} "
                          f"theta med {th.median():.3g} q10 {th.quantile(.1):.3g} q90 {th.quantile(.9):.3g} [{time.time()-t0:.0f}s]", flush=True)
    return L, np.concatenate([gu.cpu().numpy(), [ga.item() * al]])


x0 = np.concatenate([np.zeros(co.NS), [math.log(0.766)]])
bnd = [(math.log(1e-4), math.log(10))] * co.NS + [(math.log(0.15), math.log(2.5))]
res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bnd, options={"maxfun": 45, "maxiter": 40})
th = np.exp(res.x[:-1])
torch.save({"theta": th, "alpha": math.exp(res.x[-1]), "L": res.fun, "names": [s["name"] for s in co.sides] if "name" in co.sides[0] else None,
            "mean_tau": mt.cpu().numpy(), "hist": hist}, "/mnt/home/nghosh/lora/results/fspace/theta_side_fit.pt")
print(f"final L {res.fun:.6f} alpha {math.exp(res.x[-1]):.3f}; at-bound lo {(th < 1.01e-4).mean():.2f} hi {(th > 9.9).mean():.2f}")
print("THETA_SIDE_DONE")
