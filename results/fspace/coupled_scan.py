"""(1) alpha* (global lr scale) for polon in the coupled model, against the real bracketed lr (alpha = 1).
(2) raw damped inverse y = 1/(tau + theta * mean_side(tau)) on a decade grid, alpha tuned per theta; raw inverse T^-1.
Imports the model from coupled_opt.py. Golden-section on log alpha in [1/30, 3].
# SPLIT: n/a (cached statistics; selects nothing)
"""
import importlib.util, math, sys, time
import numpy as np, torch
spec = importlib.util.spec_from_file_location("co", "/mnt/home/nghosh/lora/results/fspace/coupled_opt.py")
co = importlib.util.module_from_spec(spec); spec.loader.exec_module(co)
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
y_pol = torch.tensor(np.concatenate([s["y"]["polon"] for s in co.sides])); rho2 = co.floor_rho2(y_pol)


def tune(y):
    lo, hi = math.log(1 / 30), math.log(3); gr = (math.sqrt(5) - 1) / 2
    f = lambda la: co.loss_grad(y, math.exp(la), rho2, False)
    a, b = hi - gr * (hi - lo), lo + gr * (hi - lo); fa, fb = f(a), f(b)
    for _ in range(14):
        if fa[0] < fb[0]:
            hi, b, fb = b, a, fa; a = hi - gr * (hi - lo); fa = f(a)
        else:
            lo, a, fa = a, b, fb; b = lo + gr * (hi - lo); fb = f(b)
    best = (a, fa) if fa[0] < fb[0] else (b, fb)
    return math.exp(best[0]), best[1]


t0 = time.time()
a, (L, n_, s_, _) = tune(y_pol); L1 = co.loss_grad(y_pol, 1.0, rho2, False)[0]
print(f"polon: L(alpha=1) {L1:.5f}; alpha* {a:.3f} L* {L:.5f} (noise {n_:.5f}, signal {s_:.5f}) [{time.time()-t0:.0f}s]", flush=True)
mean_tau = torch.zeros(co.NS, dtype=co.f64).index_add_(0, co.SID, co.TAU) / torch.bincount(co.SID).to(co.f64)
for th in [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]:
    y = 1.0 / (co.TAU + th * mean_tau[co.SID])
    a, (L, n_, s_, _) = tune(y)
    print(f"Y_theta theta/mean_tau {th:7.0e}: alpha* {a:.3f} L* {L:.5f} (noise {n_:.5f}, signal {s_:.5f}) [{time.time()-t0:.0f}s]", flush=True)
a, (L, n_, s_, _) = tune(1.0 / co.TAU.clamp_min(1e-30))
print(f"Y_0 raw inverse: alpha* {a:.3f} L* {L:.5f} (noise {n_:.5f}, signal {s_:.5f})", flush=True)
print("COUPLED_SCAN_DONE")
