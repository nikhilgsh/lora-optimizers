"""Final loss of one metric in the calibrated coupled model (own-channel signal, beta = 0.052, c = 0.610) on a fixed
alpha grid (lr / 0.12) over the measured ladder range; alpha* by a parabola in log alpha around the grid minimum.
usage: eval_metric.py <name> [theta_rel]   name in {polon, ytheta}; ytheta gains 1/(tau + theta_rel * mean_side tau)
# SPLIT: n/a (cached statistics; selects nothing)
"""
import importlib.util, json, math, sys
import numpy as np, torch
spec = importlib.util.spec_from_file_location("co", "/mnt/home/nghosh/lora/results/fspace/coupled_opt.py")
co = importlib.util.module_from_spec(spec); spec.loader.exec_module(co)
torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "4")))
name = sys.argv[1]; th = float(sys.argv[2]) if len(sys.argv) > 2 else None
y_pol = torch.tensor(np.concatenate([s["y"]["polon"] for s in co.sides]), device=co.DEV); R = co.own_reservoir(y_pol)
if name == "polon":
    y = y_pol
elif name == "cand":
    y = torch.tensor(np.concatenate([s["y"]["cand"] for s in co.sides]), device=co.DEV)
else:
    mt = torch.zeros(co.NS, dtype=co.f64, device=co.DEV).index_add_(0, co.SID, co.TAU) / torch.bincount(co.SID).to(co.f64)
    y = 1.0 / (co.TAU.clamp_min(1e-30) + th * mt[co.SID])
grid = np.exp(np.linspace(np.log(0.15), np.log(2.5), 9))
rows = [co.loss_grad_own(y, float(a), R, want_grad=False) for a in grid]
L = np.array([r_[0] for r_ in rows]); i = int(np.argmin(L)); j = min(max(i, 1), len(grid) - 2)
x = np.log(grid[j - 1:j + 2]); p = np.polyfit(x, L[j - 1:j + 2], 2)
xa = -p[1] / (2 * p[0]) if p[0] > 0 else x[1]; La = float(np.polyval(p, xa))
out = {"name": name, "theta_rel": th, "alpha_grid": grid.tolist(), "L": L.tolist(), "noise": [r_[1] for r_ in rows],
       "signal": [r_[2] for r_ in rows], "alpha_star": float(math.exp(xa)), "L_star": La, "edge": i in (0, len(grid) - 1)}
tag = name if th is None else f"{name}_{th:g}"
json.dump(out, open(f"/mnt/home/nghosh/lora/results/fspace/eval_{tag}.json", "w"), indent=1)
print(f"{tag}: alpha* {out['alpha_star']:.3f} L* {La:.5f} L(alpha=1) {np.interp(0, np.log(grid), L):.5f} edge {out['edge']}")
print("EVAL_METRIC_DONE")
