"""Tuned-lr comparison: for each wall gain g, tune the step size eps (stability eps*g*h<2 enforced by divergence)
and report the best final loss, with noise on the gradient. Straight vs curved valley."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
h, s, steps, sig = 40.0, 1.0, 1500, 3.0
rng = np.random.default_rng(0); NS = 16
def run(c, dcf, g, eps):
    x = np.zeros(NS); y = c(x)
    for _ in range(steps):
        r = y - c(x); n = sig * rng.standard_normal((2, NS))
        x = x - eps * (-s - h * r * dcf(x) + n[0]); y = y - eps * g * (h * r + n[1])
        if not np.all(np.isfinite(y)) or np.abs(y).max() > 1e3: return np.inf
    return np.mean(0.5 * h * (y - c(x))**2 - s * x)
curves = {"straight valley": (lambda x: 0 * x, lambda x: 0 * x),
          "curved valley": (lambda x: np.sin(0.9 * x), lambda x: 0.9 * np.cos(0.9 * x))}
gs = np.geomspace(0.002, 1.0, 14); epss = np.geomspace(1e-3, 3.0, 30)
fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
for a, (name, (c, dcf)) in zip(ax, curves.items()):
    best = []
    for g in gs:
        L = [run(c, dcf, g, e) for e in epss]; i = int(np.argmin(L)); best.append((L[i], epss[i]))
    best = np.array(best)
    a.semilogx(gs, best[:, 0], "o-", color="k")
    a.set_xlabel("wall gain g (1 = no damping)"); a.set_ylabel("final loss at the tuned step size")
    a.set_title(name)
    print(name, "best g", gs[int(np.argmin(best[:,0]))], "tuned eps per g", np.round(best[:,1],4))
fig.savefig("/mnt/home/nghosh/lora/previews/landscape/concept3.png", dpi=130, bbox_inches="tight")
