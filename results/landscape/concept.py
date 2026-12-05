"""Conceptual landscapes: classic river valley vs a valley whose floor curves along the river.
Toy loss L(x, y) = h/2 (y - c(x))^2 - s x; the step applies gain 1 along x and gain g along the wall y."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

h, s, eps, steps = 40.0, 1.0, 0.004, 1500
xs = np.linspace(0, 6, 400)
ys = np.linspace(-1.6, 1.6, 300)
X, Y = np.meshgrid(xs, ys)


def flat(x):
    return 0 * x


def curve(x):
    return np.sin(0.9 * x)


def dc(c, x):
    return (c(x + 1e-4) - c(x - 1e-4)) / 2e-4


def run(c, g):
    x, y = 0.0, c(0.0)
    path = []
    for _ in range(steps):
        r = y - c(x)
        x -= eps * (-s - h * r * dc(c, x))
        y -= eps * g * h * r
        path.append((x, y))
    return np.array(path)


CC, CF, CFL, CL = "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)

ax[0].contourf(X, Y, 0.5 * h * Y**2 - s * X, levels=30, cmap="Greys")
p = run(flat, 1.0)
ax[0].plot(p[:, 0], p[:, 1], color=CC, lw=2.5)
ax[0].set_title("(a) assumed: the river runs along the flat direction;\nthe persistent gradient points along it")
ax[0].set_xlabel("river direction (low curvature)")
ax[0].set_ylabel("wall direction (high curvature)")

L2 = 0.5 * h * (Y - curve(X)) ** 2 - s * X
pc, pf = run(curve, 1.0), run(curve, 0.08)
for a in ax[1:]:
    a.contourf(X, Y, L2, levels=30, cmap="Greys")
    a.plot(xs, curve(xs), ls="--", color=CFL, lw=1.4)
    a.plot(pc[:, 0], pc[:, 1], color=CC, lw=2.5)
    a.plot(pf[:, 0], pf[:, 1], color=CF, lw=2.5)
    a.plot(pc[::300, 0], pc[::300, 1], "o", color=CC, ms=5)
    a.plot(pf[::300, 0], pf[::300, 1], "o", color=CF, ms=5)
    a.set_xlabel("river direction")
    a.set_ylabel("wall direction (high curvature)")
ax[1].set_title("(b) the valley floor curves: following it needs\nsteps along the high-curvature wall")
xi, yi = pf[-1]
ax[2].annotate("", xy=(xi, curve(xi)), xytext=(xi, yi), arrowprops=dict(arrowstyle="<->", color=CL, lw=2))
ax[2].set_xlim(max(0.0, xi - 1.2), xi + 0.6)
ax[2].set_ylim(min(yi, curve(xi)) - 0.5, max(yi, curve(xi)) + 0.5)
ax[2].set_title("(c) damping the wall makes the iterate lag the floor:\na persistent gradient up the wall, slower river progress")
handles = [plt.Line2D([], [], color=CC, lw=2.5), plt.Line2D([], [], color=CF, lw=2.5),
           plt.Line2D([], [], color=CFL, ls="--", lw=1.4), plt.Line2D([], [], color=CL, lw=2),
           plt.Line2D([], [], marker="o", color="k", ls="", ms=5)]
fig.legend(handles, ["gain 1 on the wall (less damped)", "gain 0.08 on the wall (heavily damped)", "valley floor",
                     "lag = persistent wall gradient", "positions every 300 steps"],
           loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=5, frameon=False)
fig.savefig("/mnt/home/nghosh/lora/previews/landscape/concept.png", dpi=130, bbox_inches="tight")
print("final river position: damped", round(pf[-1, 0], 2), "undamped", round(pc[-1, 0], 2))
