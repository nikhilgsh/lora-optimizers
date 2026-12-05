"""Curved-valley toy, three uncluttered panels:
(1) both paths after the same number of steps; (2)-(3) a close-up at ONE iterate of each run, showing the floor's
low- and high-curvature axes, the -gradient, and the applied step.
Toy loss L(x, y) = h/2 (y - c(x))^2 - s x; step = -eps * (dL/dx, g * dL/dy)."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11})
h, s, eps, steps = 40.0, 1.0, 0.004, 1500


def c(x):
    return np.sin(0.9 * x)


def dc(x):
    return 0.9 * np.cos(0.9 * x)


def grad(x, y):
    r = y - c(x)
    return np.array([-s - h * r * dc(x), h * r])


def run(g):
    x, y = 0.0, 0.0
    P = []
    for _ in range(steps):
        gx, gy = grad(x, y)
        x, y = x - eps * gx, y - eps * g * gy
        P.append((x, y))
    return np.array(P)


CU, CD, CG, CS = "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"
pu, pd = run(1.0), run(0.08)
fig, axs = plt.subplots(2, 3, figsize=(16, 6.2), constrained_layout=True, gridspec_kw={"height_ratios": [1, 0.13]})
ax = axs[0]
for a_ in axs[1]:
    a_.axis("off")

xs = np.linspace(-0.2, 4.6, 400)
X, Y = np.meshgrid(xs, np.linspace(-1.3, 1.5, 300))
ax[0].contourf(X, Y, 0.5 * h * (Y - c(X)) ** 2 - s * X, levels=30, cmap="Greys", alpha=0.8)
ax[0].plot(xs, c(xs), "k--", lw=1)
ax[0].plot(pu[:, 0], pu[:, 1], color=CU, lw=3, label="wall gain 1 (less damped)")
ax[0].plot(pd[:, 0], pd[:, 1], color=CD, lw=3, label="wall gain 0.08 (damped)")
ax[0].plot([pu[-1, 0]], [pu[-1, 1]], "o", color=CU, ms=8)
ax[0].plot([pd[-1, 0]], [pd[-1, 1]], "o", color=CD, ms=8)
ax[0].set_title("Where each run is after 1500 steps")
ax[0].set_xlabel("x")
ax[0].set_ylabel("y")
ax[0].legend(loc="upper right", frameon=False, fontsize=10)


def closeup(a, P, g, i, title):
    x, y = P[i]
    fx, fy = x, c(x)
    t = np.array([1.0, dc(fx)])
    t /= np.linalg.norm(t)
    n = np.array([-t[1], t[0]])
    w = 0.06
    xx = np.linspace(fx - 2 * w, fx + 2 * w, 200)
    a.plot(xx, c(xx), "k--", lw=1.2)
    a.plot([fx - 2 * w * n[0], fx + 2 * w * n[0]], [fy - 2 * w * n[1], fy + 2 * w * n[1]], color="0.6", lw=1, ls=":")
    a.annotate("", xy=(x, y), xytext=(fx, fy), arrowprops=dict(arrowstyle="<->", color="#9467bd", lw=2))
    G = -grad(x, y)
    G = G / np.linalg.norm(G) * 0.035
    S = -np.array([grad(x, y)[0], g * grad(x, y)[1]])
    S = S / np.linalg.norm(S) * 0.035
    a.annotate("", xy=(x + G[0], y + G[1]), xytext=(x, y),
               arrowprops=dict(arrowstyle="-|>", color=CG, lw=3, mutation_scale=18))
    a.annotate("", xy=(x + S[0], y + S[1]), xytext=(x, y),
               arrowprops=dict(arrowstyle="-|>", color=CS, lw=3, mutation_scale=18, ls="--"))
    a.plot([x], [y], "o", color="k", ms=7)
    a.set_xlim(fx - w, fx + w)
    a.set_ylim(fy - w, fy + w)
    a.set_aspect("equal")
    a.set_xticks([])
    a.set_yticks([])
    a.set_title(title)


closeup(ax[1], pu, 1.0, 300, "Gain 1: iterate stays close to the floor,\n−gradient and step along the floor")
closeup(ax[2], pd, 0.08, 300, "Gain 0.08: iterate sits further up the wall,\n−gradient points back toward the floor")
handles = [plt.Line2D([], [], color="k", ls="--", lw=1),
           plt.Line2D([], [], color="#9467bd", lw=2), plt.Line2D([], [], color="0.6", lw=1, ls=":"),
           plt.Line2D([], [], color=CG, lw=3), plt.Line2D([], [], color=CS, lw=3, ls="--")]
axs[1][1].legend(handles, ["valley floor", "offset from the floor (same scale)", "high-curvature axis (across floor)",
                     "−gradient", "applied step"],
           loc="center", ncol=3, frameon=False)
fig.savefig("/mnt/home/nghosh/lora/previews/landscape/concept4.png", dpi=130, bbox_inches="tight")
print("ok", round(pu[-1, 0], 2), round(pd[-1, 0], 2))
