"""Post hoc, descriptive: how well is θ_fit identified? Per side, the range of θ over which the bin-weighted rms of the
(τ+θ)⁻¹ fit (analyze.py, same weights and units) stays within 10% of its minimum, in decades.
usage: python fit_width.py <gpu_pass.pt>
"""
import sys

import numpy as np
import torch

o = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
edges = np.array([-np.inf, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, np.inf])
grid = np.linspace(-5, 1, 601)
W = []
for key, s in o["sides"].items():
    tau, y = s["tau"], s["y"]
    ok = tau > 0
    t, ly = tau[ok], np.log(y[ok])
    x = t / s["diagT1"].mean()
    b = np.digitize(np.log10(x), edges) - 1
    w = np.zeros_like(x)
    for q_ in np.unique(b):
        w[b == q_] = 1.0 / (b == q_).sum()

    def g(lt):
        r = ly + np.log(x + 10 ** lt)
        r = r - np.sum(w * r) / w.sum()
        return np.sqrt((w * r * r).sum() / w.sum())
    v = np.array([g(l) for l in grid])
    good = grid[v <= 1.1 * v.min()]
    W.append((s["d"], good.max() - good.min(), v.min(), v[-1] / v.min(), v[0] / v.min()))
W = np.array(W)
qq = lambda a: f"{np.median(a):.3g} [{np.quantile(a, .1):.3g}, {np.quantile(a, .9):.3g}]"
print("Columns: d | width in decades of θ with rms ≤ 1.1 × min | rms(θ=10 τ̄)/min | rms(θ=1e-5 τ̄)/min (median [q10, q90])")
for dd in sorted(set(W[:, 0])):
    m = W[:, 0] == dd
    print(f"  {int(dd)} | {qq(W[m, 1])} | {qq(W[m, 3])} | {qq(W[m, 4])}")
print(f"  all | {qq(W[:, 1])} | {qq(W[:, 3])} | {qq(W[:, 4])}")
print("FIT_WIDTH_OK")
