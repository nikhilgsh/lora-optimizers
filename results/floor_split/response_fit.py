"""Relaxation spectrum of the measured damping response. For each contrast (arm − its control, same seed 0),
ΔL(t) at the 36 evals is fit as Σ_k c_k e_{z_k}(t) on z-nodes z_k (e_z: bulk_spread/m3fit.py recursion, linear decay),
least squares with a small ridge. Slow nodes also absorb any monotone persistent term (signal), so bands are read as:
  persistent z < 1 (undrained, or signal), intermediate 1 ≤ z < 30, drained z ≥ 30 (floor, ∝ η_t mid-run).
Reported: each band's contribution to ΔL(T), the fit rms, and the noise rms from the polon commit pair
(run0 at f53521a8 − ref at 8969f710, same config and seed).
# SPLIT: n/a, in-sample fit of six single-seed trajectories; reports band shares, selects nothing downstream
"""
import re
import numpy as np
R = "/mnt/home/nghosh/lora/results"
T, B = 9000, 0.9
eta = 1 - np.arange(T) / T
def ev(p):
    out = {}
    for line in open(f"{R}/{p}"):
        if '"event": "eval"' in line:
            s = re.search(r'"step": (\d+)', line); l = re.search(r'"eval_loss": ([0-9.]+)', line)
            if s and l: out[int(s.group(1))] = float(l.group(1))
    return out
ref = ev("polon_seed1/ref.out")
steps = sorted(ref)
TS = tuple(steps)
src = open(f"{R}/floor_split/floor_check.py").read()
exec(src[src.index("def e_grid"):src.index("zs = np.array")])
ZN = np.array([0.1, 0.3, 1, 3, 10, 30, 100, 1000])
E = e_grid(ZN)
X = np.array([[E[t][k] for k in range(len(ZN))] for t in steps])       # (36, K)
scale = X.max(0); Xn = X / scale
pairs = {"raw θ̃=3e-3": ("theta_sweep/raw_th3e-3.out", ref), "raw θ̃=3e-4": ("theta_sweep/raw_th3e-4.out", ref),
         "wht θ̃=3e-3": ("theta_sweep/wh_th3e-3.out", ref), "wht θ̃=3e-4": ("theta_sweep/wh_th3e-4.out", ref),
         "δ=1e-8 (8969f710)": ("polon_seed1/d8.out", ref), "δ=1e-8 (f53521a8)": ("polon_ablate/run1.out", ev("polon_ablate/run0.out"))}
noise = np.array([ev("polon_ablate/run0.out")[t] - ref[t] for t in steps])
print(f"noise (polon commit pair) rms {np.sqrt((noise ** 2).mean()) * 1e3:.3f}e-3, at 9000 {noise[-1] * 1e3:+.3f}e-3")
bands = {"z<1": ZN < 1, "1≤z<30": (ZN >= 1) & (ZN < 30), "z≥30": ZN >= 30}
lam = 1e-3
print("contrast            | ΔL(9000) meas | fit: z<1   1≤z<30   z≥30  (×1e-3 at t=9000) | fit rms | peak meas")
for name, (f, ctrl) in pairs.items():
    a = ev(f); y = np.array([a[t] - ctrl[t] for t in steps])
    c = np.linalg.solve(Xn.T @ Xn + lam * np.eye(len(ZN)), Xn.T @ y)
    fit = Xn @ c; last = Xn[-1] * c
    print(f"{name:19s} | {y[-1] * 1e3:+8.3f}     | " + " ".join(f"{last[m].sum() * 1e3:+8.3f}" for m in bands.values()) +
          f"            | {np.sqrt(((y - fit) ** 2).mean()) * 1e3:.3f}   | {y[np.argmax(abs(y))] * 1e3:+.2f}")
