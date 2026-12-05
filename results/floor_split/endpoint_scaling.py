"""Large-z scaling of the end-of-run noise residual e_z(T) of the EMA-Nesterov recursion (bulk_spread/m3fit.py e_grid).
Prediction from NM: z²φ(z) → (3√π/4) z^½, so e_z(T)/z^½ should flatten at large z.
# SPLIT: n/a, pure recursion
"""
import numpy as np
T, B = 9000, 0.9
eta = 1 - np.arange(T) / T
TS = (4500, 9000)
src = open("/mnt/home/nghosh/lora/results/floor_split/floor_check.py").read()
exec(src[src.index("def e_grid"):src.index("zs = np.array")])
zs = np.array([30, 100, 300, 1e3, 3e3, 1e4, 3e4])
E = e_grid(zs)
for i, z in enumerate(zs):
    print(f"z={z:8.0f}  e(9000)={E[9000][i]:.3e}  e(9000)/z^0.5={E[9000][i] / z ** 0.5:.3e}  e(4500)/z={E[4500][i] / z:.3e}")
