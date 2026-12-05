"""Check of the divergence edge of the run's momentum recursion (polar_step_flow.md §4, "Stability of the momentum
recursion"). One noise-free mode with gradient g = λ x, z = ε λ; momentum as in lora_playground/optim.py
(cw_nesterov): m_t = β m_{t-1} + (1-β) g_t, n_t = β m_t + (1-β) g_t, x_{t+1} = x_t - ε n_t. State (x_t, m_{t-1}):
  M(z) = [[1 - z(1-β²), -z β²], [1-β, β]].
Prints the z at which the spectral radius of M first reaches 1 (bisection) against z_c = 2(1+β)/((1-β)(1+2β)), and
the root that leaves the unit circle (-1 expected).
usage: python results/t_vs_gn/momentum_edge.py"""
import numpy as np
for b in (0.8, 0.9, 0.95):
    M = lambda z: np.array([[1 - z * (1 - b * b), -z * b * b], [1 - b, b]])
    rad = lambda z: max(abs(np.linalg.eigvals(M(z))))
    lo, hi = 1e-6, 1e4
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if rad(mid) < 1 else (lo, mid)
    zc = 2 * (1 + b) / ((1 - b) * (1 + 2 * b))
    ev = np.linalg.eigvals(M(hi)); root = ev[np.argmax(abs(ev))]
    print(f"beta {b}: bisection {hi:.6f}  closed form {zc:.6f}  escaping root {root:.4f}")
print("MOMENTUM_EDGE_OK")
