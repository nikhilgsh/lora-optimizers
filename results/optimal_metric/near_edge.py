"""Near-edge fluctuation of one mode under the Nesterov filter (docs/notes/optimal_metric.md, Proposition 10).

Mode of P H with relaxation number z = ε λ, the optimizer's filter (polar_step_flow.md §4):
  m_t = β m_{t-1} + (1-β) g_t,  n_t = β m_t + (1-β) g_t,  x_{t+1} = x_t - ε n_t,  g_t = λ x_t + ξ_t,  Var ξ = c λ.
Claim: stationary energy ½ λ Var x = (ε c λ / 4) f(z) with
  f(z) = 2[(1+β) + β(1-β)(1+2β) z] / [(1+βz)(2(1+β) - (1-β)(1+2β) z)],  f(0) = 1, pole at z_c = 2(1+β)/((1-β)(1+2β)).
Checks: symbolic discrete-Lyapunov solution, scipy Lyapunov, and a direct simulation at a few z.
usage: python results/optimal_metric/near_edge.py      (seconds, CPU)
"""
import numpy as np
import sympy as sp
from scipy.linalg import solve_discrete_lyapunov

b = 0.9
zc = 2 * (1 + b) / ((1 - b) * (1 + 2 * b))


def f_closed(z, beta=b):
    a = (1 - beta) * (1 + 2 * beta)
    return 2 * ((1 + beta) + beta * a * z) / ((1 + beta * z) * (2 * (1 + beta) - a * z))


def f_lyap(z):
    # state (x_t, m_{t-1}/λ) with ε = 1, λ = z, c = 1; SDE reference Var x = ε c / 2 = 1/2
    A = np.array([[1 - z * (1 - b ** 2), -z * b ** 2], [1 - b, b]])
    bv = np.array([-(1 - b ** 2), (1 - b) / z])
    return solve_discrete_lyapunov(A, np.outer(bv, bv) * z)[0, 0] / 0.5


def f_sim(z, steps=400_000, seed=0):
    rng = np.random.default_rng(seed)
    xi = np.sqrt(z) * rng.normal(size=steps)
    x = m = 0.0
    xs = np.empty(steps)
    for t in range(steps):
        g = z * x + xi[t]
        m_new = b * m + (1 - b) * g
        x = x - (b * m_new + (1 - b) * g)
        m = m_new
        xs[t] = x
    return np.var(xs[5000:]) / 0.5


# symbolic derivation
z_, B = sp.symbols("z beta", positive=True)
A = sp.Matrix([[1 - z_ * (1 - B ** 2), -z_ * B ** 2], [1 - B, B]])
bv = sp.Matrix([-(1 - B ** 2), (1 - B) / z_])
s11, s12, s22 = sp.symbols("s11 s12 s22")
S = sp.Matrix([[s11, s12], [s12, s22]])
E = S - (A * S * A.T + bv * bv.T * z_)
sol = sp.solve([E[0, 0], E[0, 1], E[1, 1]], [s11, s12, s22], dict=True)[0]
f_sym = sp.simplify(2 * sol[s11])
a_ = (1 - B) * (1 + 2 * B)
closed = 2 * ((1 + B) + B * a_ * z_) / ((1 + B * z_) * (2 * (1 + B) - a_ * z_))
sym_ok = sp.simplify(f_sym - closed) == 0
print(f"symbolic Lyapunov solution equals the closed form: {sym_ok}")
print(f"z_c(β=0.9) = {zc:.4f}")
print("  z      z/z_c | f closed | f Lyapunov | f simulated")
ok = sym_ok
for z in (0.1, 1.0, 5.0, 10.0, 10.7, 0.86 * zc, 12.0, 13.0):
    fc, fl = f_closed(z), f_lyap(z)
    fs = f_sim(z) if z <= 12.0 else float("nan")
    ok &= abs(fc / fl - 1) < 1e-9 and (np.isnan(fs) or abs(fs / fc - 1) < 0.05)
    print(f"  {z:6.2f} {z / zc:5.2f} | {fc:8.3f} | {fl:10.3f} | {fs:8.3f}")
zz = np.linspace(0.01, 13, 2000)
fz = f_closed(zz)
print(f"minimum of f: {fz.min():.3f} at z = {zz[fz.argmin()]:.2f}; f = 1 again at z = {zz[(zz > 2) & (fz >= 1)][0]:.2f}")
print(f"VERDICT {'PASS' if ok else 'FAIL'}")
