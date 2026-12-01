"""Known-answer test of the localization pipeline (localize.py's formulas, copied verbatim below).
Linear quadratic in D = 400 parameters with a non-trivial gain: P_eff = M M^T (M random, ill-conditioned), curvature G
(random SPD), noise Cov = c G (C = cH exactly). EMA-Nesterov step (beta 0.9, floor_model.py's recursion in parameter
space): m' = beta m + (1-beta) g, Delta = -P_eff (beta m' + (1-beta) g), g = G w + zeta. H = M^T G M has top z in
[6, 13] (below z_c = 13.57, where the linear recursion is stable) and a bulk below. After burn-in, 40 steps are saved,
projected as x_k = v_k^T M^-1 Delta (direct) and as Delta^T G M v_k / z_k (G-weighted), exactly as modes_wrap.py.
Truth: realized Var_t(x_k) = f_step(z_k) nu n_k with n_k = c z_k and f_step the stationary step factor of the
recursion (Lyapunov, 0.7-10 over this z range); a pipeline artifact would show a z^2-growing suppression instead.
usage: python results/repair_noise/toy_known_answer.py"""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

rng = np.random.default_rng(0)
D, BETA, c, NSTEP, BURN, NREP = 400, 0.9, 5.6e-5, 40, 3000, 50
NU = (1 - BETA ** 2) ** 2 + sum(((1 - BETA) * BETA ** (k + 1)) ** 2 for k in range(1, 400))
Q1, _ = np.linalg.qr(rng.standard_normal((D, D))); M = Q1 * np.logspace(0, -2, D) @ np.linalg.qr(rng.standard_normal((D, D)))[0]
Q2, _ = np.linalg.qr(rng.standard_normal((D, D)))
H0 = M.T @ (Q2 * np.logspace(0, -4, D) @ Q2.T) @ M
lam, V = np.linalg.eigh(H0)
z_target = np.concatenate([np.linspace(13.0, 6.0, 20), np.logspace(np.log10(5.5), -4, D - 20)])
H = (V[:, ::-1] * z_target) @ V[:, ::-1].T                 # H = M^T G M with the designed spectrum
Minv = np.linalg.inv(M); G = Minv.T @ H @ Minv; G = 0.5 * (G + G.T)
P = M @ M.T
z, Vz = np.linalg.eigh(H); z, Vz = z[::-1], Vz[:, ::-1]
Lc = np.linalg.cholesky(c * G + 1e-30 * np.eye(D))
var_d = np.zeros((NREP, 20)); var_g = np.zeros((NREP, 20)); vr = np.zeros(NREP)
for rep in range(NREP):
    w = np.zeros(D); m = np.zeros(D); X = []
    for t in range(BURN + NSTEP):
        g = G @ w + Lc @ rng.standard_normal(D)
        m = BETA * m + (1 - BETA) * g
        dlt = -P @ (BETA * m + (1 - BETA) * g)
        w = w + dlt
        if t >= BURN:
            X.append(dlt)
    Dl = np.array(X)                                      # (40, D)
    xd = (Minv @ Dl.T).T @ Vz[:, :20]                     # direct: v^T M^-1 Delta
    xg = Dl @ (G @ M @ Vz[:, :20]) / z[:20]               # G-weighted
    var_d[rep] = xd.var(0); var_g[rep] = xg.var(0)
    wr = rng.standard_normal((20, D)); wr /= np.linalg.norm(wr, axis=1, keepdims=True)
    vr[rep] = ((Minv @ Dl.T).T @ wr.T).var(0).mean()
# truth: stationary step factor f(z) of the scalar recursion (floor_model.py's A, b), Var(step) = f nu n
def fstep(zz):
    A = np.array([[1 - (1 - BETA ** 2) * zz, -BETA ** 2], [(1 - BETA) * zz, BETA]]); b = np.array([-(1 - BETA ** 2), 1 - BETA])
    S = solve_discrete_lyapunov(A, np.outer(b, b)); cv = A - np.eye(2)
    return (cv[0] @ S @ cv[0] + b[0] ** 2) / NU
n_k = c * z[:20]
v = var_d.mean(0)
print("Known-answer toy (C = cH exactly), localize.py formulas; 50 independent 40-step windows averaged")
print(" k     z   real Var   nu c z   model/real (localize)   truth 1/f(z)   direct vs G-weighted")
for k in range(20):
    f = fstep(z[k])
    print(f"{k + 1:2d} {z[k]:6.2f} {v[k]:.3e} {NU * n_k[k]:.3e} {NU * n_k[k] / v[k]:10.2f} {1 / f:14.2f} {var_g.mean(0)[k] / v[k]:12.3f}")
sl = np.polyfit(np.log(z[:20]), np.log(NU * n_k / v), 1)[0]
print(f"slope of log(model/real) vs log z over top 20: {sl:+.2f} (localize on the real run: +1.82..+1.87)")
print(f"random directions: real {vr.mean():.3e} vs nu c tr(H)/D {NU * c * z.sum() / D:.3e}")
# single-window spread, as the real run has one window
print(f"single-window spread of model/real at mode 1: 5-95% [{np.percentile(NU * n_k[0] / var_d[:, 0], 5):.2f}, "
      f"{np.percentile(NU * n_k[0] / var_d[:, 0], 95):.2f}]")
