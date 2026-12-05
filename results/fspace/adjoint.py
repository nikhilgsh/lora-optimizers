"""Exact final-loss gradient wrt a side's metric = schedule-weighted gradient autocovariance (linear toy, analytic).
r_{t+1} = (I - e_t K) r_t - e_t J Y xi_t, Cov xi = C = J^T J / N, g_t = J^T r_t + xi_t, L_T = 1/2 E|r_T|^2.
(A) dL_T/dY_s by finite differences of the exact moment recursion.
(B) adjoint: sum_t -e_t E[J_s^T Phi_t^T r_T g_{t,s}^T], Phi_t = prod_{t'=t+1}^{T-1}(I - e_t' K), symmetrized.
Linear decay e_t = e0 (1 - t/T).
"""
import numpy as np
rng = np.random.default_rng(1)
n, ds, N, T, e0 = 10, [5, 6, 4], 40.0, 60, 0.4
J = [rng.standard_normal((n, d)) / np.sqrt(n) for d in ds]; Jf = np.hstack(J); D = sum(ds)
Ys = []
for d in ds:
    Q, _ = np.linalg.qr(rng.standard_normal((d, d))); Ys.append(Q @ np.diag(rng.uniform(0.3, 2, d)) @ Q.T)
r0 = rng.standard_normal(n)
eps = e0 * (1 - np.arange(T) / T)
def blk(Yl):
    Y = np.zeros((D, D)); o = 0
    for d, Yk in zip(ds, Yl): Y[o:o+d, o:o+d] = Yk; o += d
    return Y
def loss(Yl):
    Y = blk(Yl); K = Jf @ Y @ Jf.T; Qn = K @ K / N
    m, V = r0.copy(), np.zeros((n, n))
    for e in eps:
        A = np.eye(n) - e * K; m = A @ m; V = A @ V @ A.T + e * e * Qn
    return 0.5 * (m @ m + np.trace(V))
def adjoint(Yl, s):
    Y = blk(Yl); K = Jf @ Y @ Jf.T; C = Jf.T @ Jf / N
    ms, Vs = [r0.copy()], [np.zeros((n, n))]
    for e in eps:
        A = np.eye(n) - e * K; ms.append(A @ ms[-1]); Vs.append(A @ Vs[-1] @ A.T + e * e * K @ K / N)
    o = sum(ds[:s]); sl = slice(o, o + ds[s]); G = np.zeros((ds[s], ds[s]))
    for t, e in enumerate(eps):
        Phi = np.eye(n)
        for e2 in eps[t+1:]: Phi = (np.eye(n) - e2 * K) @ Phi
        Psi = Phi @ (np.eye(n) - e * K)
        ErT_rt = Psi @ (np.outer(ms[t], ms[t]) + Vs[t])          # E[r_T r_t^T]
        ErT_xi = -e * Phi @ Jf @ Y @ C                            # E[r_T xi_t^T]
        ErT_g = ErT_rt @ Jf + ErT_xi                              # E[r_T g_t^T]  (n x D)
        G += -e * J[s].T @ Phi.T @ ErT_g[:, sl]
    return 0.5 * (G + G.T)
for s in range(len(ds)):
    h = 1e-6; fd = np.zeros((ds[s], ds[s]))
    for i in range(ds[s]):
        for j in range(i, ds[s]):
            E = np.zeros((ds[s], ds[s])); E[i, j] = E[j, i] = 1.0
            Yp = [y.copy() for y in Ys]; Yp[s] = Ys[s] + h * E; Ym = [y.copy() for y in Ys]; Ym[s] = Ys[s] - h * E
            v = (loss(Yp) - loss(Ym)) / (2 * h); fd[i, j] = fd[j, i] = v if i == j else v / 2
    an = adjoint(Ys, s)
    print(f"side {s}: |fd - adjoint|/|fd| = {np.linalg.norm(fd - an) / np.linalg.norm(fd):.2e}")
print("ADJOINT_DONE")
