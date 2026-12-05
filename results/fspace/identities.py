"""Toy check of the function-space identities behind y_theta_derivation rev 3 (CPU, float64 reference).
Linear model with S sides: output o = sum_s J_s w_s (n outputs), loss 1/2|o - o*|^2 + noise. H = J^T J, C = H/N.
(I1) nonzero spectrum of M = Y^1/2 H Y^1/2 equals that of K = sum_s J_s Y_s J_s^T.
(I2) dL/dY_s of tr f(M) equals J_s^T f'(K) J_s (Daleckii-Krein, trace functions).
(I3) noise part of lagged gradient covariance: E[g_{t+l,s} g_{t,s}^T] = -(eps/N) J_s^T K (I - eps K)^{l-1} J_s, by simulation.
"""
import numpy as np
rng = np.random.default_rng(0)
n, ds, S_, N = 12, [5, 7, 4], 3, 50.0
J = [rng.standard_normal((n, d)) / np.sqrt(n) for d in ds]
Jf = np.hstack(J); D = sum(ds)
Ys = []
for d in ds:
    Q, _ = np.linalg.qr(rng.standard_normal((d, d))); Ys.append(Q @ np.diag(rng.uniform(0.2, 2, d)) @ Q.T)
Y = np.zeros((D, D)); o = 0
for d, Yk in zip(ds, Ys): Y[o:o+d, o:o+d] = Yk; o += d
def msqrt(A): w, V = np.linalg.eigh(A); return V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.T
H = Jf.T @ Jf; Yh = msqrt(Y); M = Yh @ H @ Yh
K = sum(Jk @ Yk @ Jk.T for Jk, Yk in zip(J, Ys))
em, ek = np.sort(np.linalg.eigvalsh(M))[::-1][:n], np.sort(np.linalg.eigvalsh(K))[::-1]
print("I1 max|eig M - eig K| =", np.abs(em - ek).max())
# I2: f(mu) = mu^2 phi(2 mu Sx) with a smooth f; use f(mu)=mu^(3/2) (drained-like) via eigen functions
f = lambda w: np.clip(w, 0, None) ** 1.5; fp = lambda w: 1.5 * np.sqrt(np.clip(w, 0, None))
def trf_of_Y(Ylist):
    Kx = sum(Jk @ Yk @ Jk.T for Jk, Yk in zip(J, Ylist)); return f(np.linalg.eigvalsh(Kx)).sum()
wK, VK = np.linalg.eigh(K); fpK = VK @ np.diag(fp(wK)) @ VK.T
s, h = 1, 1e-6; E = rng.standard_normal((ds[s], ds[s])); E = E + E.T
Yp = [y.copy() for y in Ys]; Yp[s] = Ys[s] + h * E; Ym = [y.copy() for y in Ys]; Ym[s] = Ys[s] - h * E
fd = (trf_of_Y(Yp) - trf_of_Y(Ym)) / (2 * h); an = np.sum((J[s].T @ fpK @ J[s]) * E)
print("I2 finite diff", fd, "analytic", an, "rel err", abs(fd - an) / abs(an))
# I3 simulation: g_t = H u_t + xi_t, xi ~ N(0, C), u_{t+1} = u_t - eps Y g_t
eps, L, nrep = 0.15, 4, 1600000
C = H / N; Lc = np.linalg.cholesky(C + 1e-12 * np.eye(D))
xi = rng.standard_normal((nrep, L + 1, D)) @ Lc.T
u = np.zeros((nrep, D)); g = []
for t in range(L + 1):
    gt = u @ H + xi[:, t]; g.append(gt); u = u - eps * gt @ Y
o = sum(ds[:s]); sl = slice(o, o + ds[s])
for l in range(1, L + 1):
    emp = (g[l][:, sl].T @ xi[:, 0, sl]) / nrep  # cross with the injected noise at t=0
    emp_full = (g[l][:, sl].T @ g[0][:, sl]) / nrep  # g_0 = xi_0 since u_0 = 0
    th = -(eps / N) * J[s].T @ K @ np.linalg.matrix_power(np.eye(n) - eps * K, l - 1) @ J[s]
    print(f"I3 lag {l}: |emp-th|/|th| = {np.linalg.norm(emp_full - th) / np.linalg.norm(th):.3f}  (MC se ~ {np.linalg.norm(C[sl, sl]) / np.sqrt(nrep) / np.linalg.norm(th):.3f})")
print("FSPACE_IDENTITIES_DONE")
