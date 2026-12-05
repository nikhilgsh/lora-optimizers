"""CPU toy for results/alt_drift/derivation.md: the cand (D = q, rebase) and full-Phi (D = m / diag N) d-side rules
of lowrank_track="oi", reimplemented from lora_playground/optim.py (_oi_observe, _oi_reexpress, _oi_clip, _oi_dstep,
_oi_dcommit), float64 numpy.  Everything is written in terms of the block's raw Gram S = Z^T Z (d x d), so the
population map is the same code with S -> T.

usage: python toy.py <case> [steps]     case in {dense64, spiky64, dense128, spiky128, dense256, spiky256}
"""
import json, sys, time
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

DELTA = 1e-8


def orth(X):
    Q, R = np.linalg.qr(X)
    return Q * np.sign(np.diag(R))


def clip(K, l, d):                       # _oi_clip
    k = K.size
    c = np.sort(K)
    cs = np.concatenate([[0.0], np.cumsum(c)])
    lev = ((d - k) * l + cs) / (d - k + np.arange(k + 1))
    nxt = np.concatenate([c, [np.inf]])
    m = int(np.argmax(nxt >= lev))
    ls = l if m == 0 else lev[m]
    return np.maximum(K, ls), ls


def reexpress(U, K, l, sc):              # _oi_reexpress
    d, k = U.shape
    SU = sc[:, None] * U
    Un = orth(SU)
    B = Un.T @ SU
    dk = K - l
    Kn = l * (sc[:, None] ** 2 * Un ** 2).sum(0) + (B ** 2 * dk[None, :]).sum(1)
    ln = (l * (sc ** 2).sum() + (dk * (SU ** 2).sum(0)).sum() - Kn.sum()) / (d - k)
    return Un, Kn, ln


def track(U, K, l, C, beta):             # (6a)-(6c) + clip, C = whitened Gram  Zt^T Zt
    d, k = U.shape
    rho = 1.0 - beta
    CU = C @ U
    v2 = (U * CU).sum(0)
    Un = orth(U + (rho / beta) * CU / K[None, :])
    Kn = beta * K + rho * v2
    ln = (beta * ((d - k) * l + K.sum()) + rho * np.trace(C) - Kn.sum()) / (d - k)
    Kn, ln = clip(Kn, ln, d)
    return Un, Kn, ln


def ndiag(U, K, l):                      # _oi_model_diag
    U2 = U ** 2
    return l * np.clip(1.0 - U2.sum(1), 0, None) + (U2 * K[None, :]).sum(1)


# ---- state vectors -------------------------------------------------------------------------------------------
# cand: [q (d), W (d) = D^-1/2 of the previous block, U (d k), K (k), l]
# phi : [D (d), m (d), U (d k), K (k), l]
def unpack(x, d, k):
    a, b = x[:d], x[d:2 * d]
    U = x[2 * d:2 * d + d * k].reshape(d, k)
    K = x[2 * d + d * k:2 * d + d * k + k]
    return a, b, U, K, x[-1]


def pack(a, b, U, K, l):
    return np.concatenate([a, b, U.ravel(), K, [l]])


def step_cand(x, S, beta, d, k):
    q, W, U, K, l = unpack(x, d, k)
    D = q + DELTA * q.max()
    wh = D ** -0.5
    U, K, l = reexpress(U, K, l, wh / W)
    U, K, l = track(U, K, l, wh[:, None] * S * wh[None, :], beta)
    q = beta * q + (1 - beta) * np.diag(S)
    return pack(q, wh, U, K, l)


def step_phi(x, S, beta, d, k, gauge_fix=False):
    D, m, U, K, l = unpack(x, d, k)
    wh = D ** -0.5
    U, K, l = track(U, K, l, wh[:, None] * S * wh[None, :], beta)
    m = beta * m + (1 - beta) * np.diag(S)
    Dn = m / np.maximum(ndiag(U, K, l), 1e-30)
    Dn = np.maximum(Dn, DELTA * Dn.max())
    if gauge_fix:                        # Theorem 6(e): (D, l, K) -> (l D, 1, K / l), Y unchanged
        Dn, K, l = Dn * l, K / l, 1.0
    return pack(Dn, m, U, K, l)


def Ymat(x, rule, d, k):
    a, b, U, K, l = unpack(x, d, k)
    wh = b if rule == "cand" else a ** -0.5       # cand: the coordinates N was last fitted in
    R = (np.eye(d) - U @ U.T) / l + (U / K[None, :]) @ U.T
    return wh[:, None] * R * wh[None, :]


# ---- synthetic second moments ----------------------------------------------------------------------------------
def make_T(kind, d, k, seed=0):
    rng = np.random.default_rng(seed)
    lam = 1.0 / np.arange(1, d + 1) ** 1.0          # spread spectrum, gap lam_{k+1}/lam_k = k/(k+1)
    O = np.linalg.qr(rng.standard_normal((d, d)))[0]
    if kind == "spiky":     # the top k/2 eigenvectors each concentrated on ~2 coordinates (outlier channels)
        for i in range(k // 2):
            v = 0.15 * rng.standard_normal(d) / np.sqrt(d)
            v[2 * i] += 1.0
            v[2 * i + 1] += 0.5
            O[:, i] = v
        O = np.linalg.qr(O)[0]
    Cr = (O * lam) @ O.T
    s = np.exp(rng.standard_normal(d))              # lognormal raw scales
    return np.sqrt(s)[:, None] * Cr * np.sqrt(s)[None, :]


def ppca(C, k):
    ev, V = np.linalg.eigh(C)
    ev, V = ev[::-1], V[:, ::-1]
    U, K = V[:, :k].copy(), ev[:k].copy()
    l = ev[k:].mean()
    return U, K, l


def fixed_points(T, k, beta):
    d = T.shape[0]
    dT = np.diag(T).copy()
    # cand: D = diag T, (U, K, l) = PPCA of the correlation matrix
    wh = dT ** -0.5
    U, K, l = ppca(wh[:, None] * T * wh[None, :], k)
    xc = pack(dT, wh, U, K, l)
    # phi: the factor-analysis alternation D = diag T / diag PPCA(C(D)) iterated to convergence
    D = dT.copy()
    for it in range(200000):
        wh = D ** -0.5
        U, K, l = ppca(wh[:, None] * T * wh[None, :], k)
        Dn = dT / ndiag(U, K, l)
        Dn, K, l = Dn * l, K / l, 1.0
        err = np.abs(np.log(Dn / D)).max()
        D = Dn
        if err < 1e-13:
            break
    U, K, l = ppca(D[:, None] ** -0.5 * T * D[None, :] ** -0.5, k)
    xp = pack(D, dT, U, K, l)
    # polish both on the population maps
    for _ in range(3000):
        xc = step_cand(xc, T, beta, d, k)
        xp = step_phi(xp, T, beta, d, k, gauge_fix=True)
    return xc, xp, it


def jac(f, x, eps=1e-6):
    f0 = f(x)
    J = np.empty((f0.size, x.size))
    for i in range(x.size):
        h = eps * max(1.0, abs(x[i]))
        e = np.zeros_like(x); e[i] = h
        J[:, i] = (f(x + e) - f(x - e)) / (2 * h)
    return J


def obs_fns(T, G, rule, d, k):
    """eta = log g^T Yhat g per row g of G; u = G Yhat / ||G Yhat||_F (the dYv statistic); Yhat = d Y / tr(Y T)."""
    def Yhat(x):
        Y = Ymat(x, rule, d, k)
        return Y * d / np.trace(Y @ T)
    def eta(x):
        Y = Yhat(x)
        return np.log(np.einsum("ij,jk,ik->i", G, Y, G))
    def u(x):
        M = G @ Yhat(x)
        return (M / np.linalg.norm(M)).ravel()
    return Yhat, eta, u


def linear_noise(stepf, x0, T, r, beta, d, k, rng, nsamp, obs):
    """Jacobian J, noise covariance Q, stationary Sigma, and the linear predictions for each observable."""
    J = jac(lambda x: stepf(x, T), x0)
    Lz = np.linalg.cholesky(T + 1e-14 * np.trace(T) / d * np.eye(d))
    xi = []
    base = stepf(x0, T)
    for _ in range(nsamp):
        Z = rng.standard_normal((r, d)) @ Lz.T / np.sqrt(r)
        xi.append(stepf(x0, Z.T @ Z) - base)
    xi = np.array(xi)
    Q = np.cov(xi.T)
    Sig = solve_discrete_lyapunov(J, Q)
    out = {}
    for name, o in obs.items():
        Jo = jac(o, x0)
        G0 = Jo @ Sig @ Jo.T
        G1 = Jo @ J @ Sig @ Jo.T
        G2 = Jo @ J @ J @ Sig @ Jo.T
        res = {"var": np.diag(G0).tolist(), "inc_ms": np.diag(2 * G0 - G1 - G1.T).tolist(),
               "inc_ac1": (np.diag(2 * G1 - G0 - G2) / np.diag(2 * G0 - G1 - G1.T)).tolist(),
               "inc_ms_total": float(np.trace(2 * G0 - G1 - G1.T)), "var_total": float(np.trace(G0))}
        if name == "eta":           # integrated autocorrelation time per row
            Mt, acc = Sig.copy(), np.zeros(Jo.shape[0])
            v0 = np.diag(G0)
            for t in range(1, 20000):
                Mt = J @ Mt
                a = np.diag(Jo @ Mt @ Jo.T) / v0
                acc += a
                if np.abs(a).max() < 1e-4:
                    break
            res["tau_int"] = (1 + 2 * acc).tolist()
        out[name] = res
    return J, Q, Sig, out


def simulate(stepf, x0, T, r, beta, d, k, rng, nsteps, obs):
    Lz = np.linalg.cholesky(T + 1e-14 * np.trace(T) / d * np.eye(d))
    x = x0.copy()
    E, Uu = [], []
    burn = int(5 / (1 - beta))
    for t in range(nsteps + burn):
        Z = rng.standard_normal((r, d)) @ Lz.T / np.sqrt(r)
        x = stepf(x, Z.T @ Z)
        if t >= burn:
            E.append(obs["eta"](x)); Uu.append(obs["u"](x))
    E, Uu = np.array(E), np.array(Uu)
    inc = np.diff(E, axis=0)
    e = E - E.mean(0)
    # integrated autocorrelation (initial-positive-sequence window)
    tau = []
    for j in range(E.shape[1]):
        f = np.fft.rfft(e[:, j], 2 * len(e))
        ac = np.fft.irfft(f * np.conj(f))[:len(e)]
        ac /= ac[0]
        s = 0.0
        for t in range(1, len(ac) // 4):
            if ac[t] < 0.02:
                break
            s += ac[t]
        tau.append(1 + 2 * s)
    dU = np.diff(Uu, axis=0)
    return {"var": E.var(0).tolist(), "inc_ms": (inc ** 2).mean(0).tolist(),
            "inc_ac1": ((inc[1:] * inc[:-1]).mean(0) / (inc ** 2).mean(0)).tolist(), "tau_int": tau,
            "u_inc_ms_total": float((dU ** 2).sum(1).mean()), "u_inc_rms_mean": float(np.linalg.norm(dU, axis=1).mean())}


def main():
    case = sys.argv[1]
    nsteps = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
    kind, d = case[:5], int(case[5:])
    k = {64: 8, 128: 16, 256: 32}[d]
    r = k                                   # production: block rows r = tracker rank k
    beta = 0.99
    T = make_T(kind, d, k)
    t0 = time.time()
    xc, xp, it = fixed_points(T, k, beta)
    rng = np.random.default_rng(1)
    G = np.linalg.cholesky(T + 1e-12 * np.eye(d)) @ rng.standard_normal((d, 4))
    G = (G / np.linalg.norm(G, axis=0)).T          # 4 momentum-like unit directions g ~ N(0, T)
    res = {"case": case, "d": d, "k": k, "r": r, "beta": beta, "fa_iters": it}
    rules = {"cand": (lambda x, S: step_cand(x, S, beta, d, k), xc),
             "phi": (lambda x, S: step_phi(x, S, beta, d, k, gauge_fix=True), xp)}
    # fixed-point descriptors
    wh = xp[:d] ** -0.5
    Cp = wh[:, None] * T * wh[None, :]
    evp = np.linalg.eigvalsh(Cp)[::-1]
    evc = np.linalg.eigvalsh(xc[d:2 * d][:, None] * T * xc[d:2 * d][None, :])[::-1]
    res["spec_cand_top"] = evc[:k + 2].tolist(); res["spec_phi_top"] = evp[:k + 2].tolist()
    res["spec_phi_comp_cv"] = float(evp[k:].std() / evp[k:].mean())
    res["spec_cand_comp_cv"] = float(evc[k:].std() / evc[k:].mean())
    # the static FA map's Jacobian J_F (x = dlog D -> -dlog diag PPCA(C(D)) at fixed m)
    def FA(logD):
        D = np.exp(logD)
        U, K, l = ppca(D[:, None] ** -0.5 * T * D[None, :] ** -0.5, k)
        return np.log(np.diag(T) / ndiag(U, K, l))
    JF = jac(FA, np.log(xp[:d]))
    nu = np.sort(np.abs(np.linalg.eigvals(JF)))[::-1]
    res["JF_top_eigs"] = nu[:6].tolist()
    for name, (f, x0) in rules.items():
        Yh, eta, u = obs_fns(T, G, name, d, k)
        J, Q, Sig, lin = linear_noise(f, x0, T, r, beta, d, k, np.random.default_rng(2), 3000, {"eta": eta, "u": u})
        ev, V = np.linalg.eig(J)
        order = np.argsort(-np.abs(ev))
        ev, V = ev[order], V[:, order]
        # Y-movement of each eigenvector: ||dYhat|| / ||v||  (gauge: ~0)
        JY = jac(lambda x: Yh(x).ravel(), x0)
        ymove = np.linalg.norm(JY @ V, axis=0) / np.linalg.norm(V, axis=0)
        top = [{"eig": complex(ev[i]).real if abs(ev[i].imag) < 1e-12 else str(ev[i]), "abs": float(abs(ev[i])),
                "ymove": float(ymove[i])} for i in range(12)]
        ng = [i for i in range(len(ev)) if ymove[i] > 1e-6 * ymove.max()]
        res[name] = {"top_eigs": top, "slowest_nongauge_abs": float(abs(ev[ng[0]])),
                     "slowest_nongauge_tau": float(1 / (1 - abs(ev[ng[0]]))), "linear": lin}
        res[name]["sim"] = simulate(f, x0, T, r, beta, d, k, np.random.default_rng(3), nsteps, {"eta": eta, "u": u})
        if name == "phi":       # the ungauged map: the exact gauge eigenvalue 1
            Jr = jac(lambda x: step_phi(x, T, beta, d, k, gauge_fix=False), x0)
            evr = np.linalg.eigvals(Jr)
            res["phi"]["ungauged_top_abs"] = np.sort(np.abs(evr))[::-1][:4].tolist()
    res["seconds"] = time.time() - t0
    json.dump(res, open(f"/mnt/home/nghosh/lora/results/alt_drift/toy_{case}.json", "w"), indent=1)
    print(json.dumps({kk: res[kk] for kk in ("case", "JF_top_eigs", "spec_phi_comp_cv", "seconds")}))
    for name in rules:
        R = res[name]
        print(name, "slowest |eig|:", [(round(t["abs"], 5), "%.1e" % t["ymove"]) for t in R["top_eigs"][:8]])
        print(name, "lin var", np.round(R["linear"]["eta"]["var"], 6), "sim var", np.round(R["sim"]["var"], 6))
        print(name, "lin tau", np.round(R["linear"]["eta"]["tau_int"], 1), "sim tau", np.round(R["sim"]["tau_int"], 1))
        print(name, "lin inc_ms", np.round(R["linear"]["eta"]["inc_ms"], 8), "sim", np.round(R["sim"]["inc_ms"], 8))
        print(name, "lin inc_ac1", np.round(R["linear"]["eta"]["inc_ac1"], 3), "sim", np.round(R["sim"]["inc_ac1"], 3))
        print(name, "u inc_ms lin", R["linear"]["u"]["inc_ms_total"], "sim", R["sim"]["u_inc_ms_total"])


if __name__ == "__main__":
    main()
