"""Float64 checks (d = 40, CPU, numpy only) of the statements of docs/notes/dside_metric_derivation.md.

Each check prints a residual that must be at rounding level, or a count; the script asserts all of them.
  P1     min_c L(cX) = d (1 - (1 - J)²)
  C3     dL/dΔ_j = -2 (diag(YCYC) - diag(YC))_j by central differences; dL/dU = -4 R U W for Y = w I + U W Uᵀ, and the
         gradient of d (1 - (1 - J)²) is -4 c (C - c CYC) U W at c = tr(YC) / tr(YCYC); the two tangent forms
  level  the level (5) zeroes tr(P R); the two-coefficient system minimizes L on the cone
  C4     invariant basis: L, the level, the weights, a_j - b_j = w h_j - w² q_j
  w_J    the J-optimal level at frozen weights
  bias   E b̂ - b(M̄) = Σ_s ω_s² [b(M̄) - b(M_s)] / c2 for b, e, g; both signs occur for non-uniform ω, uniform ω gives <= 0
  MC     Monte Carlo unbiasedness of the five estimators under a common second moment (z-scores)
  sel    brute force over all complements (d = 9, k = 3): the best complement is contiguous in the sorted spectrum, and
         the window condition implies that the largest k eigenvalues are the best choice

    python scripts/diag/check_dside_metric_note.py
"""
import itertools

import numpy as np

rng = np.random.default_rng(0)
d, k, r, m = 40, 6, 5, 8
tr = np.trace
eps = 1e-6


def spd(n):
    A = rng.standard_normal((n, 3 * n)) * np.linspace(0.3, 2, n)[:, None]
    return A @ A.T / (3 * n)


def y_of(w, U, K):
    return w * (np.eye(U.shape[0]) - U @ U.T) + (U / K) @ U.T


def L_of(Y, C):
    return C.shape[0] - 2 * tr(Y @ C) + tr(Y @ C @ Y @ C)


def J_of(Y, C):
    return 1 - tr(Y @ C) / np.sqrt(C.shape[0] * tr(Y @ C @ Y @ C))


def num_grad(fun, U):
    G = np.zeros_like(U)
    for i in range(U.shape[0]):
        for j in range(U.shape[1]):
            E = np.zeros_like(U)
            E[i, j] = eps
            G[i, j] = (fun(U + E) - fun(U - E)) / (2 * eps)
    return G


def main():
    res = {}
    T = spd(d)
    D = np.diag(T) * np.exp(0.3 * rng.standard_normal(d))
    C = T / np.sqrt(np.outer(D, D))
    U = np.linalg.qr(rng.standard_normal((d, k)))[0]
    K = np.exp(rng.standard_normal(k))
    w = 0.7
    P = np.eye(d) - U @ U.T
    Y = y_of(w, U, K)
    f, q = tr(Y @ C), tr(Y @ C @ Y @ C)
    c = f / q
    res["P1"] = abs(L_of(c * Y, C) - d * (1 - (1 - J_of(Y, C)) ** 2))
    R = C - C @ Y @ C
    g = np.zeros(d)
    for j in range(d):
        def L_at(t):
            Dn = D.copy()
            Dn[j] *= np.exp(t)
            return L_of(Y, T / np.sqrt(np.outer(Dn, Dn)))
        g[j] = (L_at(eps) - L_at(-eps)) / (2 * eps)
    res["C3 diagonal"] = np.abs(g + 2 * (np.diag(Y @ C @ Y @ C) - np.diag(Y @ C))).max() / np.abs(g).max()
    W = np.diag(1 / K - w)
    yu = lambda V: w * np.eye(d) + V @ W @ V.T
    G1 = num_grad(lambda V: L_of(yu(V), C), U)
    res["C3 dL/dU"] = np.abs(G1 + 4 * R @ U @ W).max() / np.abs(G1).max()
    G2 = num_grad(lambda V: d * (1 - (1 - J_of(yu(V), C)) ** 2), U)
    res["dphi(J)/dU"] = np.abs(G2 + 4 * c * (C - c * C @ Y @ C) @ U @ W).max() / np.abs(G2).max()
    B = rng.standard_normal((d, k))
    Om = rng.standard_normal((k, k))
    Om = Om - Om.T
    res["C3 item 4"] = abs((G1 * (P @ B)).sum() + 4 * tr((P @ B).T @ R @ U @ W)) / np.abs(G1).max()
    res["C3 item 5"] = abs((G1 * (U @ Om)).sum() + 4 * tr(Om.T @ (U.T @ R @ U) @ W)) / np.abs(G1).max()
    Ki = np.diag(1 / K)
    a, b = tr(P @ C), tr(P @ C @ P @ C)
    e = tr(Ki @ U.T @ C @ P @ C @ U)
    ff, gg = tr(Ki @ U.T @ C @ U), tr(Ki @ U.T @ C @ U @ Ki @ U.T @ C @ U)
    res["level (5)"] = abs(tr(P @ (C - C @ y_of((a - e) / b, U, K) @ C)))
    sol = np.linalg.solve(np.array([[b, e], [e, gg]]), np.array([a, ff]))
    Lc = lambda w_, kap: L_of(w_ * P + kap * (U / K) @ U.T, C)
    near = min(Lc(sol[0] + dx, sol[1] + dy) for dx in (-1e-3, 1e-3) for dy in (-1e-3, 0, 1e-3))
    res["P5 not a minimum"] = float(Lc(*sol) > near)
    res["P5 deployed J"] = abs(J_of(sol[0] * P + sol[1] * (U / K) @ U.T, C) - J_of(P + sol[1] / sol[0] * (U / K) @ U.T, C))
    lam, V = np.linalg.eigh(C)
    lam, V = lam[::-1], V[:, ::-1]
    Ui, Li = V[:, :k], lam[:k]
    S1, S2 = lam[k:].sum(), (lam[k:] ** 2).sum()
    Yi = y_of(S1 / S2, Ui, Li)
    Ri = C - C @ Yi @ C
    Pi = np.eye(d) - Ui @ Ui.T
    res["C4 L"] = abs(L_of(Yi, C) - ((d - k) - S1 ** 2 / S2))
    res["C4 level"] = abs(tr(Pi @ Ri))
    res["C4 weights"] = np.abs(np.diag(Ui.T @ Ri @ Ui)).max()
    res["C4 basis"] = np.abs(Pi @ Ri @ Ui).max()
    wv = 0.37
    Y2 = y_of(wv, Ui, Li)
    H = Pi @ C @ Pi
    h, q2, lev = np.diag(H), np.diag(H @ H), (Ui ** 2).sum(1)
    res["C4 a - b"] = np.abs(np.diag(Y2 @ C) - np.diag(Y2 @ C @ Y2 @ C) - (wv * h - wv ** 2 * q2)).max()
    res["C4 a"] = np.abs(np.diag(Y2 @ C) - (wv * h + lev)).max()
    Kf = Li * np.exp(0.5 * rng.standard_normal(k))
    rho = Li / Kf
    wJ = S1 / S2 * (rho ** 2).sum() / rho.sum()
    res["w_J not a minimum"] = float(any(J_of(y_of(wJ, Ui, Kf), C) > J_of(y_of(wJ * s, Ui, Kf), C) for s in (0.9, 0.99, 1.01, 1.1)))

    Ms = [spd(d) * np.exp(rng.standard_normal()) for _ in range(m)]
    quad = {"b": lambda M, N: tr(P @ M @ P @ N), "e": lambda M, N: tr(Ki @ U.T @ M @ P @ N @ U),
            "g": lambda M, N: tr(Ki @ U.T @ M @ U @ Ki @ U.T @ N @ U)}

    def bias(om, fn):
        c2 = 1 - (om ** 2).sum()
        Mb = sum(o * M for o, M in zip(om, Ms))
        Eh = sum(om[s] * om[t] * fn(Ms[s], Ms[t]) for s in range(m) for t in range(m) if s != t) / c2
        return Eh - fn(Mb, Mb), sum(om[s] ** 2 * (fn(Mb, Mb) - fn(Ms[s], Ms[s])) for s in range(m)) / c2

    for name, fn in quad.items():
        neg = pos = 0
        err = 0.0
        for _ in range(2000):
            x, y = bias(rng.dirichlet(0.3 * np.ones(m)), fn)
            err = max(err, abs(x - y) / abs(x))
            neg += x < 0
            pos += x > 0
        res[f"bias {name} identity"] = err
        print(f"bias of {name}-hat over 2000 non-uniform weight draws: negative {neg}, positive {pos}; uniform weights "
              f"{bias(np.ones(m) / m, fn)[0]:+.3e}")
        assert neg > 0 and pos > 0 and bias(np.ones(m) / m, fn)[0] <= 0

    Mh = np.linalg.cholesky(spd(d))
    Mc = Mh @ Mh.T
    om = rng.dirichlet(np.ones(m))
    c2 = 1 - (om ** 2).sum()
    truth = np.array([tr(P @ Mc), tr(Ki @ U.T @ Mc @ U)] + [fn(Mc, Mc) for fn in quad.values()])
    acc, n = [], 20000
    for _ in range(n):
        Z = rng.standard_normal((m, r, d)) @ Mh.T / np.sqrt(r)
        Pz = Z @ U
        ah = sum(om[s] * ((Z[s] ** 2).sum() - (Pz[s] ** 2).sum()) for s in range(m))
        fh = sum(om[s] * ((Pz[s] ** 2) / K).sum() for s in range(m))
        bh = eh = gh = 0.0
        for s in range(m):
            for t in range(m):
                if s != t:
                    Gst = Z[s] @ Z[t].T - Pz[s] @ Pz[t].T
                    bh += om[s] * om[t] * (Gst ** 2).sum()
                    eh += om[s] * om[t] * tr(Ki @ Pz[s].T @ Gst @ Pz[t])
                    gh += om[s] * om[t] * (((Pz[s] / K) @ Pz[t].T) ** 2).sum()
        acc.append([ah, fh, bh / c2, eh / c2, gh / c2])
    acc = np.array(acc)
    z = (acc.mean(0) - truth) / (acc.std(0) / np.sqrt(n))
    print("Monte Carlo z-scores of (a, f, b, e, g):", np.round(z, 2))
    assert np.abs(z).max() < 4

    ratio = lambda l: l.sum() ** 2 / (l ** 2).sum()
    dd, kk, trials = 9, 3, 3000
    contiguous = holds = broken = 0
    for _ in range(trials):
        lam = np.sort(np.exp(rng.standard_normal(dd) * rng.uniform(0.2, 2.5)))[::-1]
        best = max(itertools.combinations(range(dd), dd - kk), key=lambda idx: ratio(lam[list(idx)]))
        contiguous += best[-1] - best[0] == dd - kk - 1
        ok = True
        for j in range(kk):
            u = lam[j:dd - kk + j + 1]
            A1, A2 = u.sum(), (u ** 2).sum()
            ok &= (A1 ** 2 + A2) * (u[0] + u[-1]) >= 2 * A1 * (A2 + u[0] * u[-1])
        holds += ok
        broken += ok and best[0] != kk
    print(f"selection: best complement contiguous in {contiguous} of {trials} spectra; window condition holds in {holds}, "
          f"and the largest-{kk} choice is then not the best in {broken}")
    assert contiguous == trials and broken == 0 and 0 < holds < trials
    l3 = np.array([1.0, 1.0, 0.01])
    print(f"spectrum (1, 1, 0.01), k = 1: L = {2 - ratio(l3[:2]):.3f} keeping 0.01, {2 - ratio(l3[1:]):.3f} keeping 1")

    for name, v in res.items():
        print(f"{name:22s} {v:.1e}")
    assert max(res.values()) < 1e-6, res
    print("CHECK_DSIDE_METRIC_NOTE_OK")


if __name__ == "__main__":
    main()
