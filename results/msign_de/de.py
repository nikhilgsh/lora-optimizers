"""Deterministic equivalent (DE) of E[F], F = (X X^T)^{-1/2} X, X = M + N, N = C^{1/2} Z T^{1/2}.

Notation (docs/notes/msign_det_equiv.md):
  C = C_r (r x r), T = nu * Psi (d x d), Z i.i.d. N(0,1), r <= d.
  first order in M:  E[F] ~= (2/pi) int_0^inf s^2 (s^2 + a C)^{-1} M (s^2 + b T)^{-1} ds
      a(s) = s^2 tr[T (s^2 + b T)^{-1}],  b(s) = s^2 tr[C (s^2 + a C)^{-1}]
  full (information-plus-noise, Hachem-Loubaton-Najim 2007 Thm 2.4 with separable profile):
      E[F] ~= (2/pi) int_0^inf Qbar M (I + delta T)^{-1} ds
      Qbar  = [s^2 (I + dt C) + M (I + delta T)^{-1} M^T]^{-1},  delta = tr(C Qbar)
      Qtbar = [s^2 (I + delta T) + M^T (I + dt C)^{-1} M]^{-1},   dt    = tr(T Qtbar)

Run:  python results/msign_de/de.py  [--draws 4000]
"""
import argparse
import json
import os
import time

import numpy as np
from scipy.optimize import brentq

OUT = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------- quadrature
def s_nodes(scale, n=256):
    """Nodes/weights for int_0^inf g(s) ds via s = scale * tan(theta), Gauss-Legendre in theta."""
    x, w = np.polynomial.legendre.leggauss(n)
    th = (x + 1) * np.pi / 4  # (0, pi/2)
    wt = w * np.pi / 4
    s = scale * np.tan(th)
    ds = scale / np.cos(th) ** 2
    return s, wt * ds


# ----------------------------------------------------------------------------- first-order DE
def solve_ab(s, c, t):
    """Scalar fixed point (a, b) at one s; c, t eigenvalues of C and T."""
    s2 = s * s

    def b_of(a):
        return s2 * np.sum(c / (s2 + a * c))

    def h(a):
        b = b_of(a)
        return s2 * np.sum(t / (s2 + b * t)) - a

    hi = t.sum()
    lo = 1e-300
    if h(hi) >= 0:  # only when b=0 exactly; not expected
        a = hi
    else:
        a = brentq(h, lo, hi, xtol=1e-14 * hi, rtol=1e-13, maxiter=500)
    return a, b_of(a)


def first_order_weights(c, t, n_nodes=256):
    """W_ij with E[F]' = W o M' in the eigenbases of C (rows) and T (columns)."""
    scale = np.sqrt(t.sum() * c.mean())
    s, w = s_nodes(scale, n_nodes)
    W = np.zeros((len(c), len(t)))
    ab = []
    for sk, wk in zip(s, w):
        a, b = solve_ab(sk, c, t)
        ab.append((sk, a, b))
        W += wk * sk**2 / np.outer(sk**2 + a * c, sk**2 + b * t)
    return (2 / np.pi) * W, np.array(ab)


def de_first_order(M, C, T, n_nodes=256):
    c, Uc = np.linalg.eigh(C)
    t, Ut = np.linalg.eigh(T)
    W, _ = first_order_weights(c, t, n_nodes)
    return Uc @ (W * (Uc.T @ M @ Ut)) @ Ut.T


def linear_prediction(M, C, T, full=False):
    """Prop 2: (S^2 + tau C)^{-1/2} M, tau = tr T; first order drops S^2."""
    tau = np.trace(T)
    G = tau * C + (M @ M.T if full else 0)
    e, U = np.linalg.eigh(G)
    return U @ np.diag(e**-0.5) @ U.T @ M


# ----------------------------------------------------------------------------- full (nonlinear in M) DE
def de_full(M, C, T, n_nodes=256, iters=2000, tol=1e-12):
    """Information-plus-noise DE of E[F] (task 4), in the eigenbases of C and T."""
    c, Uc = np.linalg.eigh(C)
    t, Ut = np.linalg.eigh(T)
    Mp = Uc.T @ M @ Ut
    r, d = Mp.shape
    scale = np.sqrt(t.sum() * c.mean() + np.sum(Mp**2) / r)
    s, w = s_nodes(scale, n_nodes)
    EF = np.zeros_like(Mp)
    for sk, wk in zip(s, w):
        s2 = sk * sk
        # warm start: first-order solution
        a, b = solve_ab(sk, c, t)
        dl, dt = b / s2, a / s2
        for _ in range(iters):
            Dd = 1 + dl * t  # (I + delta T), diagonal
            Qbar = np.linalg.inv(s2 * np.diag(1 + dt * c) + (Mp / Dd) @ Mp.T)
            dl_new = np.sum(c * np.diag(Qbar))
            # tr(T Qtbar) by Woodbury: Qtbar = (s2 Dd + Mp^T K Mp)^{-1}, K = (I + dt C)^{-1}
            Dinv = 1 / (s2 * Dd)
            Kinv = np.diag(1 + dt * c)
            MD = Mp * Dinv  # r x d
            inner = np.linalg.inv(Kinv + MD @ Mp.T)
            dt_new = np.sum(t * Dinv) - np.trace(inner @ (MD * t) @ MD.T)
            err = abs(dl_new - dl) / max(dl, 1e-300) + abs(dt_new - dt) / max(dt, 1e-300)
            dl, dt = 0.5 * dl + 0.5 * dl_new, 0.5 * dt + 0.5 * dt_new
            if err < tol:
                break
        Dd = 1 + dl * t
        Qbar = np.linalg.inv(s2 * np.diag(1 + dt * c) + (Mp / Dd) @ Mp.T)
        EF += wk * (Qbar @ Mp) / Dd
    EF *= 2 / np.pi
    return Uc @ EF @ Ut.T


# ----------------------------------------------------------------------------- Monte Carlo
def polar_rows(X):
    U, _, Vt = np.linalg.svd(X, full_matrices=False)
    return U @ Vt


def sqrtm_psd(A):
    e, U = np.linalg.eigh(A)
    return (U * np.sqrt(np.clip(e, 0, None))) @ U.T


def mc_response(Ms, C, T, draws, rng, eps=1e-5, batch=250):
    """Antithetic first-order response: mean over N of (F(N + eps M) - F(N - eps M)) / (2 eps).

    Returns per-M (mean, standard-error matrix)."""
    r, d = C.shape[0], T.shape[0]
    Ch, Th = sqrtm_psd(C), sqrtm_psd(T)
    sums = [np.zeros((r, d)) for _ in Ms]
    sq = [np.zeros((r, d)) for _ in Ms]
    done = 0
    while done < draws:
        nb = min(batch, draws - done)
        N = Ch @ rng.standard_normal((nb, r, d)) @ Th
        for k, M in enumerate(Ms):
            R = (polar_rows(N + eps * M) - polar_rows(N - eps * M)) / (2 * eps)
            sums[k] += R.sum(0)
            sq[k] += (R**2).sum(0)
        done += nb
    out = []
    for k in range(len(Ms)):
        mean = sums[k] / draws
        var = sq[k] / draws - mean**2
        out.append((mean, np.sqrt(var / draws)))
    return out


def mc_full(M, C, T, draws, rng, batch=250):
    """E[F(M + N)] with the N -> -N antithetic pair; also mean ||E F||^2 is formed from the mean."""
    r, d = C.shape[0], T.shape[0]
    Ch, Th = sqrtm_psd(C), sqrtm_psd(T)
    s1 = np.zeros((r, d))
    s2 = np.zeros((r, d))
    done = 0
    while done < draws:
        nb = min(batch, draws - done)
        N = Ch @ rng.standard_normal((nb, r, d)) @ Th
        R = 0.5 * (polar_rows(M + N) + polar_rows(M - N))
        s1 += R.sum(0)
        s2 += (R**2).sum(0)
        done += nb
    mean = s1 / draws
    se = np.sqrt((s2 / draws - mean**2) / draws)
    return mean, se


# ----------------------------------------------------------------------------- test cases
def geom(n, kappa):
    return kappa ** (-np.arange(n) / max(n - 1, 1))


def rand_orth(n, rng):
    Q, R = np.linalg.qr(rng.standard_normal((n, n)))
    return Q * np.sign(np.diag(R))


def make_case(r, d, kappa_c, kappa_t, rng, nu=0.071):
    c = geom(r, kappa_c)
    psi = geom(d, kappa_t)
    Uc, Ut = rand_orth(r, rng), rand_orth(d, rng)
    C = (Uc * c) @ Uc.T
    T = nu * (Ut * psi) @ Ut.T
    return C, T, Uc, Ut, c, psi


def d_eff(T):
    e = np.linalg.eigvalsh(T)
    return e.sum() ** 2 / np.sum(e**2)


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--big", action="store_true", help="run only the r=256 first-order cases")
    ap.add_argument("--part", choices=["first", "full", "both"], default="both")
    ap.add_argument("--cases", type=str, default="", help="comma list of case indices (first-order part)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    results = {"first_order": [], "full": [], "quadrature": []}

    cases = [(32, 48, 10, 10), (32, 96, 10, 10), (32, 320, 10, 10), (32, 48, 10, 100), (32, 96, 1, 1), (32, 96, 10, 1), (32, 96, 1, 10)]
    if args.big:  # r = 256 production-size cases only
        cases = [(256, 512, 10, 10), (256, 2048, 10, 10)]
    if args.cases:
        cases = [cases[int(i)] for i in args.cases.split(",")]
    if args.part == "full":
        cases = []
    tag = f"seed{args.seed}{'_big' if args.big else ''}_{args.part}{('_c' + args.cases.replace(',', '-')) if args.cases else ''}"
    jl = open(os.path.join(OUT, f"selfcheck_{tag}.jsonl"), "w")
    for (r, d, kc, kt) in cases:
        C, T, Uc, Ut, c, psi = make_case(r, d, kc, kt, rng)
        # quadrature convergence of the DE weights
        W1, _ = first_order_weights(c, 0.071 * psi, 128)
        W2, _ = first_order_weights(c, 0.071 * psi, 512)
        results["quadrature"].append({"r": r, "d": d, "rel_W_128_vs_512": rel(W1, W2)})
        Ms = {
            "gauss": rng.standard_normal((r, d)),
            "topC_topPsi": np.outer(Uc[:, 0], Ut[:, 0]),
            "botC_botPsi": np.outer(Uc[:, -1], Ut[:, -1]),
            "botC_topPsi": np.outer(Uc[:, -1], Ut[:, 0]),
            "topC_botPsi": np.outer(Uc[:, 0], Ut[:, -1]),
        }
        draws = args.draws if r <= 64 else max(500, args.draws // 8)
        t0 = time.time()
        mc = mc_response(list(Ms.values()), C, T, draws, rng)
        tmc = time.time() - t0
        for (name, M), (mean, se) in zip(Ms.items(), mc):
            de = de_first_order(M, C, T)
            lin = linear_prediction(M, C, T)
            row = {
                "r": r, "d": d, "kappa_C": kc, "kappa_Psi": kt, "d_eff": d_eff(T), "r_over_deff": r / d_eff(T),
                "M": name, "draws": draws,
                "err_DE": rel(de, mean), "err_lin": rel(lin, mean),
                "mc_noise": np.linalg.norm(se) / np.linalg.norm(mean),
                # scalar gain along the rank-1 direction: <M, E F>/<M,M>
                "gain_MC": float(np.sum(M * mean) / np.sum(M * M)),
                "gain_DE": float(np.sum(M * de) / np.sum(M * M)),
                "gain_lin": float(np.sum(M * lin) / np.sum(M * M)),
                "mc_seconds": tmc,
            }
            results["first_order"].append(row)
            jl.write(json.dumps({"part": "first", **row}) + "\n"); jl.flush()
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    # task 4: finite M, signal share ||E F||_F^2 / r
    for (r, d, kc, kt) in ([] if (args.big or args.part == "first") else [(32, 96, 10, 10), (32, 320, 10, 10), (32, 48, 10, 10)]):
        C, T, Uc, Ut, c, psi = make_case(r, d, kc, kt, rng)
        tau = np.trace(T)
        G = rng.standard_normal((r, d))
        G *= np.sqrt(tau * c.mean() / np.sum(G**2) * r)  # ||G||_F^2 = r tau cbar  -> rho ~ 1
        for kappa in [0.3, 1.0, 3.0]:
            M = kappa * G
            mean, se = mc_full(M, C, T, args.draws, rng)
            de = de_full(M, C, T)
            lin = linear_prediction(M, C, T, full=True)
            row = {
                "r": r, "d": d, "r_over_deff": r / d_eff(T), "kappa": kappa,
                "err_DE": rel(de, mean), "err_lin": rel(lin, mean), "mc_noise": np.linalg.norm(se) / np.linalg.norm(mean),
                "share_MC": float(np.sum(mean**2) / r), "share_DE": float(np.sum(de**2) / r),
                "share_lin": float(np.sum(lin**2) / r),
            }
            results["full"].append(row)
            jl.write(json.dumps({"part": "full", **row}) + "\n"); jl.flush()
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    jl.close()


if __name__ == "__main__":
    main()
