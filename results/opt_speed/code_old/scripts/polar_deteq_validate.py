"""Monte Carlo validation of lora_playground.polar_deteq (CPU, float64).

--geom fro (default): Frobenius cosine; table rho, d, case, J_MC +- stderr, J_MC ratio-of-means, J_deteq, J_w.
--geom T: T-weighted cosine tr(X T Y^T); cases are A spectra (A = T^{1/2} Qh^{-1} T^{1/2}) realised with a
          non-commuting T; table rho, d, case, J_MC +- stderr, J_deteq (polar_deteq_T), J_T,w = 1 - mean(a)/rms(a).
--gain:   no Monte Carlo; the filler family Qh(z) = D^{1/2}(z I + U (K - z) U^T) D^{1/2} (U, K top-k eigenpairs of
          D^{-1/2} T D^{-1/2}, every other direction at level z) in both geometries: J at k = 0 (diagonal), k at
          z = 1, k at the z minimising each column's own J, and the gains between them.
Usage: python scripts/polar_deteq_validate.py [--geom fro|T] [--draws N] [--gain]
"""

from __future__ import annotations

import argparse

import numpy as np

from lora_playground.polar_deteq import _sym_fn, j_w, polar_deteq, polar_deteq_T, polar_mc, spectrum_A


def power_law(d: int, alpha: float) -> np.ndarray:
    return np.arange(1, d + 1, dtype=np.float64) ** -alpha


def filler_metric(T: np.ndarray, k: int, z: float = 1.0) -> np.ndarray:
    """Qh = D^{1/2} (z I + U (K - z) U^T) D^{1/2}, D = diag(T), U/K top-k eigenpairs of D^{-1/2} T D^{-1/2}.
    z = 1 is the diagonal + rank-k metric of polon's form."""
    Ds = np.sqrt(np.diag(T))
    C = T / np.outer(Ds, Ds)
    lam, V = np.linalg.eigh(C)
    inner = z * np.eye(T.shape[0])
    if k > 0:
        U, K = V[:, -k:], lam[-k:]
        inner = inner + (U * (K - z)) @ U.T
    return inner * np.outer(Ds, Ds)


def diag_plus_lowrank(T: np.ndarray, k: int) -> np.ndarray:
    return filler_metric(T, k, 1.0)


def realistic_T(d: int, rng: np.random.Generator, alpha: float = 0.8) -> np.ndarray:
    """T = D0^{1/2} O diag(i^-alpha) O^T D0^{1/2}, O Haar, D0 log-normal (sigma 1)."""
    O, _ = np.linalg.qr(rng.standard_normal((d, d)))
    C = (O * power_law(d, alpha)) @ O.T
    d0 = np.exp(1.0 * rng.standard_normal(d))
    T = C * np.sqrt(np.outer(d0, d0))
    return 0.5 * (T + T.T)


def make_cases(d: int, seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    lam = power_law(d, 1.0)
    cases = {
        # commuting: Qh diagonal in T's eigenbasis
        "comm-lognormal": (np.diag(lam), np.diag(lam * np.exp(0.7 * rng.standard_normal(d)))),
        "comm-sqrt": (np.diag(lam), np.diag(np.sqrt(lam))),
    }
    T = realistic_T(d, rng)
    for k in (0, 8):
        cases[f"diag+rank{k}"] = (T, diag_plus_lowrank(T, k))
    return cases


def a_spectra(d: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    two = lambda k, z: np.r_[np.ones(k), np.full(d - k, z)]
    return {
        "lognormal(0.7)": np.exp(0.7 * rng.standard_normal(d)),
        "power(i^-1)": power_law(d, 1.0),
        "two-level k=8,z=0.3": two(8, 0.3),
        "two-level k=d/8,z=3": two(d // 8, 3.0),
    }


def make_cases_T(d: int, seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(T, Qh) with a prescribed A spectrum: Qh = T^{1/2} (O diag(a) O^T)^{-1} T^{1/2}, T and O random
    (so the T-weighted cancellation is exercised, not assumed), plus polon-form diag+rank{0,8} metrics."""
    rng = np.random.default_rng(seed)
    T = realistic_T(d, rng)
    Th = _sym_fn(T, np.sqrt)
    cases = {}
    for name, a in a_spectra(d, rng).items():
        O, _ = np.linalg.qr(rng.standard_normal((d, d)))
        Qh = Th @ ((O / a) @ O.T) @ Th
        cases[name] = (T, 0.5 * (Qh + Qh.T))
    for k in (0, 8):
        cases[f"diag+rank{k}"] = (T, diag_plus_lowrank(T, k))
    return cases


def run_fro(args) -> None:
    print("| rho | d | r | case | J_MC ± se | J_MC (ratio of means) | J_deteq | J_w |")
    print("|---|---|---|---|---|---|---|---|")
    for d in args.ds:
        cases = make_cases(d, seed=d)
        n = args.draws or {128: 200, 256: 80, 512: 30}.get(d, 30)
        for rho in args.rhos:
            r = max(1, int(round(rho * d)))
            for name, (T, Qh) in cases.items():
                p = polar_deteq(T, Qh, r)
                mc = polar_mc(T, Qh, r, n, seed=1000 * d + r)
                jw = j_w(T, Qh)
                assert abs(jw - p.J_w) < 1e-10
                print(
                    f"| {rho} | {d} | {r} | {name} | {mc['J']:.4f} ± {mc['J_se']:.4f} | "
                    f"{mc['J_ratio']:.4f} | {p.J:.4f} | {jw:.4f} |",
                    flush=True,
                )


def run_T(args) -> None:
    print("| rho | d | r | case | J_T,MC ± se | J_T,deteq | J_T,w |")
    print("|---|---|---|---|---|---|---|")
    worst = {}
    for d in args.ds:
        cases = make_cases_T(d, seed=d)
        n = args.draws or {128: 200, 256: 80, 512: 30}.get(d, 30)
        for rho in args.rhos:
            r = max(1, int(round(rho * d)))
            for name, (T, Qh) in cases.items():
                p = polar_deteq_T(spectrum_A(T, Qh), r)
                mc = polar_mc(T, Qh, r, n, seed=1000 * d + r)
                worst[d] = max(worst.get(d, 0.0), abs(p.J - mc["J_T"]))
                print(
                    f"| {rho} | {d} | {r} | {name} | {mc['J_T']:.4f} ± {mc['J_T_se']:.4f} | "
                    f"{p.J:.4f} | {p.J_w:.4f} |",
                    flush=True,
                )
    for d, e in worst.items():
        print(f"d = {d}: max |J_T,deteq - J_T,MC| = {e:.4f}")


def _gain_cell(cell) -> float:
    """J for one (alpha, d, geom, rho, k, z) cell; rho = 0 means the small-rho surrogate."""
    alpha, d, geom, rho, k, z = cell
    T = realistic_T(d, np.random.default_rng(d), alpha)
    Qh = filler_metric(T, k, z)
    r = max(1, int(round(rho * d)))
    p = polar_deteq_T(spectrum_A(T, Qh), r) if geom == "T" else polar_deteq(T, Qh, r)
    return p.J_w if rho == 0.0 else p.J


def run_gain(args) -> None:
    from concurrent.futures import ProcessPoolExecutor

    d, k = args.gain_d, args.gain_k
    zgrid = np.exp(np.linspace(np.log(0.005), np.log(4.0), 41))
    rows = [(a, g, rho) for a in args.gain_alphas for g in ("T", "fro") for rho in [0.0] + list(args.gain_rhos)]
    cells = [(a, d, g, rho, 0, 1.0) for a, g, rho in rows] + [
        (a, d, g, rho, k, z) for a, g, rho in rows for z in np.r_[1.0, zgrid]
    ]
    with ProcessPoolExecutor(args.workers) as ex:
        Js = dict(zip(cells, ex.map(_gain_cell, cells)))
    for alpha in args.gain_alphas:
        print(f"\n### T spectrum i^-{alpha}, d = {d}, k = {k}")
        print("| geom | rho | J(diag) | J(k, z=1) | J(k, z*) | z* | gain diag→(k,1) | gain (k,1)→(k,z*) | gain diag→(k,z*) |")
        print("|---|---|---|---|---|---|---|---|---|")
        for a, geom, rho in rows:
            if a != alpha:
                continue
            j0, j1 = Js[(a, d, geom, rho, 0, 1.0)], Js[(a, d, geom, rho, k, 1.0)]
            jz = np.array([Js[(a, d, geom, rho, k, z)] for z in zgrid])
            i = int(jz.argmin())
            # an edge optimum is unbracketed: report it as a bound (z* <= or >= the edge)
            zs = f"{zgrid[i]:.3f}" if 0 < i < zgrid.size - 1 else ("≤ " if i == 0 else "≥ ") + f"{zgrid[i]:.3f}"
            lab = "surrogate" if rho == 0.0 else f"{rho}"
            print(
                f"| {geom} | {lab} | {j0:.4f} | {j1:.4f} | {jz[i]:.4f} | {zs} | "
                f"{j0 - j1:.4f} | {j1 - jz[i]:.4f} | {j0 - jz[i]:.4f} |",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", choices=("fro", "T"), default="fro")
    ap.add_argument("--draws", type=int, default=0, help="MC draws per cell (0: auto by d)")
    ap.add_argument("--ds", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.03, 0.125, 0.25, 0.5, 1.0])
    ap.add_argument("--gain", action="store_true", help="filler-family gain table instead of MC validation")
    ap.add_argument("--gain_d", type=int, default=512)
    ap.add_argument("--gain_k", type=int, default=8)
    ap.add_argument("--gain_rhos", type=float, nargs="+", default=[0.125, 0.5])
    ap.add_argument("--gain_alphas", type=float, nargs="+", default=[0.8, 1.5])
    ap.add_argument("--workers", type=int, default=12, help="processes for --gain (set OMP_NUM_THREADS=1)")
    args = ap.parse_args()
    if args.gain:
        run_gain(args)
    elif args.geom == "T":
        run_T(args)
    else:
        run_fro(args)


if __name__ == "__main__":
    main()
