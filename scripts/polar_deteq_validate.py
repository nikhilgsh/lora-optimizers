"""Monte Carlo validation of lora_playground.polar_deteq (CPU, float64).

Prints a markdown table: rho, d, case, J_MC +- stderr, J_MC ratio-of-means,
J_deteq, J_w.  Usage: python scripts/polar_deteq_validate.py [--draws N]
"""

from __future__ import annotations

import argparse

import numpy as np

from lora_playground.polar_deteq import j_w, polar_deteq, polar_mc


def power_law(d: int, alpha: float) -> np.ndarray:
    return np.arange(1, d + 1, dtype=np.float64) ** -alpha


def diag_plus_lowrank(T: np.ndarray, k: int) -> np.ndarray:
    """Qh = D^{1/2} (I + U (K - I) U^T) D^{1/2}, U/K top-k eigenpairs of D^{-1/2} T D^{-1/2}."""
    D = np.diag(T)
    Ds = np.sqrt(D)
    C = T / np.outer(Ds, Ds)
    lam, V = np.linalg.eigh(C)
    U, K = V[:, -k:], lam[-k:]
    inner = np.eye(T.shape[0]) + (U * (K - 1.0)) @ U.T if k > 0 else np.eye(T.shape[0])
    return inner * np.outer(Ds, Ds)


def make_cases(d: int, seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    lam = power_law(d, 1.0)
    cases = {
        # commuting: Qh diagonal in T's eigenbasis
        "comm-lognormal": (np.diag(lam), np.diag(lam * np.exp(0.7 * rng.standard_normal(d)))),
        "comm-sqrt": (np.diag(lam), np.diag(np.sqrt(lam))),
    }
    # non-commuting: T = D0^{1/2} O diag(power law) O^T D0^{1/2}
    O, _ = np.linalg.qr(rng.standard_normal((d, d)))
    C = (O * power_law(d, 0.8)) @ O.T
    d0 = np.exp(1.0 * rng.standard_normal(d))
    T = C * np.sqrt(np.outer(d0, d0))
    T = 0.5 * (T + T.T)
    for k in (0, 8):
        cases[f"diag+rank{k}"] = (T, diag_plus_lowrank(T, k))
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=0, help="MC draws per cell (0: auto by d)")
    ap.add_argument("--ds", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.03, 0.125, 0.25, 0.5, 1.0])
    args = ap.parse_args()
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


if __name__ == "__main__":
    main()
