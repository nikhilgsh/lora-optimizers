"""Check the θ(t) sandwich of the note on the saved per-step optimum of tv.py, per config.

    ε_*(t) := (ν Σ_j n_j ŝ_j(t)²)^{1/2},  ŝ_j := h_j² D_j u_j / n_j,  D_j(t) := 2 λ_j(t+1) / h_j
    ε_*/ε - max_j h_j D_j  <=  θ(t)  <=  ε_*/ε - min_j h_j D_j
Also: the myopic constant ε_my := (ν Σ_j n_j SNR_j²)^{1/2}, and the share of directions with h_j D_j > θ(t).
"""
import sys

import numpy as np

import tv


def main():
    tags = {"u30": dict(c=30.0), "s30": dict(c=30.0, scatter=1.0), "u300": dict(c=300.0), "u3": dict(c=3.0)}
    for tag, kw in tags.items():
        z = np.load(f"tv_{tag}.npz")
        cfg = tv.config(tag, **kw)
        Y, th = z["Ypmp"], z["th_pmp"]
        h, n, eps = cfg["h"], cfg["n"], cfg["eps"]
        U = tv.forward(Y, cfg)[:-1]
        Lam = tv.backward(Y, cfg)
        D = 2 * Lam / h
        hD = h * D
        shat = h ** 2 * D * U / n
        estar = np.sqrt(tv.NU * (n * shat ** 2).sum(1))
        e_my = np.sqrt(tv.NU * (n * (cfg["s2"] / n) ** 2).sum())
        lo = estar / eps - hD.max(1)
        hi = estar / eps - hD.min(1)
        inside = np.mean((th >= lo * (1 - 1e-3) - 1e-12) & (th <= hi * (1 + 1e-3) + 1e-12))
        Q = Lam * tv.forward(Y, cfg)[1:]                                   # λ_{t+1} u_{t+1}, nondecreasing exactly
        eQ = np.sqrt(tv.NU * (4 * h ** 2 * Q ** 2 / n).sum(1))
        print(f"== {tag}: ε_my {e_my:.3e}; sandwich holds at {inside:.1%} of steps; ε_* from Q = λ_(t+1) u_(t+1) "
              f"nondecreasing: {np.all(np.diff(eQ) >= 0)}")
        print(f"   {'t':>5s} {'ε':>8s} {'θ':>10s} {'lower':>10s} {'upper':>10s} {'ε_*':>9s} {'ε_*/ε_my':>8s} "
              f"{'θ·ε':>9s} {'share hD>θ':>10s} {'med D':>7s} {'ε/ε_g':>7s}")
        for t in (0, 200, 500, 1000, 1500, 1800, 1900, 1950, 1990, 1999):
            eg = np.sqrt(tv.NU * (h ** 2 * U[t] ** 2 / n).sum())                # θ > 0 iff ε < ε_g
            print(f"   {t:5d} {eps[t]:8.4f} {th[t]:10.3e} {lo[t]:10.3e} {hi[t]:10.3e} {estar[t]:9.3e} "
                  f"{estar[t] / e_my:8.3f} {th[t] * eps[t]:9.3e} {np.mean(hD[t] > th[t]):10.2f} "
                  f"{np.median(D[t]):7.3f} {eps[t] / eg:7.3f}")
        # monotonicity of θ
        dth = np.diff(th)
        print(f"   θ nondecreasing at {np.mean(dth >= 0):.1%} of steps; min θ {th.min():.3e} at t={th.argmin()}")
    print("ANALYZE_OK")


if __name__ == "__main__":
    sys.exit(main())
