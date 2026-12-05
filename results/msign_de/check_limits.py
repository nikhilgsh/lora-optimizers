"""Limit checks of the first-order DE weights W_ij (no Monte Carlo).

(1) W_ij -> (tau c_i)^{-1/2} as d_eff / r -> infinity (Proposition 2).
(2) The first correction in r / d_eff (Corollary in docs/notes/msign_det_equiv.md):
      W_ij ~= (tau c_i)^{-1/2} [1 + (tr T^2 / tau^2) sum_k (2 sqrt c_i + sqrt c_k) sqrt c_k / (2 (sqrt c_i + sqrt c_k)^2)
                                    - (t_j / tau) sum_k sqrt c_k / (sqrt c_i + sqrt c_k)]
(3) Isotropic C = c I, T = t I: closed-form a, b and W = (tau c)^{-1/2} (1 - r/(8d) + ...).

Run: python results/msign_de/check_limits.py
"""
import numpy as np

from de import first_order_weights, geom


def perturb(c, t):
    tau = t.sum()
    sc = np.sqrt(c)
    row = (t @ t / tau**2) * np.sum((2 * sc[:, None] + sc[None, :]) * sc[None, :] / (2 * (sc[:, None] + sc[None, :]) ** 2), 1)
    col = np.sum(sc[None, :] / (sc[:, None] + sc[None, :]), 1)  # per i
    W0 = 1 / np.sqrt(tau * c)
    return W0[:, None] * (1 + row[:, None] - np.outer(col, t / tau)), W0


def main():
    r = 32
    c = geom(r, 10)
    print("geometric spectra, condition 10 on both sides")
    print(f"{'d':>6} {'r/d_eff':>8} {'|W-W0|/|W0|':>12} {'|W-Wpert|/|W0|':>15}")
    for d in [48, 96, 320, 1000, 3200, 10000]:
        t = 0.071 * geom(d, 10)
        W, _ = first_order_weights(c, t, 256)
        Wp, W0 = perturb(c, t)
        W0m = np.broadcast_to(W0[:, None], W.shape)
        deff = t.sum() ** 2 / (t @ t)
        print(f"{d:6d} {r/deff:8.3f} {np.linalg.norm(W-W0m)/np.linalg.norm(W0m):12.4f} "
              f"{np.linalg.norm(W-Wp)/np.linalg.norm(W0m):15.5f}")
    print("isotropic C = I, T = I: W * sqrt(d) vs 1 - r/(8d)")
    for d in [48, 96, 320, 3200]:
        W, _ = first_order_weights(np.ones(r), np.ones(d), 256)
        print(f"{d:6d} r/d={r/d:.3f}  W*sqrt(d)={W[0,0]*np.sqrt(d):.5f}  1-r/(8d)={1-r/(8*d):.5f}")


if __name__ == "__main__":
    main()
