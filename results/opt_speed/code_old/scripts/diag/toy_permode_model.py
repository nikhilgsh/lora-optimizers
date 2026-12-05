"""Per-mode linear model of the conditioned-polar toy (scripts/diag/linearized_polar_nqm.py), without momentum.

Each eigenmode i of G_r (x) G_d (curvature lam_i) is treated independently. A conditioner of power p gives the mode a
relative per-step gain k_i = lam_i^(-2p), normalised to unit RMS over the modes (the Frobenius normalisation of the
step); the tuned learning rate absorbs the global scale. With a linear decay eta_t = eta0 (1 - t/T),

    z_{t+1} = (1 - eta_t k_i lam_i) z_t - eta_t k_i xi_t,   Var(xi_t) = c0 / B,

and the final loss is sum_i 1/2 lam_i (zbar_i^2 + Var z_i), propagated exactly (discrete recursion, no continuous
approximation). A schedule p(t) recomputes k_i(t) each step. The learning rate is tuned per (arm, B, T) on a log grid.

Spectrum and constants match make_problem: lam_r = logspace(0, -1, 8), lam_d = 1/j (j = 1..32), 4 blocks, isotropic
init E z_0^2 = 1, c0 = 1.

    python scripts/diag/toy_permode_model.py
"""
import numpy as np

LAM = np.outer(np.logspace(0, -1, 8), 1.0 / np.arange(1, 33)).ravel()
NBLOCK, Z02, C0 = 4, 1.0, 1.0
ETAS = np.logspace(-3, 1.5, 46)


def final_loss(p_sched, eta0, B, T):
    zb2 = np.full(LAM.shape, Z02)
    v = np.zeros_like(LAM)
    with np.errstate(over="ignore", invalid="ignore"):
        for s in range(T):
            eta = eta0 * (1 - s / T)
            k = LAM ** (-2 * p_sched(s / T))
            k = k / np.sqrt((k ** 2).mean())
            a = eta * k * LAM
            zb2 = (1 - a) ** 2 * zb2
            v = (1 - a) ** 2 * v + eta ** 2 * k ** 2 * C0 / B
        out = NBLOCK * 0.5 * (LAM * (zb2 + v)).sum()
    return out if np.isfinite(out) else np.inf


def tuned(p_sched, B, T):
    L = np.array([final_loss(p_sched, e, B, T) for e in ETAS])
    i = int(L.argmin())
    return L[i], ETAS[i], i in (0, len(ETAS) - 1)


ARMS = {
    "p0": lambda x: 0.0,
    "p1/4": lambda x: 0.25,
    "p1/2": lambda x: 0.5,
    "dec 1/2->0 from 0": lambda x: 0.5 * (1 - x),
    "inc 0->1/2 from 0": lambda x: 0.5 * x,
    "inc 0->1/2 from 0.5T": lambda x: 0.0 if x < 0.5 else (x - 0.5),
}
CELLS = [(8, 1024), (32, 1024), (128, 256), (128, 1024), (512, 256), (128, 4096), (8, 16384)]


def main():
    print("R = tuned loss(arm) / tuned loss(p0), per-mode model without momentum; * = lr at grid edge")
    print("B T N | " + " | ".join(ARMS))
    for B, T in CELLS:
        L0 = tuned(ARMS["p0"], B, T)[0]
        row = []
        for f in ARMS.values():
            L, _, edge = tuned(f, B, T)
            row.append(f"{L / L0:.3f}{'*' if edge else ''}")
        print(B, T, B * T, "|", " | ".join(row), flush=True)


if __name__ == "__main__":
    main()
