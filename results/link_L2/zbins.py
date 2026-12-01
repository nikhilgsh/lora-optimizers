"""Init vs Pers by relaxation bin. Per direction j at each state: run gain per step gam_j = s_p |y_j| / norm (as model.py),
kappa_j = m tau_j N_tok / r (Fisher own side, m = 1; m = 56 marginal), relaxation per unit eta-sum lam_j = 2 kappa_j gam_j / eta_state,
whole-run relaxation z_tot = lam T/2, interval relaxation z(t1->t2) = lam * sum_{t1}^{t2} eta. Directions are binned by z_tot
computed at their own state (eigenbases differ across states; bins are matched, directions are not).
Per bin: pooled SNR = sum s2 / sum n at each state, bootstrap CI over sides; ratio SNR(t2)/SNR(t1) for consecutive states.
Predictions with floor ~ eta: Pers  R = (a eta2 + b)/(a eta1 + b);  Init  R = (a eta2 + b e^-z(0,t2))/(a eta1 + b e^-z(0,t1)),
  (a, b) least-squares (relative) over the 4 states for each model, z per direction averaged with n weights: E_B(t) = sum n e^-z / sum n.
Init mean-gradient POWER decays as e^-z (z = 2 y kappa sum eps, NM Lemma 2), i.e. amplitude e^-z/2.
usage: python zbins.py <arm> <m>"""
import math
import sys

import numpy as np

C = np.load("/mnt/home/nghosh/lora/results/link_L2/cache.npz")
NU, N_TOK, T = 0.0706, 4 * 4 * 2048, 9000
arm, M = sys.argv[1], float(sys.argv[2])
STEPS = [2000, 4500, 7500, 8500]
EDGES = [0, 0.03, 0.1, 0.3, 1, 3, 10, 30, 1e9]
rng = np.random.default_rng(0)


def etasum(t1, t2):
    return (t2 - t1) - (t2 * t2 - t1 * t1) / (2 * T)


nb_ = len(EDGES) - 1
# per side arrays: s2 sum, n sum, n*e^-z(0,t) sum, count, n*z_tot
data = {}
for t in STEPS:
    st = f"s{t}_{arm}"
    keys = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith(st + "|")})
    A = np.zeros((len(keys), nb_, 5))
    for i, k in enumerate(keys):
        tau, n, s2, y = C[k + "|tau"], C[k + "|n"], C[k + "|s2"], C[k + "|y"]
        nb, s2b, d, tr, s_p, r, N, eta, cb = C[k + "|sc"]
        norm = math.sqrt(float((y[:-1] ** 2 * (NU * np.maximum(n, 0) + np.maximum(s2, 0))).sum())
                         + y[-1] ** 2 * (NU * max(nb, 0) + max(s2b, 0)) * (d - len(n)))
        gam = s_p * np.abs(y[:-1]) / norm
        lam = 2 * M * tau * N_TOK / r * gam / eta
        ztot = lam * T / 2
        z0t = lam * etasum(0, t)
        b = np.digitize(ztot, EDGES) - 1
        ok = n > 0
        for j in range(nb_):
            m_ = ok & (b == j)
            A[i, j] = [s2[m_].sum(), n[m_].sum(), (n[m_] * np.exp(-np.minimum(z0t[m_], 700))).sum(), m_.sum(),
                       (n[m_] * ztot[m_]).sum()]
    data[t] = A


def snr(A, idx):
    return A[idx, :, 0].sum(0) / np.maximum(A[idx, :, 1].sum(0), 1e-300)


ns = data[STEPS[0]].shape[0]
eta = np.array([1 - t / T for t in STEPS])
print(f"arm {arm}, kappa multiplier m={M:.0f}; bins of z_tot (whole-run relaxation under the run's own gains): {EDGES}")
for j in range(nb_):
    snrs = np.array([snr(data[t], np.arange(ns))[j] for t in STEPS])
    E = np.array([data[t][:, j, 2].sum() / max(data[t][:, j, 1].sum(), 1e-300) for t in STEPS])
    cnt = np.mean([data[t][:, j, 3].sum() / ns for t in STEPS])
    zmean = data[STEPS[1]][:, j, 4].sum() / max(data[STEPS[1]][:, j, 1].sum(), 1e-300)
    if cnt < 1:
        continue
    boots = []
    for _ in range(300):
        idx = rng.integers(0, ns, ns)
        boots.append([snr(data[t], idx)[j] for t in STEPS])
    boots = np.array(boots)
    w = 1 / snrs
    fits = {}
    for name, h in (("Pers", np.ones(4)), ("Init", E)):
        X = np.stack([eta, h], 1)
        coef, *_ = np.linalg.lstsq(X * w[:, None], snrs * w, rcond=None)
        pred = X @ coef
        fits[name] = (coef, pred, float(np.sqrt((((pred - snrs) / snrs) ** 2).mean())))
    print(f"\n bin z_tot in [{EDGES[j]}, {EDGES[j + 1]}): {cnt:.0f} dirs/side, n-weighted z_tot {zmean:.2f}; "
          f"Init survival e^-z(0,t) at 2000/4500/7500/8500: " + " ".join(f"{e:.3g}" for e in E))
    print("   SNR      " + "  ".join(f"{s:.2e} [{np.quantile(boots[:, i], .025):.1e},{np.quantile(boots[:, i], .975):.1e}]"
                                 for i, s in enumerate(snrs)))
    for k in range(3):
        rb = boots[:, k + 1] / boots[:, k]
        print(f"   ratio {STEPS[k]}->{STEPS[k + 1]}: meas {snrs[k + 1] / snrs[k]:.3f} [{np.quantile(rb, .025):.3f},"
              f"{np.quantile(rb, .975):.3f}]  | floor-only eta ratio {eta[k + 1] / eta[k]:.3f} | Pers fit "
              f"{fits['Pers'][1][k + 1] / fits['Pers'][1][k]:.3f} | Init fit {fits['Init'][1][k + 1] / fits['Init'][1][k]:.3f}"
              f" | pure-signal Init e^-dz {E[k + 1] / max(E[k], 1e-300):.3g}")
    for name in ("Pers", "Init"):
        c, p, rms = fits[name]
        print(f"   fit {name}: a(eta) {c[0]:+.2e}, b {c[1]:+.2e}, rms rel residual {rms:.3f}")
print("ZBINS_OK")
