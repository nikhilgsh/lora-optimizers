"""NQM floor + lag test: can the noise floor's restoring gradient of a time-varying NQM (no signal), lagging the
decaying lr, reproduce the measured band SNR (s2/n) by relaxation bin (results/link_L2/zbins.py), incl. the flat
high-z ratios?

Per direction j of one side at state t_s (cache.npz, cand arm), exact EMA-Nesterov recursion (gap_model/floor_model.py
form) from step 0 to t_s, no signal:
    g = kappa(t) x + xi,  Var xi = n(t);  m' = beta m + (1-beta) g;  x' = x - gam(t) (beta^2 m + (1-beta^2) g)
    H(t) = s(t) H0:  kappa(t) = kappa_s rho(t),  n(t) = n_s rho(t)  (C ∝ H),  rho = s(t)/s(t_s)
    gam(t) = gam_s (eta(t)/eta_s) rho(t)^-1/2      (merged-Frobenius step norm ∝ eta, metric ∝ 1/T)
    q(t) = kappa gam = q_s (eta/eta_s) rho^1/2, clipped at 0.95 z_c (floor_model's RHO).
Predicted SNR_j = kappa_s^2 Var x(t_s) / n_s; band value = sum n_j SNR_j / sum n_j (as measured sum s2 / sum n).
gam_s as zbins.py (run's own gain, merged-Frobenius norm); kappa_s = m tau N_tok/r (N_tok 32768, zbins convention).
Curvature multipliers m: 1 (own-side Fisher; the single measured c gives m ≈ 0.56 in these units: 1/c = 0.78 x 23456
tokens), 56 (gate), a scan, and 'ck': m_j = c_rand/c_k by the theta band of gap_model Table A3 (theta = per-step
relaxation at peak lr = m q_s(1)/eta_s, fixed point from m = 1; state 2000 uses the 2000 row, later states the 4500 row).
s(t): cumulative median signed dln trT of results/early_stats/summary.log (cand), constant before 250; or s = const.
usage: python nqm_floor.py <step> <side_stride>  -> nqm_floor_s<step>.npz"""
import math
import sys
import time

import numpy as np

C = np.load("/mnt/home/nghosh/lora/results/link_L2/cache.npz")
NU, N_TOK, T, BETA, ZC = 0.0706, 4 * 4 * 2048, 9000, 0.9, 13.575
EDGES = [0, 0.03, 0.1, 0.3, 1, 3, 10, 30, 1e9]
S_T = np.array([0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 4500, 6000, 7500, 8500, 9000])
S_LN = np.array([0, 0, .196, .280, .342, .390, .432, .451, .477, .580, .593, .604, .586, .586])
CK = {2000: [(6, 0.13), (2, 0.82), (0.6, 2.7), (0, 2.7)], 4500: [(6, 0.065), (2, 0.32), (0.6, 1.5), (0, 7.9)]}
MS = [0.03, 0.1, 0.3, 0.56, 1.0, 3.0, 10.0, 56.0, 300.0]


def side_data(st, stride):
    keys = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith(st + "|")})[::stride]
    tau, n, s2, q1, sid = [], [], [], [], []
    for i, k in enumerate(keys):
        t_, n_, s2_, y = C[k + "|tau"], C[k + "|n"], C[k + "|s2"], C[k + "|y"]
        nb, s2b, d, tr, s_p, r, N, eta, cb = C[k + "|sc"]
        norm = math.sqrt(float((y[:-1] ** 2 * (NU * np.maximum(n_, 0) + np.maximum(s2_, 0))).sum())
                         + y[-1] ** 2 * (NU * max(nb, 0) + max(s2b, 0)) * (d - len(n_)))
        gam = s_p * np.abs(y[:-1]) / norm
        ok = n_ > 0
        tau.append(t_[ok]); n.append(n_[ok]); s2.append(s2_[ok]); q1.append((t_ * N_TOK / r * gam)[ok])
        sid.append(np.full(ok.sum(), i))
    return [np.concatenate(a) for a in (tau, n, s2, q1, sid)], float(eta), len(keys)


def m_ck(q1, eta_s, step):
    rows = CK[2000 if step <= 2000 else 4500]
    m = np.ones_like(q1)
    for _ in range(20):
        th = m * q1 / eta_s
        r = np.select([th >= rows[0][0], th >= rows[1][0], th >= rows[2][0]], [rows[0][1], rows[1][1], rows[2][1]],
                      rows[3][1])
        m = 1 / r
    return m


def recursion(qs, ts, eta_s, drift):
    """qs: (L,) per-step relaxation at the state; returns Var(u) at ts with u = kappa_s x, n_s = 1."""
    lnS = np.interp(np.arange(ts + 1), S_T, S_LN) if drift else np.zeros(ts + 1)
    rho = np.exp(lnS - lnS[ts])
    b2 = BETA * BETA
    Suu = np.zeros_like(qs); Sum = np.zeros_like(qs); Smm = np.zeros_like(qs)
    clip = 0.0
    for t in range(ts):
        e = (1 - t / T) / eta_s
        q = qs * e * math.sqrt(rho[t])
        qc = np.minimum(q, 0.95 * ZC)
        if t == 0:
            clip = float(np.mean(q > 0.95 * ZC))
        kg = qc / rho[t]                       # kappa_s gam(t)
        # u' = a11 u + a12 m + b1 xi ; m' = a21 u + a22 m + b2_ xi ; g = rho u + xi (u = kappa_s x)
        a11 = 1 - kg * (1 - b2) * rho[t]; a12 = -kg * b2; b1 = -kg * (1 - b2)
        a21 = (1 - BETA) * rho[t]; a22 = BETA; bb = 1 - BETA
        v = rho[t]
        Suu, Sum, Smm = (a11 * a11 * Suu + 2 * a11 * a12 * Sum + a12 * a12 * Smm + v * b1 * b1,
                         a11 * a21 * Suu + (a11 * a22 + a12 * a21) * Sum + a12 * a22 * Smm + v * b1 * bb,
                         a21 * a21 * Suu + 2 * a21 * a22 * Sum + a22 * a22 * Smm + v * bb * bb)
    return Suu, clip


if __name__ == "__main__":
    step, stride = int(sys.argv[1]), int(sys.argv[2])
    (tau, n, s2, q1, sid), eta_s, nside = side_data(f"s{step}_cand", stride)
    out = dict(tau=tau, n=n, s2=s2, q1=q1, sid=sid, eta=eta_s, nside=nside)
    mck = m_ck(q1, eta_s, step)
    out["m_ck"] = mck
    variants = [(f"m{m:g}", np.full_like(q1, m)) for m in MS] + [("ck", mck)]
    t0 = time.perf_counter()
    for drift in (True, False):
        Q = np.concatenate([m * q1 for _, m in variants])
        V, clip = recursion(Q, step, eta_s, drift)
        L = len(q1)
        for i, (name, _) in enumerate(variants):
            out[f"snr_{name}_{'drift' if drift else 'const'}"] = V[i * L:(i + 1) * L]
        print(f"step {step} drift={drift}: {L} dirs x {len(variants)} variants, {time.perf_counter() - t0:.0f}s, "
              f"clipped-at-t0 share {clip:.3f}", flush=True)
    np.savez_compressed(f"/mnt/home/nghosh/lora/results/theta_pers_attrib/nqm_floor_s{step}.npz", **out)
    print("NQM_OK")
