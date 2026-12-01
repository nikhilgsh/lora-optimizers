"""Link L2: which signal model describes the per-direction mean gradient near the boundary directions (tau ~ theta0).

Per side and state (fx_*.pt via cache.npz; 224 sides x 4 states x 2 arms):
- run's own per-step gain along u_j: gam_j = s_p y_j / sqrt(sum_k y_k^2 (nu n_k + s2_k))   (merged-Frobenius norm s_p,
  y_j the arm's metric gain along u_j, bulk entry with multiplicity d - 2047); gam_j(t) = gam_j eta(t)/eta(state).
- curvature kappa_j = m tau_j / c_T, c_T = r/N_tok (Fisher, own side; m = 1), or m = 56 (whole-network marginal/own
  factor of the theta0 gate near theta0).
- floor (no signal): the noise-driven displacement x_j accumulated from step 0 under the run's gains (DC limit, NM
  Lemma 2 form):  F_j(t) = kappa_j^2 sum_{s<t} gam_j(s)^2 exp(-2 kappa_j (Gam_j(t) - Gam_j(s))), as an SNR (/n_j).
- (Init) signal: sigma0 * exp(-z_j(t)), z_j(t) = 2 kappa_j Gam_j(t).   (Pers) signal: constant sigma_p.
Band SNR = sum_B s2_j / sum_B n_j over all sides, B = tau_j/theta0 in [1/3, 3] (theta0 = NM (15)); models fitted by
least squares over the 4 states of each arm, relative residuals reported.
theta factor: NM Remark 5 (Pers) in the per-direction form of NM Sec. 6: z minimizes -z + z^2 (phi(z) + 1/u)/(2Z),
u = tau/theta, Z = 1.5 T sigma, y_j = c_T z_j/(2 S tau_j), norm nu sum tau_j y_j^2 = 1 solved for theta (bisection).
usage: python results/link_L2/model.py   (CPU, a few minutes)"""
import math
import sys

import numpy as np

sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")   # bootstrap: NM's own phi/psi/z_of_u, not a package
import nm  # noqa: E402
import rot  # noqa: E402

C = np.load("/mnt/home/nghosh/lora/results/link_L2/cache.npz")
NU, N_TOK, T_RUN, GAM = nm.NU, 4 * 4 * 2048, 9000, 0.5772156649
STEP = {"s2000": 2000, "s4500": 4500, "s7500": 7500, "s8500": 8500}
BANDS = [(0, 1 / 9), (1 / 9, 1 / 3), (1 / 3, 3), (3, 9), (9, 1e9)]
MS = (1.0, 56.0)
UG = np.geomspace(0.5, 9000, 500)            # lag grid u = t - s


def theta0(trace, d, s_p, r, eta):
    S = s_p * T_RUN / (2 * eta)
    return (r / N_TOK) / S * math.sqrt(NU * trace / (math.log(d) + GAM))


def Gam(t, g_st, eta_st):                     # sum_{s<t} gam(s), gam(s) = g_st (1 - s/T)/eta_st
    return g_st / eta_st * (t - t * t / (2 * T_RUN))


def floor_snr(kap, g_st, eta_st, t):
    u = UG[UG < t]
    s = t - u
    gs = g_st[:, None] * (1 - s[None] / T_RUN) / eta_st
    dG = Gam(t, g_st[:, None], eta_st) - Gam(s[None], g_st[:, None], eta_st)
    f = gs ** 2 * np.exp(-2 * kap[:, None] * dG)
    return kap ** 2 * np.trapezoid(f, u, axis=1)


def side_iter(st):
    for k in sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith(st + "|")}):
        yield k, C[k + "|tau"], C[k + "|n"], C[k + "|s2"], C[k + "|y"], C[k + "|sc"]


def band_series():
    out = {}
    for arm in ("cand", "l1"):
        for sname, t in STEP.items():
            st = f"{sname}_{arm}"
            acc = np.zeros((len(BANDS), 3 + 2 * len(MS)))   # s2, n, count, floor*n (m...), init-decay*n (m...)
            for k, tau, n, s2, y, sc in side_iter(st):
                nb, s2b, d, tr, s_p, r, N, eta, cb = sc
                mult = d - len(n)
                # expected filtered-step energy; debiased s2 clipped at 0 (single-direction estimates can be negative)
                norm = math.sqrt(float((y[:-1] ** 2 * (NU * np.maximum(n, 0) + np.maximum(s2, 0))).sum())
                                 + y[-1] ** 2 * (NU * max(nb, 0) + max(s2b, 0)) * mult)
                g = s_p * np.abs(y[:-1]) / norm
                th = theta0(tr, d, s_p, r, eta)
                cT = r / N_TOK
                for b, (lo, hi) in enumerate(BANDS):
                    m_ = (tau / th >= lo) & (tau / th < hi) & (n > 0)
                    if not m_.any():
                        continue
                    acc[b, 0] += s2[m_].sum()
                    acc[b, 1] += n[m_].sum()
                    acc[b, 2] += m_.sum()
                    for i, M in enumerate(MS):
                        kap = M * tau[m_] / cT
                        acc[b, 3 + i] += (floor_snr(kap, g[m_], eta, t) * n[m_]).sum()
                        acc[b, 3 + len(MS) + i] += (np.exp(-2 * kap * Gam(t, g[m_], eta)) * n[m_]).sum()
            out[st] = acc
            print(f"  done {st}", flush=True)
    return out


def lsq(X, y):
    w = 1 / y                                  # relative residuals
    coef, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    res = (X @ coef - y) / y
    return coef, float(np.sqrt((res ** 2).mean())), res


def z_pers(u, Z, zg=np.geomspace(1e-5, 1e5, 4000)):
    """per-direction minimizer of -z + z^2 (phi(z) + 1/u) / (2Z) (NM Remark 5 in Sec. 6 units)."""
    ph = nm.phi(zg)
    obj = -zg[None] + zg[None] ** 2 * (ph[None] + 1 / u[:, None]) / (2 * Z)
    return zg[np.argmin(obj, 1)]


def theta_pers(spec, S, cT, sig):
    Z = 1.5 * T_RUN * sig
    tt = spec[spec > 0]

    def norm(th):
        z = z_pers(tt / th, Z)
        y = cT * z / (2 * S * tt)
        return NU * float((tt * y ** 2).sum())
    lo, hi = math.log(tt.min() * 1e-6), math.log(tt.max() * 1e6)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if norm(math.exp(mid)) > 1:
            lo = mid
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


def main():
    B = band_series()
    steps = np.array(list(STEP.values()), float)
    eta = 1 - steps / T_RUN
    print("\n== band SNR = sum s2/sum n against floor (no fit) and signal fits over 4 states; band index b over"
          f" {BANDS}")
    print("   F1, F56: predicted floor SNR (kappa = m tau/c_T, m = 1, 56); fits: coefficient(s) and rms relative residual")
    fitres = {}
    for arm in ("cand", "l1"):
        A = np.stack([B[f"{s}_{arm}"] for s in STEP])                # states x bands x cols
        for b in range(len(BANDS)):
            meas = A[:, b, 0] / A[:, b, 1]
            F = {M: A[:, b, 3 + i] / A[:, b, 1] for i, M in enumerate(MS)}
            E = {M: A[:, b, 3 + len(MS) + i] / A[:, b, 1] for i, M in enumerate(MS)}
            print(f" {arm:4s} b{b} dirs/side {A[0, b, 2] / 224:6.0f}  meas " + " ".join(f"{v:.2e}" for v in meas)
                  + "  | F1 " + " ".join(f"{v:.1e}" for v in F[1.0]) + "  | F56 " + " ".join(f"{v:.1e}" for v in F[56.0]))
            rows = []
            rows.append(("a*eta + b (model-free)", lsq(np.stack([eta, np.ones(4)], 1), meas)))
            rows.append(("const only (Pers, no floor)", lsq(np.ones((4, 1)), meas)))
            for M in MS:
                rows.append((f"a*F{M:.0f} (floor only)", lsq(F[M][:, None], meas)))
                rows.append((f"a*F{M:.0f} + sig_p (Pers)", lsq(np.stack([F[M], np.ones(4)], 1), meas)))
                rows.append((f"a*F{M:.0f} + sig0 e^-z (Init)", lsq(np.stack([F[M], E[M]], 1), meas)))
                rows.append((f"sig0 e^-z only (Init, m={M:.0f})", lsq(E[M][:, None], meas)))
            for name, (coef, rms, res) in rows:
                print(f"      {name:30s} coef " + " ".join(f"{c:+.2e}" for c in coef) + f"   rms rel res {rms:.3f}")
            fitres[(arm, b)] = {name: (coef, rms) for name, (coef, rms, res) in rows}
            if b == 2:
                print("      Init decay e^-z on band (m=1, m=56): " + " ".join(f"{v:.3f}" for v in E[1.0]) + " | "
                      + " ".join(f"{v:.3f}" for v in E[56.0]))

    # theta factor: Pers with the measured persistent SNR of the boundary band, against theta0 (15)
    print("\n== theta under (Pers) [NM Remark 5, per-direction minimizer, norm (6)] / theta0 (NM 15), medians over"
          " sides [q10, q90]")
    for arm in ("cand", "l1"):
        sig = {nm_: fitres[(arm, 2)][nm_][0][-1] for nm_ in ("a*eta + b (model-free)", "a*F56 + sig_p (Pers)",
                                                             "a*F1 + sig_p (Pers)")}
        for sname in ("s2000", "s4500"):
            st = f"{sname}_{arm}"
            for label, sg in sig.items():
                if sg <= 0:
                    print(f"   {st} {label}: sigma_p {sg:+.2e} <= 0, no Pers signal")
                    continue
                rr, rb = [], []
                for i, (k, tau, n, s2, y, sc) in enumerate(side_iter(st)):
                    if i % 4:
                        continue
                    nb, s2b, d, tr, s_p, r, N, et, cb = sc
                    spec = np.append(tau, np.full(int(d) - len(tau), max(nb, 0.0)))
                    S = s_p * T_RUN / (2 * et)
                    cT = r / N_TOK
                    t0 = theta0(tr, d, s_p, r, et)
                    rr.append(theta_pers(spec, S, cT, sg) / t0)
                    zi = float(rot.z_of_u(np.array([1.0]), 1.5 * T_RUN * sg)[0])
                    from boundary import theta_B
                    rb.append(theta_B(spec, S, cT, zi) / t0)
                rr, rb = np.array(rr), np.array(rb)
                print(f"   {st} sigma_p = {sg:.2e} ({label}): theta_Pers/theta0 {np.median(rr):.2f} "
                      f"[{np.nanquantile(rr, .1):.2f}, {np.nanquantile(rr, .9):.2f}];  theta_B(Init, z0=z(1;Z))/theta0 "
                      f"{np.nanmedian(rb):.2f};  n={len(rr)}", flush=True)
    print("MODEL_OK")


if __name__ == "__main__":
    main()
