"""Attribution of theta_fam = inf under (Pers): re-solve theta_fam on cand s4500 (same inputs as
results/link_L2/fam_pers.py: rot_cache spectra, N_tok 23456, T 9000, K = 2 chi S/(c_T sqrt nu)), changing one suspect
component at a time.

Per-side loss (theta_derivation.md (4)/(10), Pers, prefactor c_T/2):
    L_s(theta) = (c_T/2) sum_j [ -b_j z_j + nscale * z_j^2 phi(z_j) / (3 T) ],   z_j = zeta w_j,  w_j = tau_j/(tau_j+theta)
(uniform b: = (c_T b/2) sum g(z), g = -z + z^2 phi/(2Z), Z = 1.5 T b, i.e. fam_pers.py at pi = 1).
zeta modes:
    norm : zeta = kfac K / sqrt(sum tau/(tau+theta)^2)                 (fixed step norm; fam_pers.py)
    edge : zeta = z_c T / (A w_1)   (per-side lr at the own-side momentum edge times a cross-side amplification A,
           top per-step relaxation at peak = z_1 / T on the linear decay; A independent of theta = ASSUMPTION)
Global variant: one lr multiplier lam shared by all sides, theta_s = delta * max_j T_jj (polon's floor form),
    lam(delta) = z_c / (A max_s r_s(delta)),  r_s = per-step top relaxation of side s at lam = 1 (edge.py's quantity).
b_j by band of u = tau/theta0_bands (bands.py's theta0, N_tok 32768), values from link_L2/model.log (cand, a*eta + b
model-free fit, constant part b) or bands.log (raw s4500 band SNR, floor included).
usage: python attrib.py <part>   part in {one, v12, v345, v6, thr}"""
import math
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")      # bootstrap: NM's phi/NU, not a package
import nm  # noqa: E402

C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True)
DMAX = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NTOK, NTOK_BANDS, T, GAM, ZC, ST = 23456, 4 * 4 * 2048, 9000, 0.5772156649, nm.ZC, "s4500_cand"
BANDS = [(0, 1 / 9), (1 / 9, 1 / 3), (1 / 3, 3), (3, 9), (9, 1e300)]
B_CONST = np.array([3.74e-4, 8.66e-5, 1.78e-4, 2.61e-4, 1.71e-2])   # model.log cand, a*eta+b fit, b
B_RAW = np.array([2.75e-4, 2.98e-4, 1.31e-3, 2.69e-3, 2.59e-2])     # bands.log s4500_cand pooled SNR
B_UNI = 1.8e-4
SIDES = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith(ST + "|")})


def side(sd):
    tau = C[sd + "|tau"]
    nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
    m = tau > 0
    spec = tau[m].astype(np.float64)
    cT = r / NTOK
    S = s_p * T / (2 * eta)
    K = 2 * S / (cT * math.sqrt(nm.NU))
    th0 = cT / S * math.sqrt(nm.NU * trT / (math.log(d) + GAM))
    th0b = (r / NTOK_BANDS) / S * math.sqrt(nm.NU * trT / (math.log(d) + GAM))
    u = spec / th0b
    band = np.searchsorted([lo for lo, _ in BANDS][1:], u, side="right")
    return dict(spec=spec, cT=cT, K=K, th0=th0, band=band, dmax=float(DMAX[sd]))


def zeta_of(th, s, kfac, mode, A):
    spec = s["spec"]
    if mode == "norm":
        return kfac * s["K"] / np.sqrt((spec[None] / (spec[None] + th[:, None]) ** 2).sum(1))
    w1 = spec[0] / (spec[0] + th)
    return ZC * T / (A * w1)


def loss(th, s, b, ns, kfac=1.0, mode="norm", A=1.0):
    th = np.atleast_1d(np.asarray(th, dtype=np.float64))
    w = s["spec"][None] / (s["spec"][None] + th[:, None])
    z = zeta_of(th, s, kfac, mode, A)[:, None] * w
    return (s["cT"] / 2) * (-(b[None] * z) + ns * z ** 2 * nm.phi(z) / (3 * T)).sum(1)


def theta_opt(s, b, ns, kfac=1.0, mode="norm", A=1.0):
    spec = s["spec"]
    xs = np.linspace(math.log(spec.min() * 1e-6), math.log(spec.max() * 1e6), 400)
    v = loss(np.exp(xs), s, b, ns, kfac, mode, A)
    i = int(np.argmin(v))
    if i == 0:
        return 0.0
    if i == len(xs) - 1:
        return float("inf")
    f = lambda x: float(loss(math.exp(x), s, b, ns, kfac, mode, A)[0])
    return math.exp(minimize_scalar(f, bracket=(xs[i - 1], xs[i], xs[i + 1]), tol=1e-10).x)


def bvec(s, kind):
    if kind == "uni":
        return np.full(len(s["spec"]), B_UNI)
    return (B_CONST if kind == "const" else B_RAW)[s["band"]]


def report(name, ths, th0s):
    ths, th0s = np.array(ths), np.array(th0s)
    fin = np.isfinite(ths) & (ths > 0)
    rr = ths[fin] / th0s[fin]
    q = f"{np.median(rr):.3g} [{np.quantile(rr, .1):.3g}, {np.quantile(rr, .9):.3g}]" if fin.any() else "n/a"
    print(f"  {name:58s} theta/theta0 {q:30s} (n finite>0 = {fin.sum():3d})  inf {np.mean(~np.isfinite(ths)):.2f}"
          f"  zero {np.mean(ths == 0):.2f}", flush=True)


def run(cases):
    sides = [side(sd) for sd in SIDES]
    for name, kw in cases:
        b_kind = kw.pop("b", "uni")
        ths = [theta_opt(s, bvec(s, b_kind), **kw) for s in sides]
        report(name, ths, [s["th0"] for s in sides])


def global_edge(b_kind, ns, A_list, kfac=1.0):
    """One lr multiplier for all sides; theta_s = delta*dmax_s; lam = min(lam_cap, z_c/(A max_s r_s))."""
    sides = [side(sd) for sd in SIDES]
    deltas = np.concatenate([np.geomspace(1e-12, 1e6, 73), [np.inf]])
    r_top = np.zeros((len(deltas), len(sides)))         # per-step top relaxation at lam = 1 (fixed norm)
    Lsig = np.zeros((len(deltas), len(sides)))          # signal coefficient  (lam multiplies z)
    zs = []
    for k, s in enumerate(sides):
        spec = s["spec"]
        th = deltas * s["dmax"]
        zk = np.empty((len(deltas), len(spec)))
        for i, t in enumerate(th):
            if np.isinf(t):                              # identity: z_j = kfac K tau_j / sqrt(sum tau)
                zk[i] = kfac * s["K"] * spec / math.sqrt(spec.sum())
            else:
                w = spec / (spec + t)
                zk[i] = kfac * s["K"] / math.sqrt((spec / (spec + t) ** 2).sum()) * w
        r_top[:, k] = zk[:, 0] / T
        zs.append((s, zk, bvec(s, b_kind)))
    rec = int(np.argmin(np.abs(np.log(deltas[:-1] / 1e-4))))
    A_cal = ZC / r_top[rec].max()
    print(f"  own-side top relax/step at lam=1: recipe(delta=1e-4) max {r_top[rec].max():.3g}, identity max "
          f"{r_top[-1].max():.3g}; A_cal (recipe exactly at edge at lam=1) = {A_cal:.0f}", flush=True)

    def total(lam):                                      # lam: (n_delta,)
        out = np.zeros(len(deltas))
        for s, zk, b in zs:
            z = lam[:, None] * zk
            out += (s["cT"] / 2) * (-(b[None] * z) + ns * z ** 2 * nm.phi(z) / (3 * T)).sum(1)
        return out
    rows = [("fixed norm (lam = 1)", np.ones(len(deltas)))]
    for A in A_list:
        Av = A_cal if A == "cal" else A
        lam_e = ZC / (Av * r_top.max(1))
        rows.append((f"edge only, A={'A_cal' if A == 'cal' else A}", lam_e))
        rows.append((f"min(norm cap, edge), A={'A_cal' if A == 'cal' else A}", np.minimum(1.0, lam_e)))
    for name, lam in rows:
        L = total(lam)
        i = int(np.argmin(L))
        dstr = "identity (inf)" if np.isinf(deltas[i]) else f"{deltas[i]:.2g}"
        extra = ""
        if np.isfinite(deltas[i]):
            rr = np.array([deltas[i] * s["dmax"] / s["th0"] for s, _, _ in zs])
            extra = f" theta/theta0 {np.median(rr):.3g} [{np.quantile(rr, .1):.3g}, {np.quantile(rr, .9):.3g}]"
        print(f"  global {name:38s}: argmin delta = {dstr}{extra}; lam there {lam[i]:.3g}; "
              f"L(id) - L(delta=1e-4) = {L[-1] - L[rec]:+.3e}", flush=True)


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "one":
        s = side(SIDES[0])
        t0 = time.perf_counter()
        th = theta_opt(s, bvec(s, "uni"), 1.0)
        print(f"one side: theta={th}  {time.perf_counter() - t0:.2f}s; bands count {np.bincount(s['band'], minlength=5)}")
    elif part == "v12":
        print(f"{ST}: Pers (pi = 1), fixed step norm unless stated, all {len(SIDES)} sides")
        run([("baseline: uniform b 1.8e-4, chi=1 (fam_pers repro)", dict(ns=1.0)),
             ("V1a: b_j per band, constant part b (model.log)", dict(b="const", ns=1.0)),
             ("V1b: b_j per band, raw s4500 band SNR (bands.log)", dict(b="raw", ns=1.0))]
            + [(f"V2: noise / {f:g}", dict(ns=1.0 / f)) for f in (2, 33, 60, 100)])
    elif part == "v345":
        run([("V4: old per-side form, chi = 56 (K x 56)", dict(kfac=56.0, ns=1.0)),
             ("V5: GN scale kappa x 0.84 (K x 0.84)", dict(kfac=0.84, ns=1.0)),
             ("V3: per-side lr at own-side edge, A=1", dict(mode="edge", A=1.0, ns=1.0)),
             ("V3: per-side lr at edge, A=100", dict(mode="edge", A=100.0, ns=1.0)),
             ("V3: per-side lr at edge, A=1500", dict(mode="edge", A=1500.0, ns=1.0)),
             ("V3: per-side lr at edge, A=1e4", dict(mode="edge", A=1e4, ns=1.0))])
        print("V3 global (one lr for all sides, theta_s = delta*dmax_s), uniform b:")
        global_edge("uni", 1.0, [1.0, "cal"])
    elif part == "v6":
        for f in (33, 60):
            run([(f"V1a+V2: b_j const, noise/{f}", dict(b="const", ns=1.0 / f)),
                 (f"V1b+V2: b_j raw, noise/{f}", dict(b="raw", ns=1.0 / f)),
                 (f"V1a+V2+V3 per-side edge A=1: noise/{f}", dict(b="const", ns=1.0 / f, mode="edge", A=1.0)),
                 (f"V1a+V2+V3 per-side edge A=1500: noise/{f}", dict(b="const", ns=1.0 / f, mode="edge", A=1500.0))])
            print(f"V1a+V2+V3 global, b_j const, noise/{f}:")
            global_edge("const", 1.0 / f, [1.0, "cal"])
        print("V1a+V3 global (noise unscaled):")
        global_edge("const", 1.0, [1.0, "cal"])
    elif part == "thr":
        print("noise scaled UP (Z down), uniform b, fixed norm: where does an interior theta appear?")
        run([(f"noise x {f:g}", dict(ns=float(f))) for f in (3, 10, 30, 100, 300, 1000)])
    print("ATTRIB_OK")
