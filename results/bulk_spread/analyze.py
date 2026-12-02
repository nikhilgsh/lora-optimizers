"""Bulk spread of M at polon s4500 and what it does to the late noise-loss difference d8 - polon.

Inputs: b64_{metric}.json (bspread_wrap.py MS_MODE=bulk): per probe u = P z with P = I - Q Q^T, Q the 20-step Lanczos
basis of M_A (start seed 1000, the m_spectrum k64 seed-1000 basis), tB = u.M_B u, tC, m2_XY = (P M_X u).(M_Y u).
Statistics (per metric; probes are shared across metrics, so metric differences are paired per probe):
  tau     = tr(P M P)            bulk trace, mean of the B and C estimates
  mu2     = tr(P M P M)          bulk cross-fit second moment: BC (selection-free; A chose Q) is the headline, AB and AC
                                 reported beside it
  r_eff   = tau^2 / mu2          effective bulk rank (participation ratio of the bulk eigenvalues)
  z_typ   = zfac * mu2 / tau     second-moment-weighted mean bulk z
Noise model (results/delta_traj/traj.py, as run c = 1): per eigenvalue lambda, z = c zfac lambda; e_z(t) = 1/2 Cxx(t) of
the EMA-Nesterov recursion (beta 0.9, eta_t = 1 - t/9000, noise on throughout); L_noise(t) = sum count * e_z(t) / N_tok.
Bulk models with the measured (count D_bulk, trace tau, second moment mu2):
  lump     all D_bulk eigenvalues at tau / D_bulk (the old model's z<1 node)
  twopoint r_eff eigenvalues at mu2 / tau, the rest at 0
  gamma    Gamma(shape k, scale s) with mean tau/D_bulk and second moment mu2/D_bulk (k = 1/(D_bulk mu2/tau^2 - 1))
Top part: the 20 eigenvalues of the cross-fit compression T_B = Q^T M_B Q (saved m_spectrum seed-1000 run, first 20x20
block), count 1 each. e(9000)/e(5000) is the retained fraction; dD(t) = [L_d8(t) - L_d8(9000)] - [L_polon(t) - L_polon(9000)].
# SPLIT: n/a, reads cross-fit outputs (Q from GN A = [0,64); traces and second moments on B = [64,128), C = [128,192));
# T_B from the m_spectrum run, Lanczos on A, compression on B); selects nothing
usage: OMP_NUM_THREADS=4 python analyze.py
"""
import importlib.util, json, math, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..")
_s = importlib.util.spec_from_file_location("nm", os.path.join(R, "nonmyopic", "nm.py"))
nm = importlib.util.module_from_spec(_s); _s.loader.exec_module(nm)
MS = os.path.join(R, "m_spectrum")
SAVED = {"polon": "k64_polon.json", "polon_d8": "k64_polon_d8_s1000.json", "I": "k64_I_s1000.json"}
METRICS = ("polon", "polon_d8", "I")
T, BETA, NSTEP = 9000, 0.9, 20
eta = 1 - np.arange(T) / T
TS = (2000, 3500, 5000, 6000, 7000, 8000, 9000)

PFX = os.environ.get("BS_PREFIX", "b64")              # BS_PREFIX=smoke tests the script on the smoke unit
J = {m: json.load(open(os.path.join(HERE, f"{PFX}_{m}.json"))) for m in METRICS if os.path.exists(os.path.join(HERE, f"{PFX}_{m}.json"))}
J = {m: j for m, j in J.items() if j.get("bulk")}
meta = next(iter(J.values()))
D, ZF, NTOK = meta["D"], meta["zfac"], meta["ntok_step"]
tail = json.load(open(os.path.join(R, "late_deficit", "tail.json")))
out = {"stats": {}, "paired": {}, "model": {}}

print("== 0. checks: Lanczos reproduction (alpha vs saved seed-1000 run), basis orthogonality, |Pz|^2/D")
for m, j in J.items():
    sv = json.load(open(os.path.join(MS, SAVED[m])))["probes"][0]
    a, a0 = np.array(j["alpha"]), np.array(sv["alpha"][:len(j["alpha"])])
    print(f"  {m:8s} m {j['m']} max rel |alpha - saved| {np.max(np.abs(a - a0) / np.abs(a0)):.2e} orth {j['orth_err']:.1e} "
          f"|Pz|^2/D {np.mean([p['unorm2_over_D'] for p in j['bulk']]):.6f} probes {len(j['bulk'])}")

common = sorted(set.intersection(*[{p["seed"] for p in j["bulk"]} for j in J.values()]))
if os.environ.get("BS_NMAX"):                          # interim read-out: the first BS_NMAX probe seeds only
    common = [s for s in common if s < meta["bseed"] + int(os.environ["BS_NMAX"])]
arr = {m: {k: np.array([next(p[k] for p in J[m]["bulk"] if p["seed"] == s) for s in common])
           for k in ("tA", "tB", "tC", "m2_AB", "m2_AC", "m2_BC", "m2_AA_in", "m2_BB_in")} for m in J}
n = len(common)


def jk(f, *xs):
    """estimate f(means) and its leave-one-probe-out jackknife SE (xs share the probe index)."""
    est = f(*[x.mean() for x in xs])
    loo = np.array([f(*[(x.sum() - x[i]) / (n - 1) for x in xs]) for i in range(n)])
    return est, math.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum())


print(f"\n== 1. bulk statistics on the complement of the 20-dim A-Krylov basis ({n} paired probes; ± = probe SE / jackknife)")
print("  metric   | tau=trPMP (B, C)          | mu2 BC          | mu2 AB    | mu2 AC    | in-sample BB / BC | r_eff/D (BC)      | z_typ (BC)    | z_typ (AB)")
for m in J:
    a = arr[m]; tau = lambda b, c: 0.5 * (b + c)
    se = lambda x: x.std(ddof=1) / math.sqrt(n)
    reff, reff_se = jk(lambda b, c, q: tau(b, c) ** 2 / q / D, a["tB"], a["tC"], a["m2_BC"])
    zt, zt_se = jk(lambda b, c, q: ZF * q / tau(b, c), a["tB"], a["tC"], a["m2_BC"])
    ztab, _ = jk(lambda b, c, q: ZF * q / tau(b, c), a["tB"], a["tC"], a["m2_AB"])
    st = dict(tau=float(tau(a["tB"], a["tC"]).mean()), tau_se=float(se(tau(a["tB"], a["tC"]))),
              tB=float(a["tB"].mean()), tC=float(a["tC"].mean()), tA=float(a["tA"].mean()),
              mu2_BC=float(a["m2_BC"].mean()), mu2_BC_se=float(se(a["m2_BC"])), mu2_AB=float(a["m2_AB"].mean()),
              mu2_AB_se=float(se(a["m2_AB"])), mu2_AC=float(a["m2_AC"].mean()), mu2_AC_se=float(se(a["m2_AC"])),
              mu2_BB_in=float(a["m2_BB_in"].mean()), reff_over_D=reff, reff_over_D_se=reff_se, z_typ=zt, z_typ_se=zt_se,
              z_typ_AB=ztab, z_lump=ZF * float(tau(a["tB"], a["tC"]).mean()) / D)
    out["stats"][m] = st
    print(f"  {m:8s} | {st['tau']:.4e}±{st['tau_se']:.1e} ({st['tB']:.3e}, {st['tC']:.3e}) | {st['mu2_BC']:.3e}±{st['mu2_BC_se']:.1e} | "
          f"{st['mu2_AB']:.3e} | {st['mu2_AC']:.3e} | {st['mu2_BB_in'] / st['mu2_BC']:.1f} | {reff:.2e}±{reff_se:.1e} | "
          f"{zt:.2f}±{zt_se:.2f} | {ztab:.2f}   (lump z {st['z_lump']:.3f})")
if "polon" in J:
    print("  paired metric - polon (jackknife over shared probes):")
    for m in J:
        if m == "polon":
            continue
        P_, Q_ = arr["polon"], arr[m]
        for name, f in (("tau ratio", lambda b1, c1, b2, c2: (b2 + c2) / (b1 + c1)),):
            v, s = jk(f, P_["tB"], P_["tC"], Q_["tB"], Q_["tC"])
            print(f"    {m:8s} {name} {v:.4f}±{s:.4f}", end="")
        v, s = jk(lambda q1, q2: q2 / q1, P_["m2_BC"], Q_["m2_BC"]); print(f" | mu2_BC ratio {v:.4f}±{s:.4f}", end="")
        v, s = jk(lambda b1, c1, q1, b2, c2, q2: ZF * q2 / (0.5 * (b2 + c2)) - ZF * q1 / (0.5 * (b1 + c1)),
                  P_["tB"], P_["tC"], P_["m2_BC"], Q_["tB"], Q_["tC"], Q_["m2_BC"])
        print(f" | Δz_typ {v:+.3f}±{s:.3f}")
        out["paired"][m] = dict(dz_typ=v, dz_typ_se=s)


def e_grid(z, c=1.0):
    """e_z(t) at TS for an array of z (traj.py recursion, noise on throughout)."""
    z = c * np.asarray(z, float); S1 = eta.sum(); b = BETA; b2 = b * b
    Cxx = np.zeros_like(z); Cxm = np.zeros_like(z); Cmm = np.zeros_like(z); res = {}
    for t in range(T):
        q = z * eta[t] / (2 * S1)
        a_, bm, bx, c_ = 1 - q * (1 - b2), -q * b2, -q * (1 - b2), (1 - b)
        Cxx, Cxm, Cmm = (a_ * a_ * Cxx + 2 * a_ * bm * Cxm + bm * bm * Cmm + bx * bx,
                         a_ * c_ * Cxx + (a_ * b + bm * c_) * Cxm + bm * b * Cmm + bx * (1 - b),
                         c_ * c_ * Cxx + 2 * c_ * b * Cxm + b * b * Cmm + (1 - b) ** 2)
        if t + 1 in TS:
            res[t + 1] = 0.5 * Cxx
    return res


ZG = np.logspace(-8, 5, 1301)                         # z grid for the gamma bulk
EG = e_grid(ZG)
lgz = np.log(ZG)


def bulk_loss(model, Db, tau, mu2):
    """per-t bulk L_noise for a bulk with D_bulk eigenvalues, trace tau, second moment mu2 (lambda units)."""
    if model == "lump":
        e = e_grid([ZF * tau / Db]); return {t: Db * e[t][0] / NTOK for t in TS}, None
    if model == "twopoint":
        r = tau ** 2 / mu2; e = e_grid([ZF * mu2 / tau]); return {t: r * e[t][0] / NTOK for t in TS}, ZF * mu2 / tau
    mean, m2 = tau / Db, mu2 / Db                       # gamma in z units
    var = m2 - mean ** 2; k = mean ** 2 / var; s = ZF * var / mean
    edges = np.concatenate([[0], np.sqrt(ZG[1:] * ZG[:-1]), [np.inf]])
    pmass = np.diff(stats.gamma.cdf(edges, k, scale=s))
    tail_mass = pmass.sum()
    return {t: Db * float((pmass * EG[t]).sum()) / NTOK for t in TS}, dict(k=k, scale_z=s, grid_mass=tail_mass)


def top_loss(m):
    TB = np.array(json.load(open(os.path.join(MS, SAVED[m])))["probes"][0]["TB"])[:NSTEP, :NSTEP]
    th = np.clip(np.linalg.eigvalsh(0.5 * (TB + TB.T)), 0, None)
    e = e_grid(ZF * th)
    return {t: float(e[t].sum()) / NTOK for t in TS}, float(th.sum())


print("\n== 2. noise loss L_n(t) per metric: deflated top (20 T_B eigenvalues, count 1) + bulk model (as run, c = 1)")
Db = D - NSTEP
for m in J:
    st = out["stats"][m]; tl, trtop = top_loss(m)
    out["model"][m] = {"top": tl, "trace_top": trtop}
    print(f"  {m:8s} top: tr {trtop:.3e} ({trtop / (trtop + st['tau']):.3f} of total) L_top(5000) {tl[5000]:.3e} L_top(9000) {tl[9000]:.3e}")
    for bm in ("lump", "twopoint", "gamma"):
        for mu_key in ("mu2_BC", "mu2_AB"):
            if bm == "lump" and mu_key == "mu2_AB":
                continue
            bl, info = bulk_loss(bm, Db, st["tau"], st[mu_key])
            out["model"][m][f"{bm}_{mu_key}"] = dict(bulk=bl, info=info)
            print(f"    bulk {bm:8s} ({mu_key}) L(2000) {bl[2000]:.3e} L(5000) {bl[5000]:.3e} L(9000) {bl[9000]:.3e} "
                  f"retained e9000/e5000 {bl[9000] / bl[5000]:.3f}  info {info}")

print("\n== 3. paired d8 - polon: ΔL_n(t) and dD_n(t) = ΔL_n(t) - ΔL_n(9000); measured dD(5000) -1.96e-3 (seed0), -1.00e-3 (seed1)")
meas = {k: {int(t): v["dD"] for t, v in r.items()} for k, r in tail["meas"].items()}
sig = {int(t): v["dDs"] for t, v in tail["model"]["as_run"]["rows"].items()}
if "polon" in J and "polon_d8" in J:
    for bm in ("lump_mu2_BC", "twopoint_mu2_BC", "gamma_mu2_BC", "twopoint_mu2_AB", "gamma_mu2_AB"):
        tot = {mm: {t: out["model"][mm]["top"][t] + out["model"][mm][bm]["bulk"][t] for t in TS} for mm in ("polon", "polon_d8")}
        dL = {t: tot["polon_d8"][t] - tot["polon"][t] for t in TS}
        dB = {t: out["model"]["polon_d8"][bm]["bulk"][t] - out["model"]["polon"][bm]["bulk"][t] for t in TS}
        dD = {t: dL[t] - dL[9000] for t in TS}
        out["model"][f"paired_{bm}"] = dict(dL=dL, dbulk=dB, dD=dD, bulk_retained=dB[9000] / dB[5000])
        print(f"  {bm:16s} bulk Δ retained Δ(9000)/Δ(5000) {dB[9000] / dB[5000]:.3f}")
        Dp = {mm: {t: tot[mm][t] - tot[mm][9000] for t in TS} for mm in tot}
        out["model"][f"paired_{bm}"]["D_arm"] = Dp
        mD = {k: {int(t): (v["D_polon"], v["D_d8"]) for t, v in r.items()} for k, r in tail["meas"].items()}
        for t in TS:
            print(f"     t={t:5d} per-arm noise tail drop D_n polon {Dp['polon'][t]:.3e} d8 {Dp['polon_d8'][t]:.3e} | measured "
                  f"total D polon {mD['orig(seed0)'][t][0]:.3e} / {mD['rerun(seed1)'][t][0]:.3e}")
        for t in TS:
            print(f"     t={t:5d} ΔL_n {dL[t]:+.3e} (bulk {dB[t]:+.3e}) | dD_n {dD[t]:+.3e} | +signal dD {dD[t] + sig[t]:+.3e} | "
                  f"measured dD {meas['orig(seed0)'][t]:+.2e} / {meas['rerun(seed1)'][t]:+.2e}")
json.dump(out, open(os.path.join(HERE, f"analyze_{PFX}{os.environ.get('BS_NMAX', '')}.json"), "w"), indent=1, default=float)
print("ANALYZE_OK")
