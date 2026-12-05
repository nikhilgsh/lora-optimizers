"""lr-schedule ranking from FSL THEORY (not a fit): per-mode risk of a normalized (sign-like) update on power-law
linear regression, WSD50 / linear / cosine / (1-t/T)^2, each at its own tuned peak lr.

Model (Wang, Li et al. 2026, arXiv:2611.16560, SignSGD FSL): eq. (10) effective dynamics
    d delta_j = -rho_j delta_j dt + sqrt(n_B(t)) dW,   rho_j = (c/a_j) lambda_j = kappa sqrt(lambda_j)   (Sec. 6.2)
in intrinsic time t = sqrt(B) sum eta (Sec. 2.2), noise injection n_B dt = eta^2 per step (Q_B ~ I, local regime),
excess risk eq. (11): E = 1/2 sum_j lambda_j [theta*_j^2 e^{-2 rho_j t} + Var_j(t)], whose power-law limit is the
FSL of Thm 3.1 eq. (3)-(4): S(t) ~ t^{-2s}, K(t) ~ t^{-(2-2/q)}.  General preconditioner power p: rho_j = lambda_j^{1-p},
per-step noise lambda_j^{1-2p} (p = 1/2 sign; p = 0 SGD, where it is the Li et al. 2025 / Colomban-Bach-Schaipp
2026 model with K ~ t^{-(2-1/q)}).

Dimensionless form (lambda normalized to mean 1 over d modes, as the CE toy's make_problem does):
    u_k = kappa sqrt(B) eta_k (peak u tuned),  w_j = lambda_j theta*_j^2 / (2 E0) ∝ j^{-(1+s q)},  sum w = 1,
    R/E0 = sum_j w_j exp(-2 r_j U_T) + nu * 1/2 sum_j lambda_j V_j,
    V_j <- V_j e^{-2 x} + (u f_k)^2 n_j (1 - e^{-2x})/(2x),   x = r_j u f_k,   r_j = lambda_j^{1-p},  n_j = lambda_j^{1-2p},
    nu = sigma^2 / (c^2 B E0)  (sign law: nu ∝ 1/B at fixed peak-u tuning; B16 at fixed tokens = nu x 8, T x 8).
Cap: r_max u_peak <= 1 (the top mode moves at most one e-fold per step); a tuned peak at the cap is flagged.

Observables computed on the tuned WSD50 trajectory (the LLM/toy SNR probe is on WSD50):
    SNR_B(f) ∝ sum_j lambda_j^2 E[delta_j^2] / nu   -> shape SNR(f)/SNR(0.1)  (scorecard O4 / T4: 128 / B_noise),
    gamma(f) = slope of log(lambda_j^2 E[delta_j^2]) on log lambda_j over log-spaced modes (population-gradient tilt).

Toy map (scripts/toy/lora_teacher_ce.py make_problem): lambda_i ∝ i^{-a} (q = a), teacher coefficient along
Sigma_x's eigenbasis ∝ i^{(1-beta)/2}, so w_i ∝ i^{-a+1-beta} and s = (a + beta - 2)/a; d = d_in = 256.

    python scripts/analysis/schedule_fsl_theory.py grid      # phase diagram + toy + LLM, writes theory_grid.json
    python scripts/analysis/schedule_fsl_theory.py report    # theory_phase_summary.txt from theory_grid.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
OUT = os.path.join(ROOT, "results/schedule_fsl")
torch.set_default_dtype(torch.float64)

SCHEDS = ("lin", "wsd50", "cos", "quad")
SNAP_F = (0.1, 0.25, 0.5, 1.0)
U_REL = 10.0 ** np.linspace(-4.0, 0.0, 81)          # peak u / cap, factor 1.122 per point
CAP = [1.0]                                         # r_max u_peak <= CAP[0] (--cap)
QS = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
SS = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
NUS = tuple(10.0 ** np.arange(-7.0, 1.01, 0.5))
TOY = dict(q=1.5, beta=0.15, d=256, T=1125, k=16)
KL0 = {"G": 0.5433, "a1": 1.2306, "a2": 0.2747, "b-1": 5.9961, "b0.5": 0.2743}   # knobmap_summary checks block


def sched(name, T):
    k = np.arange(T, dtype=float)
    if name == "lin":
        return 1.0 - k / T
    if name == "wsd50":
        n = int(round(0.5 * T))
        return np.where(k < T - n, 1.0, (T - k) / n)
    if name == "cos":
        return 0.5 * (1.0 + np.cos(np.pi * k / T))
    if name == "quad":
        return (1.0 - k / T) ** 2
    raise ValueError(name)


def spectrum(q, d):
    lam = np.arange(1, d + 1, dtype=float) ** (-q)
    return lam / lam.mean()


def source_w(q, s, d):
    w = np.arange(1, d + 1, dtype=float) ** (-(1.0 + s * q))
    return w / w.sum()


def top_w(d, k):
    w = np.zeros(d)
    w[:k] = 1.0 / k
    return w


def dynamics(qs, p, d, T):
    """Per (q, schedule, u, mode): bias factor exp(-2 r U_T) and unit-noise variance V at the snapshot fractions.
    Returns dict of numpy arrays: lam (Q,d), u (Q,U), Ucum (F,Q,S,U), V (F,Q,S,U,d)."""
    lam = torch.tensor(np.stack([spectrum(q, d) for q in qs]))
    r, nw = lam ** (1.0 - p), lam ** (1.0 - 2.0 * p)
    cap = CAP[0] / r.max(1).values
    u = cap[:, None] * torch.tensor(U_REL)[None, :]
    f = torch.tensor(np.stack([sched(s, T) for s in SCHEDS]))
    Q, S, U = len(qs), len(SCHEDS), len(U_REL)
    v = torch.zeros(Q, S, U, d)
    Uc = torch.zeros(Q, S, U)
    snaps = {int(round(fr * T)): i for i, fr in enumerate(SNAP_F)}
    Vs, Us = [None] * len(SNAP_F), [None] * len(SNAP_F)
    rr, nn = r[:, None, None, :], nw[:, None, None, :]
    for kk in range(T):
        step = u[:, None, :] * f[None, :, kk, None]           # (Q,S,U)
        x = rr * step[..., None]
        e = torch.exp(-2.0 * x)
        psi = torch.where(x > 1e-12, -torch.expm1(-2.0 * x) / (2.0 * x).clamp_min(1e-300), torch.ones_like(x))
        v = v * e + (step ** 2)[..., None] * nn * psi
        Uc = Uc + step
        if kk + 1 in snaps:
            Vs[snaps[kk + 1]], Us[snaps[kk + 1]] = v.clone(), Uc.clone()
    return dict(lam=lam.numpy(), r=r.numpy(), u=u.numpy(), Ucum=torch.stack(Us).numpy(), V=torch.stack(Vs).numpy())


def risk_curves(dyn, W, nus, fi=-1):
    """R[a, nu, q, s, u] for source weights W (A, Q, d) at snapshot fi."""
    bias = np.exp(-2.0 * dyn["r"][:, None, None, :] * dyn["Ucum"][fi][..., None])     # (Q,S,U,d)
    Rb = np.einsum("aqj,qsuj->aqsu", W, bias)
    Rv = 0.5 * np.einsum("qj,qsuj->qsu", dyn["lam"], dyn["V"][fi])
    return Rb[:, None] + np.asarray(nus)[None, :, None, None, None] * Rv[None, None]


def tune(R):
    """Min over the last axis (u grid) with a parabolic refine in log u; returns (Rmin, iu, at_edge)."""
    lR = np.log(R)
    iu = lR.argmin(-1)
    n = lR.shape[-1]
    i = np.clip(iu, 1, n - 2)
    g = lambda k: np.take_along_axis(lR, k[..., None], -1)[..., 0]
    y0, y1, y2 = g(i - 1), g(i), g(i + 1)
    den = y0 - 2 * y1 + y2
    off = np.where(den > 0, 0.5 * (y0 - y2) / np.where(den > 0, den, 1.0), 0.0)
    ymin = y1 - 0.25 * (y0 - y2) * off
    ymin = np.where((iu == 0) | (iu == n - 1), g(iu), np.minimum(ymin, g(iu)))
    return np.exp(ymin), iu, (iu == 0) | (iu == n - 1)


def observables(dyn, W, nus, iu_w):
    """SNR(f)/SNR(0.1) and gradient tilt gamma(f) on the tuned WSD50 trajectory; W (A,Q,d), iu_w (A,N,Q)."""
    si = SCHEDS.index("wsd50")
    lam, r = dyn["lam"], dyn["r"]
    A, N, Q = iu_w.shape
    d = lam.shape[1]
    jj = np.unique(np.round(np.geomspace(1, d, 24)).astype(int)) - 1
    snr = np.zeros((len(SNAP_F), A, N, Q))
    gam = np.zeros((len(SNAP_F), A, N, Q))
    qi = np.arange(Q)[None, None, :]
    for fi in range(len(SNAP_F)):
        Uc = dyn["Ucum"][fi][:, si][qi, iu_w]                          # (A,N,Q)
        V = dyn["V"][fi][:, si][qi, iu_w]                              # (A,N,Q,d)
        th2 = 2.0 * W[:, None] / lam[None, None]                       # (A,1,Q,d)
        Ed2 = th2 * np.exp(-2.0 * r[None, None] * Uc[..., None]) + np.asarray(nus)[None, :, None, None] * V
        g2 = lam[None, None] ** 2 * Ed2
        snr[fi] = g2.sum(-1) / np.asarray(nus)[None, :, None]
        x = np.log(lam[:, jj])                                         # (Q,J)
        y = np.log(g2[..., jj])
        xm = x - x.mean(-1, keepdims=True)
        gam[fi] = ((y - y.mean(-1, keepdims=True)) * xm[None, None]).sum(-1) / (xm ** 2).sum(-1)[None, None]
    return snr / snr[0], gam


def evaluate(qs, p, d, T, W, nus):
    """Tuned risk per schedule, gaps vs linear (%), tuned-u ratios, observables on WSD50."""
    t0 = time.time()
    dyn = dynamics(qs, p, d, T)
    R = risk_curves(dyn, W, nus)                                       # (A,N,Q,S,U)
    Rm, iu, edge = tune(R)                                             # (A,N,Q,S)
    il = SCHEDS.index("lin")
    gaps = 100.0 * (Rm / Rm[..., il:il + 1] - 1.0)
    uratio = U_REL[iu] / U_REL[iu[..., il:il + 1]]
    snr, gam = observables(dyn, W, nus, iu[..., SCHEDS.index("wsd50")])
    return dict(Rm=Rm, gaps=gaps, edge=edge, uratio=uratio, snr=snr, gam=gam, sec=time.time() - t0)


def phase(p, d, T, qs=QS, ss=SS, nus=NUS):
    W = np.stack([np.stack([source_w(q, s, d) for q in qs]) for s in ss])     # (A=s, Q, d)
    return evaluate(qs, p, d, T, W, nus)


def toy_settings():
    """Knob-map settings with a theory analog: (name, q, W(d), nu multiplier vs G, T). Others have no analog."""
    q, b, d, T, k = TOY["q"], TOY["beta"], TOY["d"], TOY["T"], TOY["k"]
    sG = (q + b - 2) / q
    wG = source_w(q, sG, d)
    wb1 = source_w(q, (q - 1.0 - 2) / q, d)
    out = [("G", q, wG, 1.0, T)]
    for a in (1.0, 2.0):
        out.append((f"a{a:g}", a, source_w(a, (a + b - 2) / a, d), KL0["G"] / KL0[f"a{a:g}"], T))
    out.append(("b-1", q, wb1, KL0["G"] / KL0["b-1"], T))
    out.append(("b0.5", q, source_w(q, (q + 0.5 - 2) / q, d), KL0["G"] / KL0["b0.5"], T))
    out += [("m32", q, wG, 4.0, T), ("m512", q, wG, 0.25, T)]
    out += [("N72k", q, wG, 1.0, 562), ("N288k", q, wG, 1.0, 2250)]
    out += [("tau1", q, wG, 0.02, T), ("tau4", q, wG, 3.0, T)]
    out += [("al0.5", q, 0.5 * wG + 0.5 * top_w(d, k), 1.0, T), ("al1", q, top_w(d, k), 1.0, T)]
    out += [("ff0.3", q, 0.7 * top_w(d, k) + 0.3 * wb1, 1.0, T), ("ff0.7", q, 0.3 * top_w(d, k) + 0.7 * wb1, 1.0, T)]
    return out


def main_grid(args):
    out = {}
    torch.set_num_threads(args.threads)
    t0 = time.time()
    # 1. phase diagram, sign update, toy size (d 256) and LLM-like size (d 2048), B128 horizon
    for tag, p, d, T in (("sign_d256_T1125", 0.5, 256, 1125), ("sign_d2048_T1125", 0.5, 2048, 1125),
                         ("sign_d2048_T9000", 0.5, 2048, 9000), ("sgd_d256_T1125", 0.0, 256, 1125),
                         ("sign_d256_T9000", 0.5, 256, 9000)):
        if args.only and tag not in args.only:
            continue
        nus = NUS if "T9000" not in tag else tuple(8.0 * np.asarray(NUS))     # B16 at fixed tokens: nu x 8
        ev = phase(p, d, T, nus=nus)
        out[tag] = dict(p=p, d=d, T=T, qs=QS, ss=SS, nus=list(nus), **{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                                      for k, v in ev.items()})
        print(f"{tag}: {ev['sec']:.0f}s  edge frac {ev['edge'].mean():.3f}", flush=True)
    # 2. toy settings: nu multiplier applied to a nu_G grid
    if not args.only or "toy" in args.only:
        nuG = 10.0 ** np.arange(-6.0, 1.01, 0.25)
        sets = toy_settings()
        toy = {}
        for (q, T) in sorted({(s[1], s[4]) for s in sets}):
            group = [s for s in sets if s[1] == q and s[4] == T]
            for s in group:
                ev = evaluate((q,), 0.5, TOY["d"], T, s[2][None, None, :], nuG * s[3])
                sel = lambda k, v: v[:, 0, :, 0] if k in ("snr", "gam") else v[0, :, 0]   # (F,A,N,Q) vs (A,N,Q,S)
                toy[s[0]] = dict(q=q, T=T, mult=s[3], nuG=nuG.tolist(),
                                 **{k: (sel(k, v).tolist() if isinstance(v, np.ndarray) else v) for k, v in ev.items()})
        out["toy" + args.suffix] = toy
        print(f"toy: {time.time() - t0:.0f}s", flush=True)
    path = os.path.join(OUT, args.out)
    prev = json.load(open(path)) if os.path.exists(path) else {}
    prev.update(out)
    json.dump(prev, open(path, "w"))
    print("wrote", path, f"{time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------------------------------
# Toy moves vs G from results/lora_teacher_ce/knobmap_summary.txt ("Knob -> observable: move relative to G"), in
# Δ/KL percentage points: (WSD50-lin 1s, cos-lin 1s, cos-lin wh). 3-seed rows (CONFIRMATIONS block) where they exist.
TOY_MOVES = {
    "a1": (+0.24, -0.17, -0.14, "1 seed"), "a2": (-0.15, +0.16, +0.26, "3 seeds"),
    "b-1": (-0.57, -1.87, -0.94, "3 seeds"), "b0.5": (+0.11, +0.13, +0.15, "1 seed"),
    "m32": (+0.37, +0.06, +0.21, "1 seed"), "m512": (-0.18, -0.11, +0.01, "1 seed"),
    "N72k": (-0.04, +0.17, +0.09, "1 seed"), "N288k": (+0.07, -0.06, -0.08, "1 seed"),
    "tau1": (+3.31, -9.05, -9.27, "1 seed"), "tau4": (+0.01, +0.15, +0.19, "1 seed"),
    "al0.5": (+0.13, +0.06, +0.15, "1 seed"), "al1": (+0.15, +0.05, +0.13, "1 seed"),
    "ff0.3": (+0.34, -0.08, -0.09, "1 seed"), "ff0.7": (+0.18, -0.10, -0.02, "1 seed"),
}
TOY_G = dict(wsd=+0.12, cos1s=-0.17, coswh=-0.19, quadwh=-0.14, snr025=0.126, snr1=0.007)   # 3-seed G / scorecard T1,T4
TOY_NOISE_PP = 0.10          # paired seed sd of a gap at G is 0.04-0.15 pp (toy_models.md F22)
NO_ANALOG = "k*, zipf, output exponent, depth L4: no analog in diagonal linear regression"
LLM = dict(wsd=-0.473, cos=+1.26, quad=+2.06, snr025=0.156, snr1=0.0774, gamma=1.02)


def _load():
    d = {}
    for f in sorted(os.listdir(OUT)):
        if f.startswith("theory_") and f.endswith(".json") and f != "theory_grid_test.json":
            d.update(json.load(open(os.path.join(OUT, f))))
    return d


def _interp_lognu(nus, y, x):
    return float(np.interp(np.log(x), np.log(nus), y))


def _sign_cross(nus, y):
    """log10 nu where y changes sign (first crossing, linear in log nu); None if no crossing."""
    lx = np.log10(nus)
    for i in range(len(y) - 1):
        if y[i] == 0 or (y[i] > 0) != (y[i + 1] > 0):
            return lx[i] + (lx[i + 1] - lx[i]) * y[i] / (y[i] - y[i + 1]) if y[i] != y[i + 1] else lx[i]
    return None


def phase_tables(D, tag, lines, nu_cols=(-6, -4, -3, -2, -1, 0, 1)):
    P = D[tag]
    g, e, nus = np.array(P["gaps"]), np.array(P["edge"]), np.array(P["nus"])
    qs, ss = P["qs"], P["ss"]
    nu0 = np.log10(nus / (8.0 if "T9000" in tag else 1.0))
    lines.append(f"### {tag}: p = {P['p']} ({'sign' if P['p'] == 0.5 else 'SGD'}), d = {P['d']}, T = {P['T']}")
    lines.append("Phase boundaries: log10 nu where WSD50-lin / cos-lin change sign (scan from low nu; '-' = no change in "
                 "the grid, then the sign held over the whole grid is given; cells whose tuned lr sits at the cap are "
                 "excluded from the scan).")
    lines.append("  s \\ q   " + "".join(f"{q:>17g}" for q in qs))
    for ai, s in enumerate(ss):
        row = []
        for qi in range(len(qs)):
            ok = ~e[ai, :, qi, :3].any(-1)
            cells = []
            for si in (1, 2):
                y = g[ai, ok, qi, si]
                c = _sign_cross(nus[ok], y) if ok.sum() > 1 else None
                if c is not None:
                    c -= math.log10(8.0) if "T9000" in tag else 0.0
                cells.append(f"{c:+.1f}" if c is not None else ("all+" if (y > 0).all() else "all-") if len(y) else "n/a")
            row.append(f"{cells[0]:>8}/{cells[1]:<8}")
        lines.append(f"  {s:+5.2f}   " + "".join(f"{r:>17}" for r in row))
    lines.append("Gap magnitudes, % of the tuned-linear final excess risk, 'WSD50-lin / cos-lin / quad-lin' ('!' = some "
                 "tuned lr at the cap or the grid floor):")
    for qi, q in enumerate(qs):
        lines.append(f"  q = {q:g}   " + "".join(f"{'log nu ' + format(c, '+d'):>22}" for c in nu_cols))
        for ai, s in enumerate(ss):
            cells = []
            for c in nu_cols:
                n = int(np.argmin(np.abs(nu0 - c)))
                cells.append(f"{g[ai, n, qi, 1]:+6.1f}/{g[ai, n, qi, 2]:+5.1f}/{g[ai, n, qi, 3]:+6.1f}"
                             + ("!" if e[ai, n, qi].any() else " "))
            lines.append(f"   s {s:+5.2f} " + "".join(f"{x:>22}" for x in cells))
    lines.append("")


def toy_section(D, lines, key="toy"):
    T = D[key]
    G = T["G"]
    nuG = np.array(G["nuG"])
    snr = np.array(G["snr"])            # (F, N)
    gaps = np.array(G["gaps"])          # (N, S)
    # calibrate nu_G on the toy's SNR shape at the end, SNR(1)/SNR(0.1) = 0.007 (log-interp; monotone check)
    y = np.log(snr[-1])
    order = np.argsort(y)
    lnuG = float(np.interp(np.log(TOY_G["snr1"]), y[order], np.log(nuG)[order]))
    nu_c = math.exp(lnuG)
    mono = bool(np.all(np.diff(y) > 0) or np.all(np.diff(y) < 0))
    lines.append(f"## 3. Toy validation [{key}: cap r_max u_peak <= {10 if key.endswith('cap10') else 1}] (CE toy sweep G and the knob map; no new toy runs)")
    lines.append(f"Map: q = a, s = (a + beta - 2)/a, d = d_in = 256, T = N/128; G -> q 1.5, s {(1.5 + 0.15 - 2) / 1.5:+.3f}.")
    lines.append("nu (noise per step / initial excess) is not observable directly. It is calibrated ONCE on G from the "
                 "toy's own SNR shape on the tuned WSD50 trajectory,")
    lines.append(f"SNR(1)/SNR(0.1) = {TOY_G['snr1']} -> log10 nu_G = {lnuG / math.log(10):+.2f} (theory SNR(1)/SNR(0.1) "
                 f"monotone in nu over the grid: {mono}).")
    lines.append("Knob -> theory parameters: a -> q (and s through beta fixed); beta -> s; nu x KL0(G)/KL0(knob) for a, beta "
                 "(same noise, different initial excess); m -> nu x 128/m (examples per step);")
    lines.append("N -> T = N/128; tau_max 1 -> nu x 0.02 (realizable teacher), 4 -> nu x 3 (heuristic: direction only); "
                 "align -> source mixed toward the top-16 modes (w = (1-x) w_G + x top16, x 0.5 / 1);")
    lines.append("two-part teacher ff -> w = (1-f) top16 + f w(beta=-1). " + NO_ANALOG + ".")
    lines.append("")
    lines.append(f"G at the calibrated nu: theory WSD50-lin {_interp_lognu(nuG, gaps[:, 1], nu_c):+.2f}%, "
                 f"cos-lin {_interp_lognu(nuG, gaps[:, 2], nu_c):+.2f}%, quad-lin {_interp_lognu(nuG, gaps[:, 3], nu_c):+.2f}% "
                 f"(of excess) ; SNR(0.25)/SNR(0.1) {math.exp(_interp_lognu(nuG, np.log(snr[1]), nu_c)):.3f} "
                 f"(toy {TOY_G['snr025']}); tuned lr ratio WSD/lin {_interp_lognu(nuG, np.array(G['uratio'])[:, 1], nu_c):.2f} "
                 f"(toy 0.5041/0.71 = 0.71), cos/lin {_interp_lognu(nuG, np.array(G['uratio'])[:, 2], nu_c):.2f} (toy 1.00)")
    lines.append(f"toy G (3 seeds, Δ/KL): WSD50-lin {TOY_G['wsd']:+.2f}%, cos-lin {TOY_G['cos1s']:+.2f}% (1s) / "
                 f"{TOY_G['coswh']:+.2f}% (wh), quad-lin {TOY_G['quadwh']:+.2f}% (wh).")
    lines.append("Units differ: theory % of EXCESS risk, toy % of KL, most of which is irreducible at G (tau = 1 drives KL "
                 "0.124 -> 0.003), so compare signs and directions, not sizes.")
    lines.append("")
    lines.append("Direction of the move from G (theory at nu_G x mult; toy from the knob map, Δ/KL pp; toy moves with "
                 f"|x| < {TOY_NOISE_PP} pp are within seed noise and scored '~'):")
    hdr = f"  {'knob':<7}{'theory dW':>10}{'toy dW':>9}{'agree':>7}   {'theory dC':>10}{'toy dC 1s':>10}{'toy dC wh':>10}{'agree(1s/wh)':>14}  {'toy seeds':<9} theory params"
    lines.append(hdr)
    gW = _interp_lognu(nuG, gaps[:, 1], nu_c)
    gC = _interp_lognu(nuG, gaps[:, 2], nu_c)
    score = {"W": [0, 0], "C1": [0, 0], "Cw": [0, 0]}

    def agree(th, toy, key):
        if abs(toy) < TOY_NOISE_PP:
            return "~"
        score[key][1] += 1
        if (th > 0) == (toy > 0):
            score[key][0] += 1
            return "yes"
        return "NO"

    for name, (tw, tc1, tcw, seeds) in TOY_MOVES.items():
        S = T[name]
        nus_k = np.array(S["nuG"]) * S["mult"]
        gk = np.array(S["gaps"])
        dW = _interp_lognu(nus_k, gk[:, 1], nu_c * S["mult"]) - gW
        dC = _interp_lognu(nus_k, gk[:, 2], nu_c * S["mult"]) - gC
        a1, a2, a3 = agree(dW, tw, "W"), agree(dC, tc1, "C1"), agree(dC, tcw, "Cw")
        lines.append(f"  {name:<7}{dW:>+10.2f}{tw:>+9.2f}{a1:>7}   {dC:>+10.2f}{tc1:>+10.2f}{tcw:>+10.2f}{a2 + '/' + a3:>14}  "
                     f"{seeds:<9} q {S['q']:g}, T {S['T']}, nu x {S['mult']:.3g}")
    lines.append(f"  agreement (toy moves outside seed noise): WSD50-lin {score['W'][0]}/{score['W'][1]}, "
                 f"cos-lin {score['C1'][0]}/{score['C1'][1]} (1s), {score['Cw'][0]}/{score['Cw'][1]} (wh)")
    lines.append("")
    return lnuG


def llm_section(D, lines, d=2048, traj=True):
    P = D[f"sign_d{d}_T1125"]
    t16 = f"sign_d{d}_T9000" if f"sign_d{d}_T9000" in D else "sign_d256_T9000"
    P16 = D[t16]
    g, e, R = np.array(P["gaps"]), np.array(P["edge"]), np.array(P["Rm"])
    snr, gam = np.array(P["snr"]), np.array(P["gam"])
    g16, e16 = np.array(P16["gaps"]), np.array(P16["edge"])
    nus, qs, ss = np.array(P["nus"]), P["qs"], P["ss"]
    order = (g[..., 1] < 0) & (g[..., 2] > 0) & (g[..., 3] > g[..., 2]) & ~e[..., :].any(-1)
    snr_ok = (np.abs(np.log(snr[1] / LLM["snr025"])) < math.log(2)) & (np.abs(np.log(snr[3] / LLM["snr1"])) < math.log(2))
    gmean = gam[1:].mean(0)
    gam_ok = np.abs(gmean - LLM["gamma"]) < 0.3
    same16 = d == 256 or t16.startswith(f"sign_d{d}")
    lines.append(f"### d = {d} (B128: T 1125; B16: nu x 8, T 9000 from {t16})")
    lines.append(f"cells (s x nu x q = {g.shape[0]} x {g.shape[1]} x {g.shape[2]}): (i) {int(order.sum())}, (i)+(ii) "
                 f"{int((order & snr_ok).sum())}, (i)+(iii) {int((order & gam_ok).sum())}, all three {int((order & snr_ok & gam_ok).sum())}")
    lines.append(f"remaining excess R_lin(T)/E0 over (i) cells: 10/50/90% = "
                 + "/".join(f"{x:.3f}" for x in np.percentile(R[..., 0][order], [10, 50, 90]))
                 + (f"; over (i)+(ii): " + "/".join(f"{x:.3f}" for x in np.percentile(R[..., 0][order & snr_ok], [0, 50, 100]))
                    if (order & snr_ok).any() else ""))
    if same16:
        v = g16[..., 1][order]
        lines.append(f"B16 (sign law) over the (i) cells: WSD50-lin < 0 in {int((v < 0).sum())}/{len(v)}, max |B16 - B128| "
                     f"{np.abs(g16[..., 1][order] - g[..., 1][order]).max():.3f} pp (the batch symmetry, see theory_b16_prediction.txt)")
    lines.append("Region of (i) [log10 nu range per (q, s); '.' = none]:")
    lines.append("  s \\ q " + "".join(f"{q:>13g}" for q in qs))
    for ai, s_ in enumerate(ss):
        row = []
        for qi in range(len(qs)):
            idx = np.flatnonzero(order[ai, :, qi])
            row.append(f"{np.log10(nus[idx[0]]):+.1f}..{np.log10(nus[idx[-1]]):+.1f}" if len(idx) else ".")
        lines.append(f"  {s_:+5.2f} " + "".join(f"{r:>13}" for r in row))
    lines.append("Cells meeting (i)+(ii) (gaps in % of excess; gamma = mean tilt over f 0.25/0.5/1; traj = WSD50-lin at f 0.667 "
                 "over f 1, LLM B128 +0.0032/-0.0016 = -2.0; uW/uL = tuned peak ratio, LLM 0.2/0.34 = 0.59):")
    lines.append(f"  {'q':>4}{'s':>7}{'log nu':>8}{'W-l':>7}{'c-l':>7}{'qd-l':>7}{'R/E0':>7}{'SNR.25':>8}{'SNR1':>7}{'gamma':>7}"
                 f"{'B16 W-l':>9}{'traj':>7}{'uW/uL':>7}")
    for ai, s_ in enumerate(ss):
        for n in range(len(nus)):
            for qi, q in enumerate(qs):
                if order[ai, n, qi] and snr_ok[ai, n, qi]:
                    tr = ur = float("nan")
                    if traj:
                        gt, ur = gap_trajectory(q, s_, nus[n], d=d)
                        tr = gt[1] / gt[-1]
                    lines.append(f"  {q:>4g}{s_:>+7.2f}{np.log10(nus[n]):>+8.1f}{g[ai, n, qi, 1]:>+7.2f}{g[ai, n, qi, 2]:>+7.2f}"
                                 f"{g[ai, n, qi, 3]:>+7.2f}{R[ai, n, qi, 0]:>7.3f}{snr[1, ai, n, qi]:>8.3f}{snr[3, ai, n, qi]:>7.3f}"
                                 f"{gmean[ai, n, qi]:>7.2f}{g16[ai, n, qi, 1]:>+9.2f}{tr:>+7.2f}{ur:>7.2f}")
    gi = np.argwhere(gam_ok & ~e.any(-1))
    if len(gi):
        mags = np.abs(g[..., 1:])[gam_ok & ~e.any(-1)].max(-1)
        lines.append(f"Cells with gamma within 0.3 of 1.02 (no cap): {len(gi)}; their largest |gap| median {np.median(mags):.2f}% "
                     f"(max {mags.max():.2f}%); s values {sorted(set(ss[a] for a, _, _ in gi))}, q values "
                     f"{sorted(set(qs[q_] for _, _, q_ in gi))}.")
    return dict(order=order, snr_ok=snr_ok, gam_ok=gam_ok)


TRAJ_F = (0.5, 0.667, 0.75, 0.875, 1.0)


def gap_trajectory(q, s, nu, d=2048, T=1125, p=0.5, scheds=("lin", "wsd50")):
    """WSD50-lin risk gap along the run (each arm at its END-tuned peak u), at TRAJ_F; returns (gap (F,) in units of
    the tuned-linear final excess, u_wsd/u_lin). Single cell, numpy."""
    lam = spectrum(q, d)
    r, nw = lam ** (1 - p), lam ** (1 - 2 * p)
    u = U_REL * CAP[0] / r.max()
    w = source_w(q, s, d)
    th2 = 2 * w / lam
    f = np.stack([sched(x, T) for x in scheds])
    v = np.zeros((len(scheds), len(u), d))
    Uc = np.zeros((len(scheds), len(u)))
    snaps = {int(round(fr * T)): i for i, fr in enumerate(TRAJ_F)}
    R = np.zeros((len(TRAJ_F), len(scheds), len(u)))
    for k in range(T):
        step = u[None, :] * f[:, k, None]
        x = r[None, None, :] * step[..., None]
        v = v * np.exp(-2 * x) + step[..., None] ** 2 * nw * np.where(x > 1e-12, -np.expm1(-2 * x) / np.maximum(2 * x, 1e-300), 1.0)
        Uc += step
        if k + 1 in snaps:
            R[snaps[k + 1]] = (0.5 * lam * th2 * np.exp(-2 * r * Uc[..., None])).sum(-1) + nu * 0.5 * (lam * v).sum(-1)
    iu = R[-1].argmin(-1)
    traj = R[:, np.arange(len(scheds)), iu]                         # (F, S)
    return (traj[:, 1] - traj[:, 0]) / traj[-1, 0], u[iu[1]] / u[iu[0]]


def b16_cells(D, tag128, tag16):
    """Per (q, s, nu) meeting LLM criteria (i)+(ii) at B128: the B16 (nu x 8, T 9000) WSD50-lin gap."""
    P, P16 = D[tag128], D[tag16]
    g, e, snr = np.array(P["gaps"]), np.array(P["edge"]), np.array(P["snr"])
    g16, e16 = np.array(P16["gaps"]), np.array(P16["edge"])
    order = (g[..., 1] < 0) & (g[..., 2] > 0) & (g[..., 3] > g[..., 2]) & ~e.any(-1)
    snr_ok = (np.abs(np.log(snr[1] / LLM["snr025"])) < math.log(2)) & (np.abs(np.log(snr[3] / LLM["snr1"])) < math.log(2))
    return order, snr_ok, g16[..., 1], e16.any(-1), g[..., 1]


def main_report(args):
    D = _load()
    L = ["# lr-schedule ranking from FSL THEORY for a normalized (sign-like) update: phase diagram, toy validation, LLM",
         "# placement, B16 prediction. Driver: scripts/analysis/schedule_fsl_theory.py grid (CPU, genx) / report;",
         "# grids results/schedule_fsl/theory_*.json. Theory, not a fit: the only calibrated number is the toy's nu_G (sec. 3).",
         "",
         "## Takeaways (numbers from the tables below)",
         "1. One axis sets the ranking: what limits the END of the run. Noise-floor-limited (the tuned run has learned what",
         "   it can; low nu = noise per step / initial excess, or long T): WSD50 loses to linear by a near-constant",
         "   +13..17% of excess, and cosine / (1-t/T)^2 beat linear for q <= 1.5. Progress-limited (a large unlearned",
         "   residual at T; high nu or short T): WSD50 beats linear (more lr area) and cos, quad lose. Larger s (target",
         "   energy on fast modes) at small q, and a longer unlearnable tail (larger d), move the crossover to lower nu.",
         "   Only nu/T matters at fixed (q, s, d): B at fixed tokens is an exact symmetry below the critical batch.",
         "2. Toy: calibrating nu on G's SNR end-shape alone reproduces G's other SNR point (0.132 vs 0.126), its tuned-lr",
         "   ratios (WSD/lin 0.68 vs 0.71, cos/lin 1.08 vs 1.00) and all three gap signs (WSD +, cos -, quad -). G is deep",
         "   on the noise-floor side (remaining excess R_T/E0 ~ 4e-6). Knob directions: cos-lin agrees 7/9 (8/9 with cap 1);",
         "   WSD50-lin agrees 2/11: the theory's WSD gap is flat on that side, so it does not resolve the toy's 0.1-0.6 pp",
         "   WSD moves.",
         "3. LLM: its B128 ranking and SNR shape put it on the progress-limited side, q ~ 1-1.5, s ~ 0.25-0.5, ending with",
         "   ~4-23% of the reducible excess unlearned, tuned-lr ratio WSD/lin 0.63-0.71 (LLM 0.59), and WSD50 behind",
         "   mid-decay but ahead at the end (as measured). The theory does NOT reproduce gamma_A = 1.02 there (1.4-1.8);",
         "   cells with gamma ~ 1 rank WSD50 last. DiMuon (linear wins at both batches) is on the noise-floor side.",
         "4. B16 prediction (theory_b16_prediction.txt, committed before the jobs finished): WSD50 - lin NEGATIVE, as at",
         "   B128 (symmetry; 101/107 d2048 and 43/44 d256 LLM-ranked cells keep the sign, |B16 - B128| <= 0.07 pp); point",
         "   -0.0016 nats, 80% [-0.004, +0.002], P ~ 0.6 because the B16 lr grid misplaces WSD by ~13% (cost ~1% of excess).",
         "5. Moving the toy: it needs nu/T up by ~5 decades (sec. 5): smaller teacher delta (E0 down), fewer examples per",
         "   step, larger s; e.g. a 1.25, beta 1.4 (s 0.52), delta_scale 0.3 -> 0.003, m 16. No knob fixes gamma.",
         ""]
    L += ["## 1. The functional (sources read: docs/papers/schedloss_2611.16560.txt, schedopt_2610.16518.txt, "
          "lora_playground/fsl_fit.py)",
          "SignSGD, Wang/Li/.../Wu 2026 (arXiv:2611.16560): PLK regression, H = diag(lambda), lambda_j ~ j^-q (capacity q),",
          "  lambda_j |theta*_j|^2 ~ j^-(1+s q) (source s) (Assumption 2.3), label noise sigma ~ 1 (2.1), curvature-aligned",
          "  noise Sigma ~ H (2.5), batch B. Intrinsic time t = sqrt(B) sum_k eta_k, noise intensity n_B = eta / sqrt(B)",
          "  per unit t (Sec. 2.2, SDE eq. 2). Theorem 3.1, eq. (3)-(4):",
          "      E[E(theta_t)] ~ S(t) + int_0^t K(t - tau) n_B(tau) dtau,   S(t) ~ t^-2s,  K(t) ~ t^-(2 - 2/q);",
          "  discrete form eq. (7): L_k = L_inf + C_S (A_S + t_k)^-alpha + C_K sum_j (A_K + t_k - t_j)^-nu eta_j^2.",
          "  Mechanism (Sec. 6, eq. 10-11): noise-induced preconditioning, rho_j = c lambda_j / a_j ~ sqrt(lambda_j), unit",
          "  sign-noise variance; S(t) = 1/2 sum lambda_j theta*_j^2 e^{-2 rho_j t}, K(t) = 1/2 sum lambda_j e^{-2 rho_j t}.",
          "SGD (Li et al. 2025, quoted in the same paper Sec. 3 table): t = sum eta, n_B = eta/B, S ~ t^-s, K ~ t^-(2 - 1/q).",
          "  Colomban/Bach/Schaipp 2026 (arXiv:2610.16518, SGD only, Slock's model): exact risk Thm 3.1 eq. (7)-(9);",
          "  tuned-lr asymptotics Table 1-3, eq. (17): R ~ C_B gamma^-w T^-w + C_V gamma^v T^-r, w = (alpha+beta-1)/alpha;",
          "  WSD of any cooldown fraction c has the same T-exponent, c only sets the constant, minimized at c = 1 (linear)",
          "  (Corollary 5.2); for alpha > 2 linear is not optimal among all schedules, a polynomial cooldown with",
          "  delta > alpha - 1 is better (Sec. 7-8). Their (alpha, beta_C) = (q, 1 + s q - q), so w = s.",
          "Equivalence used here: sign(q, s) has the same per-mode dynamics as SGD(q/2, 2s) in its own intrinsic time",
          "  (rates sqrt(lambda), risk weight lambda = rate^2), so Colomban's alpha = q/2: alpha > 2 <-> q > 4.",
          "fsl_fit.py form (Liu et al. eq. E.1): L = L_inf + C1 (B1 + t)^-a1 + C2 sum (B2 + t - t_j)^-a2 r_j^2, so",
          "  theory -> fit: a1 = 2s, a2 = 2 - 2/q (sign); a1 = s, a2 = 2 - 1/q (SGD); a2 is in (0, 2) for any q > 1.",
          "  The earlier direct fits (mfro_nystrom_summary.txt) put the LLM at a2 1.38 / a1 0.18 (ms750: q 3.2, s 0.09 under",
          "  the sign map) and the toy at a2 = 8 (bound), outside the theory's range: the toy fit is not a theory point.",
          "Evaluated here exactly per mode (finite d, no asymptotics) for 4 schedules, peak lr tuned per schedule:",
          "  u_k = kappa sqrt(B) eta_k, w_j ∝ j^-(1+sq) (sum 1), R/E0 = sum_j w_j e^{-2 r_j U_T} + nu 1/2 sum_j lambda_j V_j,",
          "  V_j <- V_j e^{-2x} + (u f_k)^2 (1 - e^{-2x})/(2x), x = r_j u f_k, r_j = sqrt(lambda_j) (sign) | lambda_j (SGD,",
          "  noise weight lambda_j), lambda normalized to mean 1; nu = sigma^2/(c^2 B E0) is the ONE noise knob: noise per",
          "  step relative to the initial excess. Sign law at fixed tokens: B16 = nu x 8, T x 8. Peak u on an 81-point",
          "  log grid over 4 decades below the cap r_max u <= 1 (parabolic refine in log u).",
          "Schedules (as the toy and the LLM): lin 1 - k/T; wsd50 1 then linear to 0 over the last 50%; cos (1 + cos pi k/T)/2;",
          "  quad (1 - k/T)^2. Gaps = (R*_sched - R*_lin) / R*_lin in % of EXCESS risk.",
          "Toy map (scripts/toy/lora_teacher_ce.py make_problem): lambda_i = i^-a / mean (q = a); teacher coefficient along",
          "  Sigma_x's eigenbasis ∝ i^((1-beta)/2), so w_i ∝ i^(-a + 1 - beta) and s = (a + beta - 2)/a; d = d_in = 256.",
          "  Sweep G (a 1.5, beta 0.15): s = -0.233 (target energy per mode decays only as i^-0.65).",
          ""]
    L += ["## 2. Phase diagram, sign update",
          "Reading: the gap's sign is set by WHAT LIMITS THE END OF THE RUN.",
          "  noise-floor-limited (low nu: the tuned run learns what it can and the final risk is the lr-set noise floor):",
          "    WSD50 loses to linear by a near-constant ~+13..17% of excess (Colomban: cooldown length sets only the",
          "    constant, linear optimal), cos and quad beat linear (longer low-lr tail; quad most) once q is not tiny.",
          "  progress-limited (high nu: the tuned lr is small, the run ends far from the floor, a large unlearned residual):",
          "    WSD50 beats linear (more area under the lr, 0.75 vs 0.5), cos and quad lose (less area) -> the LLM's ranking.",
          "  The crossover nu moves down (WSD wins earlier) for larger s at small q and for larger d (more unlearnable",
          "  tail); for q >= 2.5 and s <= -0.5 almost nothing is learned and every gap is ~0.", ""]
    for tag in ("sign_d256_T1125", "sign_d2048_T1125"):
        if tag in D:
            phase_tables(D, tag, L)
    if "sgd_d256_T1125" in D:
        L.append("SGD contrast (p = 0; most low-nu cells are at the cap, see '!'):")
        phase_tables(D, "sgd_d256_T1125", L, nu_cols=(-3, -2, -1, 0, 1))
    lnuG = toy_section(D, L, "toy_cap10" if "toy_cap10" in D else "toy")
    if "toy_cap10" in D:
        L.append("(The same table with the cap at 1 has a2 and N72k at the cap at nu_G, giving -105 / -57 pp WSD moves; with "
                 "the cap at 10 no toy cell is at the cap. Cos-lin agreement 8/9 at cap 1, 7/9 at cap 10.)")
        L.append("")
    L.append("## 4. Where the LLM sits (sign update; the LLM's d is unknown, so d = 256 and d = 2048 are both shown)")
    L.append(f"LLM facts used: B128 ranking WSD50 < lin < cos < quad (Δ/CE {LLM['wsd']:+.2f}% / {LLM['cos']:+.2f}% / "
             f">= {LLM['quad']:+.2f}%); SNR(f)/SNR(0.1) on WSD50 {LLM['snr025']} at f 0.25, {LLM['snr1']} at f 1; "
             f"input-side gradient tilt gamma_A {LLM['gamma']}; DiMuon prefers linear at B16 and B128.")
    L.append("Criteria: (i) ranking WSD50<lin<cos<quad, no tuned lr at cap; (ii) both SNR-shape values within 2x; "
             "(iii) gamma (mean over f 0.25, 0.5, 1) within 0.3 of 1.02.")
    for d in (256, 2048):
        if f"sign_d{d}_T1125" in D:
            llm_section(D, L, d=d, traj=not args.no_traj)
            L.append("")
    # section 5: what moves the toy into the region
    G = D["toy_cap10" if "toy_cap10" in D else "toy"]
    L.append("## 5. Moving the toy into the LLM's region")
    for name in ("G", "a1", "b0.5"):
        S = G[name]
        nus_k = np.array(S["nuG"]) * S["mult"]
        gk = np.array(S["gaps"])
        okk = ~np.array(S["edge"])[:, :3].any(-1)
        cw = _sign_cross(nus_k[okk], gk[okk, 1])
        cc = _sign_cross(nus_k[okk], gk[okk, 2])
        Rl = np.array(S["Rm"])[:, 0]
        L.append(f"  {name:<5} (q {S['q']:g}): WSD50-lin turns negative at log10 nu = {cw if cw is None else round(cw, 2)}, "
                 f"cos-lin turns positive at {cc if cc is None else round(cc, 2)}; at nu_G x mult (log "
                 f"{lnuG / math.log(10) + math.log10(S['mult']):+.2f}) R_lin/E0 = "
                 f"{math.exp(_interp_lognu(nus_k, np.log(Rl), math.exp(lnuG) * S['mult'])):.1e}")
    L += ["  Region (i)+(ii) needs R_lin/E0 ~ 0.04-0.23 (sec. 4), i.e. nu about 5-6 decades above nu_G at G's (q, s), or",
          "  ~5 decades at q 1.25, s 0.5 (d256 region: log nu 0..+1). Since only nu/T = sigma^2/(c^2 E0 x examples seen)",
          "  matters (batch at fixed tokens drops out), the toy knobs that move it are:",
          "    - teacher signal E0: delta_scale 0.3 -> 0.003 (KL0 ∝ delta^2 for a small delta -> nu x ~1e4; assumes the",
          "      gradient noise, set by tau_max and input sampling, does not scale with delta);",
          "    - examples per step m 128 -> 16 (nu x 8), or a shorter horizon N (nu/T, same lever);",
          "    - source s up and capacity q down: a 1.25 with beta 1.4 gives s = (1.25 + 1.4 - 2)/1.25 = 0.52;",
          "    - NOT batch B at fixed tokens (symmetry), and NOT a: with beta fixed, a 1 drops s to -0.85 (WSD never wins).",
          "  Recommended setting (theory, untested): a 1.25, beta 1.4, delta_scale 0.003, m 16, N 144k, B128 -> predicted",
          "  q 1.25, s 0.52, log nu ~ +0.0..+0.5 (in the region; gaps WSD50-lin ~ -0.5..-2%, cos-lin ~ +6%,",
          "  quad-lin ~ +12% of excess). It cannot match gamma_A ~ 1 (theory gamma 1.4-1.8 in the region).",
          "  Do not trust sizes: the toy's KL is mostly irreducible at G, so its Δ/KL gaps are ~1/30-1/100 of the",
          "  theory's %-of-excess gaps; signs and directions are the comparable quantities."]
    print("\n".join(L))
    path = os.path.join(OUT, "theory_phase_summary.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grid", "report"])
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default="theory_grid.json")
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--no_traj", action="store_true")
    ap.add_argument("--suffix", default="", help="key suffix for the toy block (e.g. _cap10)")
    a = ap.parse_args()
    CAP[0] = a.cap
    if a.cmd == "grid":
        main_grid(a)
    else:
        main_report(a)
