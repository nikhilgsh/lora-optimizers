"""theta ladder and cand-vs-polon from the matched states: model final-loss difference = noise + head signal.

Noise term (results/delta_traj/traj.py noise_traj, spectrum fixed at the state): per cross-fit SLQ node (lambda, w) of
k64_{arm}_s{step}_{metric}_p{seed}.json, z = zfac * lambda (zfac from that state's lr; the run IS lr 0.12 / Nesterov, so
c = 1), exact EMA-Nesterov recursion over the linear schedule, L_noise(T) = sum D w Cxx/2 / N_tok. Paired over probe seeds
(same Rademacher start vector for every metric at a state).
Signal term (traj.py signal_traj): head reservoir R0 = b cT/(2m) on directions tau >= 9 theta0, consumed at rate
2 BL omega s_p eta y tau / cT; per-module b_xf and m (pooled / median) from results/head_xf/{attn,mlp}.json; y[R] from the
state's fx file, normalised with the run's nu; contribution at T = remaining reservoir sum R0 exp(-Z(T)).
# SPLIT: n/a, re-evaluates cross-fit quadratures (Lanczos on GN A=[0,64), rule on B=[64,128)) and cross-fit head inputs already built on disjoint sets; selects nothing
usage: OMP_NUM_THREADS=4 python ladder.py
"""
import glob, importlib.util, json, math, os, re
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..")
_spec = importlib.util.spec_from_file_location("nm", os.path.join(R, "nonmyopic", "nm.py"))
nm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(nm)

T, BETA, M_STEPS = 9000, 0.9, 20
NU = 0.0706                                   # ema_nesterov_noise_factor(0.9); both matched runs use Nesterov
eta = 1 - np.arange(T) / T
WT_FX = "/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full"
THETA_POLON = 1e-4


def load_rules(arm, step):
    rules, meta = {}, {}
    for f in sorted(glob.glob(os.path.join(HERE, f"k64_{arm}_s{step}_*_p*.json"))):
        if f.endswith("_dry.json"):
            continue
        r = json.load(open(f))
        for p in r["probes"]:
            e, U = np.linalg.eigh(np.array(p["TB"])[:M_STEPS, :M_STEPS])
            rules[(r["metric"], p["seed"])] = (np.clip(e, 0, None), U[0] ** 2)
            meta[r["metric"]] = r
    return rules, meta


def noise_final(lam, w, D, ntok, zfac, sel=None):
    """EMA-Nesterov recursion at T (traj.py noise_traj, n = 1 throughout), and the no-momentum closed form."""
    z = zfac * lam; S1 = eta.sum()
    Cxx = np.zeros_like(z); Cxm = np.zeros_like(z); Cmm = np.zeros_like(z)
    b = BETA; b2 = b * b
    for t in range(T):
        q = z * eta[t] / (2 * S1)
        a, bm, bx, c_ = 1 - q * (1 - b2), -q * b2, -q * (1 - b2), (1 - b)
        Cxx, Cxm, Cmm = (a * a * Cxx + 2 * a * bm * Cxm + bm * bm * Cmm + bx * bx,
                         a * c_ * Cxx + (a * b + bm * c_) * Cxm + bm * b * Cmm + bx * (1 - b),
                         c_ * c_ * Cxx + 2 * c_ * b * Cxm + b * b * Cmm + (1 - b) ** 2)
    per = D * w * 0.5 * Cxx / ntok
    if sel == "lo":
        return float(per[z < 1].sum())
    if sel == "hi":
        return float(per[z >= 1].sum())
    return float(per.sum())


def closed_form(lam, w, D, ntok, zfac, c1):
    z = zfac * lam
    return c1 / (8 * ntok) * float((D * w * nm.phi(z) * z ** 2).sum())


# ---------- head signal inputs (traj.py) ----------
NT, BL, OMEGA = 32768, 30, 0.79
S_T = np.array([0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 4500, 6000, 7500, 8500, 9000])
S_LN = np.array([0, 0, .196, .280, .342, .390, .432, .451, .477, .580, .593, .604, .586, .586])
per = {}
for f in ("attn.json", "mlp.json"):
    per.update(json.load(open(os.path.join(R, "head_xf", f)))["per_side"])
mods = sorted({v["module"] for v in per.values()})


def pool(vs):
    m = np.concatenate([np.asarray(v["m_head"]) for v in vs]); t = np.concatenate([np.asarray(v["tau_head"]) for v in vs])
    e = np.concatenate([np.asarray(v["step_energy_head"]) for v in vs])
    return {"m_harm": float((e * m * t).sum() / (e * t).sum()), "m_med": float(np.median(m)),
            "b_xf": sum(v["s2_xf"] for v in vs) / sum(v["n_xf"] for v in vs)}


P = {md: pool([v for v in per.values() if v["module"] == md]) for md in mods}
SIG_ROWS = {"pooled": lambda md: (P[md]["b_xf"], P[md]["m_harm"]), "median": lambda md: (P[md]["b_xf"], P[md]["m_med"])}


def signal_final(fx, step, metrics, bm):
    """Remaining head reservoir at T per metric (traj.py signal_traj at t = T, run's nu)."""
    names = fx["names"]; eta_s = 1 - step / T
    tb = np.arange(0, T, BL) + BL / 2; etab = 1 - tb / T
    s_rel = np.exp(np.interp(tb, S_T, S_LN) - np.interp(step, S_T, S_LN))
    out = {R_: 0.0 for R_ in metrics}
    for key, s in fx["side_stats"]["raw"].items():
        b, m = bm(names[key[0]].split(".")[-1])
        tau = s["tau"].double().numpy(); ok = tau > 0; tau = tau[ok]
        cT = s["r"] / NT; sp_peak = s["s_p"] / eta_s; S = s["s_p"] * T / (2 * eta_s)
        th0 = cT / S * math.sqrt(NU * s["trace"] / (math.log(s["d"]) + 0.5772156649))
        R0 = np.where(tau >= 9 * th0, b * cT / (2 * m), 0.0)
        for R_ in metrics:
            y = np.abs(np.asarray(s["y"][R_], dtype=np.float64)[:-1][ok]); y /= math.sqrt(NU * float((tau * y ** 2).sum()))
            Z = (2 * BL * OMEGA * sp_peak * (etab * s_rel)).sum() * (y * tau / cT)
            out[R_] += float((R0 * np.exp(-Z)).sum())
    return out


def paired(L, ref, R_):
    seeds = sorted(s for (m, s) in L if m == R_ and (ref, s) in L)
    d = np.array([L[(R_, s)] - L[(ref, s)] for s in seeds])
    return (float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan"), len(d))


res = {}
FX = {("polon", 4500): os.path.join(HERE, "fx_s4500_polon.pt"), ("polon", 7000): os.path.join(HERE, "fx_s7000_polon.pt"),
      ("cand", 4500): os.path.join(WT_FX, "fx_s4500_cand.pt")}
# rule name in the fx file for each SLQ metric
FXNAME = {"th0.0001": "polon", "th1e-08": "th1e-08", "th1e-06": "th1e-06", "th0.01": "th0.01", "th1": "th1",
          "own": "cand", "polonrule": "polon4"}
for (arm, step), fxp in FX.items():
    rules, meta = load_rules(arm, step)
    if not rules:
        continue
    ref = "th0.0001" if arm == "polon" else "polonrule"
    m0 = next(iter(meta.values()))
    D, NTOK, ZF, C1 = m0["D"], m0["ntok_step"], m0["zfac"], m0["c1_over_S2"]
    assert all(abs(mm["nu"] - NU) < 1e-3 for mm in meta.values()), [mm["nu"] for mm in meta.values()]
    Ln = {k: noise_final(l, w, D, NTOK, ZF) for k, (l, w) in rules.items()}
    Lc = {k: closed_form(l, w, D, NTOK, ZF, C1) for k, (l, w) in rules.items()}
    Llo = {k: noise_final(l, w, D, NTOK, ZF, "lo") for k, (l, w) in rules.items()}   # lumped bottom node(s), z < 1
    Lhi = {k: noise_final(l, w, D, NTOK, ZF, "hi") for k, (l, w) in rules.items()}   # resolved nodes, z >= 1
    zlo = {k: (float((w[ZF * l < 1] * ZF * l[ZF * l < 1]).sum() / max(w[ZF * l < 1].sum(), 1e-300)),
               float(w[ZF * l < 1].sum())) for k, (l, w) in rules.items()}
    metrics = sorted({m for m, _ in rules})
    fx = torch.load(fxp, map_location="cpu", weights_only=False) if os.path.exists(fxp) else None
    sig = {}
    if fx is not None and "raw" not in fx["side_stats"]:
        fx = None
    if fx is not None:
        have = [mt for mt in metrics if FXNAME[mt] in next(iter(fx["side_stats"]["raw"].values()))["y"]]
        for rn, f in SIG_ROWS.items():
            s_ = signal_final(fx, step, [FXNAME[mt] for mt in have], f)
            sig[rn] = {mt: s_[FXNAME[mt]] for mt in have}
    print(f"\n=== {arm} s{step}: zfac {ZF:.1f} nu {m0['nu']:.4f} lr_now {m0['lr_now']:.4g}; reference {ref}; "
          f"fx {'yes' if fx is not None else 'MISSING'} ===")
    print("columns: metric | theta/theta_polon | probes | L_noise(T) mean | noise dL vs ref +- paired SE "
          "(closed form, no momentum) | signal dL vs ref [m pooled / m median] | total dL [pooled / median]")
    rows = []
    for mt in metrics:
        th = meta[mt].get("theta")
        n_ = [Ln[k] for k in Ln if k[0] == mt]
        dn, se, npair = paired(Ln, ref, mt) if mt != ref else (0.0, 0.0, len(n_))
        dc = paired(Lc, ref, mt)[0] if mt != ref else 0.0
        sp = sig.get("pooled", {}); sm = sig.get("median", {})
        ds_p = sp[mt] - sp[ref] if mt in sp and ref in sp else float("nan")
        ds_m = sm[mt] - sm[ref] if mt in sm and ref in sm else float("nan")
        dlo = paired(Llo, ref, mt) if mt != ref else (0.0, 0.0, 0)
        dhi = paired(Lhi, ref, mt) if mt != ref else (0.0, 0.0, 0)
        zl = np.mean([zlo[k][0] for k in zlo if k[0] == mt]); wl = np.mean([zlo[k][1] for k in zlo if k[0] == mt])
        rows.append(dict(noise_lo=dlo[0], noise_lo_se=dlo[1], noise_hi=dhi[0], noise_hi_se=dhi[1],
                         L_lo=float(np.mean([Llo[k] for k in Llo if k[0] == mt])),
                         L_hi=float(np.mean([Lhi[k] for k in Lhi if k[0] == mt])), z_lo_mean=zl, w_lo=wl, metric=mt, theta=th, theta_ratio=(th / THETA_POLON if th else None), probes=len(n_),
                         L_noise=float(np.mean(n_)), noise=dn, noise_se=se, npair=npair, noise_closed=dc,
                         sig_pooled=ds_p, sig_median=ds_m, total_pooled=dn + ds_p, total_median=dn + ds_m))
        print(f"{mt:10s} | {('%.0e' % (th / THETA_POLON)) if th else '-':>6s} | {len(n_)} | {np.mean(n_):.4e} | "
              f"{dn:+.3e} +- {se:.1e} ({dc:+.3e}) | {ds_p:+.3e} / {ds_m:+.3e} | {dn + ds_p:+.3e} / {dn + ds_m:+.3e}")
        print(f"{'':10s}   split: z<1 node(s) L {rows[-1]['L_lo']:.3e} (weight {wl:.3f}, mean z {zl:.3f}) dL {dlo[0]:+.3e} +- {dlo[1]:.1e}"
              f" | z>=1 nodes L {rows[-1]['L_hi']:.3e} dL {dhi[0]:+.3e} +- {dhi[1]:.1e}")
    if arm == "polon":
        lad = [r for r in rows if r["theta"]]
        best = min(lad, key=lambda r: r["total_pooled"] if np.isfinite(r["total_pooled"]) else r["noise"])
        print(f"argmin over the ladder (total, m pooled): {best['metric']} (theta/theta_polon "
              f"{best['theta_ratio']:.0e}), predicted gain over polon {-best['total_pooled']:+.3e} "
              f"(noise {-best['noise']:+.3e} +- {best['noise_se']:.1e}); same-seed spread at T ~7e-4")
    res[f"{arm}_s{step}"] = rows
json.dump(res, open(os.path.join(HERE, "ladder.json"), "w"), indent=1, default=float)
print("LADDER_OK")
