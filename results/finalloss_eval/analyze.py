"""Tests 1-4 on the fl_s{step}_{arm}.json outputs of fl.py.
L_R(t; σ̄) = N_R(t) + σ̄ S_R(t), S under signal model I (initial displacement) or D (persistent drift), amplitude
normalized 'rel' (σ̄ × the arm's noise energy at t₀) or 'meas' (σ̄ × the measured signal energy ½ s2⁺/h at t₀).
usage: python analyze.py [--states 2000,4500]"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--states", default="2000,4500,7500,8500")
ap.add_argument("--curv", default="a3")
a = ap.parse_args()
D = os.path.dirname(os.path.abspath(__file__))
T = 9000
SIG = np.concatenate([[0.0], np.logspace(-10, 4, 561)])
MEAS = {"polon4": 0.34405, "l1": 0.34478, "cand": 0.34546}
GAP_CL, GAP_LP = MEAS["cand"] - MEAS["l1"], MEAS["l1"] - MEAS["polon4"]
A_MEAS, B_MEAS = -0.98e-3, 5.66e-3          # ℓ=1 − cand = a + bη (results/t_vs_gn/m0_fit.py)
MODELS = [("I", "rel"), ("I", "meas"), ("D", "rel"), ("D", "meas")]
states = [(int(s), arm) for s in a.states.split(",") for arm in ("cand", "l1")]
CT = "" if a.curv == "a3" else f"_{a.curv}"
res = {f"s{s}_{arm}": json.load(open(f"{D}/fl_s{s}_{arm}{CT}.json")) for s, arm in states
       if os.path.exists(f"{D}/fl_s{s}_{arm}{CT}.json")}


def intervals(mask):
    """σ̄ ranges (on the grid, σ̄ > 0) where mask holds, as [(lo, hi)]."""
    out, cur = [], None
    for s, ok in zip(SIG[1:], mask[1:]):
        if ok and cur is None:
            cur = [s, s]
        elif ok:
            cur[1] = s
        elif cur is not None:
            out.append(tuple(cur)); cur = None
    if cur is not None:
        out.append(tuple(cur))
    return [(f"{lo:.2g}", f"{hi:.2g}") for lo, hi in out]


summary = {}
for name, r in res.items():
    res_cur = r
    out = summary.setdefault(name, {})
    t0 = r["info"]["step"]
    for kind in ("switch", "own"):
        run = r[kind]
        fin = {R: (run[R]["N"][-1], {f"{m}_{v}": run[R][f"{m}_{v}"][-1] for m, v in MODELS})
               for R in ("cand", "l1", "polon4", "polon8")}
        out[f"{kind}_noise_final"] = {R: fin[R][0] for R in fin}
        for m, v in MODELS:
            L = {R: fin[R][0] + SIG * fin[R][1][f"{m}_{v}"] for R in fin}
            ok = (L["polon4"] < L["l1"]) & (L["l1"] < L["cand"])
            gcl, glp = L["cand"] - L["l1"], L["l1"] - L["polon4"]
            # σ̄ best matching both measured gaps (log-ratio least squares over σ̄ where both are positive)
            pos = (gcl > 0) & (glp > 0)
            err = np.where(pos, np.log(np.clip(gcl, 1e-300, None) / GAP_CL) ** 2
                           + np.log(np.clip(glp, 1e-300, None) / GAP_LP) ** 2, np.inf)
            ib = int(np.argmin(err))
            # test 3: ℓ=1 − cand fitted as a + bη over evals in [max(t0, 4000), 9000] step 500
            ev = np.array(run["cand"].get("evals") or r["evals"])
            sel = (ev >= max(t0 if kind == "switch" else 0, 4000)) & (ev % 500 == 0)
            X = np.stack([np.ones(sel.sum()), 1 - ev[sel] / T], 1)
            g = lambda R: np.array(run[R]["N"])[sel][:, None] + np.array(run[R][f"{m}_{v}"])[sel][:, None] * SIG[None]
            gt = g("l1") - g("cand")
            ab = np.linalg.lstsq(X, gt, rcond=None)[0] if sel.sum() >= 2 else np.full((2, len(SIG)), np.nan)
            sign_ok = (ab[0] < 0) & (ab[1] > 0)
            # test 4 (own runs only meaningful from t = 0): polon4 − polon8 mid (2000..4500) > 0 and late (≥ 8000) < 0
            evo = ev
            d48 = (np.array(run["polon4"]["N"])[:, None] + np.array(run["polon4"][f"{m}_{v}"])[:, None] * SIG[None]
                   - np.array(run["polon8"]["N"])[:, None] - np.array(run["polon8"][f"{m}_{v}"])[:, None] * SIG[None])
            mid = (evo >= 2000) & (evo <= 4500)
            late = evo >= 8000
            rev = (d48[mid].min(0) > 0) & (d48[late].max(0) < 0) if mid.any() and late.any() else np.zeros(len(SIG), bool)
            out[f"{kind}_{m}_{v}"] = {
                "order_ok_sigma": intervals(ok), "order_at_sigma0": sorted(fin, key=lambda R: fin[R][0]),
                "best_gap_sigma": float(SIG[ib]) if np.isfinite(err[ib]) else None,
                "best_gaps_cl_lp": [float(gcl[ib]), float(glp[ib])] if np.isfinite(err[ib]) else None,
                "gaps_in_order_range": ([float(gcl[ok].min()), float(gcl[ok].max()), float(glp[ok].min()),
                                         float(glp[ok].max())] if ok.any() else None),
                "ab_sign_ok_sigma": intervals(sign_ok),
                "ab_at_best_gap_sigma": [float(ab[0][ib]), float(ab[1][ib])] if np.isfinite(err[ib]) else None,
                "delta_reversal_sigma": intervals(rev),
                "signal_final": {R: fin[R][1][f"{m}_{v}"] for R in fin},
            }

json.dump(summary, open(f"{D}/summary{CT}.json", "w"), indent=1)
for name, o in summary.items():
    print(f"== {name}")
    for kind in ("switch", "own"):
        nf = o[f"{kind}_noise_final"]
        print(f"  {kind:6s} noise floor at T: " + "  ".join(f"{R} {nf[R]:.4e}" for R in nf)
              + f"   (order {o[f'{kind}_I_rel']['order_at_sigma0']})")
        for m, v in MODELS:
            q = o[f"{kind}_{m}_{v}"]
            sf = q["signal_final"]
            print(f"    {m}_{v:4s} S_T: " + " ".join(f"{R} {sf[R]:.3e}" for R in sf))
            print(f"           order polon<l1<cand for σ̄ in {q['order_ok_sigma']};  best-gap σ̄ {q['best_gap_sigma']}"
                  f" gaps(c-l1, l1-p) {q['best_gaps_cl_lp']};  a<0,b>0 for σ̄ in {q['ab_sign_ok_sigma']};"
                  f" (a,b) at best {q['ab_at_best_gap_sigma']};  δ reversal σ̄ {q['delta_reversal_sigma']}")

# trajectories (own runs): ℓ=1 − cand and polon4 − polon8 (×1e-3) at a few steps, σ̄ = 0 and the I/D signal at σ̄ = 1
TS = [1000, 2000, 3500, 4500, 6000, 7000, 8000, 8250, 9000]
print("\nown-run trajectories ×1e-3 at steps", TS)
for name, r in res.items():
    ev = np.array(r["evals"])
    ix = [int(np.where(ev == t)[0][0]) for t in TS]
    for m, v, s in (("I", "rel", 0.0), ("I", "rel", 1.0), ("I", "meas", 1.0), ("D", "rel", 1e-4), ("D", "meas", 1e-4)):
        L = {R: np.array(r["own"][R]["N"]) + s * np.array(r["own"][R][f"{m}_{v}"]) for R in r["own"]}
        g1 = (L["l1"] - L["cand"])[ix] * 1e3
        g2 = (L["polon4"] - L["polon8"])[ix] * 1e3
        sel = (ev >= 4000) & (ev % 500 == 0)
        X = np.stack([np.ones(sel.sum()), 1 - ev[sel] / T], 1)
        ab = np.linalg.lstsq(X, (L["l1"] - L["cand"])[sel], rcond=None)[0] * 1e3
        print(f"  {name} {m}_{v} σ̄={s:g}: l1−cand " + " ".join(f"{x:+.2f}" for x in g1)
              + f"  [a {ab[0]:+.2f}, b {ab[1]:+.2f}] | p4−p8 " + " ".join(f"{x:+.2f}" for x in g2))
print("measured: l1−cand a −0.98, b +5.66; p4−p8 +0.9..+2.8 for 1000..4500, crosses ~6000, −0.88 at 8250")
# switch runs: final ℓ=1 − cand and polon4 − l1 vs t₀ (noise only and σ̄ = 1 I_rel)
print("\nswitch-run final gaps ×1e-3 vs t0 (l1−cand, polon4−l1), noise only | I_rel σ̄=1")
for name, r in res.items():
    f = lambda R, s: r["switch"][R]["N"][-1] + s * r["switch"][R]["I_rel"][-1]
    print(f"  {name}: {1e3 * (f('l1', 0) - f('cand', 0)):+.3f} {1e3 * (f('polon4', 0) - f('l1', 0)):+.3f} | "
          f"{1e3 * (f('l1', 1) - f('cand', 1)):+.3f} {1e3 * (f('polon4', 1) - f('l1', 1)):+.3f}")
print("ANALYZE_OK", len(summary), "states")
