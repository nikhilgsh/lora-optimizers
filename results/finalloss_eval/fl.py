"""Non-myopic (final-loss) noisy-quadratic evaluator on the measured per-mode spectra of fx_s{step}_{arm}.pt.

Per LoRA side and per raw-T eigendirection j (all d directions: d-1 eigenvectors + the complement):
  n_j   per-step gradient-noise variance (summed over the r rows), measured (side_stats['raw'][key]['n'], 'n_bulk')
  h_j   curvature, A3: h_j = n_j / (r c_eff)  (c_eff: the state's network-GN calibration)
  y_j   rule gain shape (Rayleigh quotient of the rule's metric, side_stats['raw'][key]['y'][rule])
  k_j   absolute gain at the state's lr: β y_j, β = s_p / sqrt(Σ_j y_j² (ν n_j + s2_j⁺))   (merged-Fro step norm s_p)
  z_j(t) = k_j h_j η(t)/η(t₀),  η(t) = 1 - t/9000  (lr 0.12 linear decay; s_p ∝ lr_eff)

Exact discrete EMA-Nesterov recursion (optim.py cw_nesterov; same as results/nonmyopic/nm.py loss_mom_exact) in
gradient units w = h x, unit noise (Var ξ = 1; physical variance scales by n_j):
  w' = (1 - z(1-β²)) w - zβ² m - z(1-β²) ξ - D,   m' = (1-β) w + β m + (1-β) ξ
Under A3 the noise loss is ½ Var(x) h = ½ (n/h) C_ww = ½ r c C_ww (unit-noise C_ww).

Signal models (σ̄ the one free scalar; mean loss is linear in σ̄, so σ̄ is applied post hoc):
  I  initial displacement: at the start w̄ = 1, m̄ = 1 (EMA at the steady gradient), D = 0
  D  persistent drift: constant per-step drift D = 1 (gradient units), w̄ = m̄ = 0 at t = 0
Amplitude: the ARM's own run (from t = 0 on these frozen spectra) has, at t₀, mean energy ½w̄²/h = σ̄ × its noise
energy ½ r c C_ww (variant 'rel'), or = σ̄ × the measured signal ½ s2⁺/h (variant 'meas').
Runs per state: 'own' (each rule from t = 0 to 9000) and 'switch' (arm's own state at t₀, then each rule to 9000).
usage: python fl.py <step> <arm> [--threads N]"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("step", type=int)
ap.add_argument("arm")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--max_modes", type=int, default=0, help="debug: subsample modes")
ap.add_argument("--curv", default="a3", choices=["a3", "pl", "plr", "plbr"],
                help="a3: h = n/(r c_eff); pl: per-side κ = a τ^α fitted on the measured span κ_j (s4500 cand); "
                     "plr: pl × module cross-layer factor r_m; plbr: plr with the tail (j >= 256) rescaled so its "
                     "mean matches the measured random-complement κ")
a = ap.parse_args()
os.environ.setdefault("NUMBA_NUM_THREADS", str(a.threads))
import numba as nb  # noqa: E402
import torch  # noqa: E402

nb.set_num_threads(a.threads)
WT = "/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full"
OUT = os.path.dirname(os.path.abspath(__file__))
T, BETA, ZC = 9000, 0.9, 13.575
RULES = ["cand", "l1", "polon4", "polon8"]
ARM_RULE = {"cand": "cand", "l1": "l1"}[a.arm]
EVALS = np.arange(0, T + 1, 250)


def nu(beta=0.9, n=4000):
    k = (1 - beta) * beta ** (np.arange(n) + 1.0)
    k[0] = 1 - beta ** 2
    return float((k ** 2).sum())


NU = nu(BETA)


@nb.njit(parallel=True, cache=True)
def run(z0, eta0, t0, t1, Cww, Cwm, Cmm, wI, mI, wD, mD, wN, WI, WD, evals, zcap, beta):
    """Advance every mode from step t0 to t1 in place; at each eval step e in [t0, t1] (state after e updates)
    accumulate S[e, 0] = Σ wN C_ww, S[e, 1+v] = Σ WI[:, v] wI², S[e, 1+V+v] = Σ WD[:, v] wD². Returns (S, n_clipped)."""
    M = z0.shape[0]
    V = WI.shape[1]
    E = evals.shape[0]
    nch = 256
    S = np.zeros((nch, E, 1 + 2 * V))
    clip = np.zeros(nch)
    b2 = beta * beta
    for c in nb.prange(nch):
        lo = c * M // nch
        hi = (c + 1) * M // nch
        for j in range(lo, hi):
            cww, cwm, cmm = Cww[j], Cwm[j], Cmm[j]
            wi, mi, wd, md = wI[j], mI[j], wD[j], mD[j]
            for t in range(t0, t1 + 1):
                for e in range(E):
                    if evals[e] == t:
                        S[c, e, 0] += wN[j] * cww
                        for v in range(V):
                            S[c, e, 1 + v] += WI[j, v] * wi * wi
                            S[c, e, 1 + V + v] += WD[j, v] * wd * wd
                if t == t1:
                    break
                z = z0[j] * (1.0 - t / 9000.0) / eta0
                if z > zcap:
                    z = zcap
                    clip[c] += 1.0
                A = 1.0 - z * (1.0 - b2)
                B = -z * b2
                bx = -z * (1.0 - b2)
                Cc = 1.0 - beta
                bm = 1.0 - beta
                ncww = A * A * cww + 2 * A * B * cwm + B * B * cmm + bx * bx
                ncwm = A * Cc * cww + (A * beta + B * Cc) * cwm + B * beta * cmm + bx * bm
                ncmm = Cc * Cc * cww + 2 * Cc * beta * cwm + beta * beta * cmm + bm * bm
                cww, cwm, cmm = ncww, ncwm, ncmm
                wi, mi = A * wi + B * mi, Cc * wi + beta * mi
                wd, md = A * wd + B * md - 1.0, Cc * wd + beta * md
            Cww[j], Cwm[j], Cmm[j] = cww, cwm, cmm
            wI[j], mI[j], wD[j], mD[j] = wi, mi, wd, md
    return S.sum(0), clip.sum()


KAP = None


def _fit(kk, tt):
    ok = (kk > 0) & (tt > 0)
    if ok.sum() <= 10:
        return None
    al, la = np.polyfit(np.log(tt[ok]), np.log(kk[ok]), 1)
    return al, la


def curv_side(key, st, ckpt):
    """Measured-curvature model for one side (raw-T eigenbasis order, the complement last)."""
    global KAP
    if KAP is None:
        p = torch.load(f"{WT}/kappa_tau_s4500_cand_perdir.pt", weights_only=False)
        fits, mods = {}, {}
        for k_, v in p.items():
            f = _fit(np.asarray(v["kappa"][:256]), np.asarray(v["tau"][:256]))
            fits[k_] = f
            if f is not None:
                mods.setdefault(v["module"], []).append(f)
        modmed = {m: (float(np.median([f[0] for f in fs])), float(np.median([f[1] for f in fs]))) for m, fs in mods.items()}
        rm = {m: v["r"] for m, v in json.load(open(f"{WT}/group_share_4500_{a.arm}.json")).items()
              if not m.startswith("_") and not m.startswith("L")}
        KAP = {"p": p, "fits": fits, "modmed": modmed, "rm": rm, "n_fallback": 0, "tail_ratio": []}
    kk_ = f"{key[0]}{key[1]}"
    v = KAP["p"][kk_]
    f = KAP["fits"][kk_]
    if f is None:
        f = KAP["modmed"][v["module"]]
        KAP["n_fallback"] += 1
    al, la = f
    tau = np.concatenate([st["tau"].numpy(), [float(st["n_bulk"] + st["s2_bulk"])]]).clip(1e-300, None)
    kap = np.exp(la) * tau ** al
    # floor (as kappa_side in metric_score_full.py): 1e-3 × the side's median span κ; τ ≈ 0 directions would
    # otherwise get κ = 0 and an infinite noise weight ½ n/κ
    kap = np.maximum(kap, 1e-3 * float(np.median(kap[:256])))
    meas_bulk = float(np.median(v["kappa"][256:272]))       # 16 random complement directions
    pred_bulk = float(kap[256:].mean())
    KAP["tail_ratio"].append(meas_bulk / pred_bulk)
    if a.curv == "plbr" and meas_bulk > 0:
        kap[256:] *= meas_bulk / pred_bulk
    if a.curv in ("plr", "plbr"):
        kap = kap * KAP["rm"][v["module"]]
    return kap


def load_state(step, arm):
    d = torch.load(f"{WT}/fx_s{step}_{arm}.pt", map_location="cpu", weights_only=False)
    raw = d["side_stats"]["raw"]
    cols = {k: [] for k in ["n", "s2p", "h", "side"] + [f"k_{R}" for R in RULES]}
    info = {"eta0": float(d["meta"]["eta"]), "lr_eff": float(d["lr_eff"]), "ckpt": d["meta"]["ckpt"]}
    rc = None
    for si, (key, st) in enumerate(sorted(raw.items())):
        n = np.concatenate([st["n"].numpy(), [float(st["n_bulk"])]]).clip(1e-30, None)
        s2p = np.concatenate([st["s2"].numpy(), [float(st["s2_bulk"])]]).clip(0, None)
        r, c = st["r"], st["c_eff"]
        rc = r * c if rc is None else rc
        assert abs(rc - r * c) < 1e-12 * rc
        h = n / (r * c) if a.curv == "a3" else curv_side(key, st, d["meta"]["ckpt"])
        for R in RULES:
            y = np.asarray(st["y"][R], dtype=np.float64)
            assert y.shape == n.shape, (key, R, y.shape, n.shape)
            beta = st["s_p"] / math.sqrt(float((y ** 2 * (NU * n + s2p)).sum()))
            cols[f"k_{R}"].append(beta * y)
        cols["n"].append(n), cols["s2p"].append(s2p), cols["h"].append(h)
        cols["side"].append(np.full(len(n), si))
    out = {k: np.concatenate(v) for k, v in cols.items()}
    info["rc"] = rc
    info["curv"] = a.curv
    if KAP is not None:
        tr = np.array(KAP["tail_ratio"])
        info["kappa_fallback_sides"] = KAP["n_fallback"]
        info["tail_meas_over_pl_median"] = float(np.median(tr))
        info["tail_meas_over_pl_q10_q90"] = [float(np.quantile(tr, .1)), float(np.quantile(tr, .9))]
    info["n_sides"] = len(raw)
    return out, info


def main():
    t_start = time.time()
    st, info = load_state(a.step, a.arm)
    M = len(st["n"])
    if a.max_modes:
        idx = np.random.default_rng(0).choice(M, a.max_modes, replace=False)
        st = {k: v[idx] for k, v in st.items()}
        M = a.max_modes
    eta0, t0 = info["eta0"], a.step
    assert abs(eta0 - (1 - t0 / T)) < 1e-9
    half_rc = 0.5 * info["rc"]
    zcap = 0.97 * ZC
    zs = {R: st[f"k_{R}"] * st["h"] for R in RULES}
    zinfo = {R: {"z_at_t0_max": float(zs[R].max()), "z_at_t0_med": float(np.median(zs[R])),
                 "z_at_eta1_max": float(zs[R].max() / eta0),
                 "frac_above_cap_eta1": float((zs[R] / eta0 > zcap).mean())} for R in RULES}
    ctag = "" if a.curv == "a3" else f"_{a.curv}"
    log = open(f"{OUT}/logs/fl_s{a.step}_{a.arm}{ctag}.log", "w")

    def P(*x):
        s = " ".join(str(v) for v in x)
        print(s), log.write(s + "\n"), log.flush()
    P(f"state s{a.step} {a.arm}: M={M} modes, η0 {eta0:.4f}, ½rc {half_rc:.3e}")
    for R in RULES:
        P(f"  z {R}: {zinfo[R]}")
    zeros = lambda: np.zeros(M)
    wN = 0.5 * st["n"] / st["h"]              # ½ n/h (= ½ r c_eff under A3)
    if a.curv != "a3":
        P(f"  curvature {a.curv}: fallback sides {info.get('kappa_fallback_sides')}, measured/pl tail κ median "
          f"{info.get('tail_meas_over_pl_median'):.3g} q10/q90 {info.get('tail_meas_over_pl_q10_q90')}; "
          f"Σ½n/h {wN.sum():.4e} vs A3 {half_rc * M:.4e}")
    ones_w = np.zeros((M, 1))
    # 1. the arm's own run 0 -> t0 (gives its noise and unit-drift mean at t0)
    A = [zeros() for _ in range(3)] + [np.ones(M), np.ones(M), zeros(), zeros()]
    _, clipA = run(zs[ARM_RULE], eta0, 0, t0, *A, wN, ones_w, ones_w, np.array([t0]), zcap, BETA)
    Cww0, wD0 = A[0].copy(), A[5].copy()
    snap = [x.copy() for x in A]
    # amplitude weights: mean loss at t0 under the arm = σ̄ × reference energy
    ref_rel = wN * Cww0                  # noise energy of the mode at t0
    # measured signal energy ½ s2⁺/h; directions with a non-positive noise estimate (n clamped to 1e-30, ~100 of
    # 704k) have no curvature under A3 and are excluded (they would give ½ s2⁺/h ~ 1e18)
    ref_meas = np.where(st["n"] > 1e-29, 0.5 * st["s2p"] / st["h"], 0.0)
    WI = np.stack([ref_rel, ref_meas], 1)     # I: w̄(t0) = 1 in switch runs; own runs start at w̄(0) = 1
    wD0s = np.where(np.abs(wD0) > 0, wD0, np.inf)
    WD = np.stack([ref_rel, ref_meas], 1) / wD0s[:, None] ** 2
    P(f"  arm run 0->{t0} done ({time.time() - t_start:.0f}s); noise energy at t0 Σ ½rcC_ww = {ref_rel.sum():.4e}, "
      f"measured signal energy Σ ½s2⁺/h = {ref_meas.sum():.4e}, clipped mode-steps {clipA:.0f}")
    res = {"info": {**info, "M": M, "zinfo": zinfo, "step": a.step, "arm": a.arm, "nu": NU},
           "evals": EVALS.tolist(), "own": {}, "switch": {},
           "t0_energy": {"noise": float(ref_rel.sum()), "meas_signal": float(ref_meas.sum())}}
    cols = ["N", "I_rel", "I_meas", "D_rel", "D_meas"]
    for R in RULES:                           # own runs 0 -> T
        tt = time.time()
        S0 = [zeros() for _ in range(3)] + [np.ones(M), np.ones(M), zeros(), zeros()]
        S, cl = run(zs[R], eta0, 0, T, *S0, wN, WI, WD, EVALS, zcap, BETA)
        res["own"][R] = {c: S[:, i].tolist() for i, c in enumerate(cols)}
        res["own"][R]["clipped"] = cl
        P(f"  own {R}: final N {S[-1, 0]:.5e} I_rel {S[-1, 1]:.5e} D_rel {S[-1, 3]:.5e}  ({time.time() - tt:.0f}s)")
    ev_sw = EVALS[EVALS >= t0]
    for R in RULES:                           # switch runs t0 -> T from the arm's state
        tt = time.time()
        S0 = [x.copy() for x in snap]
        S0[3][:] = 1.0                        # I: displacement placed at t0 (w̄ = m̄ = 1)
        S0[4][:] = 1.0
        S, cl = run(zs[R], eta0, t0, T, *S0, wN, WI, WD, ev_sw, zcap, BETA)
        res["switch"][R] = {c: S[:, i].tolist() for i, c in enumerate(cols)}
        res["switch"][R]["evals"] = ev_sw.tolist()
        res["switch"][R]["clipped"] = cl
        P(f"  switch {R}: final N {S[-1, 0]:.5e} I_rel {S[-1, 1]:.5e} D_rel {S[-1, 3]:.5e}  ({time.time() - tt:.0f}s)")
    tag = (f"_sub{a.max_modes}" if a.max_modes else "") + ctag
    json.dump(res, open(f"{OUT}/fl_s{a.step}_{a.arm}{tag}.json", "w"))
    P(f"done {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
