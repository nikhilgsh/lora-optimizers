"""Part 1: does time variation of the per-direction gain shape matter on the REAL measured spectra?

Per LoRA side (a stratified subsample) and per raw-T eigendirection j of fx_s{step}_{arm}.pt (all d modes), the model and
units are those of results/finalloss_eval/fl.py:
  n_j   per-step gradient-noise variance (measured), s2_j = measured mean-gradient signal (clipped at 0)
  h_j   curvature: a3 -> n_j/(r c_eff); pl -> per-side kappa = a tau^alpha (fl.py curv_side, "pl" branch)
  omega_j = nu n_j + s2_j  (merged-Frobenius step-norm weight); every shape obeys sum_j omega_j y_j^2 = s_p^2
  z_j(t) = y_j(t) h_j eta(t)/eta0, eta(t) = 1 - t/9000 (linear decay), eta0 = eta at the state
Signal: initial displacement at t = 0 with gradient-signal energy s2_j (fl.py 'I_meas' at sigma = 1, own run):
  loss weights wS_j = 1/2 s2_j/h_j (mean), wN_j = 1/2 n_j/h_j (unit-noise covariance).
Exact EMA-Nesterov recursion (fl.py run()). Final loss L = sum_j wS_j wbar_T^2 + wN_j Cww_T.
Rules:
  fixed     best fixed shape (K = 1), L-BFGS-B over y >= 0 with the norm per block, exact adjoint gradient
  tvK       best shape piecewise constant on K equal time blocks (warm start from K/... chain)
  myo_norm  myopic y_j(t) = SNR_j/(h_j + theta(t)), theta(t) from the norm at every step (theta ~ 1/eta late)
  myo_fam   y_j(t) proportional to SNR_j/(h_j + theta0 eta0/eta(t)), normalized per step, theta0 best on a grid
  myo_const y_j proportional to SNR_j/(h_j + theta0), one theta0 for all steps, best on the grid (fixed-shape reference)
  cand      the deployed candidate's shape (fx y['cand']), fixed
Convergence-rerun copy of tv_real.py: identical model and solver; the per-mode loops run in parallel (numba prange,
--threads per side), each finished side is written to parts_<tag>/ and skipped on restart (resumable across allocations),
and the optimized shapes Y are saved there (npz) so a capped solve can be continued.
usage: python tv_real_conv.py <step> <arm> <curv> <side_index_list|all> [--K 5,10] [--procs N]"""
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
ap.add_argument("curv", choices=["a3", "pl"])
ap.add_argument("--sides", default="strat3", help="strat<k>: k layers per (module, side) stratum, or comma indices")
ap.add_argument("--K", default="5,10")
ap.add_argument("--procs", type=int, default=1)
ap.add_argument("--maxiter", type=int, default=3000)
ap.add_argument("--tag", default="")
ap.add_argument("--threads", type=int, default=1, help="numba threads per side process")
a = ap.parse_args()
import numba as nb  # noqa: E402
import torch  # noqa: E402

WT = "/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full"
OUT = os.path.dirname(os.path.abspath(__file__))
T, BETA = 9000, 0.9
ZC = 13.575


def nu(beta=0.9, n=4000):
    k = (1 - beta) * beta ** (np.arange(n) + 1.0)
    k[0] = 1 - beta ** 2
    return float((k ** 2).sum())


NU = nu(BETA)


@nb.njit(cache=True, parallel=True)
def loss_grad(Y, blk, sc, h, wS, wN, beta, want_grad):
    """Y (M, K) block shapes; blk (T,) block of step t; sc (T,) eta(t)/eta0. Returns (L, dL/dY, max z)."""
    M, K = Y.shape
    Tn = blk.shape[0]
    G = np.zeros((M, K))
    Lj = np.zeros(M)
    Zj = np.zeros(M)
    b2 = beta * beta
    Cc = 1.0 - beta
    bm = 1.0 - beta
    for j in nb.prange(M):
        S = np.zeros((Tn + 1, 5))
        zmax = 0.0
        w, m, cww, cwm, cmm = 1.0, 1.0, 0.0, 0.0, 0.0
        S[0, 0], S[0, 1], S[0, 2], S[0, 3], S[0, 4] = w, m, cww, cwm, cmm
        for t in range(Tn):
            z = Y[j, blk[t]] * h[j] * sc[t]
            if z > zmax:
                zmax = z
            A = 1.0 - z * (1.0 - b2)
            B = -z * b2
            bx = -z * (1.0 - b2)
            ncww = A * A * cww + 2 * A * B * cwm + B * B * cmm + bx * bx
            ncwm = A * Cc * cww + (A * beta + B * Cc) * cwm + B * beta * cmm + bx * bm
            ncmm = Cc * Cc * cww + 2 * Cc * beta * cwm + beta * beta * cmm + bm * bm
            w, m = A * w + B * m, Cc * w + beta * m
            cww, cwm, cmm = ncww, ncwm, ncmm
            S[t + 1, 0], S[t + 1, 1], S[t + 1, 2], S[t + 1, 3], S[t + 1, 4] = w, m, cww, cwm, cmm
        Lj[j] = wS[j] * w * w + wN[j] * cww
        Zj[j] = zmax
        if not want_grad:
            continue
        lw, lm = 2.0 * wS[j] * w, 0.0
        uww, uwm, umm = wN[j], 0.0, 0.0
        dA = -(1.0 - b2)
        dB = -b2
        dbx = -(1.0 - b2)
        for t in range(Tn - 1, -1, -1):
            z = Y[j, blk[t]] * h[j] * sc[t]
            A = 1.0 - z * (1.0 - b2)
            B = -z * b2
            bx = -z * (1.0 - b2)
            w0, m0, c0, c1, c2 = S[t, 0], S[t, 1], S[t, 2], S[t, 3], S[t, 4]
            dz = lw * (dA * w0 + dB * m0)
            dz += uww * (2 * A * dA * c0 + 2 * (dA * B + A * dB) * c1 + 2 * B * dB * c2 + 2 * bx * dbx)
            dz += uwm * (dA * Cc * c0 + (dA * beta + dB * Cc) * c1 + dB * beta * c2 + dbx * bm)
            G[j, blk[t]] += dz * h[j] * sc[t]
            lw, lm = A * lw + Cc * lm, B * lw + beta * lm
            uww, uwm, umm = (A * A * uww + A * Cc * uwm + Cc * Cc * umm,
                             2 * A * B * uww + (A * beta + B * Cc) * uwm + 2 * Cc * beta * umm,
                             B * B * uww + B * beta * uwm + beta * beta * umm)
    return Lj.sum(), G, Zj.max()


@nb.njit(cache=True, parallel=True)
def loss_rule(snr, h, wS, wN, theta, cfac, sc, beta):
    """Per-step rule y_j(t) = cfac(t) snr_j/(h_j + theta(t)); z = y h sc. Returns (L, max z)."""
    M = snr.shape[0]
    Tn = theta.shape[0]
    Lj = np.zeros(M)
    Zj = np.zeros(M)
    b2 = beta * beta
    Cc = 1.0 - beta
    bm = 1.0 - beta
    for j in nb.prange(M):
        zmax = 0.0
        w, m, cww, cwm, cmm = 1.0, 1.0, 0.0, 0.0, 0.0
        for t in range(Tn):
            z = cfac[t] * snr[j] / (h[j] + theta[t]) * h[j] * sc[t]
            if z > zmax:
                zmax = z
            A = 1.0 - z * (1.0 - b2)
            B = -z * b2
            bx = -z * (1.0 - b2)
            ncww = A * A * cww + 2 * A * B * cwm + B * B * cmm + bx * bx
            ncwm = A * Cc * cww + (A * beta + B * Cc) * cwm + B * beta * cmm + bx * bm
            ncmm = Cc * Cc * cww + 2 * Cc * beta * cwm + beta * beta * cmm + bm * bm
            w, m = A * w + B * m, Cc * w + beta * m
            cww, cwm, cmm = ncww, ncwm, ncmm
        Lj[j] = wS[j] * w * w + wN[j] * cww
        Zj[j] = zmax
    return Lj.sum(), Zj.max()


# ---------------------------------------------------------------- data
def curv_pl(key, st, kap_cache={}):
    """fl.py curv_side, 'pl' branch (per-side kappa = a tau^alpha fitted on the measured span; module-median fallback)."""
    if not kap_cache:
        p = torch.load(f"{WT}/kappa_tau_s4500_cand_perdir.pt", weights_only=False)
        fits, mods = {}, {}
        for k_, v in p.items():
            kk, tt = np.asarray(v["kappa"][:256]), np.asarray(v["tau"][:256])
            ok = (kk > 0) & (tt > 0)
            f = tuple(np.polyfit(np.log(tt[ok]), np.log(kk[ok]), 1)) if ok.sum() > 10 else None
            fits[k_] = f
            if f is not None:
                mods.setdefault(v["module"], []).append(f)
        modmed = {m: (float(np.median([f[0] for f in fs])), float(np.median([f[1] for f in fs])))
                  for m, fs in mods.items()}
        kap_cache.update(p=p, fits=fits, modmed=modmed)
    kk_ = f"{key[0]}{key[1]}"
    v = kap_cache["p"][kk_]
    f = kap_cache["fits"][kk_] or kap_cache["modmed"][v["module"]]
    al, la = f
    tau = np.concatenate([st["tau"].numpy(), [float(st["n_bulk"] + st["s2_bulk"])]]).clip(1e-300, None)
    kap = np.exp(la) * tau ** al
    return np.maximum(kap, 1e-3 * float(np.median(kap[:256])))


def load_sides():
    d = torch.load(f"{WT}/fx_s{a.step}_{a.arm}.pt", map_location="cpu", weights_only=False)
    eta0 = float(d["meta"]["eta"])
    raw = d["side_stats"]["raw"]
    keys = sorted(raw)
    mod = {k: d["names"][k[0]].split(".")[-1] for k in keys}
    layer = {k: int(d["names"][k[0]].split(".")[2]) for k in keys}
    if a.sides.startswith("strat"):
        kper = int(a.sides[5:])
        rng = np.random.default_rng(0)
        pick = []
        for m in sorted(set(mod.values())):
            for s in ("A", "B"):
                ks = [k for k in keys if mod[k] == m and k[1] == s]
                pick += [ks[i] for i in sorted(rng.choice(len(ks), kper, replace=False))]
    else:
        pick = [keys[int(i)] for i in a.sides.split(",")]
    sides = []
    for k in pick:
        st = raw[k]
        n = np.concatenate([st["n"].numpy(), [float(st["n_bulk"])]]).clip(1e-30, None)
        s2 = np.concatenate([st["s2"].numpy(), [float(st["s2_bulk"])]]).clip(0, None)
        rc = st["r"] * st["c_eff"]
        h = n / rc if a.curv == "a3" else curv_pl(k, st)
        ok = n > 1e-29
        wS = np.where(ok, 0.5 * s2 / h, 0.0)
        wN = 0.5 * n / h
        y_cand = np.asarray(st["y"]["cand"], dtype=np.float64)
        sides.append(dict(key=f"{k[0]}{k[1]}", module=mod[k], layer=layer[k], side=k[1], d=int(st["d"]), n=n, s2=s2,
                          h=h, wS=wS, wN=wN, omega=NU * n + s2, s_p=float(st["s_p"]), y_cand=y_cand,
                          snr=np.where(ok, s2 / n, 0.0)))
    return sides, eta0


# ---------------------------------------------------------------- per-side solve
def solve_side(sd, eta0, Ks, maxiter):
    from scipy.optimize import minimize
    tt = np.arange(T)
    sc = (1.0 - tt / T) / eta0
    h, wS, wN, om, sp = sd["h"], sd["wS"], sd["wN"], sd["omega"], sd["s_p"]
    M = len(h)
    out = {k: sd[k] for k in ("key", "module", "layer", "side", "d", "s_p")}
    out["L0"] = float(wS.sum() + 0.5 * 0)  # initial mean loss (cov 0)
    snr = sd["snr"]

    def norm_shape(v):              # v (M, K) >= 0 -> y with sum omega y^2 = s_p^2 per block
        nr = np.sqrt((om[:, None] * v * v).sum(0))
        return sp * v / nr[None], nr

    def evalY(Y, K):
        blk = (tt * K // T).astype(np.int64)
        L, _, zm = loss_grad(Y, blk, sc, h, wS, wN, BETA, False)
        return L, zm

    # --- myopic rules
    def fam_loss_th(th):
        # per-step normalization: cfac(t) = s_p / sqrt(sum om (snr/(h+th))^2)
        cfac = np.empty(T)
        for t in range(T):
            cfac[t] = sp / math.sqrt(float((om * (snr / (h + th[t])) ** 2).sum()))
        L, zm = loss_rule(snr, h, wS, wN, th, cfac, sc, BETA)
        return (L if np.isfinite(L) and zm < ZC else np.inf), zm     # momentum-unstable (z >= 13.575): diverges

    def theta_norm(target):
        # solve sum om snr^2/(h+theta)^2 = target^2 for theta > -min_{snr>0} h
        pos = snr > 0
        hmin = h[pos].min()
        f = lambda th: math.sqrt(float((om[pos] * snr[pos] ** 2 / (h[pos] + th) ** 2).sum())) - target
        lo, hi = -hmin * (1 - 1e-12), max(1.0, 1e3 * h.max())
        while f(hi) > 0:
            hi *= 10
        if f(lo) < 0:
            return lo
        lo_u, hi_u = math.log(lo + hmin), math.log(hi + hmin)
        for _ in range(100):
            mid = 0.5 * (lo_u + hi_u)
            if f(math.exp(mid) - hmin) > 0:
                lo_u = mid
            else:
                hi_u = mid
        return math.exp(0.5 * (lo_u + hi_u)) - hmin

    # myo_norm: absolute gain k_j(t) = snr/(h+theta(t)) with sum om k^2 = (s_p eta/eta0)^2; in kernel units z = cfac*snr/(h+theta)*h*sc
    # theta(t) from the norm on 301 grid points (theta*eta interpolated), then the per-step norm imposed exactly
    tg = np.linspace(0, T - 1, 301)
    the = np.array([theta_norm(sp * (1 - t / T) / eta0) * (1 - t / T) for t in tg])
    th_my = np.interp(tt, tg, the) / (1 - tt / T)
    L_my, zm_my = fam_loss_th(th_my)
    out["myo_norm"] = {"L": L_my, "zmax": zm_my, "theta_eta": [float(th_my[t] * sc[t]) for t in (0, 2250, 4500, 6750, 8500, 8999)],
                       "theta": [float(th_my[t]) for t in (0, 2250, 4500, 6750, 8500, 8999)]}

    def fam_loss(th0, rising):
        return fam_loss_th(th0 / sc if rising else np.full(T, th0))

    hpos = h[snr > 0]
    grid = np.exp(np.linspace(math.log(hpos.min() * 1e-2), math.log(hpos.max() * 1e2), 41))
    for nm, rising in (("myo_fam", True), ("myo_const", False)):
        Ls = np.array([fam_loss(g, rising)[0] for g in grid])
        i = int(np.argmin(Ls))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        fine = np.exp(np.linspace(math.log(lo), math.log(hi), 21))
        Lf = np.array([fam_loss(g, rising)[0] for g in fine])
        jf = int(np.argmin(Lf))
        out[nm] = {"L": float(Lf[jf]), "theta0": float(fine[jf]), "edge": bool(i in (0, len(grid) - 1)),
                   "zmax": fam_loss(fine[jf], rising)[1]}

    # --- deployed cand shape (fixed)
    yc, _ = norm_shape(np.clip(sd["y_cand"], 0, None)[:, None])
    out["cand"] = {"L": evalY(yc, 1)[0]}

    # --- best fixed shape and K-block optima: L-BFGS on u = log y over the signal-carrying modes,
    # y = s_p e^u / ||e^u||_omega per block. Modes with wS = 0 carry only noise (loss increasing in y): y = 0 exactly.
    act = wS > 0

    def solve(K, y0):
        blk = (tt * K // T).astype(np.int64)
        oa = om[act]
        scale = [None]
        hist = []

        def toY(u):
            e = np.exp(u - u.max(0, keepdims=True))
            nr = np.sqrt((oa[:, None] * e * e).sum(0))
            Ya = sp * e / nr[None]
            Y = np.zeros((M, K))
            Y[act] = Ya
            return Y, Ya

        def fg(x):
            u = x.reshape(-1, K)
            Y, Ya = toY(u)
            L, G, zm = loss_grad(Y, blk, sc, h, wS, wN, BETA, True)
            if not np.isfinite(L) or zm >= ZC:          # unstable region: a large finite value makes the line search back off
                return 1e6, np.zeros(x.size)
            Ga = G[act]
            # y_k = s_p e_k / nr: dL/du_k = y_k (G_k - om_k y_k sum_i G_i y_i / s_p^2)
            gy = (Ga * Ya).sum(0)
            Gu = Ya * (Ga - oa[:, None] * Ya * (gy / sp ** 2)[None])
            if scale[0] is None:
                scale[0] = L
            hist.append(L)
            return L / scale[0], (Gu / scale[0]).ravel()
        u0 = np.log(np.clip(y0[act], 1e-300, None))
        u0 = np.maximum(u0, u0.max(0, keepdims=True) - 60)
        r = minimize(fg, u0.ravel(), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=maxiter, maxfun=maxiter * 2, ftol=1e-14, gtol=1e-12, maxcor=30))
        Y, _ = toY(r.x.reshape(-1, K))
        L, zm = evalY(Y, K)
        n = len(hist)
        drop = (hist[max(n - 101, 0)] - hist[-1]) / hist[-1] if n > 1 else 0.0   # loss drop over the last 100 evals
        return Y, {"L": L, "zmax": zm, "nit": int(r.nit), "nfev": int(r.nfev), "msg": str(r.message)[:60],
                   "drop_last100": float(drop), "L_start": float(hist[0])}

    th_c = out["myo_const"]["theta0"]
    y0 = (snr / (h + th_c))[:, None]
    Y1, out["fixed"] = solve(1, y0)
    Ysave = {"fixed": Y1}
    out["fixed"]["y_over_myoconst_corr"] = float(np.corrcoef(Y1[act, 0], (snr / (h + th_c))[act])[0, 1])
    print(f"  side {sd['key']} fixed: L {out['fixed']['L']:.6e} myo_const {out['myo_const']['L']:.6e} "
          f"nit {out['fixed']['nit']} drop100 {out['fixed']['drop_last100']:.1e}", flush=True)
    Yprev = Y1
    for K in Ks:
        y0 = np.repeat(Yprev, K // Yprev.shape[1], axis=1) if K % Yprev.shape[1] == 0 else np.repeat(Y1, K, axis=1)
        Yprev, out[f"tv{K}"] = solve(K, y0)
        Ysave[f"tv{K}"] = Yprev
        print(f"  side {sd['key']} K={K}: L {out[f'tv{K}']['L']:.6e} nit {out[f'tv{K}']['nit']} "
              f"drop100 {out[f'tv{K}']['drop_last100']:.1e}", flush=True)
    out["M"] = M
    out["_Y"] = Ysave
    return out


def work(args):
    sd, eta0, Ks, maxiter, part = args
    nb.set_num_threads(a.threads)
    t0 = time.time()
    r = solve_side(sd, eta0, Ks, maxiter)
    r["secs"] = time.time() - t0
    r["threads"] = a.threads
    Y = r.pop("_Y")
    np.savez_compressed(part.replace(".json", "_Y.npz"), **Y)
    json.dump(r, open(part + ".tmp", "w"))
    os.replace(part + ".tmp", part)
    return r


def brief(r):
    return json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in ("L", "nit", "theta0", "edge", "zmax")})
                       for k, v in r.items()})


def main():
    sides, eta0 = load_sides()
    Ks = [int(k) for k in a.K.split(",")]
    tag = f"s{a.step}_{a.arm}_{a.curv}{a.tag}"
    pdir = f"{OUT}/parts_{tag}"
    os.makedirs(pdir, exist_ok=True)
    part = {sd["key"]: f"{pdir}/{sd['key']}.json" for sd in sides}
    todo = [sd for sd in sides if not os.path.exists(part[sd["key"]])]
    print(f"{tag}: {len(sides)} sides ({len(sides) - len(todo)} already done), eta0 {eta0}, K {Ks}, maxiter {a.maxiter}, "
          f"procs {a.procs} x threads {a.threads}", flush=True)
    jobs = [(sd, eta0, Ks, a.maxiter, part[sd["key"]]) for sd in todo]
    jobs.sort(key=lambda j: -len(j[0]["h"]))
    if a.procs > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.procs) as pool:
            for r in pool.imap_unordered(work, jobs):
                print(brief(r), flush=True)
    else:
        for j in jobs:
            print(brief(work(j)), flush=True)
    res = [json.load(open(part[sd["key"]])) for sd in sides if os.path.exists(part[sd["key"]])]
    if len(res) == len(sides):
        json.dump({"tag": tag, "eta0": eta0, "nu": NU, "Ks": Ks, "maxiter": a.maxiter, "sides": res},
                  open(f"{OUT}/tv_{tag}.json", "w"))
    print("TV_REAL_OK", len(res), "of", len(sides), "sides", flush=True)
    sys.exit(0 if len(res) == len(sides) else 3)


if __name__ == "__main__":
    main()
