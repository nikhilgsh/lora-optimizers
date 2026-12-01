"""Stability-edge probe of the whole-network noise-averaged preconditioned GN, M = P_eff^1/2 G P_eff^1/2, for one d-side
metric Y at a polon checkpoint (docs/notes/theta_derivation.md §2.7; gap_model.md Part A).

Launch (from the repo root): python results/theta_edge/edge_probe.py <train_lora argv...>
with THETA_EDGE_VARIANT in {polon, fam, fam10, ident, d1e-8} and THETA_EDGE_OUT=<json path>. The train_lora
continuation (--sharpness_every, LORA_SHARP_MEAN=1, LORA_SHARP_REALIZED=0) calls precond_sharpness.measure at the first
probe step; this file replaces `_measure_mean` there, writes the JSON and exits the process (no further training).

Metric per variant (d side only; the r side is msign's own C_r^-1/2, which the DE gains of the mean map carry):
  polon   the deployed metric T̂^-1, T̂ = D^1/2 (I + U (K - 1) Uᵀ) D^1/2, D = q/max q + δ (δ = run's 1e-4)
  fam     (T̂ + θ̃ I)^-1, θ̃ = θ_fam/Tmax per side, θ_fam from rule (9) (results/theta_derivation/fam.py) on the
          spectrum of Tmax·T̂ (raw units); the factor is polon's production `_dmp_factor` (raw placement)
  fam10   same with 10 θ_fam
  ident   d-side identity (θ = ∞)
  d1e-8   polon's step with δ = 1e-8 in D (the stored sketch U, K unchanged)
Scales: s_X = s_pair/||W_X|| from the production merged Frobenius rule on this variant's own direction W_X (one per pair,
s_pair = lr/||B dA + dB A||_F); for polon it is checked against the scale fitted from the applied step.
"""
import json
import math
import os
import runpy
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/results/theta_derivation")   # bootstrap: fam.py (rule (9)), not a package
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")          # fam.py imports nm
import fam  # noqa: E402

from lora_playground import precond_sharpness as ps  # noqa: E402

VARIANT = os.environ["THETA_EDGE_VARIANT"]
OUT = os.environ["THETA_EDGE_OUT"]
ITERS = int(os.environ.get("THETA_EDGE_ITERS", "48"))
TOPK = 8
NTOK, T_RUN, B_SIG = 23456, 9000, 4e-4     # B16 openmath loss tokens/step; run length; band signal b (cand, real.py)


def log(msg):
    print(f"[theta_edge {VARIANT}] {msg}", flush=True)


def _side_names(opt, model):
    from lora_playground.utils import collect_lora_pairs_named
    named = collect_lora_pairs_named(model)
    if len(named) != len(opt.pairs):
        return [f"pair{i}" for i in range(len(opt.pairs))]
    return [n for _, _, n in named]


@torch.no_grad()
def merged_scales(opt, fm):
    """Per factor s_X so that Δ_X = -s_X W_X under the production merged Frobenius rule."""
    from lora_playground.optim import merged_fro_step, MERGED_FRO_FLOOR_FRAC
    lr = float(opt.param_groups[0]["lr"])
    n = len(fm.q) // 2
    sc = [None] * (2 * n)
    spair = [None] * n
    for i in range(n):
        WA, WB = fm.direction(2 * i).float(), fm.direction(2 * i + 1).float()
        A, B = fm.theta0[2 * i], fm.theta0[2 * i + 1]
        _, _, s, _ = merged_fro_step(A.unsqueeze(0), B.unsqueeze(0), WA.unsqueeze(0), WB.unsqueeze(0), lr,
                                     opt.cw_merged_lora_scale, opt.lora_plus_multiplier, MERGED_FRO_FLOOR_FRAC)
        s = float(s[0])
        spair[i] = s
        sc[2 * i] = s / max(float(WA.norm()), 1e-300)
        sc[2 * i + 1] = s * float(opt.lora_plus_multiplier) / max(float(WB.norm()), 1e-300)
    return sc, spair


@torch.no_grad()
def theta_fam_side(opt, idxs, j, side, U, lam, Dw, s_p, eta_t):
    """θ_fam (raw units) of one member side from rule (9), and Tmax; Dw = D (polon units, incl. δ)."""
    step = int(opt.pair_state[0]["step"])
    _, st = opt._dmp_side_stats(idxs, [j], side, step)
    Tmax, r, d = float(st["Tmax"][0]), st["r"], st["d"]
    if not Tmax > 0:
        return 0.0, Tmax, None
    Dh = Dw.sqrt()
    That = torch.diag(Dw) + (Dh[:, None] * U) @ ((lam - 1.0)[:, None] * (U.T * Dh[None, :]))
    ev = torch.linalg.eigvalsh(0.5 * (That + That.T).double()).cpu().numpy()[::-1]
    spec = Tmax * ev[ev > 0]
    cT = r / NTOK
    S = s_p * T_RUN / (2 * eta_t)
    K = 2 * S / (cT * math.sqrt(NU_RUN))
    Z = 1.5 * T_RUN * B_SIG
    th, zeta = fam.theta_fam(spec, K, Z)
    return th, Tmax, {"zeta": zeta, "tau1": float(spec[0]), "trT_hat": float(spec.sum()), "d": d}


NU_RUN = None


@torch.no_grad()
def variant_cap(opt, cap, fm0, spair0):
    """A copy of cap whose d-side K is the variant's; info per side."""
    global NU_RUN
    NU_RUN = ps.momentum_noise_factor(fm0.mu, fm0.omega == fm0.mu and fm0.omega < 1.0)
    if VARIANT == "polon":
        return cap, {}
    new = dict(cap)
    new["dside"] = dict(cap["dside"])
    new["lowrank"] = {g: dict(v) for g, v in cap["lowrank"].items()}
    info = {}
    lr = float(opt.param_groups[0]["lr"])
    eta_t = lr / float(opt.param_groups[0].get("initial_lr", 0.19))
    for idxs in ps._groups(opt.pairs):
        g = tuple(idxs)
        Qw, Pw = cap["dside"][g]
        lrg = cap["lowrank"].get(g)
        if VARIANT == "ident":
            new["dside"][g] = (torch.ones_like(Qw), torch.ones_like(Pw))
            if lrg is not None:
                new["lowrank"][g] = {sd: (v[0], torch.zeros_like(v[1]), torch.zeros_like(v[2]))
                                     for sd, v in lrg.items()}
            continue
        if VARIANT == "d1e-8":
            st = [cap["state"][i] for i in idxs]
            Q = torch.stack([s["Q"] for s in st]); P = torch.stack([s["P"] for s in st])
            old = opt.rdinv_delta
            opt.rdinv_delta = 1e-8
            try:
                Qi = opt._rdinv(Q, partner_trace=P.sum(-1, keepdim=True))
                Pi = opt._rdinv(P, partner_trace=Q.sum(-1, keepdim=True))
            finally:
                opt.rdinv_delta = old
            new["dside"][g] = opt._dside_diag(Qi, Pi)
            continue
        # fam / fam10: raw placement (T̂ + θ̃ I)^-1 via the production factor
        mult = 10.0 if VARIANT == "fam10" else 1.0
        Qn, Pn = Qw.clone(), Pw.clone()
        lr_new = {}
        for side, Xw in (("A", Qn), ("B", Pn)):
            U, km1, _ = lrg[side]
            lam = km1 + 1.0
            Dr = Xw.square().reciprocal()                         # D = (D^-1/2)^-2, polon units
            ths = []
            for j, i in enumerate(idxs):
                th_raw, Tmax, extra = theta_fam_side(opt, idxs, j, side, U[j].float(), lam[j].float(), Dr[j].float(),
                                                     spair0[i], eta_t)
                if math.isinf(th_raw):
                    thp = 1e10                                    # identity on this side (θ = ∞), see docstring
                else:
                    thp = mult * th_raw / Tmax if Tmax > 0 else 0.0
                ths.append(thp)
                info[f"{i}{side}"] = {"theta_fam_raw": th_raw, "Tmax": Tmax, "theta_tilde": thp,
                                      "theta_over_delta": thp / float(opt._lf_delta()), **(extra or {})}
            th = torch.tensor(ths, dtype=torch.float32, device=Xw.device)
            Lh, C = opt._dmp_factor(U.float(), lam.float(), Dr.float(), th)
            Xw.mul_(Lh)
            lr_new[side] = (Lh.unsqueeze(-1) * U.float(), km1, C)
        new["dside"][g] = (Qn, Pn)
        new["lowrank"][g] = lr_new
    return new, info


def _measure_mean_edge(opt, cap, deltas, probe, gprobe, *, ns, lanczos_iters, topk, b_seq, seed, basis_budget):
    from nlalib.polar import Sandwich
    from nlalib.lanczos import lanczos_full, combine
    t0 = time.time()
    res = {"variant": VARIANT, "lr": float(opt.param_groups[0]["lr"]), "step": int(opt.pair_state[0]["step"])}
    fm0 = ps.build(opt, cap)
    ps.fit_scales(fm0, deltas)
    sc0, spair0 = merged_scales(opt, fm0)
    rat = np.array(sc0) / np.array(fm0.scales)
    res["polon_scale_check"] = {"computed_over_fitted_median": float(np.median(rat)),
                                "computed_over_fitted_min": float(rat.min()), "computed_over_fitted_max": float(rat.max()),
                                "fit_resid_max": float(max(fm0.fit_resid)), "s_pair_median": float(np.median(spair0))}
    log(f"polon scale check: computed/fitted median {np.median(rat):.5f} [{rat.min():.5f}, {rat.max():.5f}], "
        f"fit resid max {max(fm0.fit_resid):.2e}")
    capv, info = variant_cap(opt, cap, fm0, spair0)
    res["side_info"] = info
    if info:
        tod = [v["theta_over_delta"] for v in info.values()]
        res["theta_over_delta_quantiles"] = [float(np.quantile(tod, q)) for q in (0, 0.1, 0.5, 0.9, 1)]
        log(f"θ̃/δ quantiles (0,10,50,90,100%): {res['theta_over_delta_quantiles']}")
    fm = ps.build(opt, capv)
    fm.scales, spair = merged_scales(opt, fm)
    res["s_pair_median"] = float(np.median(spair))
    thr = ps.momentum_threshold(fm.mu, fm.omega)
    nu = ps.momentum_noise_factor(fm.mu, fm.omega == fm.mu and fm.omega < 1.0)
    res.update({"mu": fm.mu, "omega": fm.omega, "threshold_run": thr, "nu": nu, "b_seq": b_seq})
    nf = len(fm.q)
    shapes = [fm.q[i].shape for i in range(nf)]
    sizes = [int(np.prod(s)) for s in shapes]

    def split(x):
        o, r_ = 0, []
        for s, k in zip(shapes, sizes):
            r_.append(x[o:o + k].reshape(s)); o += k
        return r_

    def cat(xs):
        return torch.cat([x.reshape(-1).double() for x in xs])

    def apply_A(x):
        zs = split(x)
        gs = gprobe.gn_apply([fm.k_out[i](zs[i].float()) for i in range(nf)])
        return cat([fm.k_in[i](gs[i]) for i in range(nf)])
    _, g_ho = gprobe.grad(fm.theta0)
    kg = [fm.k_in[i](g_ho[i]) for i in range(nf)]
    stats = ps.NoiseStats(fm)
    n = max(ns)
    t1 = time.time()
    for gseq in ps.per_sequence_grads(probe, fm.theta0, range(n)):
        stats.add(gseq)
    parts, minfo = stats.mean_map(fm.scales, b_seq, nu, inplace=True)
    res["sec_spectra"] = time.time() - t1
    res["trPCov"] = minfo["trPCov"]

    def half(x):
        return cat(ps.mean_half(parts, [z.double() for z in split(x)]))
    sand = Sandwich(half, apply_A)
    v0 = half(cat(kg))
    t2 = time.time()
    tprod = time.time(); sand(0, v0); res["sec_one_product"] = time.time() - tprod
    log(f"one M product {res['sec_one_product']:.1f} s; projected Lanczos {ITERS} iters "
        f"~{ITERS * res['sec_one_product'] / 60:.1f} min")
    out = lanczos_full(sand, v0.float(), ITERS, dot_dtype=torch.float32, gpu_rows=4, pin_host=False,
                       log=log, log_every=8)
    a, b = out["alpha"], out["beta"]
    m = len(a)
    T = np.diag(a) + np.diag(b[:m - 1], 1) + np.diag(b[:m - 1], -1)
    th, Y = np.linalg.eigh(T)
    order = np.argsort(th)[::-1]
    th, Y = th[order], Y[:, order]
    bl = float(out.get("beta_last", 0.0))
    res["mu_top"] = [float(x) for x in th[:TOPK]]                    # eigenvalues of M at this lr (= ε_t μ)
    res["ritz_resid"] = [float(bl * abs(Y[m - 1, k])) for k in range(TOPK)]
    res["ritz_all"] = [float(x) for x in th]
    res["lanczos_iters"] = m
    res["sec_lanczos"] = time.time() - t2
    log(f"top-{TOPK} eigenvalues of M (ε_t μ): {[round(x, 4) for x in res['mu_top']]}")
    log(f"residual bounds: {[f'{x:.2e}' for x in res['ritz_resid']]}")
    # top Ritz vectors: mass per factor (in M's own coordinates)
    names = _side_names(opt, probe.model)
    shares = []
    for k in range(3):
        e = combine(out["Qg"], out["Qc"], Y[:, k]).double()
        e = e / e.norm()
        mass = [float(z.square().sum()) for z in split(e)]
        tot = sum(mass)
        p = np.array(mass) / tot
        top = np.argsort(p)[::-1][:8]
        pr_side = float(1.0 / np.sum(p ** 2))
        pa = float(p[0::2].sum())
        # per-pair (both factors of one module) and per-layer
        pp = p[0::2] + p[1::2]
        layer = {}
        for i, nm_ in enumerate(names):
            parts_ = nm_.split(".")
            li = next((parts_[t + 1] for t in range(len(parts_) - 1) if parts_[t] == "layers"), "?")
            layer[li] = layer.get(li, 0.0) + float(pp[i])
        shares.append({"k": k, "mu": float(th[k]), "max_factor_share": float(p[top[0]]),
                       "participation_factors": pr_side, "A_share": pa, "B_share": 1 - pa,
                       "max_pair_share": float(pp.max()), "participation_pairs": float(1.0 / np.sum(pp ** 2)),
                       "top_factors": [{"name": names[t // 2], "side": "AB"[t % 2], "share": float(p[t])}
                                       for t in top],
                       "layer_share": layer})
        log(f"mode {k}: μ {th[k]:.4f} max factor share {p[top[0]]:.3f} ({names[top[0] // 2]} {'AB'[top[0] % 2]}), "
            f"participation {pr_side:.1f} factors, A share {pa:.3f}")
        del e
    res["mode_shares"] = shares
    res["edge_ratio_run"] = res["mu_top"][0] / thr
    res["seconds"] = time.time() - t0
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    log(f"wrote {OUT}; total {res['seconds']:.0f} s")
    sys.stdout.flush()
    os._exit(0)


ps._measure_mean = _measure_mean_edge
sys.argv = ["train_lora.py"] + sys.argv[1:]
runpy.run_path("train_lora.py", run_name="__main__")
