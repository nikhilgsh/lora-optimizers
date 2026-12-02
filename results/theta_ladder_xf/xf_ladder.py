"""[theta_ladder_xf copy of results/matched_states/mspec_ladder.py with MS_MODE=m3 from results/bulk_spread/bspread_wrap.py:
cross-fit deflated bulk moments tau, mu2, mu3 on GN sets B, C, D with Q the 20-step Krylov basis of M_A.]
[matched_states copy of results/m_spectrum/mspec_wrap.py: MS_METRIC = "th<theta>" (d-side D^-1/2 = rdinv(q, theta),
polon's own rank-k X held fixed) or "I"; the rung equal to the run's own delta uses the fitted scales, every other rung
the merged-Frobenius counterfactual scales. nu is the run's (Nesterov 0.0706 here).]
Population spectrum of the whole-network preconditioned curvature M = Y^1/2 G Y^1/2 at a polon checkpoint, cross-fit.

Runs train_lora.py (resume + one step, as results/repair_noise/stepmap_wrap.py) with precond_sharpness.measure replaced.
At the captured state of step S+1:
  Y   the noise-averaged (mean-map) linearized step of precond_sharpness: P_eff = s K^T Wop K per factor, with the
      run's momentum factor nu (0.0526 for --no-cw_nesterov) and b_seq = LORA_SHARP_BSEQ documents per step. Its
      noise statistics come from held-out documents [MS_NOISE0, MS_NOISE0 + MS_NOISE_N), disjoint from both GN sets.
      d-side metric (MS_METRIC): polon = the optimizer's own K (D^-1/2 and the rank-k X as the step applies them);
      polon_d8 = the same X with D^-1/2 = rdinv(q, 1e-8); I = identity d side (K = I). For polon the factor scales s
      are fitted to the realized step; for the counterfactuals s comes from the merged Frobenius rule at each pair's
      own effective lr (fitted on polon's step), applied to the counterfactual directions K^T msign(K q).
  G   exact token-mean Gauss-Newton (nlalib NetworkGN) on held-out contexts. A = [0, k), B = [k, 2k), k = MS_K.
Per Rademacher probe p (seed MS_SEED + p): Lanczos with full reorthogonalisation on M_A = P^1/2 G_A P^1/2 (Z space,
the precond_sharpness Sandwich), MS_ITERS steps, basis Q on the host. Every step also applies M_B to the same basis
vector, so T_B = Q^T M_B Q (the compression of the cross-fit operator to A's Krylov space) costs no extra products.
  in-sample   Ritz values theta (eig of the Lanczos tridiagonal T_A), SLQ rule (theta, D * U[0]^2), z^T M_A z
  cross-fit   Ritz vectors' Rayleigh quotients under M_B: diag(Y^T T_B Y); rule of T_B (eig, weights of e_1);
              z^T M_B z = D * T_B[0, 0]
Units: lambda is the per-step eigenvalue at the current lr. z = 2 mu S with S = sum_t eps_t over the run's schedule
(linear, eps_t proportional to lr(t), metric held at this state): z = lambda * 2 sum_t eta(t) / eta_now.
tr f(M) = sum_i mu_i^2 phi(2 mu_i S) = (1 / 4S^2) sum_i z_i^2 phi(z_i); the noise loss of theta_derivation.md (1) is
L_noise = (c_1 / S^2) / (8 N_tok) * sum_i z_i^2 phi(z_i), c_1 / S^2 = sum eta^2 / (sum eta)^2.
env: MS_OUT (prefix), MS_K, MS_METRIC, MS_PROBES, MS_ITERS (40), MS_SEED (1000), MS_NOISE0 (256), MS_NOISE_N (128),
     MS_NTOK (23456), LORA_SHARP_BSEQ (61.6), MS_DRY=1 (setup, scales and one timed product only).
"""
# SPLIT: deflation basis Q = MS_ITERS-step Lanczos Krylov basis of M_A, A = GN contexts [0, k) (the selection set);
# bulk moments tau = tr(P M_D P), mu2 = tr(P M_C P M_D P), mu3 = tr(P M_B P M_C P M_D P) on B = [k, 2k), C = [2k, 3k),
# D = [3k, 4k), all disjoint from A and each other; Hutchinson probes seeds MS_BSEED + p independent of the Lanczos start;
# mean-map noise on [MS_NOISE0, MS_NOISE0 + MS_NOISE_N), MS_NOISE0 >= 4k asserted for m3.
import importlib.util
import json
import math
import os
import runpy
import sys
import time

import numpy as np
import torch

from lora_playground import precond_sharpness as PS
from lora_playground.applied_metric import rdinv
from lora_playground.optim import merged_fro_step

_spec = importlib.util.spec_from_file_location(
    "nm", "/mnt/home/nghosh/lora/results/nonmyopic/nm.py")
nm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nm)                         # phi(z) = 3 int_0^1 x^2 e^{-z x^2} dx (theta_derivation.md)

OUT = os.environ["MS_OUT"]
KC = int(os.environ["MS_K"])
METRIC = os.environ.get("MS_METRIC", "polon")
NPROBE = int(os.environ.get("MS_PROBES", "1"))
ITERS = int(os.environ.get("MS_ITERS", "40"))
SEED = int(os.environ.get("MS_SEED", "1000"))
N0 = int(os.environ.get("MS_NOISE0", "256"))
NN = int(os.environ.get("MS_NOISE_N", "128"))
NTOK = float(os.environ.get("MS_NTOK", "23456"))
DRY = os.environ.get("MS_DRY") == "1"
ZTH = (0.1, 1.0, 10.0)
assert METRIC in ("I", "own", "polonrule") or METRIC.startswith(("th", "raw", "wht")), METRIC
# raw<k> / wht<k>: LowRankCurvatureWhitenLoRA damped_placement "raw" / "whitened" with damped_theta_rule "fixed",
# θ̃ = k·δ_run (polon units), formed from the optimizer's own code: raw = opt._dmp_factor (D^-1/2 Λ^-1/2 and the
# rank-k root with basis Λ^-1/2 U and matrix core C, as _rdinv_side / _lowrank_group deploy them); whitened =
# K -> (K + θ')/(1 + θ'), θ' = θ̃ d / tr D_r (as _dmp_sync / _lowrank_group). D_r = D_t = polon's D at this state.
DMP = (METRIC[:3], float(METRIC[3:])) if METRIC.startswith(("raw", "wht")) else None
# own: the run's own applied metric (fitted scales). polonrule: polon's rule at this state, D^-1/2 = rdinv(q, 1e-4) and
# the Nystrom sketch's (U, K) (the oi tracker switched off for the capture), for a cand (lowrank_track=oi) state.
THETA = float(METRIC[2:]) if METRIC.startswith("th") else (1e-4 if METRIC == "polonrule" else None)
MODE = os.environ.get("MS_MODE", "lanczos")
# MS_MODE=moments: cross-fit Hutchinson moments on four disjoint GN sets A, B, C, D = [0,k), [k,2k), [2k,3k), [3k,4k).
# Per Rademacher z (entries +-1): a = M_A z, d = M_D z, cd = M_C d, bcd = M_B cd;
#   m1 = z.a, m2 = a.d = z M_A M_D z, m3 = a.cd = z M_A M_C M_D z, m4 = a.bcd = z M_A M_B M_C M_D z.
# Independent sets make each an unbiased estimate of tr(Mbar^j) with Mbar = E[M_set] (no in-sample bias);
# a.a = z M_A^2 z is the in-sample second moment, logged for the bias. Noise documents must start at >= 4k.
assert MODE in ("lanczos", "moments", "m3"), MODE
assert N0 >= (4 if MODE in ("moments", "m3") else 2) * KC, "mean-map noise documents overlap the GN sets"


def _arg(flag, typ, default=None):
    v = [sys.argv[i + 1] for i, t in enumerate(sys.argv[:-1]) if t == flag]
    if not v and default is not None:
        return default
    return typ(v[-1])


T_RUN = _arg("--max_steps", int)
_sched = _arg("--lr_scheduler_type", str)
assert _arg("--warmup_steps", int, 0) == 0 and (_sched == "linear" or (_sched == "hold_power" and _arg("--hold_frac", float) == 0
                                                                    and _arg("--decay_power", float, 1.0) == 1.0)), _sched


def fz(z):
    z = np.clip(np.asarray(z, float), 0.0, None)
    return z * z * nm.phi(z)


def rule_stats(nodes, counts, zfac):
    """tr M, tr f (in z units), and the count / trace mass above each z threshold of a discrete rule."""
    nodes, counts = np.asarray(nodes, float), np.asarray(counts, float)
    z = np.clip(nodes, 0.0, None) * zfac
    trm = float((counts * np.clip(nodes, 0.0, None)).sum())
    out = {"trM": trm, "sum_z2phi": float((counts * fz(z)).sum())}
    for t in ZTH:
        sel = z > t
        out[f"count_z_gt_{t:g}"] = float(counts[sel].sum())
        out[f"massfrac_z_gt_{t:g}"] = float((counts[sel] * nodes[sel]).sum() / trm) if trm > 0 else float("nan")
    return out


def measure(opt, cap, deltas, probe, **_kw):
    from nlalib.lanczos import lanczos_full
    from nlalib.polar import Sandwich
    from nlalib.slq import rademacher
    t0 = time.time()
    log = lambda m: print(f"MS [{time.time() - t0:6.0f}s] {m}", flush=True)
    bseq = PS._bseq_from_env()
    assert len(probe.ctx) >= N0 + NN, (len(probe.ctx), N0 + NN)
    fm = PS.build(opt, cap)
    PS.fit_scales(fm, deltas)
    nu = PS.momentum_noise_factor(fm.mu, fm.omega == fm.mu and fm.omega < 1.0)
    nf = len(fm.q)
    shapes = [fm.q[i].shape for i in range(nf)]
    sizes = [int(np.prod(s)) for s in shapes]
    off = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    D = int(off[-1])
    dev = fm.q[0].device
    lr_now = float(opt.param_groups[0]["lr"])
    lr_peak = float(opt.param_groups[0].get("initial_lr", lr_now))
    eta_now = lr_now / lr_peak
    eta = 1.0 - np.arange(T_RUN) / T_RUN
    zfac = 2.0 * eta.sum() / eta_now
    c1_S2 = float((eta ** 2).sum() / eta.sum() ** 2)
    log(f"nf {nf} D {D} nu {nu:.5f} b_seq {bseq} lr_now {lr_now:.5g} lr_peak {lr_peak:.5g} eta_now {eta_now:.5f} "
        f"zfac {zfac:.1f} c1/S^2 {c1_S2:.4e} fit_resid max {max(fm.fit_resid):.2e} metric {METRIC} k {KC}")
    assert abs(nu - float(os.environ.get("MS_NU_EXPECT", "0.0706"))) < 1e-3, nu

    # d-side diagonals: the captured ones must be rdinv(q, delta_run) (variant A, no diag tracker), else a swap is wrong
    d_run = opt.delta if getattr(opt, "rdinv_delta", None) is None else opt.rdinv_delta
    err = 0.0
    for idxs, (Qw, Pw) in cap["dside"].items():
        Q = torch.stack([cap["state"][i]["Q"] for i in idxs])
        P = torch.stack([cap["state"][i]["P"] for i in idxs])
        err = max(err, float(((rdinv(Q, d_run) - Qw).abs() / Qw.abs()).max()), float(((rdinv(P, d_run) - Pw).abs() / Pw.abs()).max()))
    log(f"captured D^-1/2 vs rdinv(q, {d_run:g}): max rel diff {err:.2e}; lowrank groups {len(cap['lowrank'])}")
    assert err < 1e-4, err

    # merged-Frobenius bookkeeping on polon's own (fitted) step: per pair s1 = 1 / merged norm of the unit directions
    def pair_terms(fmx):
        s1, nA, nB = [], [], []
        for p in range(nf // 2):
            WA, WB = fmx.direction(2 * p).float(), fmx.direction(2 * p + 1).float()
            _, _, s, _ = merged_fro_step(fmx.theta0[2 * p][None], fmx.theta0[2 * p + 1][None], WA[None], WB[None], 1.0)
            s1.append(float(s.reshape(-1)[0])); nA.append(float(WA.norm())); nB.append(float(WB.norm()))
        return np.array(s1), np.array(nA), np.array(nB)
    s1, nA, nB = pair_terms(fm)
    sc = np.array(fm.scales)
    spA, spB = sc[0::2] * nA, sc[1::2] * nB                      # fitted s_pair from each factor
    lr_pair = spA / s1
    log(f"fitted s_pair A vs B max rel diff {np.max(np.abs(spA - spB) / np.abs(spA)):.2e}; lr_pair / lr_now: median "
        f"{np.median(lr_pair) / lr_now:.4f} min {lr_pair.min() / lr_now:.4f} max {lr_pair.max() / lr_now:.4f}")

    fmx, scales = fm, list(fm.scales)
    own = METRIC == "own" or (METRIC.startswith("th") and abs(THETA / d_run - 1) < 1e-9)
    if METRIC == "polonrule":
        assert getattr(opt, "_oi_on", False), "polonrule is for an oi-tracking (cand) state"
        opt._lr_cache.clear(); opt._oi_on = False
        lr_polon = {}
        for idxs in PS._groups(opt.pairs):
            lr = opt._lowrank_group(idxs)
            if lr is not None:
                lr_polon[tuple(idxs)] = {sd: tuple(t.detach().float().clone() for t in v) for sd, v in lr.items()}
        opt._oi_on = True; opt._lr_cache.clear()
        dU = max(float((lr_polon[k_]["A"][0] - cap["lowrank"][k_]["A"][0]).abs().max()) for k_ in lr_polon)
        log(f"polonrule: sketch pairs for {len(lr_polon)} groups; max |U_sketch - U_tracked| side A {dU:.3e}")
    log(f"metric {METRIC}: theta {THETA} run delta {d_run:g} own {own}")
    if not own:
        cap2 = dict(cap)
        if DMP is not None:
            assert hasattr(opt, "_dmp_factor"), type(opt)
            tt = DMP[1] * d_run
            cap2["dside"], cap2["lowrank"] = {}, {}
            dmp_info = []
            for idxs, (Qw, Pw) in cap["dside"].items():
                lr0 = cap["lowrank"][idxs]
                new_lr, new_d = {}, {}
                for side, w0, key in (("A", Qw, "Q"), ("B", Pw, "P")):
                    U, km1, _ = lr0[side]
                    K = km1 + 1.0
                    x = torch.stack([cap["state"][i][key] for i in idxs])
                    Dr = w0.square().reciprocal()                       # polon's D (= opt._rdinv(x)^-2, checked above)
                    live = (x.amax(-1) > 1e-30).float()                 # damping_theta guard: θ̃ = 0 where q ≡ 0
                    th = torch.full((x.shape[0],), tt, device=x.device) * live
                    if DMP[0] == "raw":
                        Lh, C = opt._dmp_factor(U.float(), K.float(), Dr.float(), th.float())
                        new_lr[side] = (Lh.unsqueeze(-1) * U, K - 1.0, C)
                        new_d[side] = w0 * Lh
                        dmp_info.append(float((1.0 / Lh.square()).amax()))
                    else:
                        w = (th * Dr.shape[-1] / Dr.sum(-1)).unsqueeze(-1)
                        lam = (K + w) / (1.0 + w)
                        new_lr[side] = (U, lam - 1.0, lam.rsqrt() - 1.0)
                        new_d[side] = w0
                        dmp_info.append(float(w.median()))
                cap2["dside"][idxs] = (new_d["A"], new_d["B"])
                cap2["lowrank"][idxs] = new_lr
            log(f"{METRIC}: damped_placement {DMP[0]} theta~ {tt:g} (= {DMP[1]:g} delta); "
                + ("max Lambda = 1 + theta~/D_r " if DMP[0] == "raw" else "median theta' ") + f"{np.median(dmp_info):.4g} "
                  f"(range {min(dmp_info):.4g} .. {max(dmp_info):.4g})")
        elif THETA is not None:
            cap2["dside"] = {}
            for idxs in cap["dside"]:
                Q = torch.stack([cap["state"][i]["Q"] for i in idxs])
                P = torch.stack([cap["state"][i]["P"] for i in idxs])
                cap2["dside"][idxs] = (rdinv(Q, THETA), rdinv(P, THETA))
        else:
            cap2["dside"] = {k: (torch.ones_like(a), torch.ones_like(b)) for k, (a, b) in cap["dside"].items()}
            cap2["lowrank"] = {}
        if METRIC == "polonrule":
            cap2["lowrank"] = lr_polon
        fmx = PS.build(opt, cap2)
        s1x, nAx, nBx = pair_terms(fmx)
        spx = lr_pair * s1x
        scales = [None] * nf
        scales[0::2] = list(spx / nAx)
        scales[1::2] = list(spx / nBx)
        fmx.scales = scales
        log(f"{METRIC}: s_pair / polon s_pair median {np.median(spx / spA):.4f} (min {np.min(spx / spA):.4f}, "
            f"max {np.max(spx / spA):.4f})")

    # mean map from the disjoint noise documents
    stats = PS.NoiseStats(fmx)
    for g in PS.per_sequence_grads(probe, fm.theta0, range(N0, N0 + NN)):
        stats.add(g)
    parts, info = stats.mean_map(scales, bseq, nu, inplace=True)
    del stats
    log(f"mean map ({NN} docs from {N0}) trPCov {info['trPCov']:.4f}")

    gA = PS.HeldoutProbe(probe.model, probe.factors, probe.ctx[:KC], probe.masks[:KC])
    gB = PS.HeldoutProbe(probe.model, probe.factors, probe.ctx[KC:2 * KC], probe.masks[KC:2 * KC])
    log(f"GN A: contexts 0..{KC - 1} ({gA.ntok:.0f} tokens); B: {KC}..{2 * KC - 1} ({gB.ntok:.0f} tokens)")

    def split(x):
        return [x[off[i]:off[i + 1]].reshape(shapes[i]) for i in range(nf)]

    def cat(xs):
        return torch.cat([x.reshape(-1).double() for x in xs])

    def gn_of(g):
        def apply(x):
            zs = split(x)
            gs = g.gn_apply([fmx.k_out[i](zs[i].float()) for i in range(nf)])
            return cat([fmx.k_in[i](gs[i]) for i in range(nf)])
        return apply

    def half_all(x):
        return cat(PS.mean_half(parts, [z.double() for z in split(x)]))
    sA, sB = Sandwich(half_all, gn_of(gA)), Sandwich(half_all, gn_of(gB))

    torch.cuda.synchronize(); tt = time.time()
    v = rademacher(D, 7, dev, torch.float64) / math.sqrt(D)
    qa = float((v * sA(0, v)).sum()); torch.cuda.synchronize(); ta = time.time() - tt
    tt = time.time(); qb = float((v * sB(0, v)).sum()); torch.cuda.synchronize(); tb = time.time() - tt
    log(f"TIMING one product: A {ta:.1f} s, B {tb:.1f} s; projected per probe {ITERS * (ta + tb) / 60:.1f} min, "
        f"all {NPROBE} probes {NPROBE * ITERS * (ta + tb) / 3600:.2f} h; random Rayleigh A {qa:.3e} B {qb:.3e} "
        f"(z {qa * zfac:.3f} / {qb * zfac:.3f}); peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    res = {"metric": METRIC, "theta": THETA, "run_delta": d_run, "own": own, "k": KC, "D": D, "nu": nu, "b_seq": bseq, "lr_now": lr_now, "eta_now": eta_now,
           "zfac": zfac, "c1_over_S2": c1_S2, "ntok_step": NTOK, "T_run": T_RUN, "noise_docs": [N0, N0 + NN],
           "ctx_A": [0, KC], "ctx_B": [KC, 2 * KC], "ntok_A": gA.ntok, "ntok_B": gB.ntok, "iters": ITERS,
           "trPCov": info["trPCov"], "dside_check": err, "lr_pair_over_lr_now": (lr_pair / lr_now).tolist(),
           "scales": [float(s) for s in scales], "rand_rayleigh": [qa, qb], "sec_product": [ta, tb],
           "edge": PS.momentum_threshold(fm.mu, fm.omega), "probes": []}
    if DRY:
        json.dump(res, open(OUT + "_dry.json", "w"), indent=1)
        print("MS_DONE dry", flush=True)
        sys.exit(0)

    if MODE == "m3":
        # results/bulk_spread/bspread_wrap.py MS_MODE=m3, same math: Q = Lanczos basis of M_A from rademacher(SEED)
        # (the k64 lanczos-mode start vector, so alpha reproduces that run); P = I - QQ^T; per probe u = P z (seed
        # MS_BSEED + p): d = P M_D u, c = P M_C d, b = M_B c; tau = u.d, mu2 = u.c, mu3 = u.b.
        BSEED = int(os.environ.get("MS_BSEED", "5000"))
        gC = PS.HeldoutProbe(probe.model, probe.factors, probe.ctx[2 * KC:3 * KC], probe.masks[2 * KC:3 * KC])
        gD = PS.HeldoutProbe(probe.model, probe.factors, probe.ctx[3 * KC:4 * KC], probe.masks[3 * KC:4 * KC])
        sC, sD = Sandwich(half_all, gn_of(gC)), Sandwich(half_all, gn_of(gD))
        res.update(ctx_C=[2 * KC, 3 * KC], ctx_D=[3 * KC, 4 * KC], ntok_C=gC.ntok, ntok_D=gD.ntok, bseed=BSEED)
        z0 = rademacher(D, SEED, dev, torch.float32)
        tl = time.time()

        # MS_M3_TB=1: also apply M_B to each Krylov vector (host copy), giving the cross-fit compression T_B = Q^T M_B Q
        # of the k64 lanczos mode (the resolved nodes) from the same run.
        WB = torch.empty(ITERS, D, dtype=torch.float32) if os.environ.get("MS_M3_TB") == "1" else None

        def prodA(j, q):
            if j < 2 or j % 5 == 4:
                log(f"lanczos A step {j + 1}/{ITERS} ({(time.time() - tl) / (j + 1):.1f} s/step)")
            if WB is not None:
                WB[j].copy_(sB(0, q.double()).float())
            return sA(0, q.double())
        out = lanczos_full(prodA, z0, ITERS, dot_dtype=torch.float32, gpu_rows=ITERS, pin_host=False)
        a_, b_ = np.asarray(out["alpha"]), np.asarray(out["beta"])
        Q = out["Qg"][:len(a_)]
        assert out["Qc"] is None
        m = Q.shape[0]
        ch = 1 << 24
        if WB is not None:
            Cb = torch.zeros(m, m, dtype=torch.float64, device=dev)
            for s0 in range(0, D, ch):
                Cb += Q[:, s0:s0 + ch].double() @ WB[:m, s0:s0 + ch].to(dev).double().T
            Cb = Cb.cpu().numpy()
            res["TB"] = (0.5 * (Cb + Cb.T)).tolist()
            res["TB_asym"] = float(np.abs(Cb - Cb.T).max() / np.abs(Cb).max())
            log(f"T_B captured: asym {res['TB_asym']:.1e}; top z {np.round(np.sort(np.linalg.eigvalsh(np.array(res['TB'])))[::-1][:5] * zfac, 1).tolist()}")
            del WB
        G = torch.zeros(m, m, dtype=torch.float64, device=dev)
        for s0 in range(0, D, ch):
            Qk = Q[:, s0:s0 + ch].double(); G += Qk @ Qk.T
        orth = float((G - torch.eye(m, device=dev, dtype=torch.float64)).abs().max())
        res.update(alpha=a_.tolist(), beta=b_.tolist(), m=m, orth_err=orth, lanczos_seconds=time.time() - tl)
        log(f"LANCZOS done m {m} in {(time.time() - tl) / 60:.1f} min; |QQ^T - I|max {orth:.2e}; alpha[:3] {a_[:3]}")
        assert orth < 1e-3, orth
        json.dump(res, open(OUT + ".json", "w"), indent=1)

        def proj(x):
            c = torch.zeros(m, dtype=torch.float64, device=dev)
            for s0 in range(0, D, ch):
                c += Q[:, s0:s0 + ch].double() @ x[s0:s0 + ch]
            y = x.clone()
            for s0 in range(0, D, ch):
                y[s0:s0 + ch] -= Q[:, s0:s0 + ch].double().T @ c
            return y, c
        res["m3"] = []
        for p in range(NPROBE):
            tp = time.time()
            z = rademacher(D, BSEED + p, dev, torch.float64)
            u, _ = proj(z); del z
            d, _ = proj(sD(0, u)); c, _ = proj(sC(0, d)); b = sB(0, c)
            rec = {"seed": BSEED + p, "tau_D": float((u * d).sum()), "mu2_CD": float((u * c).sum()),
                   "mu3_BCD": float((u * b).sum()), "seconds": time.time() - tp}
            del u, d, c, b
            res["m3"].append(rec)
            log(f"M3 probe {p} seed {rec['seed']}: tau {rec['tau_D']:.4e} mu2 {rec['mu2_CD']:.4e} mu3 {rec['mu3_BCD']:.4e} | "
                f"mu3/mu2 z {zfac * rec['mu3_BCD'] / rec['mu2_CD']:.1f} | {rec['seconds']:.0f} s | peak mem "
                f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
            json.dump(res, open(OUT + ".json", "w"), indent=1)
        print("MS_DONE", flush=True)
        sys.exit(0)

    if MODE == "moments":
        gC = PS.HeldoutProbe(probe.model, probe.factors, probe.ctx[2 * KC:3 * KC], probe.masks[2 * KC:3 * KC])
        gD = PS.HeldoutProbe(probe.model, probe.factors, probe.ctx[3 * KC:4 * KC], probe.masks[3 * KC:4 * KC])
        sC, sD = Sandwich(half_all, gn_of(gC)), Sandwich(half_all, gn_of(gD))
        res["ctx_C"], res["ctx_D"], res["ntok_C"], res["ntok_D"] = [2 * KC, 3 * KC], [3 * KC, 4 * KC], gC.ntok, gD.ntok
        res["moments"] = []
        dot = lambda x, y: float((x * y).sum())
        for p in range(NPROBE):
            tp = time.time()
            z = rademacher(D, SEED + p, dev, torch.float64)
            a = sA(0, z); d = sD(0, z)
            cd = sC(0, d); bcd = sB(0, cd)
            rec = {"seed": SEED + p, "m1_A": dot(z, a), "m1_D": dot(z, d), "m2": dot(a, d), "m3": dot(a, cd),
                   "m4": dot(a, bcd), "m2_in_A": dot(a, a), "seconds": time.time() - tp}
            res["moments"].append(rec)
            del z, a, d, cd, bcd
            log(f"MOMENTS probe {p} seed {SEED + p}: m1 A {rec['m1_A']:.4e} D {rec['m1_D']:.4e} | m2 {rec['m2']:.4e} "
                f"(in-sample A {rec['m2_in_A']:.4e}) | m3 {rec['m3']:.4e} | m4 {rec['m4']:.4e} | {rec['seconds']:.0f} s")
            json.dump(res, open(OUT + ".json", "w"), indent=1)
        print("MS_DONE", flush=True)
        sys.exit(0)

    for p in range(NPROBE):
        z0 = rademacher(D, SEED + p, dev, torch.float32)
        WB = torch.empty(ITERS, D, dtype=torch.float32)                 # M_B q_j, host
        tp = time.time()

        def product(j, q):
            q64 = q.double()
            wa = sA(0, q64)
            WB[j].copy_(sB(0, q64).float())
            if j < 2 or j % 5 == 4:
                log(f"probe {p} lanczos step {j + 1}/{ITERS} ({(time.time() - tp) / (j + 1):.1f} s/step)")
            return wa
        out = lanczos_full(product, z0, ITERS, dot_dtype=torch.float32, gpu_rows=4, pin_host=False)
        a, b = np.asarray(out["alpha"]), np.asarray(out["beta"])
        m = len(a)
        Qg, Qc = out["Qg"], out["Qc"]
        C = torch.zeros(m, m, dtype=torch.float64, device=dev)
        ch = 1 << 24
        for s0 in range(0, D, ch):
            Qk = Qg[:, s0:s0 + ch].double()
            if Qc is not None:
                Qk = torch.cat([Qk, Qc[:, s0:s0 + ch].to(dev).double()])
            C += Qk @ WB[:m, s0:s0 + ch].to(dev).double().T            # C[i, j] = q_i . M_B q_j
        C = C.cpu().numpy()
        asym = float(np.abs(C - C.T).max() / np.abs(C).max())
        TB = 0.5 * (C + C.T)
        TA = np.diag(a) + np.diag(b[:m - 1], 1) + np.diag(b[:m - 1], -1)
        thA, YA = np.linalg.eigh(TA)
        o = np.argsort(thA)[::-1]
        thA, YA = thA[o], YA[:, o]
        xB = np.einsum("ik,ij,jk->k", YA, TB, YA)                      # Ritz vectors' B Rayleigh quotients
        thB, UB = np.linalg.eigh(TB)
        oB = np.argsort(thB)[::-1]
        thB, UB = thB[oB], UB[:, oB]
        # orthogonality of the stored basis (first rows), a sanity check on the compression
        rec = {"probe": p, "seed": SEED + p, "m": m, "alpha": a.tolist(), "beta": b.tolist(), "TB": TB.tolist(),
               "TB_asym": asym, "ritz_in": thA.tolist(), "ritz_cross": xB.tolist(), "eig_TB": thB.tolist(),
               "w_in": (YA[0] ** 2).tolist(), "w_TB": (UB[0] ** 2).tolist(),
               "hutch_A": D * float(a[0]), "hutch_B": D * float(TB[0, 0]),
               "in": rule_stats(thA, D * YA[0] ** 2, zfac), "cross": rule_stats(thB, D * UB[0] ** 2, zfac),
               "seconds": time.time() - tp}
        res["probes"].append(rec)
        log(f"PROBE {p}: tr M A {rec['hutch_A']:.4e} B {rec['hutch_B']:.4e}; TB asym {asym:.1e}; {rec['seconds'] / 60:.1f} min")
        log("TOP10 k | in-sample lambda (z) | cross-fit lambda (z) | ratio")
        for i in range(min(10, m)):
            log(f"TOP10 {i + 1:2d} | {thA[i]:.4e} ({thA[i] * zfac:9.2f}) | {xB[i]:.4e} ({xB[i] * zfac:9.3f}) | "
                f"{thA[i] / max(xB[i], 1e-300):9.1f}")
        for kind in ("in", "cross"):
            r = rec[kind]
            log(f"RULE {kind}: trM {r['trM']:.4e} sum z2phi {r['sum_z2phi']:.4e} L_noise "
                f"{r['sum_z2phi'] * c1_S2 / (8 * NTOK):.4e} | count z>0.1 {r['count_z_gt_0.1']:.3e} z>1 "
                f"{r['count_z_gt_1']:.3e} z>10 {r['count_z_gt_10']:.3e} | massfrac {r['massfrac_z_gt_0.1']:.3f} "
                f"{r['massfrac_z_gt_1']:.3f} {r['massfrac_z_gt_10']:.3f}")
        del out, Qg, Qc, WB
        json.dump(res, open(OUT + ".json", "w"), indent=1)
    print("MS_DONE", flush=True)
    sys.exit(0)


PS.measure = measure
print("MS mspec wrap", PS.__file__, flush=True)
sys.argv = [os.path.join(os.getcwd(), "train_lora.py")] + sys.argv[1:]
runpy.run_path(os.path.join(os.getcwd(), "train_lora.py"), run_name="__main__")
