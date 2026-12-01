"""Hypothesis B: step noise = Fisher noise pushed through the Jacobian of polon's step map at the momentum state.

Runs train_lora.py with precond_sharpness's mean-map measurement replaced (as results/flipflop/modes_wrap.py; no tracked
file edited). At the step-2000 state of one arm:
  fm            polon's frozen per-factor map: direction(i, q) = K_i^T msign(K_i q) (PS.build), scales s_i fitted to the
                step taken at 2001 (PS.fit_scales), so the realized step is Delta_i = -s_i direction(i, q_i).
  parts         the mean map at b_seq = 61.6 documents (identical to modes_wrap), M = K^T o half, P_eff = M M^T.
  V             the saved top-20 Ritz vectors of M^T G M (flipflop ritz_vectors.pt, Z space); recheck z_0 by one product.
Per held-out document j (128) and factor i, with zeta_ij = g_ij (centred over j afterwards; all maps are linear):
  lin   y = half(K zeta)                              the mean-map (deterministic-equivalent) linear model, Var = nu n_k
  jac   y = s_i half^-1( P_i[K zeta] )                exact step-map linearization: P_i = D msign at K_i q_i
                                                      (nlalib.polar.PolarJacobian, one SVD per factor)
  (y = M^-1 Delta coordinates, the same ones x_direct of the realized steps uses: M^-1 K^T s P[.] = s half^-1 P[.])
Projections p[var][k, i, j] = V_k,i . y_ij. Per mode k, with the per-step noise scale nu / b_seq on the per-document
covariance (Cov_step = Cov_doc / b_seq, momentum filter sum a^2 = nu):
  coherent  Var_j( sum_i p_kij ) nu / b_seq           (per-document phases kept across factors)
  pinched   sum_i Var_j( p_kij ) nu / b_seq           (each factor's contribution shuffled independently over documents:
                                                       cross-side phase decoherence)
Random-direction level: tr Cov(y) / D (the expectation over Gaussian directions), per variant.
Output: RN_OUT.pt / RN_OUT.json; realized Var_t(x_k) from results/flipflop/<arm>_modes.pt in the json.
env: RN_OUT, RN_VEC (ritz_vectors.pt), RN_REAL (flipflop *_modes.pt), RN_BSEQ (default 61.6)."""
import json
import os
import runpy
import sys
import time

import numpy as np
import torch

from lora_playground import precond_sharpness as PS

OUT = os.environ["RN_OUT"]
VEC = os.environ["RN_VEC"]
REAL = os.environ["RN_REAL"]
BSEQ = float(os.environ.get("RN_BSEQ", "61.6"))
NDOCS = int(os.environ.get("RN_NDOCS", "0"))          # smoke: limit the projection pass to this many documents


def _half_inv(parts, i, z):
    Vc, Vt, sW, tr = parts[i]
    x = PS._rows(z.float(), tr)
    y = Vc @ ((Vc.T @ x @ Vt) / sW.clamp_min(1e-30)) @ Vt.T
    return PS._rows(y, tr)


def _half(parts, i, z):
    return PS.mean_half([parts[i]], [z.float()])[0]


def _injection(fm, parts, info, probe, gprobe, nu, n, shapes, sizes, off, dev, log):
    """RN_MODE=inj: whole-network per-step noise injection of the mean-map linear model, coherent and side-pinched.
    y_j = half(K g_j) per document (Z space, the realized-step coordinate). Hutchinson over documents with multiplier
    weights: yhat = sum_j (w_j - wbar) y_j / sqrt(n-1), so E[yhat yhat^T] = Cov_doc(y).
      coherent: one weight per document (all factors share it)  -> E[yhat^T H yhat] = tr(H Cov)
      pinched:  independent weights per (document, factor)        -> E[yhat^T H yhat] = sum_s tr(H_ss Cov_ss)
    H = M^T G M (sandwich of the held-out GN, the mean map's curvature). Per-step injection = 1/2 (nu / b_seq) E[.]."""
    from nlalib.polar import Sandwich
    nf = len(sizes)
    ND = int(os.environ.get("RN_NDRAW", "8"))
    g = torch.Generator(device="cpu").manual_seed(777)
    Wc = torch.randn(ND, n, generator=g, dtype=torch.float64)
    Wp = torch.randn(ND, nf, n, generator=g, dtype=torch.float64)
    Wc -= Wc.mean(1, keepdim=True); Wp -= Wp.mean(2, keepdim=True)
    acc = {"coh": [[torch.zeros(sizes[i], device=dev) for i in range(nf)] for _ in range(ND)],
           "pin": [[torch.zeros(sizes[i], device=dev) for i in range(nf)] for _ in range(ND)]}
    # RN_DOC_START: first held-out document of the noise sample. The GN (H) uses contexts 0..LORA_SHARP_GN_CTX-1, so
    # documents from that set give an in-sample (selection-biased) tr(H Cov); start at the GN count for a cross-fit.
    j0 = int(os.environ.get("RN_DOC_START", "0"))
    n = n - j0
    Wc, Wp = Wc[:, :n] - Wc[:, :n].mean(1, keepdim=True), Wp[:, :, :n] - Wp[:, :, :n].mean(2, keepdim=True)
    log(f"inj noise documents {j0}..{j0 + n - 1}")
    it = PS.per_sequence_grads(probe, fm.theta0, range(j0, j0 + n))
    for j in range(n):
        gj = next(it)
        for i in range(nf):
            y = _half(parts, i, fm.k_in[i](gj[i].float())).reshape(-1)
            for d in range(ND):
                acc["coh"][d][i].add_(y, alpha=float(Wc[d, j]))
                acc["pin"][d][i].add_(y, alpha=float(Wp[d, i, j]))
        if j % 32 == 31:
            log(f"inj doc {j + 1}/{n} peak_mem_gb {torch.cuda.max_memory_allocated() / 2**30:.1f}")

    def split(x):
        return [x[off[i]:off[i + 1]].reshape(shapes[i]) for i in range(nf)]

    def cat(xs):
        return torch.cat([x.reshape(-1).double() for x in xs])

    def apply_A(x):
        zs = split(x)
        gs = gprobe.gn_apply([fm.k_out[i](zs[i].float()) for i in range(nf)])
        return cat([fm.k_in[i](gs[i]) for i in range(nf)])

    def half_all(x):
        return cat(PS.mean_half(parts, [z.double() for z in split(x)]))
    sand = Sandwich(half_all, apply_A)
    sc = nu / BSEQ / (n - 1)
    out = {"nu": nu, "b_seq": BSEQ, "n_docs": n, "n_draw": ND, "trPCov_meanmap": info["trPCov"]}
    for kind in ("coh", "pin"):
        q, e2 = [], []
        for d in range(ND):
            yh = cat(acc[kind][d]); acc[kind][d] = None
            q.append(float((yh * sand(0, yh)).sum()) * sc)
            e2.append(float((yh * yh).sum()) * sc)
            del yh
            log(f"inj {kind} draw {d + 1}/{ND}: 1/2 y^T H y = {0.5 * q[-1]:.3e}, nu tr Cov = {e2[-1]:.4f}")
        out[kind] = {"inj": 0.5 * float(np.mean(q)), "inj_se": 0.5 * float(np.std(q, ddof=1) / np.sqrt(ND)),
                     "nu_trCov": float(np.mean(e2)), "draws": q}
    json.dump(out, open(OUT + "_inj.json", "w"), indent=1)
    print(f"RN_INJ coherent {out['coh']['inj']:.3e} +- {out['coh']['inj_se']:.1e} | pinched {out['pin']['inj']:.3e} +- "
          f"{out['pin']['inj_se']:.1e} | nu trCov coh {out['coh']['nu_trCov']:.4f} pin {out['pin']['nu_trCov']:.4f}", flush=True)
    print("RN_DONE", flush=True)


def measure(opt, cap, deltas, probe, gprobe, *, ns, lanczos_iters, topk, b_seq, seed, basis_budget):
    from nlalib.polar import PolarJacobian, Sandwich
    t0 = time.time()
    log = lambda m: print(f"RN [{time.time() - t0:6.0f}s] {m}", flush=True)
    fm = PS.build(opt, cap)
    PS.fit_scales(fm, deltas)
    nu = PS.momentum_noise_factor(fm.mu, fm.omega == fm.mu and fm.omega < 1.0)
    nf = len(fm.q)
    n = min(max(ns), len(probe.ctx))
    shapes = [fm.q[i].shape for i in range(nf)]
    sizes = [int(np.prod(s)) for s in shapes]
    off = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    D = int(off[-1])
    dev = fm.q[0].device
    log(f"nf {nf} D {D} nu {nu:.5f} b_seq {BSEQ} n_docs {n} fit_resid max {max(fm.fit_resid):.2e}")

    # mean map (identical to modes_wrap: same probe, same b_seq, same nu)
    stats = PS.NoiseStats(fm)
    it = PS.per_sequence_grads(probe, fm.theta0, range(len(probe.ctx)))
    while stats.n < n:
        stats.add(next(it))
    parts, info = stats.mean_map(fm.scales, BSEQ, nu, inplace=True)
    del stats
    log(f"mean map done trPCov {info['trPCov']:.4f}")
    if os.environ.get("RN_MODE") == "inj":
        _injection(fm, parts, info, probe, gprobe, nu, n, shapes, sizes, off, dev, log)
        sys.exit(0)

    train_ctx = None
    if os.environ.get("RN_MODE") == "train":
        # the training microbatches that follow the hook (steps S+2 ..): pull them from the live train iterator
        nsteps = int(os.environ.get("RN_TRAIN_STEPS", "40"))
        ld, itr = max(_LOADERS, key=lambda t: len(t[0].dataset) if hasattr(t[0], "dataset") else 0)
        accum = 4
        mbs = [next(itr) for _ in range(nsteps * accum)]
        mbs = [{k: v for k, v in b.items() if torch.is_tensor(v)} for b in mbs]
        log(f"train microbatches pulled: {len(mbs)} (dataset len {len(ld.dataset)}), keys {sorted(mbs[0])}, "
            f"shape {tuple(mbs[0]['input_ids'].shape)}")
        tctx, tmasks = PS.split_contexts(mbs, 10 ** 9, dev)
        ntok = [float(m.sum()) for m in tmasks]
        log(f"train slots {len(tctx)}; loss tokens per slot mean {np.mean(ntok):.0f} sd {np.std(ntok):.0f} "
            f"min {min(ntok):.0f} max {max(ntok):.0f}")
        import copy
        train_ctx = copy.copy(probe)
        train_ctx.ctx, train_ctx.masks = tctx, tmasks
        train_ctx.ntok = float(sum(ntok))
        train_bseq = 16.0          # slots per optimizer step (batch 4 x accum 4)

    # Ritz vectors (Z space), recheck the top Rayleigh quotient against the saved z
    rv = torch.load(VEC, mmap=True, weights_only=False)
    assert [list(s) for s in shapes] == [list(s) for s in rv["shapes"]], "factor shapes differ from the saved Ritz run"
    th = np.array(rv["theta"], float)
    K = len(th)
    Vg = [rv["V"][:, off[i]:off[i + 1]].to(dev).float() for i in range(nf)]      # per factor (K, size_i), ~14 GB
    log(f"Ritz vectors on device; saved z {th[:4]}")

    def split(x):
        return [x[off[i]:off[i + 1]].reshape(shapes[i]) for i in range(nf)]

    def cat(xs):
        return torch.cat([x.reshape(-1).double() for x in xs])

    def apply_A(x):
        zs = split(x)
        gs = gprobe.gn_apply([fm.k_out[i](zs[i].float()) for i in range(nf)])
        return cat([fm.k_in[i](gs[i]) for i in range(nf)])

    def half_all(x):
        return cat(PS.mean_half(parts, [z.double() for z in split(x)]))
    v0 = torch.cat([Vg[i][0].double() for i in range(nf)])
    Hv = Sandwich(half_all, apply_A)(0, v0)
    rq0 = float((v0 * Hv).sum()); res0 = float((Hv - rq0 * v0).norm() / abs(rq0))
    del Hv, v0
    log(f"recheck: v0^T H v0 = {rq0:.3f} (saved {th[0]:.3f}), residual {res0:.2e}")
    if os.environ.get("RN_MODE") == "zcross":
        # cross-fit curvature: Rayleigh quotients of the saved Ritz vectors (fit on GN contexts 0..31) under the GN of
        # disjoint held-out contexts (RN_ZB = "a,b"), and under the in-sample GN for reference
        a_, b_ = [int(x) for x in os.environ.get("RN_ZB", "32,64").split(",")]
        gB = PS.HeldoutProbe(probe.model, probe.factors, probe.ctx[a_:b_], probe.masks[a_:b_])

        def apply_B(x):
            zs = split(x)
            gs = gB.gn_apply([fm.k_out[i](zs[i].float()) for i in range(nf)])
            return cat([fm.k_in[i](gs[i]) for i in range(nf)])
        sandA, sandB = Sandwich(half_all, apply_A), Sandwich(half_all, apply_B)
        zA, zB = [], []
        for k in range(K):
            v = torch.cat([Vg[i][k].double() for i in range(nf)])
            zA.append(float((v * sandA(0, v)).sum())); zB.append(float((v * sandB(0, v)).sum()))
            log(f"ZCROSS k{k + 1} saved {th[k]:.3f} in-sample {zA[-1]:.3f} cross-fit[{a_}:{b_}] {zB[-1]:.3f}")
        # random-direction control: mean Rayleigh (trace / D) under both GNs
        gen = torch.Generator(device=dev).manual_seed(99)
        rA, rB = [], []
        for _ in range(4):
            v = torch.randn(D, generator=gen, device=dev, dtype=torch.float64); v /= v.norm()
            rA.append(float((v * sandA(0, v)).sum())); rB.append(float((v * sandB(0, v)).sum()))
        log(f"ZCROSS random mean Rayleigh in-sample {np.mean(rA):.3e} cross-fit {np.mean(rB):.3e}")
        json.dump({"saved": th.tolist(), "in_sample": zA, "cross_fit": zB, "ctx_B": [a_, b_], "rand_A": rA, "rand_B": rB},
                  open(OUT + "_zcross.json", "w"), indent=1)
        print("RN_DONE", flush=True)
        sys.exit(0)

    # step-map Jacobians at the momentum state (one SVD per factor), and the implemented-vs-exact msign check
    # Napkin form of B (same pass): per factor, Z = K q = U S V^T. For a test direction v in y-space the step-noise
    # projection is s <u, P[K zeta]> with u = half^-1 v; the linear model's is <half v, K zeta>. Per direction:
    #   killed fraction  ||sym(U^T u V)||^2 / ||u||^2   (the subspace P maps to 0)
    #   napkin ratio     sum_s s_s^2 ||P_s u_s||^2 / ||half v||^2   (J over linear for white K zeta)
    # for the 20 Ritz vectors and 20 Gaussian y-space directions.
    gen = torch.Generator(device=dev).manual_seed(4321)
    NR = 20
    nap = {k: np.zeros((2, K if k == "ritz" else NR)) for k in ("ritz", "rand")}     # [killed num, u norm2]
    napJ = {k: np.zeros(K if k == "ritz" else NR) for k in ("ritz", "rand")}
    napL = {k: np.zeros(K if k == "ritz" else NR) for k in ("ritz", "rand")}
    top_e = {k: np.zeros((2, K if k == "ritz" else NR)) for k in ("ritz", "rand")}
    sp_w = {k: np.zeros(K if k == "ritz" else NR) for k in ("ritz", "rand")}
    spike = []
    PJ, perr = [], 0.0
    for i in range(nf):
        Z = fm.k_in[i](fm.q[i]).double()
        pj = PolarJacobian(Z)
        PJ.append(pj)
        U, Sv, Vh = torch.linalg.svd(Z, full_matrices=False)
        spike.append((float(Sv[0] / Sv.median()), float(Sv[0] / Sv[min(9, len(Sv) - 1)])))
        ms = U @ Vh
        perr = max(perr, float((fm.polar[i](Z.float()).double() - ms).norm() / ms.norm()))
        for kind in ("ritz", "rand"):
            W = Vg[i] if kind == "ritz" else torch.randn(NR, sizes[i], generator=gen, device=dev)
            for k in range(W.shape[0]):
                v = W[k].reshape(shapes[i])
                u = _half_inv(parts, i, v).double()
                # energy on the top-1 / top-5 singular directions of the r-sized side (spike rows)
                for qi, q in enumerate((1, 5)):
                    e = (U[:, :q].T @ u) if Z.shape[0] <= Z.shape[1] else (u @ Vh[:q].T)
                    top_e[kind][qi, k] += float(e.square().sum())
                # gain-weighted spike share: per-side sigma_1 / median sigma weighted by this side's energy
                sp_w[kind][k] += float(u.square().sum()) * float(Sv[0] / Sv.median())
                blk = U.T @ u @ Vh.T
                nap[kind][0, k] += float((0.5 * (blk + blk.T)).square().sum())
                nap[kind][1, k] += float(u.square().sum())
                napJ[kind][k] += fm.scales[i] ** 2 * float(pj.apply(u, 1.0).square().sum())
                napL[kind][k] += float(_half(parts, i, v).double().square().sum())
        del U, Vh, ms, Z
    log(f"Jacobians built; implemented-vs-exact msign max rel err {perr:.2e}")
    for kind in ("ritz", "rand"):
        kf = nap[kind][0] / nap[kind][1]; rt = napJ[kind] / napL[kind]
        log(f"NAPKIN {kind}: killed fraction " + " ".join(f"{x:.3f}" for x in kf))
        log(f"NAPKIN {kind}: J/lin ratio     " + " ".join(f"{x:.2e}" for x in rt))
        log(f"SPIKE {kind}: top-1 row energy " + " ".join(f"{x:.3f}" for x in top_e[kind][0] / nap[kind][1]))
        log(f"SPIKE {kind}: top-5 row energy " + " ".join(f"{x:.3f}" for x in top_e[kind][1] / nap[kind][1]))
        log(f"SPIKE {kind}: energy-weighted sigma1/median " + " ".join(f"{x:.1f}" for x in sp_w[kind] / nap[kind][1]))
    sa = np.array(spike)
    log(f"SPIKE per side sigma1/median: median {np.median(sa[:, 0]):.1f} q10 {np.quantile(sa[:, 0], .1):.1f} "
        f"q90 {np.quantile(sa[:, 0], .9):.1f} max {sa[:, 0].max():.1f}; sigma1/sigma10 median {np.median(sa[:, 1]):.2f} "
        f"max {sa[:, 1].max():.2f}")
    json.dump({"spike_sigma1_over_median": sa[:, 0].tolist(), "spike_sigma1_over_sigma10": sa[:, 1].tolist(),
               **{f"{k}_top{q}": (top_e[k][qi] / nap[k][1]).tolist() for k in ("ritz", "rand") for qi, q in enumerate((1, 5))}},
              open(OUT + "_spike.json", "w"), indent=1)
    json.dump({"ritz_killed": (nap["ritz"][0] / nap["ritz"][1]).tolist(), "rand_killed": (nap["rand"][0] / nap["rand"][1]).tolist(),
               "ritz_J_over_lin": (napJ["ritz"] / napL["ritz"]).tolist(), "rand_J_over_lin": (napJ["rand"] / napL["rand"]).tolist(),
               "z": th.tolist()}, open(OUT + "_napkin.json", "w"), indent=1)
    if os.environ.get("RN_NAPKIN_ONLY") == "1":
        print("RN_NAPKIN_DONE", flush=True)
        sys.exit(0)

    if train_ctx is not None:
        probe_used, n, scale_b = train_ctx, len(train_ctx.ctx), train_bseq
        VARS = ("lin",)
    else:
        probe_used, scale_b = probe, BSEQ
        VARS = ("lin", "jac")
    if NDOCS:
        n = min(n, NDOCS)
    P = {v: torch.zeros(K, nf, n, dtype=torch.float64) for v in VARS}
    S1 = {v: [torch.zeros(sizes[i], dtype=torch.float64, device=dev) for i in range(nf)] for v in VARS}
    S2 = {v: 0.0 for v in VARS}
    it = PS.per_sequence_grads(probe_used, fm.theta0, range(n))
    for j in range(n):
        g = next(it)
        for i in range(nf):
            zK = fm.k_in[i](g[i].float())
            ys = {"lin": _half(parts, i, zK)}
            if "jac" in VARS:
                ys["jac"] = abs(fm.scales[i]) * _half_inv(parts, i, PJ[i].apply(zK.double(), 1.0).float())
            for v, y in ys.items():
                yf = y.reshape(-1)
                P[v][:, i, j] = (Vg[i] @ yf).double().cpu()
                S1[v][i] += yf.double()
                S2[v] += float((yf.double() ** 2).sum())
        if j % 16 == 15 or j < 2:
            log(f"doc {j + 1}/{n} peak_mem_gb {torch.cuda.max_memory_allocated() / 2**30:.1f}")
    # centre over documents and form the variances (per step: x nu / b_seq; unbiased over n docs)
    sc = nu / scale_b
    out = {"noise_source": "train" if train_ctx is not None else "heldout", "unit_per_step": scale_b, "z": th.tolist(), "rq0_recheck": rq0, "res0_recheck": res0, "polar_impl_err": perr, "nu": nu, "b_seq": BSEQ,
           "n_docs": n, "D": D, "trPCov": info["trPCov"], "scales": [float(s) for s in fm.scales]}
    for v in VARS:
        p = P[v] - P[v].mean(2, keepdim=True)
        coh = (p.sum(1) ** 2).sum(1) / (n - 1) * sc
        pin = (p ** 2).sum(2).sum(1) / (n - 1) * sc
        trc = (S2[v] - sum(float((s * s).sum()) for s in S1[v]) / n) / (n - 1) * sc
        out[v] = {"coherent": coh.tolist(), "pinched": pin.tolist(), "rand": trc / D, "trCov": trc}
        torch.save(p, OUT + f"_{v}_proj.pt")
    rr = torch.load(REAL, weights_only=False)
    x = rr["x_direct"].numpy()
    out["real"] = {"var": x.var(1).tolist(), "z": rr["z"], "rand": float(rr["y_random"].numpy().var(1).mean()),
                   "Ey2": float((rr["y_norm"].numpy() ** 2).mean())}
    json.dump(out, open(OUT + ".json", "w"), indent=1)
    vr = np.array(out["real"]["var"])
    print("RN table: k z | real | lin coh, pin | jac coh, pin  (ratios model/real)", flush=True)
    for k in range(K):
        print(f"RN {k + 1:2d} {th[k]:6.2f} | {vr[k]:.2e} | " + " | ".join(
            f"{out[v]['coherent'][k] / vr[k]:8.1f} {out[v]['pinched'][k] / vr[k]:8.1f}" for v in VARS), flush=True)
    print("RN rand real {:.2e} | ".format(out["real"]["rand"]) + " | ".join(
        f"{v} {out[v]['rand']:.2e} ({out[v]['rand'] / out['real']['rand']:.2f}x)" for v in VARS), flush=True)
    print("RN_DONE", flush=True)
    sys.exit(0)


_LOADERS = []
if os.environ.get("RN_MODE") == "train":
    import torch.utils.data as _tud
    _orig_iter = _tud.DataLoader.__iter__

    def _rec_iter(self):
        it = _orig_iter(self)
        _LOADERS.append((self, it))
        return it
    _tud.DataLoader.__iter__ = _rec_iter
PS._measure_mean = measure
print("RN stepmap wrap", PS.__file__, flush=True)
sys.argv = [os.path.join(os.getcwd(), "train_lora.py")] + sys.argv[1:]
runpy.run_path(os.path.join(os.getcwd(), "train_lora.py"), run_name="__main__")
