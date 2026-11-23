"""down_A (8192-wide input side of down_proj): block-diagonal metrics over channel orderings from cheap keys,
weight-only kernels restricted to blocks, and the banded/permutation question. Held-out as downA_structure.score_d.

Notation (layer L, step 1125): x = MLP input (2048), g = W_g x, u = W_u x, h = SiLU(g) ⊙ u (8192), w = ‖B_dᵀδ‖².
T_A = truth from the dside_kl_fit blocks; T̃_f / T̃_s = fit / score block (two folds, mean); d = E[w h hᵀ] of the fit
block (the deployable token-exact statistic); jk = E[h hᵀ] under x ~ N(μ_w, C_w) (silu_joint_kernel; the ‖e‖²-weighted
x moments of the downA_structure gather of the fit rows); N = the checkpoint Nystrom metric.

Channel orderings (perm of 8192). Similarity keys are |corr(X)| of an 8192² matrix X, ordered by recursive spectral
bisection (Fiedler vector of the normalized |corr| graph, median split; blocks of size b are subtrees):
  Tfit (oracle: the fit-block truth), dself (d of the fit block), d562 (d of the same rows at step 562: step
  stability), hco (h co-activation E[h hᵀ]), phi (gate co-activation Φ = E[φφᵀ], same rows), wu_sx (W_u S_x W_uᵀ), wg_sx (W_g S_x W_gᵀ), wgu_sx (sum of
  the two |corr|), wu_cos / wg_cos (row cosine of W_u / W_g alone, S_x = I: weight-only), jk (|corr(jk)|).
  1-D keys (sort, contiguous chunks): onrate (fraction of tokens with g > 0), diagd (diag d), idx (identity), rand.
hh = E[h hᵀ] unweighted (dside block '27|Sx'). Models per ordering and block size b: bd_d = blocks of d, bd_h = blocks of hh, bd_T = blocks of T̃_f (oracle content), bd_jk = blocks of jk;
u_<m> = m + rank-256 KL-mass correction fit on T̃_f in m-whitened coordinates (the recipe's Nystrom limit); hyb = blocks
of corr(d) inside, corr(jk) outside, truth-diagonal calibrated. Mass: share of ‖corr(T̃_s) − I‖²_F inside the blocks
(blk) or the band |pos_i − pos_j| < b (band) of the ordering.

Subcommands
  score   (GPU) one layer, one fold -> results/downA_structure/q3_L{L}_f{f}.json
  kernel  (GPU) compact x-moment forms of jk, both folds -> results/downA_structure/q3_kernel_L{L}.json
  tables  merge folds, stability of orderings across folds / steps, results/downA_structure/q3_summary.txt
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from downA_structure import ACC, C8, kl_fit_choose, load_blocks, pair_index, u_correct  # noqa: E402
from mlp_wide_structure import silu_joint_kernel, truth_block  # noqa: E402
from structure_kl import damp, logdet  # noqa: E402

D_DIR = "/mnt/ceph/users/nghosh/dside_kl_fit"
ACC562 = f"{D_DIR}/_step562.pt,{D_DIR}/b2__step562.pt"
GATHER = {0: "/mnt/ceph/users/nghosh/downA_structure/gather_fA.pt", 1: "/mnt/ceph/users/nghosh/downA_structure/gather_fB.pt"}
OUT = "results/downA_structure"
BS = (32, 64, 128, 256)
U_BS = (128, 256)
SIM_KEYS = ("Tfit", "dself", "d562", "hco", "phi", "wu_sx", "wg_sx", "wgu_sx", "wu_cos", "wg_cos", "jk")
KEYS_1D = ("onrate", "diagd", "idx", "rand")


def abs_corr(X):
    q = X.diagonal().clamp_min(1e-300).rsqrt()
    return (q[:, None] * X * q[None, :]).abs().float()


def bisect_order(A, min_size=BS[0]):
    """Recursive spectral bisection of the nonnegative similarity A (n x n): at each node the Fiedler vector of
    D^-1/2 A D^-1/2 (second-largest eigenvector, scaled by D^-1/2), median split. Returns perm (n,) with every aligned
    chunk of size min_size·2^k a subtree."""
    sets = [torch.arange(A.shape[0], device=A.device)]
    while sets[0].numel() > min_size:
        nxt = []
        for I in sets:
            S = A[I][:, I]
            deg = S.sum(1).clamp_min(1e-12)
            r = deg.rsqrt()
            _, V = torch.linalg.eigh(r[:, None] * S * r[None, :])
            f = V[:, -2] * r
            o = torch.argsort(f)
            h = I.numel() // 2
            nxt += [I[o[:h]], I[o[h:]]]
        sets = nxt
    return torch.cat(sets)


def labels_of(perm, b):
    lab = torch.empty_like(perm)
    lab[perm] = torch.arange(perm.numel(), device=perm.device) // b
    return lab


def blk(X, lab):
    return torch.where(lab[:, None] == lab[None, :], X, torch.zeros_like(X))


def mass(E2, perm, b):
    """Share of E2 (= (corr − I)², zero diagonal) inside the aligned blocks / inside the band |Δpos| < b."""
    pos = torch.empty_like(perm)
    pos[perm] = torch.arange(perm.numel(), device=perm.device)
    tot = E2.sum()
    lab = pos // b
    inb = (lab[:, None] == lab[None, :])
    band = (pos[:, None] - pos[None, :]).abs() < b
    return (E2[inb].sum() / tot).item(), (E2[band].sum() / tot).item()


def cmd_score(a):
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    dev = torch.device("cuda")
    t0 = time.time()
    L, pf = a.layer, a.fold
    psc = 1 - pf
    ps = load_blocks(ACC)
    p5 = load_blocks(ACC562)
    meta = ps[0]["meta"]
    delta = meta["delta"]
    i = pair_index(meta, L)
    assert pair_index(p5[0]["meta"], L) == i and p5[pf]["meta"]["data_start"] == ps[pf]["meta"]["data_start"]
    Nys = used_dense(*(x.to(dev).double() for x in ps[0]["used"][f"{i}|A"]))
    Tf = damp(truth_block(ps[pf], i, "A", dev), delta)
    Ts = damp(truth_block(ps[psc], i, "A", dev), delta)
    ldf, lds = logdet(Tf), logdet(Ts)
    sc = lambda M: kl_best_scale(Ts, M, lds)
    tok = lambda p: p["meta"]["tokens_per_module"]
    dd = ps[pf]["acc"][f"{i}|Sw"].to(dev).double() / tok(ps[pf])
    dd = damp(0.5 * (dd + dd.T), delta)     # pre-damped: kl_fit_choose's R adds δ again (≈ 2δ ridge; d, hh, jk alike)
    hh = ps[pf]["acc"][f"{i}|Sx"].to(dev).double() / tok(ps[pf])          # E[h hᵀ] (unweighted co-activation)
    hh = damp(0.5 * (hh + hh.T), delta)
    d5 = p5[pf]["acc"][f"{i}|Sw"].to(dev).double() / tok(p5[pf])
    gb = torch.load(GATHER[pf], weights_only=False, mmap=True)
    span = lambda p: (p["meta"]["data_start"], p["meta"]["data_start"] + p["meta"]["N"] * p["meta"]["rows_per_draw"])
    lo, hi = span(ps[pf])
    assert lo <= gb["meta"]["data_start"] < hi, (gb["meta"]["data_start"], lo, hi)
    gg = lambda k: gb["acc"][f"{L}|{k}"]
    Wg, Wu = gb["extra"][f"{L}|W_gate"].to(dev).double(), gb["extra"][f"{L}|W_up"].to(dev).double()
    chk = {"gather_start": gb["meta"]["data_start"]}
    n, sw = gg("n"), gg("sw")
    Phi = sum(gg(f"phi|Phi{c}").to(dev).double() for c in range(C8)) / n
    Sxw = sum(gg(f"phi|Sxw{c}").to(dev).double() for c in range(C8)) / sw
    mxw = sum(gg(f"phi|mxw{c}").to(dev).double() for c in range(C8)) / sw
    iu = pair_index(meta, L, "up_proj")
    Sx = ps[pf]["acc"][f"{iu}|Sx"].to(dev).double() / tok(ps[pf])        # E[xxᵀ] of the fit block (up_A's x)
    onrate = (gg("on") / n).to(dev)
    chk["Sxw_over_Sx_trace"] = (Sxw.diagonal().sum() / Sx.diagonal().sum()).item()
    C = Sxw - mxw[:, None] * mxw[None, :]
    tk = time.time()
    jk = silu_joint_kernel((Wg @ mxw).float(), (Wu @ mxw).float(), (Wg @ C @ Wg.T).float(), (Wu @ C @ Wg.T).float(),
                           (Wu @ C @ Wu.T).float()).double()
    jk = damp(0.5 * (jk + jk.T), delta)
    chk["jk_sec"] = time.time() - tk
    print(json.dumps({"event": "loaded", "L": L, "fold": pf, "chk": chk, "sec": round(time.time() - t0, 1)}), flush=True)

    kl, how, stored = {}, {}, {}

    def put(name, X, nst, as_is=False, u=False):
        try:
            Mx, h = kl_fit_choose(Tf, ldf, X, delta, as_is=as_is)
            kl[name] = sc(Mx) if Mx is not None else float("inf")
        except torch.linalg.LinAlgError:
            Mx, h, kl[name] = None, None, float("inf")
        how[name], stored[name] = h, nst
        if u and Mx is not None:
            try:
                kl[f"u_{name}"] = sc(u_correct(Tf, Mx))
            except (torch.linalg.LinAlgError, AssertionError):
                kl[f"u_{name}"] = float("inf")
            stored[f"u_{name}"] = nst + 256 * 8192 + 8192
        return Mx

    D_ = 8192
    part0 = not a.keys or a.keys.split(",")[0] == SIM_KEYS[0]
    put("nys", Nys, D_ + 256 * D_, as_is=True)
    kl["Tfit"] = sc(Tf)
    put("d", dd, D_ * D_, u=part0)
    put("jk", jk, 2048 * 2048 + 2048, u=part0)
    put("hh", hh, D_ * D_, u=part0)
    put("diagT", torch.diag(Tf.diagonal()), D_, as_is=True)
    print(json.dumps({"L": L, "fold": pf, "ref": {k: round(v, 1) for k, v in kl.items()},
                      "sec": round(time.time() - t0, 1)}), flush=True)

    # orderings
    perms, tperm = {}, {}
    sims = {"Tfit": lambda: abs_corr(Tf), "dself": lambda: abs_corr(dd), "d562": lambda: abs_corr(d5), "hco": lambda: abs_corr(hh),
            "phi": lambda: abs_corr(Phi), "wu_sx": lambda: abs_corr(Wu @ Sx @ Wu.T),
            "wg_sx": lambda: abs_corr(Wg @ Sx @ Wg.T),
            "wgu_sx": lambda: abs_corr(Wu @ Sx @ Wu.T) + abs_corr(Wg @ Sx @ Wg.T),
            "wu_cos": lambda: abs_corr(Wu @ Wu.T), "wg_cos": lambda: abs_corr(Wg @ Wg.T), "jk": lambda: abs_corr(jk)}
    keys = a.keys.split(",") if a.keys else list(SIM_KEYS + KEYS_1D)
    for k in [k for k in SIM_KEYS if k in keys]:
        tt = time.time()
        A = sims[k]()
        perms[k] = bisect_order(A)
        tperm[k] = time.time() - tt
        del A
        torch.cuda.empty_cache()
    gen = torch.Generator(device="cpu").manual_seed(0)
    perms["onrate"] = torch.argsort(onrate)
    perms["diagd"] = torch.argsort(dd.diagonal())
    perms["idx"] = torch.arange(D_, device=dev)
    perms["rand"] = torch.randperm(D_, generator=gen).to(dev)
    perms = {k: p for k, p in perms.items() if k in keys}
    print(json.dumps({"event": "perms", "sec": tperm, "total": round(time.time() - t0, 1)}), flush=True)

    # mass inside blocks / band of each ordering (held-out truth correlations)
    q = Ts.diagonal().rsqrt()
    E2 = (q[:, None] * Ts * q[None, :]).float().square()
    E2.fill_diagonal_(0)
    ms = {k: {b: mass(E2, p, b) for b in BS} for k, p in perms.items()}
    del E2
    qd = dd.diagonal().rsqrt()
    Cd = (qd[:, None] * dd * qd[None, :])
    qj = jk.diagonal().rsqrt()
    Cj = (qj[:, None] * jk * qj[None, :])
    for k, p in perms.items():
        for b in BS:
            lab = labels_of(p, b)
            nst = D_ * b
            put(f"bd_d|{k}|{b}", blk(dd, lab), nst, u=(b in U_BS))
            put(f"bd_T|{k}|{b}", blk(Tf, lab), nst)
            put(f"bd_h|{k}|{b}", blk(hh, lab), nst, u=(b == 256))
            put(f"bd_jk|{k}|{b}", blk(jk, lab), nst + 2048 * 2048, u=(b == 256 and k in ("jk", "wu_sx", "dself")))
            if b == 256 and k in ("jk", "wu_sx", "dself", "phi"):
                m = lab[:, None] == lab[None, :]
                put(f"hyb|{k}|{b}", torch.where(m, Cd, Cj), nst + 2048 * 2048, u=True)
        print(json.dumps({"L": L, "fold": pf, "key": k,
                          **{f"{m}{b}": round(kl[f"{m}|{k}|{b}"] / kl["nys"], 3) for m in ("bd_d", "bd_T") for b in BS},
                          **{f"u_bd_d{b}": round(kl[f"u_bd_d|{k}|{b}"] / kl["nys"], 3) for b in U_BS},
                          "mass": {b: [round(x, 3) for x in ms[k][b]] for b in BS},
                          "sec": round(time.time() - t0, 1)}), flush=True)
        torch.cuda.empty_cache()
    res = dict(layer=L, fold=[pf, psc], kl=kl, how=how, stored=stored, mass=ms, checks=chk, perm_sec=tperm,
               onrate_q=onrate.float().quantile(torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99], device=dev)).tolist(),
               perms={k: p.cpu().tolist() for k, p in perms.items()}, sec=time.time() - t0)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(a.out, "w"))
    print(json.dumps({"event": "done", "sec": round(time.time() - t0, 1)}), flush=True)


def cmd_kernel(a):
    """Compact forms of the weight + x-moment kernel jk (and each + rank-256 correction), one layer, both folds.
    x ~ N(μ, C) with: w = (μ_w, C_w) full (2048² + 2048 stored); wm{k} = C_w as top-k eigenpairs + diag remainder
    (k·2048 + 2·2048); nysx = C := stored up_A Nystrom metric rescaled to tr C_w (2048 + 1, the factors are already
    stored); u = unweighted (μ from gate_stats rows 310000, C = S_x of the fit block − μμᵀ); u_nysx = stored up_A metric
    rescaled to the unweighted trace. Dense apply (8192² eigh at refresh, as TABLE 5's kernel rows)."""
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    from mlp_wide_structure import phi_compressed
    dev = torch.device("cuda")
    t0 = time.time()
    L = a.layer
    ps = load_blocks(ACC)
    meta = ps[0]["meta"]
    delta = meta["delta"]
    i, iu = pair_index(meta, L), pair_index(meta, L, "up_proj")
    Nys = used_dense(*(x.to(dev).double() for x in ps[0]["used"][f"{i}|A"]))
    Snys = used_dense(*(x.to(dev).double() for x in ps[0]["used"][f"{iu}|A"]))
    gs = torch.load("/mnt/ceph/users/nghosh/mlp_wide_structure/gate_stats_step1125.pt", weights_only=False)
    mx_u = (gs["mom"][f"{L}|x"] / gs["mom"][f"{L}|n"]).to(dev).double()
    res = {"layer": L, "folds": []}
    for pf in (0, 1):
        psc = 1 - pf
        Tf = damp(truth_block(ps[pf], i, "A", dev), delta)
        Ts = damp(truth_block(ps[psc], i, "A", dev), delta)
        ldf, lds = logdet(Tf), logdet(Ts)
        gb = torch.load(GATHER[pf], weights_only=False, mmap=True)
        gg = lambda k: gb["acc"][f"{L}|{k}"]
        Wg, Wu = gb["extra"][f"{L}|W_gate"].to(dev).double(), gb["extra"][f"{L}|W_up"].to(dev).double()
        sw = gg("sw")
        Sxw = sum(gg(f"phi|Sxw{c}").to(dev).double() for c in range(C8)) / sw
        mxw = sum(gg(f"phi|mxw{c}").to(dev).double() for c in range(C8)) / sw
        Cw = Sxw - mxw[:, None] * mxw[None, :]
        Sx = ps[pf]["acc"][f"{iu}|Sx"].to(dev).double() / ps[pf]["meta"]["tokens_per_module"]
        Cu = Sx - mx_u[:, None] * mx_u[None, :]
        resc = lambda C: Snys * (C.diagonal().sum() / Snys.diagonal().sum())
        var = {"w": (mxw, Cw), "wm16": (mxw, phi_compressed(Cw, 16)), "wm64": (mxw, phi_compressed(Cw, 64)),
               "wm256": (mxw, phi_compressed(Cw, 256)), "nysx": (mxw, resc(Cw)), "u": (mx_u, Cu),
               "u_nysx": (mx_u, resc(Cu)), "w_mu0": (torch.zeros_like(mxw), Sxw)}
        kl, how = {"nys": kl_best_scale(Ts, Nys, lds), "Tfit": kl_best_scale(Ts, Tf, lds)}, {}
        for nm, (mu, C) in var.items():
            jk = silu_joint_kernel((Wg @ mu).float(), (Wu @ mu).float(), (Wg @ C @ Wg.T).float(),
                                   (Wu @ C @ Wg.T).float(), (Wu @ C @ Wu.T).float()).double()
            X = 0.5 * (jk + jk.T)
            if a.pre_damp:                    # extra ridge: kl_fit_choose's R variant then carries ≈ 2δ
                X = damp(X, delta)
            Mx, how[nm] = kl_fit_choose(Tf, ldf, X, delta)
            if Mx is None:
                kl[f"jk_{nm}"] = kl[f"u_jk_{nm}"] = float("inf")
                continue
            kl[f"jk_{nm}"] = kl_best_scale(Ts, Mx, lds)
            kl[f"u_jk_{nm}"] = kl_best_scale(Ts, u_correct(Tf, Mx), lds)
            print(json.dumps({"L": L, "fold": pf, nm: round(kl[f"jk_{nm}"] / kl["nys"], 3),
                              "u": round(kl[f"u_jk_{nm}"] / kl["nys"], 3), "how": how[nm],
                              "sec": round(time.time() - t0, 1)}), flush=True)
            del jk, Mx
            torch.cuda.empty_cache()
        res["folds"].append(dict(fit=pf, kl=kl, how=how))
        del Tf, Ts
    res["kl"] = {k: sum(f["kl"][k] for f in res["folds"]) / 2 for k in res["folds"][0]["kl"]}
    res["ratio"] = {k: v / res["kl"]["nys"] for k, v in res["kl"].items()}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "ratio": {k: round(v, 3) for k, v in res["ratio"].items()},
                      "sec": round(time.time() - t0, 1)}), flush=True)


def cmd_lowrank(a):
    """Closed-form-root bases (diag + rank m) from the weight + x-moment kernel jk, under the rank-256 correction, vs
    the stored-number-matched reference orc_k = diag T̃_f + rank-k KL-mass oracle (k = 256 + m; the recipe's Nystrom
    limit at a larger sketch rank). jk from x ~ N(μ, C) with C = C_w (full) or the stored up_A Nystrom metric rescaled
    to tr C_w ('nysx', 2049 extra numbers). Base = top-m eigenpairs of jk + diagonal remainder, truth-diagonal
    calibrated (D: diag(T̃_f)^½ corr diag(T̃_f)^½, still diag + rank m). Single damping throughout."""
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    from mlp_wide_structure import corr_cal, phi_compressed
    dev = torch.device("cuda")
    t0 = time.time()
    L = a.layer
    ps = load_blocks(ACC)
    meta = ps[0]["meta"]
    delta = meta["delta"]
    i, iu = pair_index(meta, L), pair_index(meta, L, "up_proj")
    Nys = used_dense(*(x.to(dev).double() for x in ps[0]["used"][f"{i}|A"]))
    Snys = used_dense(*(x.to(dev).double() for x in ps[0]["used"][f"{iu}|A"]))
    res = {"layer": L, "folds": []}
    for pf in (0, 1):
        Tf = damp(truth_block(ps[pf], i, "A", dev), delta)
        Ts = damp(truth_block(ps[1 - pf], i, "A", dev), delta)
        lds = logdet(Ts)
        sc = lambda M: kl_best_scale(Ts, M, lds)
        gb = torch.load(GATHER[pf], weights_only=False, mmap=True)
        gg = lambda k: gb["acc"][f"{L}|{k}"]
        Wg, Wu = gb["extra"][f"{L}|W_gate"].to(dev).double(), gb["extra"][f"{L}|W_up"].to(dev).double()
        sw = gg("sw")
        Sxw = sum(gg(f"phi|Sxw{c}").to(dev).double() for c in range(C8)) / sw
        mxw = sum(gg(f"phi|mxw{c}").to(dev).double() for c in range(C8)) / sw
        Cw = Sxw - mxw[:, None] * mxw[None, :]
        kl = {"nys": sc(Nys), "Tfit": sc(Tf)}
        dT = torch.diag(Tf.diagonal())
        for k in (256, 320, 512, 768):
            kl[f"orc{k}"] = sc(u_correct(Tf, dT, k))
        for tag, C in (("w", Cw), ("nysx", Snys * (Cw.diagonal().sum() / Snys.diagonal().sum()))):
            jk = silu_joint_kernel((Wg @ mxw).float(), (Wu @ mxw).float(), (Wg @ C @ Wg.T).float(),
                                   (Wu @ C @ Wg.T).float(), (Wu @ C @ Wu.T).float()).double()
            jk = 0.5 * (jk + jk.T)
            for m in (0, 64, 256, 512):
                X = torch.diag(jk.diagonal()) if m == 0 else phi_compressed(jk, m)
                B = corr_cal(X, Tf.diagonal())
                kl[f"jk_{tag}_m{m}"] = sc(B)
                kl[f"u_jk_{tag}_m{m}"] = sc(u_correct(Tf, B))
                print(json.dumps({"L": L, "fold": pf, "base": f"jk_{tag}_m{m}", "kl": round(kl[f"jk_{tag}_m{m}"], 1),
                                  "u": round(kl[f"u_jk_{tag}_m{m}"], 1), "nys": round(kl["nys"], 1),
                                  "sec": round(time.time() - t0, 1)}), flush=True)
            del jk
            torch.cuda.empty_cache()
        res["folds"].append(dict(fit=pf, kl=kl))
        del Tf, Ts
    res["kl"] = {k: sum(f["kl"][k] for f in res["folds"]) / 2 for k in res["folds"][0]["kl"]}
    res["ratio"] = {k: v / res["kl"]["nys"] for k, v in res["kl"].items()}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "ratio": {k: round(v, 3) for k, v in res["ratio"].items()},
                      "sec": round(time.time() - t0, 1)}), flush=True)


def agree(p1, p2, b):
    """Share of same-block pairs (i ≠ j) under ordering p1 that are also same-block under p2 (block size b)."""
    l1, l2 = labels_of(p1, b), labels_of(p2, b)
    nb = p1.numel() // b
    cont = torch.bincount(l1 * nb + l2, minlength=nb * nb).double()
    a1 = torch.bincount(l1, minlength=nb).double()
    return ((cont * (cont - 1)).sum() / (a1 * (a1 - 1)).sum()).item()


def cmd_tables(a):
    R = {}
    for f in sorted(glob.glob(f"{OUT}/q3_L*_f*.json")):
        r = json.load(open(f))
        key = (r["layer"], r["fold"][0])
        if key not in R:
            R[key] = r
            continue
        for fld in ("kl", "how", "stored", "mass", "perms", "perm_sec"):
            R[key][fld] = {**r[fld], **R[key][fld]}
    layers = sorted({L for L, _ in R})
    out = [open(f"{OUT}/q3_definitions.txt").read().rstrip("\n"), ""] if os.path.exists(f"{OUT}/q3_definitions.txt") else []
    mean = {}
    for L in layers:
        fs = [R[(L, f)] for f in (0, 1) if (L, f) in R]
        keys = set.intersection(*(set(r["kl"]) for r in fs))
        mean[L] = {k: sum(r["kl"][k] for r in fs) / len(fs) for k in keys}
        mean[L]["_nf"] = len(fs)
    out.append("TABLE Q3-REF. Reference models, KL(T̃_s‖M) nats (mean of folds) and /nys.")
    for L in layers:
        m = mean[L]
        out.append(f"  L{L:2d} ({m['_nf']} folds): " + "  ".join(
            f"{k} {m.get(k, float('nan')):.0f} ({m.get(k, float('nan')) / m['nys']:.2f})" for k in ("nys", "Tfit", "diagT", "d", "u_d", "hh", "u_hh", "jk", "u_jk")))
    allk = SIM_KEYS + KEYS_1D
    for model in ("bd_d", "u_bd_d", "bd_h", "u_bd_h", "bd_T", "bd_jk"):
        bs = U_BS if model == "u_bd_d" else ((256,) if model == "u_bd_h" else BS)
        out += ["", f"TABLE Q3-{model}. KL / KL(nys) per ordering key (rows) x block size b, layers L3 | L11; stored "
                    f"numbers per side = 8192·b" + (" + 256·8192 + 8192 (correction)" if model.startswith("u_") else "")
                    + (" + 2048² + 2048 (x moments)" if model == "bd_jk" else "") + ".",
                "  key     | " + " | ".join("  ".join(f"b={b:<4d}" for b in bs) for _ in layers)]
        for k in allk:
            cells = []
            for L in layers:
                m = mean[L]
                cells.append("  ".join(f"{m.get(f'{model}|{k}|{b}', float('nan')) / m['nys']:6.3f}" for b in bs))
            out.append(f"  {k:7s} | " + " | ".join(cells))
    out += ["", "TABLE Q3-EXTRA. Weight-kernel blocks with correction and hybrids (b = 256), KL / nys, L3 | L11."]
    for nm in sorted({k for L in layers for k in mean[L] if k.startswith(("u_bd_jk", "hyb", "u_hyb"))}):
        out.append(f"  {nm:18s} " + " | ".join(f"{mean[L].get(nm, float('nan')) / mean[L]['nys']:6.3f}" for L in layers))
    out += ["", "TABLE Q3-MASS. Share of ‖corr(T̃_s) − I‖²_F (held-out truth) inside the aligned blocks (blk) and inside "
                "the band |pos_i − pos_j| < b (band) of each ordering; random ordering expectation = (b−1)/8191 (blk), "
                "≈ (2b−1)/8191 (band). Fold 0, L3 | L11."]
    out.append("  key     | " + " | ".join("  ".join(f"blk{b:<4d}band{b:<4d}" for b in (64, 256)) for _ in layers))
    for k in allk:
        cells = []
        for L in layers:
            r = R.get((L, 0)) or R[(L, 1)]
            cells.append("  ".join(f"{r['mass'][k][str(b)][0]:7.3f}{r['mass'][k][str(b)][1]:9.3f}" for b in (64, 256)))
        out.append(f"  {k:7s} | " + " | ".join(cells))
    out += ["", "TABLE Q3-STAB. Ordering stability: share of same-block pairs kept (random ≈ (b−1)/8191). fold = "
                "ordering from fold-0 statistics vs fold-1 statistics (disjoint rows); step = d562 vs dself (same "
                "rows, steps 562 vs 1125); vsT = the key's blocks vs the oracle Tfit blocks of the same fold."]
    out.append("  key     | " + " | ".join("  ".join(f"{t}{b:<4d}" for t in ("fold", "vsT") for b in (64, 256))
                                         for _ in layers))
    for k in allk:
        cells = []
        for L in layers:
            if (L, 0) in R and (L, 1) in R:
                p0, p1 = (torch.tensor(R[(L, f)]["perms"][k]) for f in (0, 1))
                fa = [agree(p0, p1, b) for b in (64, 256)]
            else:
                fa = [float("nan")] * 2
            r = R.get((L, 0)) or R[(L, 1)]
            pk, pt = torch.tensor(r["perms"][k]), torch.tensor(r["perms"]["Tfit"])
            va = [agree(pk, pt, b) for b in (64, 256)]
            cells.append("  ".join(f"{x:7.3f}" for x in fa + va))
        out.append(f"  {k:7s} | " + " | ".join(cells))
    for L in layers:
        r = R.get((L, 0)) or R[(L, 1)]
        sa = [agree(torch.tensor(r["perms"]["d562"]), torch.tensor(r["perms"]["dself"]), b) for b in (64, 256)]
        out.append(f"  step d562 vs dself L{L}: b=64 {sa[0]:.3f}, b=256 {sa[1]:.3f}; on-rate quantiles (1/10/50/90/99%) "
                   + " ".join(f"{x:.3f}" for x in r["onrate_q"]) + f"; checks {r['checks']}")
    KS = sorted(glob.glob(f"{OUT}/q3_kernel_L*.json"))
    if KS:
        kj = {json.load(open(f))["layer"]: json.load(open(f)) for f in KS}
        kl_ = sorted(kj)
        out += ["", "TABLE Q3-KERNEL. Compact x-moment forms of the Gaussian SiLU-gate kernel jk (cmd_kernel docstring), "
                    "KL / nys (mean of 2 folds) without | with the rank-256 correction (u_), layers " + " | ".join(
                    f"L{L}" for L in kl_) + ". Extra stored per side beyond the recipe: w 2048²+2048 = 4.2M; wm{k} "
                    "(k+2)·2048; nysx / u_nysx 2049 (C = the stored up_A Nystrom metric, rescaled); w_mu0 2048² "
                    "(μ = 0, C = E_w[xxᵀ]). Apply: dense (form jk, 8192² eigh per refresh).",
                "  variant   | " + " | ".join("    jk   u_jk" for _ in kl_)]
        for v in ("w", "wm16", "wm64", "wm256", "nysx", "u", "u_nysx", "w_mu0"):
            out.append(f"  {v:9s} | " + " | ".join(f"{kj[L]['ratio'][f'jk_{v}']:6.3f} {kj[L]['ratio'][f'u_jk_{v}']:6.3f}"
                                                for L in kl_))
        out.append("  KL nys    | " + " | ".join(f"{kj[L]['kl']['nys']:13.1f}" for L in kl_))
    LR = {json.load(open(f))["layer"]: json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/q3_lowrank_L*.json"))}
    if LR:
        ll = sorted(LR)
        out += ["", "TABLE Q3-LOWRANK (closed-form inverse root). Base = jk as diag + top-m eigenpairs, truth-diagonal "
                    "calibrated (cmd_lowrank), alone | + rank-256 correction (u_), KL / nys, mean of 2 folds, single "
                    "damping. Matched reference: orc{256+m} = diag T̃_f + rank-(256+m) KL-mass oracle (the Nystrom limit "
                    "at the larger sketch rank; same total rank as u_jk_m). Extra stored per side beyond nys: m·8192 "
                    "(+ 2048² for C_w in 'w'; + 2049 for 'nysx'). Layers " + " | ".join(f"L{L}" for L in ll) + "."]
        out.append("  base       m |" + " | ".join("   base   +u_  orc256+m" for _ in ll))
        for tag in ("w", "nysx"):
            for m in (0, 64, 256, 512):
                cells = []
                for L in ll:
                    r = LR[L]["ratio"]
                    ok = r.get(f"orc{256 + m}", float("nan"))
                    cells.append(f"{r[f'jk_{tag}_m{m}']:7.3f} {r[f'u_jk_{tag}_m{m}']:6.3f} {ok:9.3f}")
                out.append(f"  jk_{tag:5s} {m:4d} |" + " | ".join(cells))
    if os.path.exists(f"{OUT}/q3_notes.txt"):
        out += ["", open(f"{OUT}/q3_notes.txt").read().rstrip("\n")]
    txt = "\n".join(out) + "\n"
    open(f"{OUT}/q3_summary.txt", "w").write(txt)
    print(txt)
    json.dump({str(L): mean[L] for L in layers}, open(f"{OUT}/q3_merged.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("score")
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--keys", default="", help="comma subset of the ordering keys (Tfit always built)")
    p.add_argument("--out", required=True)
    sub.add_parser("tables")
    p = sub.add_parser("kernel")
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--pre_damp", action="store_true", help="damp jk before the D/R choice (the score subcommand's "
                   "convention for d, hh, jk: ≈ 2δ ridge in R)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("lowrank")
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"score": cmd_score, "tables": cmd_tables, "kernel": cmd_kernel, "lowrank": cmd_lowrank}[a.cmd](a)


if __name__ == "__main__":
    main()
