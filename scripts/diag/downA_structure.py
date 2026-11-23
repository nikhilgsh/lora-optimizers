"""down_A (input side of down_proj, 8192 wide) structure search, held-out.

Notation (per token t, layer L): x = MLP input (2048), g = W_g x, φ = SiLU(g), u = W_u x, h = φ ⊙ u (8192),
e = B_dᵀ δ (r), w = ‖e‖². Truth T_A = E[g_Aᵀ g_A]/r from dside_kl_fit blocks; d = E[w h hᵀ] (the dside 'Sw'
accumulator); N = the checkpoint Nystrom metric. Every KL is KL(T̃_score‖M) at M's best scale, M's statistics and its
D/R choice from the fit block, T̃_score from the other block (two folds, mean).

Subcommands
  score_d    (Q1, Q3-from-d) compressions of d itself: diag + rank-k of d; N + rank-k correction fit to d (N-whitened);
             block-diagonal d over channel clusters (spectral clustering of |corr(d)|) vs index blocks; spectra.
  gather     (GPU, model) per fold rows: per token-group statistics at layers 3, 11 for two groupings (phi = gate
             pattern k-means centroids of kmeans_pilot; x = spherical k-means of x in its top-32 PC coordinates, fitted
             on the first microbatch): Φ_c = Σ φφᵀ, Sxw_c = Σ w xxᵀ, mxw_c = Σ w x, sw_c, n_c; per-channel gate stats.
  score_mix  (Q2, Q3-kernel) mixtures Σ_c (W_u Sxw_c W_uᵀ)/N ⊙ Φ_c/n_c and compressed forms; per-group joint Gaussian
             kernels; each + rank-256 KL-mass correction fit on T̃_fit (u_ prefix, the recipe's Nystrom limit).
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from mlp_wide_structure import (_mm, base_plus_rank, corr_cal, merge_centroids, phi_compressed,  # noqa: E402
                                silu_joint_kernel, spectrum_stats, spherical_kmeans, truth_block, whiten_curve)
from structure_kl import damp, logdet, lowrank  # noqa: E402

D_DIR = "/mnt/ceph/users/nghosh/dside_kl_fit"
ACC = f"{D_DIR}/_step1125.pt,{D_DIR}/b2__step1125.pt"
LAYERS = (3, 11)
C8 = 8


def load_blocks(acc):
    ps = [torch.load(p, weights_only=False, mmap=True) for p in acc.split(",")]
    ps.sort(key=lambda p: p["meta"]["data_start"])
    return ps


def pair_index(meta, L, mod="down_proj"):
    return {(LL, m): int(i) for i, (LL, m) in meta["names"].items()}[(L, mod)]


def kl_fit_choose(Tf, ldf, X, delta, as_is=False):
    """D (truth-diagonal calibrated correlation) or R (damped raw) by KL on the fit-half truth."""
    from head_tail import kl_best_scale
    if as_is:
        return X, "as_is"
    X = 0.5 * (X + X.T)
    best = (float("inf"), None, None)
    for hh, f in (("D", lambda: corr_cal(X, Tf.diagonal())), ("R", lambda: damp(X, delta))):
        try:
            Mx = f()
            k = kl_best_scale(Tf, Mx, ldf)
        except torch.linalg.LinAlgError:
            continue
        if k < best[0]:
            best = (k, hh, Mx)
    return best[2], best[1]


def u_correct(Tf, M, k=256):
    _, lam, V, Lc = whiten_curve(Tf, M, (k,))
    return base_plus_rank(lam, V, Lc, k)


def spectral_clusters(X, n_cl, n_vec=64, seed=0):
    """Channel clusters from |corr(X)|: rows of its top-n_vec eigenvectors, spherical k-means."""
    q = X.diagonal().clamp_min(1e-300).rsqrt()
    C = (q[:, None] * X * q[None, :]).abs().float()
    lam, V = torch.linalg.eigh(C)
    Y = V[:, -n_vec:] * lam[-n_vec:].clamp_min(0).sqrt()
    _, lab = spherical_kmeans(Y, n_cl, iters=50, seed=seed)
    return lab


def block_diag_of(X, lab):
    m = lab[:, None] == lab[None, :]
    return torch.where(m, X, torch.zeros_like(X)), int(m.sum().item())


def balanced_split(lab, cap):
    """Split clusters larger than cap into chunks of ≤ cap (index order within the cluster)."""
    out = torch.empty_like(lab)
    nxt = 0
    for c in lab.unique():
        idx = (lab == c).nonzero().flatten()
        for j in range(0, idx.numel(), cap):
            out[idx[j:j + cap]] = nxt
            nxt += 1
    return out


def cmd_score_d(a):
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    dev = torch.device("cuda")
    t0 = time.time()
    ps = load_blocks(a.acc)
    meta = ps[0]["meta"]
    delta = meta["delta"]
    L = a.layer
    i = pair_index(meta, L)
    D_, U_, K_ = (x.to(dev).double() for x in ps[0]["used"][f"{i}|A"])
    Nys = used_dense(D_, U_, K_)
    d = Nys.shape[0]
    res = {"layer": L, "folds": [], "stored": {}}
    for pf, psc in ((0, 1), (1, 0)):
        Tf = damp(truth_block(ps[pf], i, "A", dev), delta)
        Ts = damp(truth_block(ps[psc], i, "A", dev), delta)
        ldf, lds = logdet(Tf), logdet(Ts)
        dd = ps[pf]["acc"][f"{i}|Sw"].to(dev).double() / ps[pf]["meta"]["tokens_per_module"]
        dd = 0.5 * (dd + dd.T)
        kl, how, spec = {}, {}, {}
        sc = lambda M: kl_best_scale(Ts, M, lds)
        kl["nys"] = sc(Nys)
        kl["Tfit"] = sc(Tf)
        kl["diagT"] = sc(torch.diag(Tf.diagonal()))
        Md, how["d"] = kl_fit_choose(Tf, ldf, dd, delta)
        kl["d"] = sc(Md)
        kl["u_d"] = sc(u_correct(Tf, Md))
        dn = damp(dd, delta)
        # Q1a: diag + rank-k of d (in d's diag-whitened coordinates), D/R choice on Tf
        for k in (0, 64, 256, 1024):
            X = lowrank(dn, k) if k else torch.diag(dn.diagonal())
            Mx, how[f"d_dk{k}"] = kl_fit_choose(Tf, ldf, X, delta)
            kl[f"d_dk{k}"] = sc(Mx)
            if k == 256:
                kl["u_d_dk256"] = sc(u_correct(Tf, Mx))
            res["stored"][f"d_dk{k}"] = d + k * d
        # Q1b: Nystrom base + rank-k correction fit to d in N-whitened coordinates
        lamN, VN = torch.linalg.eigh(Nys)
        Nh = (VN * lamN.sqrt()) @ VN.T
        Nih = (VN * lamN.rsqrt()) @ VN.T
        for k in (64, 256, 1024):
            X = lowrank(dn, k, base=(Nh, Nih))
            kl[f"nys_dk{k}"] = sc(X)
            res["stored"][f"nys_dk{k}"] = d + 256 * d + k * d
        # spectra: d whitened by its diagonal and by N
        q = dn.diagonal().rsqrt()
        spec["d_diag"] = spectrum_stats(torch.linalg.eigvalsh(q[:, None] * dn * q[None, :]).clamp_min(1e-12))
        spec["d_nys"] = spectrum_stats(torch.linalg.eigvalsh(Nih @ dn @ Nih).clamp_min(1e-12))
        del Nh, Nih, VN
        # Q3: block-diagonal d over channel clusters (fit-block d), vs contiguous index blocks of matched cost
        for n_cl, cap in ((16, 1024), (32, 512), (64, 256), (8, 2048)):
            lab = balanced_split(spectral_clusters(dn, n_cl), cap)
            Bd, nst = block_diag_of(dn, lab)
            Mx, how[f"bd{n_cl}"] = kl_fit_choose(Tf, ldf, Bd, delta)
            kl[f"bd{n_cl}"] = sc(Mx)
            kl[f"u_bd{n_cl}"] = sc(u_correct(Tf, Mx))
            res["stored"][f"bd{n_cl}"] = nst
            res["stored"][f"u_bd{n_cl}"] = nst + 256 * d
            sizes = torch.bincount(lab)
            res.setdefault("bd_sizes", {})[f"{n_cl}_f{pf}"] = sorted(sizes.tolist(), reverse=True)[:8]
            # control: contiguous index blocks of the same sizes
            labc = torch.repeat_interleave(torch.arange(sizes.numel(), device=dev), sizes)
            Bc, nc_ = block_diag_of(dn, labc)
            Mx, how[f"bi{n_cl}"] = kl_fit_choose(Tf, ldf, Bc, delta)
            kl[f"bi{n_cl}"] = sc(Mx)
            res["stored"][f"bi{n_cl}"] = nc_
            print(json.dumps({"L": L, "fold": pf, "n_cl": n_cl, "bd": round(kl[f"bd{n_cl}"], 1),
                              "u_bd": round(kl[f"u_bd{n_cl}"], 1), "bi": round(kl[f"bi{n_cl}"], 1),
                              "stored": nst, "sec": round(time.time() - t0, 1)}), flush=True)
        res["folds"].append(dict(fit=pf, score=psc, kl=kl, how=how, spec=spec))
        print(json.dumps({"L": L, "fold": pf, "kl": {k: round(v, 1) for k, v in kl.items()},
                          "sec": round(time.time() - t0, 1)}), flush=True)
        del Tf, Ts, dd, dn
        torch.cuda.empty_cache()
    res["kl"] = {k: sum(f["kl"][k] for f in res["folds"]) / 2 for k in res["folds"][0]["kl"]}
    res["ratio"] = {k: v / res["kl"]["nys"] for k, v in res["kl"].items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "ratio": {k: round(v, 3) for k, v in res["ratio"].items()}}), flush=True)


def cmd_gather(a):
    import torch.nn.functional as F

    from dside_kl_fit import draw_loader, load_frozen
    from metric_vs_truth import _NoStep
    from lora_playground.training_kernel import run_one_train_step

    t0 = time.time()
    dev = torch.device("cuda")
    layers = list(LAYERS)
    fz = load_frozen(a.ckpt, layers, dev)
    ra, bare, model, opt = fz["ra"], fz["bare"], fz["model"], fz["opt"]
    del fz["ck"]
    mods = dict(bare.named_modules())
    wrap = lambda L, m: next(v for k, v in mods.items() if k.endswith(f"layers.{L}.mlp.{m}"))
    pair_of = {id(A): (A, B) for A, B in opt.pairs}
    cz = torch.load(a.groups, weights_only=False)["cent"]
    acc, st, extra, handles, GC = {}, {}, {}, [], {}
    for L in layers:
        GC[(L, "phi")] = cz[f"{L}|phi|cent8"].to(dev).float()
        extra[f"{L}|phi|map4"] = cz[f"{L}|phi|map4"]
        A_ = {}
        for kind in ("phi", "x"):
            for c in range(C8):
                A_[f"{kind}|Phi{c}"] = torch.zeros(8192, 8192, device=dev)
                A_[f"{kind}|Sxw{c}"] = torch.zeros(2048, 2048, device=dev)
                A_[f"{kind}|mxw{c}"] = torch.zeros(2048, device=dev, dtype=torch.float64)
                A_[f"{kind}|sw{c}"] = 0.0
                A_[f"{kind}|n{c}"] = 0
        A_.update(n=0, sw=0.0, on=torch.zeros(8192, device=dev, dtype=torch.float64),
                  mphi=torch.zeros(8192, device=dev, dtype=torch.float64),
                  mphi2=torch.zeros(8192, device=dev, dtype=torch.float64))
        acc[L] = A_
        st[L] = {}
        g, u, dn = wrap(L, "gate_proj"), wrap(L, "up_proj"), wrap(L, "down_proj")
        for m, w_ in (("gate", g), ("up", u)):
            Aw, Bw = pair_of[id(w_.lora_A["default"].weight)]
            extra[f"{L}|W_{m}"] = (w_.base_layer.weight.detach().float() + float(w_.scaling["default"])
                                   * (Bw.detach().float() @ Aw.detach().float())).cpu()

        def fg(m, inp, out, L=L):
            st[L]["g"] = out.detach().reshape(-1, out.shape[-1]).float()

        def fu(m, inp, out, L=L):
            st[L]["x"] = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()

        def fdA(m, inp, out, L=L):
            def bdA(gr, L=L):
                S_, A_ = st[L], acc[L]
                w = gr.detach().reshape(-1, gr.shape[-1]).float().square().sum(1)
                x, gg = S_["x"], S_["g"]
                phi = F.silu(gg)
                if (L, "x") not in GC:                       # x groups: fitted on the first microbatch
                    mu = x.mean(0)
                    xc = x - mu
                    _, _, Vh = torch.linalg.svd(xc[::2], full_matrices=False)
                    basis = Vh[:32].T.contiguous()
                    cent, lab = spherical_kmeans(xc @ basis, C8, iters=50)
                    GC[(L, "x")] = (mu, basis, cent)
                    cnt = torch.bincount(lab, minlength=C8)
                    extra[f"{L}|x|map4"] = merge_centroids(cent, cnt, 4).cpu()
                    extra[f"{L}|x|cent"] = (mu.cpu(), basis.cpu(), cent.cpu())
                labs = {}
                z = phi / phi.norm(dim=1, keepdim=True).clamp_min(1e-30)
                labs["phi"] = (z @ GC[(L, "phi")].T).argmax(1)
                mu, basis, cent = GC[(L, "x")]
                zx = (x - mu) @ basis
                zx = zx / zx.norm(dim=1, keepdim=True).clamp_min(1e-30)
                labs["x"] = (zx @ cent.T).argmax(1)
                for kind, lab in labs.items():
                    for c in range(C8):
                        sel = lab == c
                        if not sel.any():
                            continue
                        ph, xx, ww = phi[sel], x[sel], w[sel]
                        A_[f"{kind}|Phi{c}"].add_(_mm(ph.T, ph))
                        A_[f"{kind}|Sxw{c}"].add_(_mm((xx * ww[:, None]).T, xx))
                        A_[f"{kind}|mxw{c}"] += (xx * ww[:, None]).double().sum(0)
                        A_[f"{kind}|sw{c}"] += ww.double().sum().item()
                        A_[f"{kind}|n{c}"] += int(sel.sum().item())
                A_["n"] += x.shape[0]
                A_["sw"] += w.double().sum().item()
                A_["on"] += (gg > 0).double().sum(0)
                A_["mphi"] += phi.double().sum(0)
                A_["mphi2"] += phi.double().square().sum(0)
            out.register_hook(bdA)
        handles += [g.register_forward_hook(fg), u.register_forward_hook(fu),
                    dn.lora_A["default"].register_forward_hook(fdA)]
    lora = [p for A_, B_ in opt.pairs for p in (A_, B_)]
    nostep = _NoStep(lora)
    dl, start = draw_loader(ra, a.n_draws, a.data_offset)
    it = iter(dl)
    model.train()
    for n in range(a.n_draws):
        _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=None, device=dev)
        print(json.dumps({"event": "draw", "n": n + 1, "sec": round(time.time() - t0, 1)}), flush=True)
    for hd in handles:
        hd.remove()
    meta = dict(n_draws=a.n_draws, data_start=start, ckpt=a.ckpt, layers=layers)
    pay = dict(meta=meta, extra=extra,
               acc={f"{L}|{k}": (v.cpu() if torch.is_tensor(v) else v) for L in layers for k, v in acc[L].items()})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(pay, a.out)
    print(json.dumps({"event": "done", "out": a.out, "sec": time.time() - t0}), flush=True)


def cmd_score_mix(a):
    """Per fold: gather inside the fit block, D/R + correction on that block's T̃, scored on the other block."""
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    dev = torch.device("cuda")
    t0 = time.time()
    ps = load_blocks(a.acc)
    meta = ps[0]["meta"]
    delta = meta["delta"]
    L = a.layer
    i = pair_index(meta, L)
    Nys = used_dense(*(x.to(dev).double() for x in ps[0]["used"][f"{i}|A"]))
    G = [torch.load(f, weights_only=False, mmap=True) for f in a.gather.split(",")]
    span = lambda p: (p["meta"]["data_start"], p["meta"]["data_start"] + p["meta"]["N"] * p["meta"]["rows_per_draw"])
    res = {"layer": L, "folds": [], "stored": {}}
    d, p_ = 8192, 2048
    for gb in G:
        s0 = gb["meta"]["data_start"]
        pf = next(j for j, p in enumerate(ps) if span(p)[0] <= s0 < span(p)[1])
        psc = 1 - pf
        Tf = damp(truth_block(ps[pf], i, "A", dev), delta)
        Ts = damp(truth_block(ps[psc], i, "A", dev), delta)
        ldf, lds = logdet(Tf), logdet(Ts)
        sc = lambda M: kl_best_scale(Ts, M, lds)
        g = lambda k: gb["acc"][f"{L}|{k}"]
        Wg, Wu = gb["extra"][f"{L}|W_gate"].to(dev).double(), gb["extra"][f"{L}|W_up"].to(dev).double()
        n = g("n")
        kl, how = {"nys": sc(Nys), "Tfit": sc(Tf)}, {}
        P = {}
        for kind in ("phi", "x"):
            ph = [g(f"{kind}|Phi{c}").to(dev).double() for c in range(C8)]
            sx = [g(f"{kind}|Sxw{c}").to(dev).double() for c in range(C8)]
            mx = [g(f"{kind}|mxw{c}").to(dev).double() for c in range(C8)]
            sw = [g(f"{kind}|sw{c}") for c in range(C8)]
            nc = [g(f"{kind}|n{c}") for c in range(C8)]
            mp = gb["extra"][f"{L}|{kind}|map4"].tolist()
            for C in (1, 4, 8):
                grp = {0: list(range(C8))} if C == 1 else ({c: [c] for c in range(C8)} if C == 8 else
                                                            {j: [c for c in range(C8) if mp[c] == j] for j in range(4)})
                grp = {j: v for j, v in grp.items() if sum(nc[c] for c in v) > 0}
                if C == 1 and kind == "x":
                    continue
                tag = "c" if C == 1 else f"mix{C}_{kind}"
                Mfull = torch.zeros(d, d, device=dev, dtype=torch.float64)
                Mm1 = torch.zeros_like(Mfull)
                Mm1lr = torch.zeros_like(Mfull)
                Mjk = torch.zeros_like(Mfull)
                for j, cs in grp.items():
                    Nc = sum(nc[c] for c in cs)
                    Phc = sum(ph[c] for c in cs) / Nc
                    Sxc = sum(sx[c] for c in cs) / n                    # π_c E_c[w xxᵀ] / E[w]-free (overall n)
                    swc = sum(sw[c] for c in cs)
                    Kc = Wu @ Sxc @ Wu.T
                    Mfull += Kc * Phc
                    Ph1 = phi_compressed(Phc, 1)
                    Mm1 += Kc * Ph1
                    Ip = torch.eye(p_, dtype=Sxc.dtype, device=dev)
                    Sxlr = lowrank((Sxc + 1e-8 * Sxc.diagonal().mean() * Ip).cpu(), 64).to(dev)  # CPU eigh (GPU
                    # syevd fails to converge on some of these 2048² covariances)
                    Mm1lr += (Wu @ Sxlr @ Wu.T) * Ph1
                    if a.kernel and swc > 0:
                        mu = sum(mx[c] for c in cs) / swc
                        Cc = sum(sx[c] for c in cs) / swc - mu[:, None] * mu[None, :]
                        Kh = silu_joint_kernel((Wg @ mu).float(), (Wu @ mu).float(), (Wg @ Cc @ Wg.T).float(),
                                               (Wu @ Cc @ Wg.T).float(), (Wu @ Cc @ Wu.T).float()).double()
                        Mjk += (swc / n) * Kh
                    del Phc, Ph1, Kc
                nG = len(grp)
                P[tag] = (Mfull, nG * (p_ * p_ + d * d))
                P[f"{tag}_m1"] = (Mm1, nG * (p_ * p_ + 2 * d))
                P[f"{tag}_m1_xlr64"] = (Mm1lr, nG * (p_ + 64 * p_ + 2 * d))
                if a.kernel:
                    P[f"jk_{tag}" if C > 1 else "jk_w"] = (Mjk, nG * (p_ * p_ + p_))
            del ph, sx
            torch.cuda.empty_cache()
        for nm, (X, nst) in P.items():
            Mx, how[nm] = kl_fit_choose(Tf, ldf, X, delta)
            res["stored"][nm] = nst
            if Mx is None:                                    # neither D nor R is positive definite
                kl[nm] = kl[f"u_{nm}"] = float("inf")
                continue
            try:
                kl[nm] = sc(Mx)
            except torch.linalg.LinAlgError:
                kl[nm] = float("inf")
            if True:
                try:
                    kl[f"u_{nm}"] = sc(u_correct(Tf, Mx))
                    res["stored"][f"u_{nm}"] = nst + 256 * d + d
                except torch.linalg.LinAlgError:
                    kl[f"u_{nm}"] = float("inf")
            print(json.dumps({"L": L, "fold": pf, nm: round(kl[nm], 1), "u": round(kl.get(f"u_{nm}", -1), 1),
                              "how": how[nm], "sec": round(time.time() - t0, 1)}), flush=True)
        cs = {k: g(k) for k in ("on", "mphi", "mphi2")}
        onf = (cs["on"] / n).float()
        res.setdefault("gate_on_frac_q", []).append(onf.quantile(torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99])).tolist())
        res["folds"].append(dict(fit=pf, score=psc, kl=kl, how=how,
                                 group_frac={k: [g(f"{k}|n{c}") / n for c in range(C8)] for k in ("phi", "x")}))
        del P, Tf, Ts
        torch.cuda.empty_cache()
    keys = set.intersection(*(set(f["kl"]) for f in res["folds"]))
    res["kl"] = {k: sum(f["kl"][k] for f in res["folds"]) / len(res["folds"]) for k in keys}
    res["ratio"] = {k: v / res["kl"]["nys"] for k, v in res["kl"].items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "ratio": {k: round(v, 3) for k, v in sorted(res["ratio"].items())}}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("score_d")
    p.add_argument("--acc", default=ACC)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("gather")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--groups", default="/mnt/ceph/users/nghosh/mlp_wide_structure/kmeans_pilot_step1125.pt")
    p.add_argument("--n_draws", type=int, default=16)
    p.add_argument("--data_offset", type=int, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score_mix")
    p.add_argument("--acc", default=ACC)
    p.add_argument("--gather", required=True)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--kernel", action="store_true")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"score_d": cmd_score_d, "gather": cmd_gather, "score_mix": cmd_score_mix}[a.cmd](a)


if __name__ == "__main__":
    main()
