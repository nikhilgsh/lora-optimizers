"""down_A (input side of down_proj, 8192 wide): token-group mixtures at C up to 16 and memory-bounded compressions.

Notation (per token t, layer L): x = MLP input (2048), φ = SiLU(W_g x), u = W_u x, h = φ ⊙ u (8192), e = B_dᵀ δ (r),
w = ‖e‖². Truth T_A = E[g_Aᵀ g_A]/r (g_A = Σ_t e_t h_tᵀ per microbatch, ustat_T). Mixture model over token groups c:
    M = Σ_c (W_u S_c W_uᵀ) ⊙ Φ_c,   S_c = Σ_{t∈c} w_t x_t x_tᵀ / n  (= π_c E_c[w xxᵀ]),   Φ_c = E_c[φφᵀ].

Subcommands
  gather  (GPU, one layer, one row block) 16 fine groups for each of four groupings, all fitted on the first
          microbatch: phi = spherical 16-means of φ_t; x = spherical 16-means of x_t − μ in its top-32 PC coordinates;
          wq = 16 quantile bins of w_t; phix = (phi merged to 4) x (x merged to 4). Per fine group: Φ_c sum, S_c sum,
          Σ w x, Σ w, n. Also the down_A truth accumulators (H = Σ g_iᵀ g_i, S = Σ g_i; layers with no dside_kl_fit
          truth use them), W_gate/W_up (incl. LoRA), the checkpoint Nystrom metrics of down_A and up_A.
  score   one (layer, fold, family) held-out: statistics and the D/R choice and rank-256 correction (u_) from the fit
          block, KL(T̃_score‖M) on the other block. Merges fine groups to C ∈ {1, 2, 4, 8, 16}.
  table   collect results/downA_structure/q2_score_*.json into q2_summary.txt.
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import ustat_T  # noqa: E402
from downA_structure import ACC, kl_fit_choose, load_blocks, pair_index, u_correct  # noqa: E402
from mlp_wide_structure import _mm, merge_centroids, spherical_kmeans, truth_block  # noqa: E402
from structure_kl import damp, logdet, lowrank  # noqa: E402

KINDS = ("phi", "x", "wq", "phix")
CF = 16                       # fine groups per kind
D_, P_ = 8192, 2048
NYS_STORE = D_ + 256 * D_     # Nystrom state per side (diag + rank-256 basis)


def cmd_gather(a):
    import torch.nn.functional as F

    from dside_kl_fit import draw_loader, load_frozen
    from metric_vs_truth import _NoStep, used_state
    from lora_playground.training_kernel import run_one_train_step

    t0 = time.time()
    dev = torch.device("cuda")
    L = a.layer
    fz = load_frozen(a.ckpt, [L], dev)
    ra, bare, model, opt, names = fz["ra"], fz["bare"], fz["model"], fz["opt"], fz["names"]
    del fz["ck"]
    assert ra.lora_dropout == 0.0
    r = ra.lora_r
    mods = dict(bare.named_modules())
    wrap = lambda m: next(v for k, v in mods.items() if k.endswith(f"layers.{L}.mlp.{m}"))
    pair_of = {id(A): (A, B) for A, B in opt.pairs}
    pidx = {(LL, mod): i for i, (LL, mod, _) in names.items()}
    g_, u_, dn = wrap("gate_proj"), wrap("up_proj"), wrap("down_proj")
    extra = {}
    for m, w_ in (("gate", g_), ("up", u_)):
        Aw, Bw = pair_of[id(w_.lora_A["default"].weight)]
        extra[f"W_{m}"] = (w_.base_layer.weight.detach().float() + float(w_.scaling["default"])
                           * (Bw.detach().float() @ Aw.detach().float())).cpu()
    us = used_state(opt, [pidx[(L, "down_proj")], pidx[(L, "up_proj")]])
    extra["used_down_A"] = tuple(us[(pidx[(L, "down_proj")], "A")][:3])
    extra["used_up_A"] = tuple(us[(pidx[(L, "up_proj")], "A")][:3])
    A_dn, _ = pair_of[id(dn.lora_A["default"].weight)]
    acc = {}
    for k in KINDS:
        for c in range(CF):
            acc[f"{k}|Phi{c}"] = torch.zeros(D_, D_, device=dev)
            acc[f"{k}|Sxw{c}"] = torch.zeros(P_, P_, device=dev)
            acc[f"{k}|mxw{c}"] = torch.zeros(P_, device=dev, dtype=torch.float64)
            acc[f"{k}|sw{c}"] = 0.0
            acc[f"{k}|n{c}"] = 0
    acc.update(H=torch.zeros(D_, D_, device=dev), S=torch.zeros(r, D_, device=dev), M=0, n=0, sw=0.0)
    st, G = {}, {}

    def fg(m, inp, out):
        st["phi"] = F.silu(out.detach().reshape(-1, out.shape[-1]).float())

    def fu(m, inp, out):
        st["x"] = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()

    def fA(m, inp, out):
        st["h"] = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()

        def bA(gr):
            e = gr.detach().reshape(-1, gr.shape[-1]).float()
            x, phi, h = st["x"], st["phi"], st["h"]
            w = e.square().sum(1)
            gi = _mm(e.T, h)                                  # r x 8192, this microbatch's g_A
            acc["H"].add_(_mm(gi.T, gi)); acc["S"].add_(gi); acc["M"] += 1
            zphi = phi / phi.norm(dim=1, keepdim=True).clamp_min(1e-30)
            if not G:                                         # groupings fitted on the first microbatch
                cp, lp = spherical_kmeans(zphi, CF, iters=50)
                mu = x.mean(0)
                _, _, Vh = torch.linalg.svd((x - mu)[::2], full_matrices=False)
                basis = Vh[:32].T.contiguous()
                cx, lx = spherical_kmeans((x - mu) @ basis, CF, iters=50)
                q = torch.quantile(w, torch.arange(1, CF, device=dev, dtype=w.dtype) / CF)
                G.update(cp=cp, mu=mu, basis=basis, cx=cx, q=q)
                maps = {}
                for kind, cent, lab in (("phi", cp, lp), ("x", cx, lx)):
                    cnt = torch.bincount(lab, minlength=CF)
                    for C in (2, 4, 8):
                        maps[f"{kind}|map{C}"] = merge_centroids(cent, cnt, C).cpu()
                G["p4"], G["x4"] = maps["phi|map4"].to(dev), maps["x|map4"].to(dev)
                extra.update(maps)
                extra["groups"] = dict(phi_cent=cp.cpu(), x_mu=mu.cpu(), x_basis=basis.cpu(), x_cent=cx.cpu(),
                                       wq=q.cpu())
                rel = ((h - phi * (_mm(x, extra["W_up"].to(dev).T))).norm() / h.norm()).item()
                print(json.dumps({"event": "h_check", "rel_h_vs_phi_u": rel}), flush=True)
            labs = {"phi": (zphi @ G["cp"].T).argmax(1)}
            zx = (x - G["mu"]) @ G["basis"]
            labs["x"] = (zx / zx.norm(dim=1, keepdim=True).clamp_min(1e-30) @ G["cx"].T).argmax(1)
            labs["wq"] = torch.bucketize(w, G["q"])
            labs["phix"] = G["p4"][labs["phi"]] * 4 + G["x4"][labs["x"]]
            for kind, lab in labs.items():
                for c in range(CF):
                    sel = lab == c
                    if not sel.any():
                        continue
                    ph, xx, ww = phi[sel], x[sel], w[sel]
                    acc[f"{kind}|Phi{c}"].add_(_mm(ph.T, ph))
                    acc[f"{kind}|Sxw{c}"].add_(_mm((xx * ww[:, None]).T, xx))
                    acc[f"{kind}|mxw{c}"] += (xx * ww[:, None]).double().sum(0)
                    acc[f"{kind}|sw{c}"] += ww.double().sum().item()
                    acc[f"{kind}|n{c}"] += int(sel.sum().item())
            acc["n"] += x.shape[0]
            acc["sw"] += w.double().sum().item()
        out.register_hook(bA)

    handles = [g_.register_forward_hook(fg), u_.register_forward_hook(fu),
               dn.lora_A["default"].register_forward_hook(fA)]
    lora = [p for A_, B_ in opt.pairs for p in (A_, B_)]
    nostep = _NoStep(lora)
    dl, start = draw_loader(ra, a.n_draws, a.data_offset)
    it = iter(dl)
    model.train()
    chk = None
    for n in range(a.n_draws):
        _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=None, device=dev)
        if n == 0:     # hook sum of g_A must equal A_down.grad
            chk = ((acc["S"] - A_dn.grad.float()).norm() / A_dn.grad.float().norm()).item()
            print(json.dumps({"event": "check", "hook_gA_rel": chk, "sec": round(time.time() - t0, 1)}), flush=True)
            assert chk < 1e-3, chk
        print(json.dumps({"event": "draw", "n": n + 1, "sec": round(time.time() - t0, 1)}), flush=True)
    for hd in handles:
        hd.remove()
    meta = dict(layer=L, n_draws=a.n_draws, data_start=start, rows=a.n_draws * ra.batch_size * ra.grad_accum_steps,
                accum=ra.grad_accum_steps, lora_r=r, delta=float(ra.precond_delta), hook_gA_rel=chk, ckpt=a.ckpt)
    pay = dict(meta=meta, extra=extra, acc={k: (v.cpu() if torch.is_tensor(v) else v) for k, v in acc.items()})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(pay, a.out)
    print(json.dumps({"event": "done", "out": a.out, "sec": round(time.time() - t0, 1)}), flush=True)


def top_eig(X, m, iters=100, seed=0):
    """Top-m eigenpairs of a PSD X by subspace iteration (m + 6 vectors) and Rayleigh-Ritz."""
    gen = torch.Generator(device=X.device).manual_seed(seed)
    V = torch.randn(X.shape[0], m + 6, generator=gen, device=X.device, dtype=X.dtype)
    for _ in range(iters):
        V, _ = torch.linalg.qr(X @ V)
    lam, Q = torch.linalg.eigh(V.T @ X @ V)
    return lam[-m:], V @ Q[:, -m:]


def phi_m(Phi, m):
    lam, V = top_eig(Phi, m)
    low = (V * lam) @ V.T
    return low + torch.diag((Phi.diagonal() - low.diagonal()).clamp_min(0))


def x_lr(S, k):
    """diag + rank-k (KL-sense, structure_kl.lowrank) of a 2048² second moment; k = 0: diagonal."""
    S = S + 1e-8 * S.diagonal().mean() * torch.eye(S.shape[0], dtype=S.dtype, device=S.device)
    if not k:
        return torch.diag(S.diagonal())
    try:
        return lowrank(S, k)
    except torch.linalg.LinAlgError:     # cusolver syevd non-convergence on small groups: LAPACK on CPU
        return lowrank(S.cpu(), k).to(S.device)


def group_map(pay, kind, C):
    """fine group (0..15) -> coarse group (0..C-1)."""
    if C == CF:
        return list(range(CF))
    if C == 1:
        return [0] * CF
    if kind in ("phi", "x"):
        return pay["extra"][f"{kind}|map{C}"].tolist()
    if kind == "wq":
        return [b * C // CF for b in range(CF)]
    raise ValueError((kind, C))


def group_store(kind, C):
    """numbers stored to assign a token to its group."""
    return {"phi": C * D_, "x": P_ + 32 * P_ + 32 * C, "wq": C, "phix": 4 * D_ + P_ + 32 * P_ + 4 * 32}[kind]


def cmd_score(a):
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    dev = torch.device("cuda")
    t0 = time.time()
    L = a.layer
    gpay = [torch.load(f, weights_only=False, mmap=True) for f in a.gather.split(",")]
    gpay.sort(key=lambda p: p["meta"]["data_start"])
    fit = gpay[a.fold]
    ex = fit["extra"]
    delta = fit["meta"]["delta"]
    if a.own_truth:            # truth from the two gathers themselves
        def Tof(p):
            m = p["meta"]
            return damp(ustat_T(p["acc"]["H"].to(dev).double(), p["acc"]["S"].to(dev).double(), p["acc"]["M"],
                                m["accum"], m["lora_r"]), delta)
        Tf, Ts = Tof(fit), Tof(gpay[1 - a.fold])
        truth_src = "gather blocks"
    else:
        ps = load_blocks(a.acc)
        i = pair_index(ps[0]["meta"], L)
        span = lambda p: (p["meta"]["data_start"], p["meta"]["data_start"] + p["meta"]["N"] * p["meta"]["rows_per_draw"])
        s0 = fit["meta"]["data_start"]
        pf = next(j for j, p in enumerate(ps) if span(p)[0] <= s0 < span(p)[1])
        assert s0 + fit["meta"]["rows"] <= span(ps[pf])[1]
        Tf = damp(truth_block(ps[pf], i, "A", dev), delta)
        Ts = damp(truth_block(ps[1 - pf], i, "A", dev), delta)
        truth_src = f"dside block {pf} fit / {1 - pf} score"
    ldf, lds = logdet(Tf), logdet(Ts)
    sc = lambda M: kl_best_scale(Ts, M, lds)
    Nys = used_dense(*(x.to(dev).double() for x in ex["used_down_A"]))
    Sre = used_dense(*(x.to(dev).double() for x in ex["used_up_A"]))       # stored up_A metric (x side, 2048²)
    Wu = ex["W_up"].to(dev).double()
    acc = fit["acc"]
    n, sw = acc["n"], acc["sw"]
    kl, how, stored = {"nys": sc(Nys), "Tfit": sc(Tf)}, {}, {"nys": NYS_STORE}

    def add(nm, X, nst, u=True):
        Mx, how[nm] = kl_fit_choose(Tf, ldf, X, delta)
        try:
            kl[nm] = sc(Mx) if Mx is not None else float("inf")
        except torch.linalg.LinAlgError:
            kl[nm] = float("inf")
        stored[nm] = nst
        if u and Mx is not None:
            try:
                kl[f"u_{nm}"] = sc(u_correct(Tf, Mx))
            except torch.linalg.LinAlgError:
                kl[f"u_{nm}"] = float("inf")
            stored[f"u_{nm}"] = nst
        print(json.dumps({"L": L, "fold": a.fold, nm: round(kl[nm], 1), "u": round(kl.get(f"u_{nm}", -1), 1),
                          "how": how[nm], "stored": nst, "sec": round(time.time() - t0, 1)}), flush=True)

    kinds = a.kinds.split(",")
    Cs = [int(c) for c in a.Cs.split(",")]
    if a.lowrank:
        cmd_score_lowrank(a, acc, n, Wu, kinds, Cs, fit, add, kl, stored, t0, dev)
        kinds = []
    for kind in kinds:
        Sall = sum(acc[f"{kind}|Sxw{c}"].to(dev).double() for c in range(CF)) / n
        Kre = Wu @ Sre @ Wu.T
        Ksh = {k: Wu @ x_lr(Sall, k) @ Wu.T for k in (256,)}
        for C in (Cs if kind != "phix" else [16]) + ([0] if kind == "wq" else []):
            if kind != "phi" and C == 1:
                continue
            # C = 0 (wq only): one group of the w > 0 tokens (bins 1..15; bin 0 holds the w = 0 tokens), i.e. (c)
            # with Φ over the tokens that carry gradient
            mp = group_map(fit, kind, C) if C else [0] + [1] * (CF - 1)
            gs = {}
            for f, j in enumerate(mp):
                gs.setdefault(j, []).append(f)
            gs = {j: v for j, v in gs.items() if sum(acc[f"{kind}|sw{f}"] for f in v) > 0}   # w = 0 groups add exactly 0
            nG = len(gs)
            tag = f"{kind}{C}" if C else "wpos1"
            gst = group_store(kind, C) if C > 1 else 0
            M = {k: torch.zeros(D_, D_, device=dev, dtype=torch.float64)
                 for k in ("full", "m1x64", "m1x256", "m4x64", "m1xd", "shphi")}
            Ph1mix = torch.zeros(D_, D_, device=dev, dtype=torch.float64)
            for j, fs in gs.items():
                nc = sum(acc[f"{kind}|n{f}"] for f in fs)
                swc = sum(acc[f"{kind}|sw{f}"] for f in fs)
                Phc = sum(acc[f"{kind}|Phi{f}"].to(dev).double() for f in fs) / nc
                Sc = sum(acc[f"{kind}|Sxw{f}"].to(dev).double() for f in fs) / n
                Kc = Wu @ Sc @ Wu.T
                M["full"] += Kc * Phc
                M["shphi"] += (swc / sw) * Phc
                Ph1, Ph4 = phi_m(Phc, 1), phi_m(Phc, 4)
                K64 = Wu @ x_lr(Sc, 64) @ Wu.T
                M["m1x64"] += K64 * Ph1
                M["m4x64"] += K64 * Ph4
                M["m1x256"] += (Wu @ x_lr(Sc, 256) @ Wu.T) * Ph1
                M["m1xd"] += (Wu @ x_lr(Sc, 0) @ Wu.T) * Ph1
                Ph1mix += (swc / sw) * Ph1
                del Phc, Sc, Kc, Ph1, Ph4, K64
            Kfull = Wu @ Sall @ Wu.T
            add(f"{tag}_full", M.pop("full"), nG * (P_ * P_ + D_ * D_) + gst)
            add(f"{tag}_shphi", Kfull * M.pop("shphi"), P_ * P_ + nG * D_ * D_ + gst)
            add(f"{tag}_m1x64", M.pop("m1x64"), nG * (2 * D_ + 65 * P_) + gst)
            add(f"{tag}_m4x64", M.pop("m4x64"), nG * (5 * D_ + 65 * P_) + gst)
            add(f"{tag}_m1x256", M.pop("m1x256"), nG * (2 * D_ + 257 * P_) + gst)
            add(f"{tag}_m1xd", M.pop("m1xd"), nG * (2 * D_ + P_) + gst)
            add(f"{tag}_m1sh256", Ksh[256] * Ph1mix, 257 * P_ + nG * 2 * D_ + gst)
            add(f"{tag}_m1re", Kre * Ph1mix, nG * 2 * D_ + gst)
            del Ph1mix, Kfull
            torch.cuda.empty_cache()
    res = dict(layer=L, fold=a.fold, fit_start=fit["meta"]["data_start"], truth=truth_src, kl=kl, how=how,
               stored=stored, ratio={k: v / kl["nys"] for k, v in kl.items()},
               group_frac={k: [acc[f"{k}|n{c}"] / n for c in range(CF)] for k in kinds}, args=vars(a))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "sec": round(time.time() - t0, 1)}), flush=True)


LR_RANKS = (256, 512)          # total rank R = Σ_c m·k_c of the deployable diag + rank-R base
LR_MS = (1, 2)


def cmd_score_lowrank(a, acc, n, Wu, kinds, Cs, fit, add, kl, stored, t0, dev):
    """Deployable diag + rank-R mixtures (cheap inverse root: Woodbury / thin eigh of an R x R Gram).
    Per group c: Φ_c ≈ Σ_{i≤m} λ_i v_i v_iᵀ + diag, S_c ≈ U_k Σ_k U_kᵀ (top k = R/(C·m) eigenpairs), and
        (W_u S_c W_uᵀ) ⊙ (λ v vᵀ) = F Fᵀ,  F = √λ D_v W_u U_k Σ_k^½  (8192 x k, W_u is a model weight),
    so M = diag(Σ_c diag(K_c) ⊙ diag(Φ_c) − Σ rowsum F²) + Σ_c F_c F_cᵀ: the diagonal equals the full mixture's.
    Stored per side: d (diag) + C·(m·(d + 1) + k·(p + 1)) + group assignment; the dense M is formed here only to
    score it."""
    jobs = []
    for kind in kinds:
        for C in (Cs if kind != "phix" else [16]) + ([0] if kind == "wq" else []):
            if C == 1 and kind != "phi":
                continue
            mp = group_map(fit, kind, C) if C else [0] + [1] * (CF - 1)
            gs = {}
            for f, j in enumerate(mp):
                gs.setdefault(j, []).append(f)
            gs = {j: v for j, v in gs.items() if sum(acc[f"{kind}|sw{f}"] for f in v) > 0}
            jobs.append((kind, C, gs))
    for kind, C, gs in jobs:
        nG = len(gs)
        tag = f"{kind}{C}" if C else "wpos1"
        gst = group_store(kind, C) if C > 1 else 0
        cfg = [(R, m, R // (nG * m)) for R in LR_RANKS for m in LR_MS if R // (nG * m) >= 8]
        if not cfg:
            continue
        kmax = max(k for _, _, k in cfg)
        dg = torch.zeros(D_, device=dev, dtype=torch.float64)
        parts = []           # per group: (λ (m), V (d x m), W_u U Σ^½ (d x kmax))
        for j, fs in gs.items():
            nc = sum(acc[f"{kind}|n{f}"] for f in fs)
            Phc = sum(acc[f"{kind}|Phi{f}"].to(dev).double() for f in fs) / nc
            Sc = sum(acc[f"{kind}|Sxw{f}"].to(dev).double() for f in fs) / n
            dg += (Wu @ Sc * Wu).sum(1) * Phc.diagonal()
            lam, V = top_eig(Phc, max(LR_MS))
            s, U = torch.linalg.eigh(0.5 * (Sc + Sc.T))
            s, U = s.flip(0)[:kmax].clamp_min(0), U.flip(1)[:, :kmax]
            parts.append((lam.flip(0), V.flip(1), Wu @ (U * s.sqrt())))
            del Phc, Sc
        for R, m, k in cfg:
            F = torch.cat([lam[i].clamp_min(0).sqrt() * V[:, i:i + 1] * WU[:, :k]
                           for lam, V, WU in parts for i in range(m)], 1)
            d_ = (dg - F.square().sum(1)).clamp_min(1e-3 * dg.mean())
            X = torch.diag(d_) + F @ F.T
            nst = D_ + nG * (m * (D_ + 1) + k * (P_ + 1)) + gst
            add(f"lr{R}_{tag}_m{m}k{k}", X, nst)
            del F, X
        add(f"lrdiag_{tag}", torch.diag(dg), D_ + gst)
        del parts
        torch.cuda.empty_cache()


def cmd_table(a):
    """q2_summary.txt: per layer the mean over folds of KL(T̃_score‖M), as ratios to nys (checkpoint Nystrom as
    stored) and to nys_d = damp(nys, δ) (the same δ-damping the 'R' choice gives every structured model;
    q2_nys_damp_*.json); deployable = lr* forms (diag + rank R, cheap inverse root)."""
    fs = sorted(glob.glob(os.path.join(a.dir, "q2_score_L*_f*_*.json")))
    agg = {}
    for f in fs:
        r = json.load(open(f))
        for k, v in r["kl"].items():
            agg.setdefault(r["layer"], {}).setdefault(k, {})[r["fold"]] = (v, r["stored"].get(k))
    nd = {}
    for f in glob.glob(os.path.join(a.dir, "q2_nys_damp_*.json")):
        for k, v in json.load(open(f)).items():
            L, fo = k.split("|")
            nd.setdefault(int(L), {})[int(fo)] = v["nys_damp"]
    layers = sorted(agg)
    mean = lambda d: sum(x[0] for x in d.values()) / len(d)
    nys = {L: mean(agg[L]["nys"]) for L in layers}
    nysd = {L: sum(nd[L].values()) / len(nd[L]) for L in layers if L in nd}
    keys = set.intersection(*(set(agg[L]) for L in layers))
    pick = lambda k: k.startswith(("lr", "u_lr")) or k in ("Tfit",) or k.endswith(("16_full", "phi1_full", "wpos1_full"))
    out = [cmd_table.__doc__.strip(), "  " + "  ".join(f"L{L}: nys {nys[L]:.0f}, nys_d {nysd.get(L, float('nan')):.0f}, "
                                                        f"folds {len(agg[L]['nys'])}" for L in layers),
           f"  {'model':26s} | " + " | ".join(f"L{L}/nys  L{L}/nys_d" for L in layers)
           + " | worst/nys worst/nys_d | stored/side"]
    rows = []
    for k in keys:
        if not pick(k):
            continue
        r1 = [mean(agg[L][k]) / nys[L] for L in layers]
        r2 = [mean(agg[L][k]) / nysd[L] for L in layers if L in nysd]
        st = next(iter(agg[layers[0]][k].values()))[1] or 0
        rows.append((max(r1), k, r1, r2, st))
    rows.sort()
    for w, k, r1, r2, st in rows:
        cells = " | ".join(f"{x:7.3f}  {y:7.3f}" for x, y in zip(r1, r2))
        out.append(f"  {k:26s} | {cells} | {w:8.3f} {max(r2) if r2 else float('nan'):8.3f} | {st / 1e6:9.3f}M")
    out += ["", "Frontier, deployable diag + rank-R forms (worst-layer ratio to nys vs stored numbers per side):"]
    best = float("inf")
    for st, w, k in sorted((st, w, k) for w, k, _, _, st in rows if "lr" in k):
        if w < best - 1e-3:
            best = w
            out.append(f"  {st / 1e6:7.3f}M  worst/nys {w:.3f}  {k}")
    txt = "\n".join(out)
    open(os.path.join(a.dir, "q2_summary.txt"), "w").write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gather")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--n_draws", type=int, default=16)
    p.add_argument("--data_offset", type=int, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score")
    p.add_argument("--acc", default=ACC)
    p.add_argument("--gather", required=True, help="both folds' gathers of this layer, comma-separated")
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--kinds", default="phi")
    p.add_argument("--Cs", default="1,2,4,8,16")
    p.add_argument("--own_truth", action="store_true")
    p.add_argument("--lowrank", action="store_true", help="only the deployable diag + rank-R forms")
    p.add_argument("--out", required=True)
    p = sub.add_parser("table")
    p.add_argument("--dir", default="results/downA_structure")
    a = ap.parse_args()
    {"gather": cmd_gather, "score": cmd_score, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
