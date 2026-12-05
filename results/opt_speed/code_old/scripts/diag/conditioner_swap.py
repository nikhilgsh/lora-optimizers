"""Conditioner swap with uncentered and centered statistics (Rule D test, previews/linearized_polar_nqm.md §7a).

State and data as scripts/diag/spectral_floor.py (DiMuon checkpoint e15_cbs2_dimuon/r256_lr1e-3/ckpt_step1000,
layers --layers, rows from the tail of the train split). For each geometry a conditioner K is built from 8 draws at
batch 16 or at batch 128, uncentered or centered, in --reps disjoint build replicates, and applied to the SAME 8
batch-128 evaluation draws (disjoint from every build draw).

Statistics (ḡ_S = mean over that build set's 8 draws, per factor):
  PoLoRA   KL-coupled diagonal fixed point (CLAUDE.md estimator), q̂ = (1/r) mean diag(XᵀC_B⁻¹X), p̂ = (1/r) mean
           diag(Y C_A⁻¹ Yᵀ) with X = G_A, Y = G_B (uncentered) or X = G_A - ḡ_S,A, Y = G_B - ḡ_S,B (centered); C_B, C_A
           from the current iterate's damped diagonals, as before (the centering only changes the samples).
  Nyström  the same diagonals, centered or not, AND the rank-256 part from H_A = mean XᵀC_B⁻¹X / r, H_B = mean
           Y C_A⁻¹ Yᵀ / r with the same X, Y (centered or not); whitened by diag(H), top k+64 eigenvalues as the sketch
           sees them, then k by KL mass (scripts/diag/spectral_floor.py `lowrank_part`).
  DiMuon   energies of one momentum surrogate m = ḡ_S + f (g_0 - ḡ_S) (uncentered) or m = f (g_0 - ḡ_S) (centered),
           f = √((1-μ)/(1+μ)), μ = 0.9.
One-step (as dimuon_cond_onestep.py): Δ_j = per-factor unit-Frobenius Ψ_K(g_j) (implemented polar), total norm 1;
g1 = mean ⟨ḡ, Δ_j⟩ with ḡ the held-out mean (--n_g x 16 sequences); Gram H_jl = Δ_jᵀ G Δ_l (token-mean GN, --gn_ctx
sequences); h_noise = (tr H - ΣH/K)/(K-1); h_sig = ΣH/K² - h_noise/K; -ΔL* = g1²/(2(h_sig+h_noise));
η* = g1/(h_sig+h_noise). Intervals: paired bootstrap over the 8 evaluation draws (same resample for every build) and
the spread over build replicates.

Usage: python scripts/diag/conditioner_swap.py --out results/noise_geometry/swap_centered.json [--smoke]
"""
import argparse
import gc
import json
import math
import os
import re
import time

import numpy as np
import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

from lora_playground.branch_curvature import make_logits_fn
from lora_playground.cond_decomp import _damped_pow
from lora_playground.data import PackingCollator
from lora_playground.optim import _polar_express as polora_polar
from lora_playground.third_party.dimuon import _conditioner, _polar_express as dimuon_polar
from lora_playground.training_kernel import build_peft_model
from lora_playground.utils import collect_lora_pairs_named

T0 = time.time()


def log(**d):
    d["sec"] = round(time.time() - T0, 1)
    print(json.dumps(d), flush=True)


def maxrel(x):
    return x / x.max().clamp_min(1e-30) + 1e-4


class Op:
    """diag / dense / low-rank whitener ('lr': D^-1/2 R̂^-1/2, R̂^-1/2 = I + U(K^-1/2 - 1)Uᵀ); see noise_geometry.py."""

    def __init__(self, kind, *a):
        self.kind, self.a = kind, a

    def mat(self, X, side, T=False):
        k, a = self.kind, self.a
        if k == "diag":
            v = a[0]
            return v[:, None] * X if side == "L" else X * v[None, :]
        if k == "dense":
            return a[0] @ X if side == "L" else X @ a[0]
        dis, U, kis = a

        def rr(Y):
            return Y + ((Y @ U) * kis[None, :]) @ U.T

        def rl(Y):
            return Y + U @ (kis[:, None] * (U.T @ Y))
        if side == "R":
            return rr(X * dis[None, :]) if not T else rr(X) * dis[None, :]
        return rl(dis[:, None] * X) if not T else dis[:, None] * rl(X)


class FactorMap:
    def __init__(self, left, right):
        self.left, self.right = left, right

    def K(self, E):
        return self.left.mat(self.right.mat(E, "R"), "L")

    def KT(self, Y):
        return self.left.mat(self.right.mat(Y, "R", T=True), "L", T=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/mnt/ceph/users/nghosh/lora_ckpt/e15_cbs2_dimuon/r256_lr1e-3/ckpt_step1000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="4,11")
    ap.add_argument("--data_offset", type=int, default=5_000_000)
    ap.add_argument("--n_g", type=int, default=64)
    ap.add_argument("--n_build", type=int, default=8)
    ap.add_argument("--n_apply", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gn_ctx", type=int, default=2)
    ap.add_argument("--k_lowrank", type=int, default=256)
    ap.add_argument("--kl_iters", type=int, default=3)
    ap.add_argument("--geoms", default="dimuon,polora,nystrom")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n_g, a.n_build, a.n_apply, a.reps, a.gn_ctx, a.layers = 2, 3, 3, 1, 1, "4"
    geoms = a.geoms.split(",")
    layers = {int(x) for x in a.layers.split(",")}
    cmd = json.load(open(os.path.join(a.ckpt, "meta.json")))["cfg_snapshot"]["command"]
    get = lambda k: re.search(rf"--{k} (\S+)", cmd).group(1)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    peft = build_peft_model(
        model_name=get("model_name"), training_mode="lora", target_modules="all-linear", lora_r=int(get("lora_r")),
        lora_alpha=int(get("lora_alpha")), lora_dropout=0.0, dtype=torch.bfloat16, attn_implementation="sdpa",
        use_liger=False, liger_flce=False, gradient_checkpointing=False, compile_mode=None, device=dev,
        world_size=1, local_rank=0)
    bare, model = peft.bare_model, peft.train_model
    bare.load_adapter(os.path.join(a.ckpt, "adapter"), adapter_name="default", is_trainable=False)
    bare.set_adapter("default")
    for p in bare.parameters():
        p.requires_grad_(False)
    names = [nm for _, _, nm in collect_lora_pairs_named(bare, "default")]
    for nm in names:
        m = bare.get_submodule(nm.split("[")[0])
        m.lora_A["default"].float()
        m.lora_B["default"].float()
    pairs = [(A, B) for A, B, _ in collect_lora_pairs_named(bare, "default")]
    sel = [i for i, nm in enumerate(names) if int(re.search(r"layers\.(\d+)\.", nm).group(1)) in layers]
    A0 = {i: pairs[i][0].detach().float().clone() for i in sel}
    B0 = {i: pairs[i][1].detach().float().clone() for i in sel}
    r = A0[sel[0]].shape[0]
    mtype = {i: re.search(r"(\w+_proj)\[", names[i]).group(1) for i in sel}
    log(event="loaded", selected=len(sel))

    ds = load_from_disk(os.path.join(get("data_dir"), "train"))
    coll = PackingCollator(seq_length=int(get("max_seq_length")), mask_dtype=torch.bfloat16)
    mb = int(get("batch_size"))
    total = a.gn_ctx + 16 * a.n_g + a.reps * a.n_build * (16 + 128) + a.n_apply * 128
    cursor = [min(a.data_offset, len(ds) - total)]
    log(event="data", start=cursor[0], total=total)

    def take(k):
        lo = cursor[0]
        cursor[0] += k
        return ds.select(range(lo, lo + k))
    ctx_rows = take(a.gn_ctx)
    ctx = [{k: v.to(dev) for k, v in coll([ctx_rows[j]]).items()} for j in range(len(ctx_rows))]
    ntok = sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx)
    for A, B in pairs:
        A.requires_grad_(True)
        B.requires_grad_(True)
    model.train()

    def grads(rows):
        acc = len(rows) // mb
        out = {i: [torch.zeros_like(A0[i]), torch.zeros_like(B0[i])] for i in sel}
        for mbt in DataLoader(rows, batch_size=mb, shuffle=False, num_workers=0, collate_fn=coll):
            (model(**{k: v.to(dev) for k, v in mbt.items()}).loss / acc).backward()
            for i, (A, B) in enumerate(pairs):
                if i in out:
                    out[i][0].add_(A.grad.float())
                    out[i][1].add_(B.grad.float())
                A.grad = B.grad = None
        return {i: [x.cpu() for x in v] for i, v in out.items()}
    gbar = {i: [torch.zeros_like(A0[i]), torch.zeros_like(B0[i])] for i in sel}
    for _ in range(a.n_g):
        g = grads(take(16))
        for i in sel:
            gbar[i][0].add_(g[i][0].to(dev) / a.n_g)
            gbar[i][1].add_(g[i][1].to(dev) / a.n_g)
    build = {B: [[grads(take(B)) for _ in range(a.n_build)] for _ in range(a.reps)] for B in (16, 128)}
    apply_ = [grads(take(128)) for _ in range(a.n_apply)]
    for A, B in pairs:
        A.requires_grad_(False)
        B.requires_grad_(False)
    log(event="draws_done")

    def dget(d, i, s):
        return d[i][s].to(dev)

    def means(draws):
        return {i: [sum(dget(d, i, s) for d in draws) / len(draws) for s in (0, 1)] for i in sel}

    def kl_fit(draws, mu):
        """KL-coupled diagonal fixed point; mu = per-factor means to subtract (None = uncentered)."""
        pv = {i: torch.ones(B0[i].shape[0], device=dev) for i in sel}
        qv = {i: torch.ones(A0[i].shape[1], device=dev) for i in sel}
        for _ in range(a.kl_iters):
            for i in sel:
                CBi = _damped_pow((B0[i].T * maxrel(pv[i])) @ B0[i], -1.0)
                CAi = _damped_pow((A0[i] * maxrel(qv[i])) @ A0[i].T, -1.0)
                q_ = torch.zeros_like(qv[i])
                p_ = torch.zeros_like(pv[i])
                for d in draws:
                    X = dget(d, i, 0) - (mu[i][0] if mu else 0)
                    Y = dget(d, i, 1) - (mu[i][1] if mu else 0)
                    q_ += ((CBi @ X) * X).sum(0)
                    p_ += ((Y @ CAi) * Y).sum(1)
                qv[i], pv[i] = q_ / (r * len(draws)), p_ / (r * len(draws))
        return pv, qv

    def lowrank_part(H, Gw=None):
        dg = H.diagonal().clamp_min(1e-30)
        s = dg.rsqrt()
        lam, V = torch.linalg.eigh(s[:, None] * H * s[None, :])
        lam = lam.clamp_min(1e-8)
        kk = min(a.k_lowrank, lam.numel())
        cand = torch.argsort(lam, descending=True)[:min(kk + 64, lam.numel())]
        idx = cand[torch.argsort(lam[cand] - 1 - lam[cand].log(), descending=True)[:kk]]
        U = V[:, idx].contiguous()
        ov = None
        if Gw is not None:                      # share of the (whitened) mean gradient's energy in span(U)
            Gs = Gw * s[None, :]
            ov = ((Gs @ U).pow(2).sum() / Gs.pow(2).sum().clamp_min(1e-30)).item()
        return U, lam[idx], ov

    def build_maps(geom, draws, centered):
        mu = means(draws)
        info = {}
        maps = {}
        if geom == "dimuon":
            f = math.sqrt(0.1 / 1.9)
            for i in sel:
                ms = []
                for s in (0, 1):
                    dev0 = dget(draws[0], i, s) - mu[i][s]
                    ms.append(f * dev0 if centered else mu[i][s] + f * dev0)
                MAi, MBi = ms
                maps[i] = (FactorMap(Op("diag", _conditioner(MAi[None], -1, 1e-4)[0]), Op("diag", _conditioner(MAi[None], -2, 1e-4)[0])),
                           FactorMap(Op("diag", _conditioner(MBi[None], -1, 1e-4)[0]), Op("diag", _conditioner(MBi[None], -2, 1e-4)[0])))
            return maps, info
        pv, qv = kl_fit(draws, mu if centered else None)
        spec = {}
        for i in sel:
            pd, qd = maxrel(pv[i]), maxrel(qv[i])
            if geom == "polora":
                CB = (B0[i].T * pd) @ B0[i]
                CA = (A0[i] * qd) @ A0[i].T
                maps[i] = (FactorMap(Op("dense", _damped_pow(CB, -0.5)), Op("diag", qd.rsqrt())),
                           FactorMap(Op("diag", pd.rsqrt()), Op("dense", _damped_pow(CA, -0.5))))
                continue
            CBi = _damped_pow((B0[i].T * pd) @ B0[i], -1.0)
            CAi = _damped_pow((A0[i] * qd) @ A0[i].T, -1.0)
            HA = torch.zeros(A0[i].shape[1], A0[i].shape[1], device=dev)
            HB = torch.zeros(B0[i].shape[0], B0[i].shape[0], device=dev)
            for d in draws:
                X = dget(d, i, 0) - (mu[i][0] if centered else 0)
                Y = dget(d, i, 1) - (mu[i][1] if centered else 0)
                HA += X.T @ (CBi @ X)
                HB += (Y @ CAi) @ Y.T
            UA, KA_, ovA = lowrank_part(0.5 * (HA + HA.T), gbar[i][0])
            UB, KB_, ovB = lowrank_part(0.5 * (HB + HB.T), gbar[i][1].T)
            del HA, HB
            spec[f"{mtype[i]}.{i}"] = dict(KA_top20=torch.sort(KA_, descending=True)[0][:20].tolist(),
                                          KB_top20=torch.sort(KB_, descending=True)[0][:20].tolist(),
                                          overlap_A=ovA, overlap_B=ovB)
            Bt = pd.sqrt()[:, None] * B0[i]
            BU = UB.T @ Bt
            CB = Bt.T @ Bt + (BU.T * (KB_ - 1)) @ BU
            At = A0[i] * qd.sqrt()[None, :]
            AU = At @ UA
            CA = At @ At.T + (AU * (KA_ - 1)) @ AU.T
            maps[i] = (FactorMap(Op("dense", _damped_pow(CB, -0.5)), Op("lr", qd.rsqrt(), UA, KA_.rsqrt() - 1)),
                       FactorMap(Op("lr", pd.rsqrt(), UB, KB_.rsqrt() - 1), Op("dense", _damped_pow(CA, -0.5))))
        info["spectrum"] = spec
        return maps, info

    bare.float()
    pname = {id(p): nm_ for nm_, p in bare.named_parameters()}
    params = [p for pr in pairs for p in pr]
    keys = [pname[id(p)] for p in params]
    prim = tuple(p.detach() for p in params)
    zeros = tuple(torch.zeros_like(p) for p in prim)
    fns = [make_logits_fn(bare, keys, c) for c in ctx]

    def polar_impl(geom, X):
        if geom == "dimuon":
            return dimuon_polar(X[None], "fp32")[0]
        return polora_polar(X, nsteps=8)

    def onestep(geom, maps):
        dirs = []
        for d in apply_:
            D = {}
            for i in sel:
                for s, side in enumerate("AB"):
                    mp = maps[i][s]
                    Z = mp.K(dget(d, i, s))
                    Zt = Z if side == "A" else Z.T
                    P = polar_impl(geom, Zt)
                    Dd = mp.KT(P if side == "A" else P.T)
                    D[(i, s)] = Dd / Dd.norm()
            tot = math.sqrt(sum(x.pow(2).sum().item() for x in D.values()))
            dirs.append({k_: v_ / tot for k_, v_ in D.items()})
        g1s = [sum((gbar[i][s] * D_[(i, s)]).sum().item() for i in sel for s in (0, 1)) for D_ in dirs]
        K_ = len(dirs)
        H = torch.zeros(K_, K_, dtype=torch.float64)
        for f in fns:
            cz, p_ = [], None
            for D_ in dirs:
                tang = list(zeros)
                for (i, s), v_ in D_.items():
                    tang[2 * i + s] = v_
                lg, dz = torch.func.jvp(f, prim, tuple(tang))
                if p_ is None:
                    p_ = torch.softmax(lg.float(), -1)
                dz = dz.float()
                cz.append((dz - (p_ * dz).sum(-1, keepdim=True)).to(torch.bfloat16))
                del lg, dz
            for t0 in range(0, p_.shape[0], 128):
                Ct = torch.stack([c[t0:t0 + 128] for c in cz]).float()
                H += torch.einsum("ktv,ltv->kl", Ct * p_[t0:t0 + 128], Ct).double().cpu()
            del cz, p_
        H /= ntok
        return np.array(g1s), H.numpy()

    def stats(g1s, H, idx=None):
        if idx is None:
            idx = np.arange(len(g1s))
        g = g1s[idx]
        Hs = H[np.ix_(idx, idx)]
        K_ = len(idx)
        hn = (np.trace(Hs) - Hs.sum() / K_) / (K_ - 1)
        hs = Hs.sum() / K_ ** 2 - hn / K_
        g1 = g.mean()
        return dict(g1=g1, h_sig=hs, h_noise=hn, dL=g1 ** 2 / (2 * (hs + hn)), dL_sig=g1 ** 2 / (2 * hs), eta=g1 / (hs + hn))

    rng = np.random.default_rng(0)
    boots = [rng.integers(0, a.n_apply, a.n_apply) for _ in range(a.n_boot)]
    res = dict(args=vars(a), layers=sorted(layers), ntok_gn=ntok, geoms={})
    keys_s = ("dL", "g1", "h_sig", "h_noise", "eta", "dL_sig")
    for geom in geoms:
        raw = {}
        spectra = {}
        for B in (16, 128):
            for centered in (False, True):
                for rep in range(a.reps):
                    maps, info = build_maps(geom, build[B][rep], centered)
                    g1s, H = onestep(geom, maps)
                    raw[(B, centered, rep)] = (g1s, H)
                    if rep == 0 and info.get("spectrum"):
                        spectra[f"B{B}_{'centered' if centered else 'uncentered'}"] = info["spectrum"]
                    log(event="build", geom=geom, B=B, centered=centered, rep=rep, **stats(g1s, H))
                    del maps
                    gc.collect()
                    torch.cuda.empty_cache()

        def ratio_table(num, den):
            """num/den = ((B, centered), (B, centered)): replicate-mean of the per-replicate ratio, its replicate
            range, and a paired bootstrap 95% interval over the evaluation draws."""
            out = {}
            for k_ in keys_s:
                per = [stats(*raw[num + (rp,)])[k_] / stats(*raw[den + (rp,)])[k_] for rp in range(a.reps)]
                bs = []
                for idx in boots:
                    try:
                        v = [stats(*raw[num + (rp,)], idx)[k_] / stats(*raw[den + (rp,)], idx)[k_] for rp in range(a.reps)]
                        bs.append(float(np.mean(v)))
                    except (ZeroDivisionError, FloatingPointError):
                        continue
                bs = np.array([x for x in bs if np.isfinite(x)])
                out[k_] = dict(mean=float(np.mean(per)), rep_min=float(np.min(per)), rep_max=float(np.max(per)),
                               boot_lo=float(np.percentile(bs, 2.5)) if len(bs) else None,
                               boot_hi=float(np.percentile(bs, 97.5)) if len(bs) else None)
            return out
        res["geoms"][geom] = dict(
            per_build={f"B{B}_{'c' if c else 'u'}_r{rp}": stats(*raw[(B, c, rp)]) for (B, c, rp) in raw},
            ratio_128_over_16_uncentered=ratio_table((128, False), (16, False)),
            ratio_128_over_16_centered=ratio_table((128, True), (16, True)),
            ratio_centered_over_uncentered_B128=ratio_table((128, True), (128, False)),
            ratio_centered_over_uncentered_B16=ratio_table((16, True), (16, False)),
            spectra=spectra)
        log(event="geom_done", geom=geom,
            unc=res["geoms"][geom]["ratio_128_over_16_uncentered"]["dL"],
            cen=res["geoms"][geom]["ratio_128_over_16_centered"]["dL"])
        json.dump(res, open(a.out, "w"), indent=1, default=float)
    log(event="done", out=a.out)


if __name__ == "__main__":
    main()
