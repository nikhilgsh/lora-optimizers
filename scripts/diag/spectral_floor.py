"""Measurement S of previews/linearized_polar_nqm.md §9: spectral noise floor, step composition and directional edge
indices of three conditioned polar maps (DiMuon, PoLoRA, Nyström PoLoRA) at one frozen state, plus Rule D.

State and data as scripts/diag/noise_geometry.py (DiMuon checkpoint e15_cbs2_dimuon/r256_lr1e-3/ckpt_step1000; data
rows from the tail of the train split). Only the factors of --layers (all 7 module types, both factors) are measured;
gradients are taken for the full model and kept for those factors only.

Per geometry (conditioner map K as in noise_geometry.py: reference conditioners = DiMuon from the stored momentum,
PoLoRA / Nyström from --n_stat batch-16 draws), batch B ∈ {16, 64, 128} and factor:
 1. q_j = ḡ + γ_q (g_j - ḡ), γ_q² = (ωμ)²(1-μ)/(1+μ) + (1-ωμ)²: DiMuon (μ, ω) = (0.9, 1) [EMA momentum is the polar
    input], PoLoRA / Nyström (0.9, 0.9) [cw_nesterov].
 2. X̄ = K ḡ (s_k, u_k, v_k), X_j = K q_j, N_j = X_j - X̄ = γ_q K(g_j - ḡ).
 3. ν̂ = mean ‖N_j‖_F² / (r d); isotropy = λ_max/mean of mean N Nᵀ (r side) and of mean NᵀN (d side, via the r x r
    Gram's nonzero spectrum is not enough, so the d-side ratio is computed on d x d only for d ≤ 2048); predicted edges
    √ν̂ (√d ± √r); empirical edge = mean top σ(N_j).
    ḡ itself carries noise of per-entry variance ν̂₁/N_g (ν̂₁ = single-sequence), reported as the ratio rho_g =
    (ν̂₁/N_g)/ν̂; detections are also counted above the ḡ-noise bulk edge √(ν̂₁/N_g)(√d+√r) (s_k that can be signal).
 4. predicted count #{s_k > √ν̂ (rd)^¼}; empirical count mean #{σ(X_j) > empirical edge}.
 5. c_k = mean_j ⟨u_k, msign(X_j) v_k⟩ (top 64 + log-spaced to r), signal share Σ_{k < n_emp} c_k² / r,
    κ_k = 1 - Δlog c_k / Δlog B.
 6. Edge indices (Rayleigh lower bounds on η λ₁(H̃)/a_crit, previews/linearized_polar_nqm.md Prop. 5-7): for unit
    Z-space directions φ — the --n_dir strongest detected signal pairs u_k v_kᵀ, the --n_dir signal pairs just below the
    empirical detection count, and complement directions u_j wᵀ of the --n_dir smallest σ_j of X_0
    (w ∝ (I - VVᵀ) X̄ᵀ u_j) — e = η* c (Kᵀ P₀^½ φ)ᵀ G (Kᵀ P₀^½ φ) / a_crit, P₀ = D msign(X_0) (ideal, damping
    1e-6 σ_max), G = token-mean GN on --gn_ctx sequences (fp32 model). Gains π_ideal = ⟨φ, P₀ φ⟩ and π_impl = ⟨φ, J φ⟩
    with J the autodiff JVP of the implemented polar (DiMuon: third_party Polar Express 5 steps fp32; PoLoRA/Nyström:
    optim._polar_express, 8 steps). c: DiMuon 23.0/‖Ψ‖_F (Dimuon.step target lr·√r·(r/32)^0.175, r = 256);
    PoLoRA/Nyström 1/((σ_max A + σ_max B) σ_max(Ψ)) (rho = η/(σ_A+σ_B), dX = rho W/σ_max(W)); Ψ = Kᵀ msign(K q_0).
    a_crit: DiMuon 38 (ω = 1), PoLoRA/Nyström 13.57 (ω = μ = 0.9). η*: tuned lr at that B (B64 interpolated in log).
 7. Rule D: conditioners rebuilt from that batch's own draws (KL fixed point + Nyström H from the 16 draws; DiMuon
    energies from one momentum surrogate m = ḡ + √((1-μ)/(1+μ)) (g_0 - ḡ)); ψ_k = Δlog(k_k/gm(k))/Δlog B on the top-64
    raw-gradient directions a_k b_kᵀ of ḡ with k_k = ‖K_B(a_k b_kᵀ)‖_F; steps 3-5 repeated, step 6 at B = 128 only.

Usage: python scripts/diag/spectral_floor.py --out results/noise_geometry/spectral.json [--smoke]
"""
import argparse
import gc
import importlib.util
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
from lora_playground.checkpoint import load_optimizer_payload
from lora_playground.cond_decomp import _damped_pow
from lora_playground.data import PackingCollator
from lora_playground.optim import _polar_express as polora_polar
from lora_playground.third_party.dimuon import _conditioner, _polar_express as dimuon_polar
from lora_playground.training_kernel import build_peft_model
from lora_playground.utils import collect_lora_pairs_named
from nlalib.polar import PolarJacobian
from nlalib.power import sigma_max_power_iter

_spec = importlib.util.spec_from_file_location("noise_geometry", os.path.join(os.path.dirname(__file__), "noise_geometry.py"))
NG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(NG)
Op, FactorMap, maxrel = NG.Op, NG.FactorMap, NG.maxrel

T0 = time.time()
MOM = {"dimuon": (0.9, 1.0), "polora": (0.9, 0.9), "nystrom": (0.9, 0.9)}
ACRIT = {g: 2 * (1 + mu) / (1 + mu - 2 * om * mu) for g, (mu, om) in MOM.items()}
LR = {"dimuon": {16: 3e-3, 128: 1e-2}, "polora": {16: 5.5e-2, 128: 1e-1}, "nystrom": {16: 5.5e-2, 128: 1e-1}}


def lr_at(geom, B):
    lo, hi = LR[geom][16], LR[geom][128]
    return math.exp(math.log(lo) + (math.log(B) - math.log(16)) / (math.log(128) - math.log(16)) * (math.log(hi) - math.log(lo)))


def gamma_q(mu, om):
    return math.sqrt((om * mu) ** 2 * (1 - mu) / (1 + mu) + (1 - om * mu) ** 2)


def log(**d):
    d["sec"] = round(time.time() - T0, 1)
    print(json.dumps(d), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/mnt/ceph/users/nghosh/lora_ckpt/e15_cbs2_dimuon/r256_lr1e-3/ckpt_step1000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="4,11")
    ap.add_argument("--data_offset", type=int, default=5_000_000)
    ap.add_argument("--n_g", type=int, default=64)
    ap.add_argument("--n_stat", type=int, default=64)
    ap.add_argument("--n_eval", type=int, default=16)
    ap.add_argument("--Bs", default="16,64,128")
    ap.add_argument("--geoms", default="dimuon,polora,nystrom")
    ap.add_argument("--n_dir", type=int, default=4)
    ap.add_argument("--gn_ctx", type=int, default=1)
    ap.add_argument("--k_lowrank", type=int, default=256)
    ap.add_argument("--kl_iters", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n_g, a.n_stat, a.n_eval, a.layers, a.n_dir, a.gn_ctx = 2, 4, 3, "4", 2, 1
    Bs = [int(x) for x in a.Bs.split(",")]
    geoms = a.geoms.split(",")
    layers = {int(x) for x in a.layers.split(",")}
    cfg = NG.ckpt_cfg(a.ckpt)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)

    peft = build_peft_model(
        model_name=cfg["model_name"], training_mode="lora", target_modules="all-linear", lora_r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"], lora_dropout=0.0, dtype=torch.bfloat16, attn_implementation="sdpa",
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
    trip = collect_lora_pairs_named(bare, "default")
    pairs = [(A, B) for A, B, _ in trip]
    n = len(pairs)
    sel = [i for i, nm in enumerate(names) if int(re.search(r"layers\.(\d+)\.", nm).group(1)) in layers]
    A0 = {i: pairs[i][0].detach().float().clone() for i in sel}
    B0 = {i: pairs[i][1].detach().float().clone() for i in sel}
    r = A0[sel[0]].shape[0]
    st = load_optimizer_payload(a.ckpt)["pytorch_state"]["state"]
    MA = {i: st[2 * i]["momentum"].to(dev).float() for i in sel}
    MB = {i: st[2 * i + 1]["momentum"].to(dev).float() for i in sel}
    del st
    mtype = {i: re.search(r"(\w+_proj)\[", names[i]).group(1) for i in sel}
    log(event="loaded", n_pairs=n, selected=len(sel))

    ds = load_from_disk(os.path.join(cfg["data_dir"], "train"))
    coll = PackingCollator(seq_length=cfg["max_seq_length"], mask_dtype=torch.bfloat16)
    mb = cfg["batch_size"]
    total = a.gn_ctx + 16 * a.n_g + sum(a.n_eval * B for B in Bs) + 16 * a.n_stat
    cursor = [min(a.data_offset, len(ds) - total)]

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

    class HostDraw(dict):
        """Per-pair factor gradients kept on the host; d[i] returns them on the GPU (the training activations of a
        backward pass need the GPU memory)."""
        def __getitem__(self, i):
            return [t.to(dev, non_blocking=True) for t in dict.__getitem__(self, i)]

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
        return HostDraw({i: [x.cpu() for x in v] for i, v in out.items()})
    gbar = {i: [torch.zeros_like(A0[i]), torch.zeros_like(B0[i])] for i in sel}
    for b_ in range(a.n_g):
        g = grads(take(16))
        for i in sel:
            gbar[i][0].add_(g[i][0] / a.n_g)
            gbar[i][1].add_(g[i][1] / a.n_g)
    Ng = 16 * a.n_g
    evald = {B: [grads(take(B)) for _ in range(a.n_eval)] for B in Bs}
    log(event="eval_draws")
    stat = [grads(take(16)) for _ in range(a.n_stat)]
    for A, B in pairs:
        A.requires_grad_(False)
        B.requires_grad_(False)
    log(event="stat_draws", K=len(stat))

    # ── conditioners ──
    def kl_fit(draws):
        pv = {i: torch.ones(B0[i].shape[0], device=dev) for i in sel}
        qv = {i: torch.ones(A0[i].shape[1], device=dev) for i in sel}
        for _ in range(a.kl_iters):
            for i in sel:
                CBi = _damped_pow((B0[i].T * maxrel(pv[i])) @ B0[i], -1.0)
                CAi = _damped_pow((A0[i] * maxrel(qv[i])) @ A0[i].T, -1.0)
                q_ = sum(((CBi @ d[i][0]) * d[i][0]).sum(0) for d in draws) / (r * len(draws))
                p_ = sum(((d[i][1] @ CAi) * d[i][1]).sum(1) for d in draws) / (r * len(draws))
                qv[i], pv[i] = q_, p_
        return pv, qv

    def lowrank_part(H):
        dg = H.diagonal().clamp_min(1e-30)
        s = dg.rsqrt()
        lam, V = torch.linalg.eigh(s[:, None] * H * s[None, :])
        lam = lam.clamp_min(1e-8)
        kk = min(a.k_lowrank, lam.numel())
        cand = torch.argsort(lam, descending=True)[:min(kk + 64, lam.numel())]    # the sketch's dominant subspace
        idx = cand[torch.argsort(lam[cand] - 1 - lam[cand].log(), descending=True)[:kk]]
        return V[:, idx].contiguous(), lam[idx]

    def nystrom_parts(draws, pv, qv):
        out = {}
        for i in sel:
            CBi = _damped_pow((B0[i].T * maxrel(pv[i])) @ B0[i], -1.0)
            CAi = _damped_pow((A0[i] * maxrel(qv[i])) @ A0[i].T, -1.0)
            HA = sum(d[i][0].T @ (CBi @ d[i][0]) for d in draws) / (r * len(draws))
            HB = sum((d[i][1] @ CAi) @ d[i][1].T for d in draws) / (r * len(draws))
            UA, KA_ = lowrank_part(0.5 * (HA + HA.T))
            UB, KB_ = lowrank_part(0.5 * (HB + HB.T))
            out[i] = (UA, KA_, UB, KB_)
        return out

    def build(geom, i, MAi=None, MBi=None, kl=None, lr_parts=None):
        """FactorMaps (A, B) of pair i."""
        if geom == "dimuon":
            MAi = MA[i] if MAi is None else MAi
            MBi = MB[i] if MBi is None else MBi
            return (FactorMap(Op("diag", _conditioner(MAi[None], -1, 1e-4)[0]), Op("diag", _conditioner(MAi[None], -2, 1e-4)[0])),
                    FactorMap(Op("diag", _conditioner(MBi[None], -1, 1e-4)[0]), Op("diag", _conditioner(MBi[None], -2, 1e-4)[0])))
        pv, qv = kl
        pd, qd = maxrel(pv[i]), maxrel(qv[i])
        if geom == "polora":
            CB = (B0[i].T * pd) @ B0[i]
            CA = (A0[i] * qd) @ A0[i].T
            return (FactorMap(Op("dense", _damped_pow(CB, -0.5)), Op("diag", qd.rsqrt())),
                    FactorMap(Op("diag", pd.rsqrt()), Op("dense", _damped_pow(CA, -0.5))))
        UA, KA_, UB, KB_ = lr_parts[i]
        Bt = pd.sqrt()[:, None] * B0[i]
        BU = UB.T @ Bt
        CB = Bt.T @ Bt + (BU.T * (KB_ - 1)) @ BU
        At = A0[i] * qd.sqrt()[None, :]
        AU = At @ UA
        CA = At @ At.T + (AU * (KA_ - 1)) @ AU.T
        return (FactorMap(Op("dense", _damped_pow(CB, -0.5)), Op("lr", qd.rsqrt(), UA, KA_.rsqrt() - 1)),
                FactorMap(Op("lr", pd.rsqrt(), UB, KB_.rsqrt() - 1), Op("dense", _damped_pow(CA, -0.5))))

    kl_ref = kl_fit(stat) if set(geoms) & {"polora", "nystrom"} else None
    lr_ref = nystrom_parts(stat, *kl_ref) if "nystrom" in geoms else None
    del stat
    gc.collect()
    log(event="ref_conditioners")

    def maps_for(geom, B=None):
        """{i: (mapA, mapB)}; B = None: reference conditioners; else Rule D from that batch's draws."""
        if B is None:
            return {i: build(geom, i, kl=kl_ref, lr_parts=lr_ref) for i in sel}
        mu, om = MOM[geom]
        if geom == "dimuon":
            f = math.sqrt((1 - mu) / (1 + mu))
            d0 = evald[B][0]
            return {i: build(geom, i, MAi=gbar[i][0] + f * (d0[i][0] - gbar[i][0]),
                             MBi=gbar[i][1] + f * (d0[i][1] - gbar[i][1])) for i in sel}
        return maps_from(geom, evald[B])

    def maps_from(geom, draws):
        """Rule-D conditioners from an explicit draw list (DiMuon: momentum surrogate of draws[0])."""
        mu, om = MOM[geom]
        if geom == "dimuon":
            f = math.sqrt((1 - mu) / (1 + mu))
            d0 = draws[0]
            return {i: build(geom, i, MAi=gbar[i][0] + f * (d0[i][0] - gbar[i][0]),
                             MBi=gbar[i][1] + f * (d0[i][1] - gbar[i][1])) for i in sel}
        kl = kl_fit(draws)
        lrp = nystrom_parts(draws, *kl) if geom == "nystrom" else None
        return {i: build(geom, i, kl=kl, lr_parts=lrp) for i in sel}

    # ── GN quadratic forms (fp32 model) ──
    bare.float()
    pname = {id(p): nm_ for nm_, p in bare.named_parameters()}
    params = [p for pr in pairs for p in pr]
    keys = [pname[id(p)] for p in params]
    prim = tuple(p.detach() for p in params)
    zeros = tuple(torch.zeros_like(p) for p in prim)
    fns = [make_logits_fn(bare, keys, c) for c in ctx]

    def gn_form(i, side, D):
        """DᵀGD for a tangent D on factor (i, side) only (token-mean GN over the contexts)."""
        j = 2 * i + (0 if side == "A" else 1)
        tang = list(zeros)
        tang[j] = D
        h = 0.0
        for f in fns:
            lg, dz = torch.func.jvp(f, prim, tuple(tang))
            p_ = torch.softmax(lg.float(), -1)
            dz = dz.float()
            cz = dz - (p_ * dz).sum(-1, keepdim=True)
            h += (p_ * cz * cz).sum().item()
            del lg, dz, p_, cz
        return h / ntok

    def polar_impl(geom, X):
        if geom == "dimuon":
            return dimuon_polar(X[None], "fp32")[0]
        return polora_polar(X, nsteps=8)

    def smax(M_):
        nf = M_.norm().clamp_min(1e-30)              # pre-scale: fp32 Gram products overflow for ‖M‖ ~ 1e10
        out_ = sigma_max_power_iter((M_ / nf).float(), n_iters=30)
        return (out_[0] if isinstance(out_, tuple) else out_).item() * nf.item()

    def svd(X):
        U, S, Vh = torch.linalg.svd(X, full_matrices=False)
        return U, S, Vh.mT

    res = dict(args=vars(a), layers=sorted(layers), N_g=Ng, ntok_gn=ntok, acrit=ACRIT, geoms={})
    sides = ("A", "B")

    def analyse(geom, maps, B, do_edge, tag):
        mu, om = MOM[geom]
        gam = gamma_q(mu, om)
        eta = lr_at(geom, B)
        rows = []
        for i in sel:
            for si, side in enumerate(sides):
                mp = maps[i][si]
                gb = gbar[i][si]
                Xb = mp.K(gb)
                if side == "B":                       # work with r x d orientation (r ≤ d)
                    T_ = lambda Y: Y.T
                else:
                    T_ = lambda Y: Y
                Xb_ = T_(Xb)
                rr, dd = Xb_.shape
                Ub, sk, Vb = svd(Xb_)
                Ns = [T_(mp.K(gam * (e[i][si] - gb))) for e in evald[B]]
                nu = float(np.mean([N.pow(2).sum().item() for N in Ns])) / (rr * dd)
                nu1 = nu / gam ** 2 / (1 / B + 1 / Ng)                 # single-sequence per-entry variance
                nu_g = nu1 / Ng                                       # ḡ's own noise
                Cr = sum(N @ N.T for N in Ns) / len(Ns)
                evr = torch.linalg.eigvalsh(Cr.double())
                iso_r = (evr[-1] / evr.mean()).item()
                if dd <= 2048:
                    Cd = sum(N.T @ N for N in Ns) / len(Ns)
                    evd = torch.linalg.eigvalsh(Cd.double())
                    iso_d = (evd[-1] / evd.mean()).item()
                else:
                    iso_d = None
                top_n = float(np.mean([torch.linalg.svdvals(N)[0].item() for N in Ns]))
                edge_pred = math.sqrt(nu) * (math.sqrt(dd) + math.sqrt(rr))
                thr = math.sqrt(nu) * (rr * dd) ** 0.25
                n_pred = int((sk > thr).sum())
                gedge = math.sqrt(nu_g) * (math.sqrt(dd) + math.sqrt(rr))
                n_pred_sig = int((sk > max(thr, gedge)).sum())
                Xs = [Xb_ + N for N in Ns]
                comps = torch.zeros(rr, device=dev, dtype=torch.float64)
                n_emp = []
                for X in Xs:
                    U, S, V = svd(X)
                    n_emp.append(int((S > top_n).sum()))
                    Pm = U @ V.T
                    comps += ((Ub.T @ Pm) * Vb.T).sum(1).double()
                comps /= len(Xs)
                n_emp_m = float(np.mean(n_emp))
                ne = int(round(n_emp_m))
                share = (comps[:ne].pow(2).sum() / rr).item()
                kidx = sorted(set(list(range(min(64, rr))) + [int(x) for x in np.unique(np.logspace(0, math.log10(rr), 16).astype(int) - 1)]))
                row = dict(i=i, type=f"{mtype[i]}.{side}", r=rr, d=dd, nu=nu, rho_g=nu_g / nu, iso_r=iso_r, iso_d=iso_d,
                           edge_pred=edge_pred, edge_emp=top_n, thr=thr, n_pred=n_pred, n_pred_above_gbar_bulk=n_pred_sig,
                           n_emp=n_emp_m, share=share, s_top=sk[:8].tolist(),
                           comp={int(k): comps[k].item() for k in kidx})
                if do_edge:
                    X0 = Xs[0]
                    U0, S0, V0 = svd(X0)
                    pj = PolarJacobian(X0.double(), damping=1e-6, relative=True)   # fp64: the rank guard is eps·d·σ_max
                    # step scale c
                    Psi = mp.KT(T_(U0 @ V0.T))
                    if geom == "dimuon":
                        cscale = 23.0 / Psi.norm().item()
                    else:
                        sA, sB, sP = (smax(M_) for M_ in (A0[i], B0[i], Psi))
                        if not (sA + sB) * sP > 0:
                            log(event="cscale_debug", i=i, side=side, sA=sA, sB=sB, sP=sP, psi_fro=Psi.norm().item(),
                                psi_finite=bool(torch.isfinite(Psi).all()), x0_fro=X0.norm().item())
                            sP = float(torch.linalg.matrix_norm(Psi.double(), ord=2))   # debug fallback only
                        cscale = 1.0 / ((sA + sB) * sP)
                    dirs = []
                    for k in range(min(a.n_dir, ne)):
                        dirs.append(("detected", k, torch.outer(Ub[:, k], Vb[:, k])))
                    for k in range(ne, min(ne + a.n_dir, rr)):
                        dirs.append(("buried", k, torch.outer(Ub[:, k], Vb[:, k])))
                    if dd > rr:
                        for j in range(rr - 1, max(rr - 1 - a.n_dir, -1), -1):
                            w = Xb_.T @ U0[:, j]
                            w = w - V0 @ (V0.T @ w)
                            dirs.append(("complement", j, torch.outer(U0[:, j], w / w.norm().clamp_min(1e-30))))
                    edges = []
                    for kind, k, phi in dirs:
                        phi = phi / phi.norm()
                        x = pj.apply(phi.double(), 0.5).float()
                        Dp = mp.KT(T_(x))
                        h = gn_form(i, side, Dp)
                        pi_ideal = (phi.double() * pj.apply(phi.double())).sum().item()
                        _, jv = torch.func.jvp(lambda Z: polar_impl(geom, Z), (X0,), (phi,))
                        pi_impl = (phi * jv).sum().item()
                        e = eta * cscale * h / ACRIT[geom]
                        edges.append(dict(kind=kind, k=k, sigma=(S0[k] if kind == "complement" else S0[min(k, rr - 1)]).item(),
                                          h=h, pi_ideal=pi_ideal, pi_impl=pi_impl, e_ideal=e,
                                          e_impl=e * pi_impl / max(pi_ideal, 1e-30)))
                    row["edges"] = edges
                    row["cscale"] = cscale
                rows.append(row)
        return rows

    def swap_check(geom):
        """Conditioner swap (Rule D one-step check): K16 from half the batch-16 draws, K128 from half the batch-128
        draws, both applied to the SAME other half of the batch-128 draws g_j. Step Δ_j = per-factor unit-Frobenius Ψ_K(g_j) (implemented
        polar) on the selected factors, total norm 1. As dimuon_cond_onestep.py: g1 = mean ⟨ḡ, Δ_j⟩, Gram
        H_jl = Δ_jᵀ G Δ_l (token-mean GN), h_noise = (tr H - ΣH/K)/(K-1), h_sig = ΣH/K² - h_noise/K,
        -ΔL* = g1²/(2(h_sig+h_noise)), η* = g1/(h_sig+h_noise)."""
        Bmax = max(Bs)
        hh = len(evald[Bmax]) // 2
        ev = evald[Bmax][hh:]
        out = {}
        for name, draws in (("K16", evald[min(Bs)][:hh]), ("K128", evald[Bmax][:hh])):
            maps = maps_from(geom, draws)
            dirs = []
            for d in ev:
                D = {}
                for i in sel:
                    for si, side in enumerate(sides):
                        mp = maps[i][si]
                        Z = mp.K(d[i][si])
                        Zt = Z if side == "A" else Z.T
                        P = polar_impl(geom, Zt)
                        P = P if side == "A" else P.T
                        Dd = mp.KT(P)
                        D[(i, si)] = Dd / Dd.norm()
                tot = math.sqrt(sum(x.pow(2).sum().item() for x in D.values()))
                dirs.append({k_: v_ / tot for k_, v_ in D.items()})
            K_ = len(dirs)
            g1s = [sum((gbar[i][si] * D_[(i, si)]).sum().item() for i in sel for si in range(2)) for D_ in dirs]
            H = torch.zeros(K_, K_, dtype=torch.float64)
            for f in fns:
                cz = []
                p_ = None
                for D_ in dirs:
                    tang = list(zeros)
                    for (i, si), v_ in D_.items():
                        tang[2 * i + si] = v_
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
            hn = ((H.trace() - H.sum() / K_) / (K_ - 1)).item()
            hs = (H.sum() / K_ ** 2).item() - hn / K_
            g1 = float(np.mean(g1s))
            out[name] = dict(g1=g1, h_sig=hs, h_noise=hn, dL=g1 ** 2 / (2 * (hs + hn)), dL_sig=g1 ** 2 / (2 * hs),
                             eta=g1 / (hs + hn))
        out["ratio_K128_over_K16"] = {k_: out["K128"][k_] / out["K16"][k_] for k_ in ("dL", "dL_sig", "eta", "g1",
                                                                                     "h_sig", "h_noise")}
        return out

    for geom in geoms:
        res["geoms"][geom] = {"ref": {}, "ruleD": {}}
        res["geoms"][geom]["swap"] = swap_check(geom)
        log(event="swap", geom=geom, **res["geoms"][geom]["swap"]["ratio_K128_over_K16"])
        json.dump(res, open(a.out, "w"))
        maps = maps_for(geom)
        for B in Bs:
            res["geoms"][geom]["ref"][B] = analyse(geom, maps, B, B in (min(Bs), max(Bs)), "ref")
            log(event="ref_done", geom=geom, B=B)
            json.dump(res, open(a.out, "w"))
        # Rule D: ψ on the top-64 raw directions of ḡ, and steps 3-5 (6 at the largest B)
        kk = {}
        for B in Bs:
            mapsB = maps_for(geom, B)
            kk[B] = {}
            for i in sel:
                for si, side in enumerate(sides):
                    U, S, V = svd(gbar[i][si] if side == "A" else gbar[i][si].T)
                    v_ = []
                    for k in range(min(64, U.shape[1])):
                        E = torch.outer(U[:, k], V[:, k])
                        E = E if side == "A" else E.T
                        v_.append(mapsB[i][si].K(E).norm().item())
                    v_ = np.log(np.array(v_))
                    kk[B][f"{i}.{side}"] = (v_ - v_.mean()).tolist()
            res["geoms"][geom]["ruleD"][B] = analyse(geom, mapsB, B, B == max(Bs), "ruleD")
            log(event="ruleD_done", geom=geom, B=B)
            del mapsB
        psi = {}
        for b0, b1 in zip(Bs[:-1], Bs[1:]):
            psi[f"{b0}-{b1}"] = {f: ((np.array(kk[b1][f]) - np.array(kk[b0][f])) / math.log(b1 / b0)).tolist() for f in kk[b0]}
        res["geoms"][geom]["psi"] = psi
        json.dump(res, open(a.out, "w"))
    log(event="done", out=a.out)


if __name__ == "__main__":
    main()
