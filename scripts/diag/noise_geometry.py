"""Noise geometry (B) and per-mode curvature-to-noise (C) of three polar-type direction maps at one frozen state.

State: the DiMuon checkpoint e15_cbs2_dimuon/r256_lr1e-3/ckpt_step1000 (constant lr, batch 16), the state of the
one-step study (previews/dimuon_preconditioner_investigation.md §2). Adapters frozen; data rows from --data_offset on
(unseen by the run).

Each geometry is a per-factor linear map K (frozen at the state) and the direction map
    Ψ(M) = Kᵀ msign(K M)  = ∇_M ‖K M‖_*,
so its steepest-descent norm is ‖X‖ = ‖K⁻ᵀ X‖_op and the dual norm is ‖G‖_* = ‖K G‖_* (nuclear). Per factor
K(E) = left(right(E)):
  dimuon   L E R, L, R = DiMuon's momentum-energy conditioners of the stored momentum (third_party/dimuon.py
           `_conditioner`, power -1/4, max-relative damping 1e-4); cond_decomp.factor_direction(kind="dimuon").
  polora   A: C_B^-1/2 E Q̃^-1/2, B: P̃^-1/2 E C_A^-1/2 (kl-diag-polar-lora; cond_decomp.two_side_direction with the
           pl_full operators of scripts/diag/dimuon_cond_onestep.py), C_B = Bᵀ P̃ B, C_A = A Q̃ Aᵀ, P̃, Q̃ = max-relative
           damped diagonals. P, Q are the KL-coupled diagonal fixed point of the optimizer's own estimator on factor
           gradients (CLAUDE.md: q̂ = (1/r) diag(G_Aᵀ C_B⁻¹ G_A), p̂ = (1/r) diag(G_B C_A⁻¹ G_Bᵀ)), averaged over
           --n_stat production-batch draws disjoint from every evaluation draw (the online EMA replaced by a mean).
  nystrom  kl-lowrank-polar-lora (optim.py LowRankCurvatureWhitenLoRA docstring): metric Q̂ = D^1/2 (I + U(K-I)Uᵀ) D^1/2,
           D = Q̃, U, K = the k eigenpairs of R = diag(H)^-1/2 H diag(H)^-1/2 with the largest KL mass λ-1-log λ,
           H = mean_s G_Aᵀ C_B⁻¹ G_A / r (the statistic the optimizer sketches); A: K(E) = C_B^-1/2 E D^-1/2 R̂^-1/2,
           Kᵀ(Y) = C_B^-1/2 Y R̂^-1/2 D^-1/2 (the factorisation the optimizer uses), C_B = Bᵀ Ŝ B; B mirrored on the left.
Every factor's map is frozen at unit Frobenius norm of Ψ(M) at the stored momentum (DiMuon's per-factor
normalisation; the one-step `opt` weighting), i.e. Ψ_f = s_f Kᵀ msign(K M), s_f = 1/‖Kᵀ msign(K M)‖_F.

B. Non-Euclidean gradient noise scale (Naganuma et al. 2602.03001, eq. 14-17 and 19), in each geometry's dual norm:
    B_S1 = ‖C̃^1/2‖_*² / ‖K ∇L‖_*²   (eq. 17, C̃ = the single-sample covariance of K g on the factor's r side, eq. 14
                                     footnote 5), summed over factors for the aggregate (dual of the max-over-blocks norm)
    B_dir(B) = B (E‖K(g_B - ∇L)‖_*)² / ‖K ∇L‖_*²   (the expectation in eq. 9 measured directly; eq. 14 is its bound)
  and the Euclidean B_l2 = tr C / ‖∇L‖² (eq. 6). ∇L is estimated by ḡ over --n_g batches (N_g sequences); the
  covariance of g_B - ḡ is C (1/B + 1/N_g), corrected for. CBS = (1/(1-√κ))² B_S1 (eq. 19, κ = 1/2: 11.66).

C. Linearised model (Dang et al. 2610.08975 App. G.1, extended to a fixed K): DΨ = Kᵀ (s P₀) K with P₀ = D msign at
   Z = K M (nlalib.polar.PolarJacobian, relative damping --p0_damping). With H̃ = (sP₀)^1/2 K G Kᵀ (sP₀)^1/2 (G the
   token-mean Gauss-Newton on --n_ctx held-out sequences, fp32 model), an eigenvector e of H̃ maps to the parameter
   direction u = Kᵀ (sP₀)^1/2 e, and the transformed noise along it is c̃ = Var⟨g_1, u⟩ = eᵀ (sP₀)^1/2 K C Kᵀ (sP₀)^1/2 e
   (single-sequence covariance C). Reported per top mode: h̃, c̃, CNR = h̃²/c̃, the scale-free h̃/c̃, and the signal
   g̃ = ⟨ḡ, u⟩.

Usage: python scripts/diag/noise_geometry.py --out results/noise_geometry/main.json [--smoke]
"""
import argparse
import gc
import json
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
from lora_playground.third_party.dimuon import _conditioner
from lora_playground.training_kernel import build_peft_model
from lora_playground.utils import collect_lora_pairs_named
from nlalib.lanczos import lanczos_full
from nlalib.polar import BlockPolarJacobian

T0 = time.time()


def log(**d):
    d["sec"] = round(time.time() - T0, 1)
    print(json.dumps(d), flush=True)


def ckpt_cfg(ckpt):
    cmd = json.load(open(os.path.join(ckpt, "meta.json")))["cfg_snapshot"]["command"]
    get = lambda k: re.search(rf"--{k} (\S+)", cmd).group(1)
    return dict(model_name=get("model_name"), data_dir=get("data_dir"), lora_r=int(get("lora_r")),
                lora_alpha=int(get("lora_alpha")), max_seq_length=int(get("max_seq_length")),
                batch_size=int(get("batch_size")), optimizer=get("optimizer"))


def maxrel(x):
    return x / x.max().clamp_min(1e-30) + 1e-4


# ── per-factor operators: K(E) = left(right(E)), Kᵀ(Y) = leftT(rightT(Y)) ──
class Op:
    """Side operator on one axis of a factor: None (identity), a vector (diagonal), a dense symmetric matrix, or a
    low-rank whitener ('lr', dis, U, kis): X ↦ D^-1/2 R̂^-1/2 applied as `apply`, its transpose R̂^-1/2 D^-1/2 as
    `applyT`, with R̂^-1/2 = I + U (K^-1/2 - 1) Uᵀ, dis = D^-1/2 (vector), kis = K^-1/2 - 1."""

    def __init__(self, kind, *a):
        self.kind, self.a = kind, a

    def mat(self, X, side, T=False):
        """side 'L': op @ X (op acts on rows); 'R': X @ op (acts on columns). T: the transpose operator."""
        k, a = self.kind, self.a
        if k == "id":
            return X
        if k == "diag":
            v = a[0]
            return v[:, None] * X if side == "L" else X * v[None, :]
        if k == "dense":
            M = a[0]
            return M @ X if side == "L" else X @ M
        dis, U, kis = a
        # F = D^-1/2 R̂^-1/2 (right-multiply form, A side): X F = (X D^-1/2) R̂^-1/2 ; Fᵀ = R̂^-1/2 D^-1/2.
        # Left form (B side): G = R̂^-1/2 D^-1/2, G X = R̂^-1/2 (D^-1/2 X); Gᵀ X = D^-1/2 (R̂^-1/2 X).
        def rhat_right(Y):
            return Y + ((Y @ U) * kis[None, :]) @ U.T

        def rhat_left(Y):
            return Y + U @ (kis[:, None] * (U.T @ Y))
        if side == "R":
            return rhat_right(X * dis[None, :]) if not T else rhat_right(X) * dis[None, :]
        return rhat_left(dis[:, None] * X) if not T else dis[:, None] * rhat_left(X)


class FactorMap:
    def __init__(self, left, right):
        self.left, self.right = left, right

    def K(self, E):
        return self.left.mat(self.right.mat(E, "R"), "L")

    def KT(self, Y):
        return self.left.mat(self.right.mat(Y, "R", T=True), "L", T=True)


def nuc(X):
    return torch.linalg.svdvals(X.float()).sum().item()


def small_gram(X, side):
    """r x r Gram on the factor's r side: A (r x d) rows: X Xᵀ; B (d x r) columns: Xᵀ X."""
    X = X.float()
    return X @ X.T if side == "A" else X.T @ X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/mnt/ceph/users/nghosh/lora_ckpt/e15_cbs2_dimuon/r256_lr1e-3/ckpt_step1000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_offset", type=int, default=5_000_000)
    ap.add_argument("--n_ctx", type=int, default=8)
    ap.add_argument("--n_g", type=int, default=64, help="production batches (16 seqs) for ḡ")
    ap.add_argument("--n_stat", type=int, default=64, help="production batches for the PoLoRA/Nyström statistics")
    ap.add_argument("--n_eval", type=int, default=16, help="evaluation draws per batch size")
    ap.add_argument("--Bs", default="16,64,128")
    ap.add_argument("--geoms", default="dimuon,polora,nystrom")
    ap.add_argument("--kl_iters", type=int, default=3)
    ap.add_argument("--k_lowrank", type=int, default=256)
    ap.add_argument("--p0_damping", type=float, default=1e-3)
    ap.add_argument("--lanczos_m", type=int, default=48)
    ap.add_argument("--gpu_rows", type=int, default=12)
    ap.add_argument("--top_k", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip_C", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n_g, a.n_stat, a.n_eval, a.n_ctx, a.lanczos_m, a.top_k, a.Bs = 2, 2, 2, 2, 4, 3, "16"
    Bs = [int(x) for x in a.Bs.split(",")]
    geoms = a.geoms.split(",")
    cfg = ckpt_cfg(a.ckpt)
    assert cfg["optimizer"] == "dimuon-lora", cfg
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)

    peft = build_peft_model(
        model_name=cfg["model_name"], training_mode="lora", target_modules="all-linear",
        lora_r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0, dtype=torch.bfloat16,
        attn_implementation="sdpa", use_liger=False, liger_flce=False, gradient_checkpointing=False,
        compile_mode=None, device=dev, world_size=1, local_rank=0)
    bare, model = peft.bare_model, peft.train_model
    bare.load_adapter(os.path.join(a.ckpt, "adapter"), adapter_name="default", is_trainable=False)
    bare.set_adapter("default")
    for p in bare.parameters():
        p.requires_grad_(False)
    trip = collect_lora_pairs_named(bare, "default")
    names = [nm for _, _, nm in trip]
    mods = [bare.get_submodule(nm.split("[")[0]) for nm in names]
    for m in mods:
        m.lora_A["default"].float()
        m.lora_B["default"].float()
    trip = collect_lora_pairs_named(bare, "default")
    pairs = [(A, B) for A, B, _ in trip]
    n = len(pairs)
    A0 = [A.detach().float().clone() for A, _ in pairs]
    B0 = [B.detach().float().clone() for _, B in pairs]
    r = A0[0].shape[0]
    payload = load_optimizer_payload(a.ckpt)
    st = payload["pytorch_state"]["state"]
    assert len(st) == 2 * n, (len(st), n)
    MA = [st[2 * i]["momentum"].to(dev).float() for i in range(n)]
    MB = [st[2 * i + 1]["momentum"].to(dev).float() for i in range(n)]
    del payload, st
    mtype = [re.search(r"(\w+_proj)\[", nm).group(1) for nm in names]
    nparam = sum(x.numel() for x in A0) + sum(x.numel() for x in B0)
    log(event="loaded", n_pairs=n, r=r, lora_params=nparam)

    # ── data ──
    ds = load_from_disk(os.path.join(cfg["data_dir"], "train"))
    coll = PackingCollator(seq_length=cfg["max_seq_length"], mask_dtype=torch.bfloat16)
    mb = cfg["batch_size"]
    total = a.n_ctx + 16 * a.n_g + sum(a.n_eval * B for B in Bs) + 16 * a.n_stat * (
        1 if [g for g in geoms if g in ("polora", "nystrom")] else 0)
    cursor = [min(a.data_offset, len(ds) - total)]     # as dimuon_cond_onestep.py: a slice the run never reached
    log(event="data", n_rows=len(ds), start=cursor[0], total=total)

    def take(nrows):
        lo = cursor[0]
        cursor[0] += nrows
        assert cursor[0] <= len(ds)
        return ds.select(range(lo, lo + nrows))
    ctx_rows = take(a.n_ctx)
    ctx = [{k: v.to(dev) for k, v in coll([ctx_rows[j]]).items()} for j in range(len(ctx_rows))]
    ntok = sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx)

    for A, B in pairs:
        A.requires_grad_(True)
        B.requires_grad_(True)
    model.train()

    def batch_grads(rows):
        """factor gradients (fp32, GPU) of the mean loss over `rows` (micro-batches of mb, as train.py)."""
        acc = len(rows) // mb
        gA = [torch.zeros_like(x) for x in A0]
        gB = [torch.zeros_like(x) for x in B0]
        for mbt in DataLoader(rows, batch_size=mb, shuffle=False, num_workers=0, collate_fn=coll):
            (model(**{k: v.to(dev) for k, v in mbt.items()}).loss / acc).backward()
            for i, (A, B) in enumerate(pairs):
                gA[i].add_(A.grad.float())
                gB[i].add_(B.grad.float())
                A.grad = B.grad = None
        return gA, gB

    # ḡ (and its first half, for the ḡ-noise check)
    gbar = ([torch.zeros_like(x) for x in A0], [torch.zeros_like(x) for x in B0])
    gh1 = ([torch.zeros_like(x) for x in A0], [torch.zeros_like(x) for x in B0])
    tg = time.time()
    for b_ in range(a.n_g):
        gA, gB = batch_grads(take(16))
        for i in range(n):
            gbar[0][i].add_(gA[i] / a.n_g)
            gbar[1][i].add_(gB[i] / a.n_g)
            if b_ < a.n_g // 2:
                gh1[0][i].add_(gA[i] / (a.n_g // 2))
                gh1[1][i].add_(gB[i] / (a.n_g // 2))
        del gA, gB
        if b_ == 0:
            log(event="timing_g_batch", sec_per_16=time.time() - tg)
    Ng = 16 * a.n_g
    log(event="gbar", N_g=Ng)

    def to_cpu(gA, gB):
        return [x.to(torch.bfloat16).cpu() for x in gA], [x.to(torch.bfloat16).cpu() for x in gB]

    evald = {}
    for B in Bs:
        evald[B] = []
        te = time.time()
        for k in range(a.n_eval):
            evald[B].append(to_cpu(*batch_grads(take(B))))
        log(event="eval_draws", B=B, K=a.n_eval, sec=time.time() - te)
    need_stat = [g for g in geoms if g in ("polora", "nystrom")]
    stat = []
    if need_stat:
        for k in range(a.n_stat):
            stat.append(to_cpu(*batch_grads(take(16))))
        log(event="stat_draws", K=len(stat))
    for A, B in pairs:
        A.requires_grad_(False)
        B.requires_grad_(False)
    log(event="data_rows_used", hi=cursor[0])

    # ── PoLoRA KL-coupled diagonal fixed point from the stat draws (optimizer's estimator, mean instead of EMA) ──
    pv = [torch.ones(x.shape[0], device=dev) for x in B0]          # P on d_out
    qv = [torch.ones(x.shape[1], device=dev) for x in A0]          # Q on d_in
    if need_stat:
        for it in range(a.kl_iters):
            for i in range(n):
                CB = (B0[i].T * maxrel(pv[i])) @ B0[i]
                CA = (A0[i] * maxrel(qv[i])) @ A0[i].T
                CBi, CAi = _damped_pow(CB, -1.0), _damped_pow(CA, -1.0)
                q_ = torch.zeros_like(qv[i])
                p_ = torch.zeros_like(pv[i])
                for gA, gB in stat:
                    GA, GB = gA[i].to(dev).float(), gB[i].to(dev).float()
                    q_ += ((CBi @ GA) * GA).sum(0) / r
                    p_ += ((GB @ CAi) * GB).sum(1) / r
                qv[i], pv[i] = q_ / len(stat), p_ / len(stat)
            log(event="kl_iter", it=it)

    # ── Nyström low-rank parts: H = mean_s G_Aᵀ C_B⁻¹ G_A / r (d_in) and G_B C_A⁻¹ G_Bᵀ / r (d_out) ──
    lowrank = {}

    def lowrank_part(H):
        dg = H.diagonal().clamp_min(1e-30)
        s = dg.rsqrt()
        lam, V = torch.linalg.eigh(s[:, None] * H * s[None, :])
        lam = lam.clamp_min(1e-8)
        kk = min(a.k_lowrank, lam.numel())
        # The optimizer's Nyström sketch (rank l = k + oversample 64) only sees R's dominant subspace, so the KL-mass
        # selection runs over the top-l eigenvalues, not the whole spectrum (whose tiny eigenvalues have the largest
        # KL mass and would get gains up to 1/√λ).
        cand = torch.argsort(lam, descending=True)[:min(kk + 64, lam.numel())]
        idx = cand[torch.argsort(lam[cand] - 1 - lam[cand].log(), descending=True)[:kk]]
        return V[:, idx].contiguous(), lam[idx], (lam[idx] - 1 - lam[idx].log()).sum() / (lam - 1 - lam.log()).sum()
    if "nystrom" in geoms:
        tn = time.time()
        for i in range(n):
            CB = (B0[i].T * maxrel(pv[i])) @ B0[i]
            CA = (A0[i] * maxrel(qv[i])) @ A0[i].T
            CBi, CAi = _damped_pow(CB, -1.0), _damped_pow(CA, -1.0)
            HA = torch.zeros(A0[i].shape[1], A0[i].shape[1], device=dev)
            HB = torch.zeros(B0[i].shape[0], B0[i].shape[0], device=dev)
            for gA, gB in stat:
                GA, GB = gA[i].to(dev).float(), gB[i].to(dev).float()
                HA += GA.T @ (CBi @ GA)
                HB += (GB @ CAi) @ GB.T
            HA /= r * len(stat)
            HB /= r * len(stat)
            UA, KA_, shA = lowrank_part(0.5 * (HA + HA.T))
            UB, KB_, shB = lowrank_part(0.5 * (HB + HB.T))
            lowrank[i] = (UA, KA_, UB, KB_)
            del HA, HB
            if i < 2 or i % 16 == 0:
                log(event="nystrom_pair", i=i, kl_share_A=shA.item(), kl_share_B=shB.item(), sec=time.time() - tn)
    del stat
    gc.collect()

    # ── geometries ──
    def build(geom):
        maps = []
        for i in range(n):
            if geom == "dimuon":
                LA = _conditioner(MA[i][None], -1, 1e-4)[0]
                RA = _conditioner(MA[i][None], -2, 1e-4)[0]
                LB = _conditioner(MB[i][None], -1, 1e-4)[0]
                RB = _conditioner(MB[i][None], -2, 1e-4)[0]
                maps += [FactorMap(Op("diag", LA), Op("diag", RA)), FactorMap(Op("diag", LB), Op("diag", RB))]
                continue
            if geom == "polora":
                pd, qd = maxrel(pv[i]), maxrel(qv[i])
                CB = (B0[i].T * pd) @ B0[i]
                CA = (A0[i] * qd) @ A0[i].T
                maps += [FactorMap(Op("dense", _damped_pow(CB, -0.5)), Op("diag", qd.rsqrt())),
                         FactorMap(Op("diag", pd.rsqrt()), Op("dense", _damped_pow(CA, -0.5)))]
                continue
            UA, KA_, UB, KB_ = lowrank[i]
            pd, qd = maxrel(pv[i]), maxrel(qv[i])
            # metric Ŝ = D^1/2 R̂ D^1/2: C_B = Bᵀ Ŝ B with B̃ = D^1/2 B
            Bt = pd.sqrt()[:, None] * B0[i]
            BU = UB.T @ Bt
            CB = Bt.T @ Bt + (BU.T * (KB_ - 1)) @ BU
            At = A0[i] * qd.sqrt()[None, :]
            AU = At @ UA
            CA = At @ At.T + (AU * (KA_ - 1)) @ AU.T
            maps += [FactorMap(Op("dense", _damped_pow(CB, -0.5)), Op("lr", qd.rsqrt(), UA, KA_.rsqrt() - 1)),
                     FactorMap(Op("lr", pd.rsqrt(), UB, KB_.rsqrt() - 1), Op("dense", _damped_pow(CA, -0.5)))]
        return maps

    def factors(gA, gB):
        out = []
        for i in range(n):
            out += [gA[i], gB[i]]
        return out
    sides = ["A", "B"] * n
    ftype = [f"{mtype[i]}.{s}" for i in range(n) for s in "AB"]
    Mf = factors(MA, MB)
    gbar_f = factors(*gbar)
    gh1_f = factors(*gh1)

    # Euclidean (raw) GNS, geometry-free
    res = dict(args=vars(a), cfg=cfg, n_pairs=n, ntok_ctx=ntok, N_g=Ng, geoms={})
    sig2 = sum(x.pow(2).sum().item() for x in gbar_f)
    eu = {}
    for B in Bs:
        e2 = []
        for gA, gB in evald[B]:
            e2.append(sum((g.to(dev).float() - gb).pow(2).sum().item() for g, gb in zip(factors(gA, gB), gbar_f)))
        trC = float(np.mean(e2)) / (1 / B + 1 / Ng)
        eu[B] = dict(trC=trC, signal2=sig2 - trC / Ng, B_l2=trC / (sig2 - trC / Ng))
    res["euclid"] = eu
    log(event="euclid", **{str(B): eu[B]["B_l2"] for B in Bs})

    # GN product on the factor tangents (fp32 model set before stage C, math SDPA via make_logits_fn)
    pname = {id(p): nm_ for nm_, p in bare.named_parameters()}
    params = [p for pr in pairs for p in pr]
    keys = [pname[id(p)] for p in params]
    prim = tuple(p.detach() for p in params)

    def gn(tangents):
        out = [torch.zeros_like(t) for t in tangents]
        for c in ctx:
            f = make_logits_fn(bare, keys, c)
            lg, dz = torch.func.jvp(f, prim, tuple(tangents))
            pr_ = torch.softmax(lg.float(), -1)
            dz = dz.float()
            w = pr_ * (dz - (pr_ * dz).sum(-1, keepdim=True)) / ntok
            del dz, pr_
            _, vjp_fn = torch.func.vjp(f, *prim)
            gs = vjp_fn(w.to(lg.dtype))
            for o_, g_ in zip(out, gs):
                o_.add_(g_.float())
            del lg, w, gs, vjp_fn
        return out

    def prep_geom(geom):
        tgeo = time.time()
        maps = build(geom)
        Zs = [mp.K(M) for mp, M in zip(maps, Mf)]
        # per-factor unit-Frobenius scale of Ψ at the stored momentum (ideal msign)
        sc = []
        for mp, Z in zip(maps, Zs):
            U_, _, Vh_ = torch.linalg.svd(Z, full_matrices=False)
            sc.append(1.0 / mp.KT(U_ @ Vh_).norm().item())
            del U_, Vh_
        bpj = BlockPolarJacobian(Zs, damping=a.p0_damping, relative=True, scales=sc)
        # kernel check: the actual direction msign(Z) is in ker P₀ (homogeneity of degree 0)
        kern = []
        for blk, Z in zip(bpj.blocks[:8], Zs[:8]):
            U_, _, Vh_ = torch.linalg.svd(Z, full_matrices=False)
            D_ = U_ @ Vh_
            kern.append((blk.apply(D_).norm() / (blk.apply(torch.randn_like(D_) * D_.norm() / D_.numel() ** 0.5).norm()
                                                  .clamp_min(1e-30))).item())
        log(event="geom_built", geom=geom, sec=time.time() - tgeo, kernel_ratio_max=max(kern))
        return maps, Zs, sc, bpj, kern

    def stage_B(geom, maps):
        # ── B: noise scale in the dual norm ‖K·‖_* ──
        per_f = []
        for fi, (mp, gb, gh, sd) in enumerate(zip(maps, gbar_f, gh1_f, sides)):
            Kg = mp.K(gb)
            row = dict(f=fi, type=ftype[fi], signal_nuc=nuc(Kg), half_diff_nuc=nuc(mp.K(gh - gb)),
                       signal_fro2=Kg.pow(2).sum().item())
            per_f.append(row)
        for B in Bs:
            grams = [None] * len(maps)
            nucs = [[] for _ in maps]
            fro2 = [[] for _ in maps]
            for gA, gB in evald[B]:
                for fi, (mp, g, gb) in enumerate(zip(maps, factors(gA, gB), gbar_f)):
                    E = mp.K(g.to(dev).float() - gb)
                    nucs[fi].append(nuc(E))
                    fro2[fi].append(E.pow(2).sum().item())
                    G_ = small_gram(E, sides[fi])
                    grams[fi] = G_ if grams[fi] is None else grams[fi] + G_
            corr = 1 / B / (1 / B + 1 / Ng)
            for fi in range(len(maps)):
                C1 = grams[fi] / len(evald[B]) / (1 / B + 1 / Ng)             # single-sample r-side covariance
                ev = torch.linalg.eigvalsh(0.5 * (C1 + C1.T).double()).clamp_min(0)
                per_f[fi][f"trCsqrt_B{B}"] = ev.sqrt().sum().item()
                per_f[fi][f"noise_nuc_B{B}"] = float(np.mean(nucs[fi])) * corr ** 0.5
                per_f[fi][f"trC_B{B}"] = float(np.mean(fro2[fi])) / (1 / B + 1 / Ng)
        agg = {}
        S = sum(x["signal_nuc"] for x in per_f)
        for B in Bs:
            Nc = sum(x[f"trCsqrt_B{B}"] for x in per_f)
            Nd = sum(x[f"noise_nuc_B{B}"] for x in per_f)
            trC = sum(x[f"trC_B{B}"] for x in per_f)
            sf2 = sum(x["signal_fro2"] for x in per_f)
            agg[B] = dict(B_S1=Nc ** 2 / S ** 2, B_dir=B * Nd ** 2 / S ** 2, CBS_S1_kappa_half=11.657 * Nc ** 2 / S ** 2,
                          B_l2_conditioned=trC / (sf2 - trC / Ng),
                          signal_nuc=S, noise1024_over_signal=Nd * (B / Ng) ** 0.5 / S)
        bytype = {}
        for t in sorted(set(ftype)):
            rows_ = [x for x in per_f if x["type"] == t]
            bytype[t] = {str(B): float(np.median([x[f"trCsqrt_B{B}"] ** 2 / x["signal_nuc"] ** 2 for x in rows_]))
                         for B in Bs}
        log(event="noise_scale", geom=geom, **{f"B_S1_B{B}": agg[B]["B_S1"] for B in Bs},
            **{f"B_dir_B{B}": agg[B]["B_dir"] for B in Bs})
        return dict(agg=agg, bytype=bytype, per_factor=per_f)

    def stage_C(geom, maps, Zs, sc, bpj, kern):
        # ── C: Lanczos on H̃ = (sP₀)^1/2 K G Kᵀ (sP₀)^1/2 ──
        sizes = [Z.numel() for Z in Zs]
        offs = np.cumsum([0] + sizes)

        def split(x):
            return [x[offs[j]:offs[j + 1]].reshape(Zs[j].shape) for j in range(len(Zs))]

        def flat(xs):
            return torch.cat([t.reshape(-1) for t in xs])
        tl = [time.time()]

        def product(j, q):
            y = split(bpj.apply(q.float(), 0.5))
            tang = [mp.KT(yy) for mp, yy in zip(maps, y)]
            Gt = gn(tang)
            z = flat([mp.K(gg) for mp, gg in zip(maps, Gt)])
            out = bpj.apply(z, 0.5)
            if j == 0:
                log(event="timing_product", geom=geom, sec=time.time() - tl[0])
            return out
        v0 = torch.randn(int(offs[-1]), device=dev, generator=torch.Generator(device=dev).manual_seed(0))
        out = lanczos_full(product, v0, a.lanczos_m, dot_dtype=torch.float32, gpu_rows=a.gpu_rows,
                           log=lambda s: log(event="lanczos", geom=geom, msg=s))
        al, be = np.asarray(out["alpha"]), np.asarray(out["beta"])
        m = len(al)
        T = np.diag(al) + np.diag(be[:m - 1], 1) + np.diag(be[:m - 1], -1)
        th, Y = np.linalg.eigh(T)
        order = np.argsort(th)[::-1]
        th, Y = th[order], Y[:, order]
        m2 = max(2, (3 * m) // 4)                         # Ritz values from the prefix: convergence check
        T2 = T[:m2, :m2]
        th2 = np.sort(np.linalg.eigvalsh(T2))[::-1]
        kk = min(a.top_k, m)
        Yt = torch.as_tensor(Y[:, :kk], dtype=torch.float32, device=dev)

        def ritz_proj(zvec):
            """⟨z, e_i⟩ for the top-kk Ritz vectors e_i = Q y_i, via the stored basis (z in Z-space, flat)."""
            Qg = out["Qg"]
            c = Qg @ zvec
            if out["Qc"] is not None:
                c = torch.cat([c, (out["Qc"] @ zvec.cpu()).to(dev)])
            return (c[:m] @ Yt)

        # transformed gradient z = (sP₀)^1/2 K g ; ⟨g, u_i⟩ = ⟨z, e_i⟩
        def zmap(gf):
            return bpj.apply(flat([mp.K(g) for mp, g in zip(maps, gf)]), 0.5)
        gsig = ritz_proj(zmap(gbar_f))
        proj2 = {}
        for B in Bs:
            acc = torch.zeros(kk, device=dev, dtype=torch.float64)
            for gA, gB in evald[B]:
                d_ = [g.to(dev).float() - gb for g, gb in zip(factors(gA, gB), gbar_f)]
                acc += ritz_proj(zmap(d_)).double().pow(2)
            proj2[B] = (acc / len(evald[B]) / (1 / B + 1 / Ng)).cpu().numpy()      # single-sequence c̃_i
        cpool = np.mean([proj2[B] for B in Bs], axis=0)
        modes = []
        for i_ in range(kk):
            h_, c_ = float(th[i_]), float(cpool[i_])
            modes.append(dict(i=i_, h=h_, c=c_, CNR=h_ * h_ / max(c_, 1e-300), h_over_c=h_ / max(c_, 1e-300),
                              g_signal=float(gsig[i_]),
                              h_prefix=float(th2[i_]) if i_ < len(th2) else None,
                              **{f"c_B{B}": float(proj2[B][i_]) for B in Bs}))
        res["geoms"][geom].update(scales_median=float(np.median(sc)), kernel_ratio_max=max(kern), modes=modes,
                                  lanczos_m=m, lanczos_sec=out["seconds"], ritz_all=[float(x) for x in th])
        log(event="modes", geom=geom, top=[(round(x["h"], 6), round(x["CNR"], 4)) for x in modes[:8]])
        pass

    def save():
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    for geom in geoms:                      # B for every geometry first (no GN products)
        maps, Zs, sc, bpj, kern = prep_geom(geom)
        res["geoms"][geom] = stage_B(geom, maps)
        res["geoms"][geom].update(scales_median=float(np.median(sc)), kernel_ratio_max=max(kern))
        del maps, Zs, bpj
        gc.collect()
        torch.cuda.empty_cache()
        save()
    log(event="stage_B_done", out=a.out)
    if not a.skip_C:
        bare.float()
        for geom in geoms:
            maps, Zs, sc, bpj, kern = prep_geom(geom)
            stage_C(geom, maps, Zs, sc, bpj, kern)
            del maps, Zs, bpj
            gc.collect()
            torch.cuda.empty_cache()
            save()
    log(event="done", out=a.out)


if __name__ == "__main__":
    main()
